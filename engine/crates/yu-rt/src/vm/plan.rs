use rustc_hash::FxHashMap;
use smallvec::{smallvec, SmallVec};
use yu_log::{Boundary, Diag};

use crate::code;
use crate::diag;
use crate::event::{ArgValue, Domain};
use crate::expr::{ParamTy, RawInstr, SimpleExpr};
use crate::semantics::{RefIntParamMode, SjisCodeMode, WindowPayloadMode};
use crate::tables::{ScriptFile, WindowRec};
use crate::task::StepOutcome;
use crate::value::{ElemType, Value, VarRef, VarSpace};

use super::handlers::helpers::{sp_trace, str_char_count_with};
use super::handlers::{HandlerKind, GOSUB_MAX_CALLS, NEST_LIMIT};
use super::{Cmd, ExecState, IfFrame, LabelTarget, LoopFrame, Vm, VmError};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum IntExpr {
    Const(i64),
    Var(VarRef),
    VarOpConst { var: VarRef, op: u8, value: i64 },
    ConstOpVar { value: i64, op: u8, var: VarRef },
    VarOpVar { lhs: VarRef, op: u8, rhs: VarRef },
}

#[derive(Clone, Copy)]
pub(super) enum ExprOp {
    ConstI32(i32),
    ConstPool(u32),
    LoadVar(VarRef),
    LoadArr1(VarRef),
    LoadArr2(VarRef),
    LoadArrN { var: VarRef, dims: u8 },
    LoadLc,
    LoadMouseX,
    LoadMouseY,
    LoadKeyCode(u16),
    LoadCountCode(u16),
    LoadPint,
    LoadRint,
    LoadPflg,
    LoadRflg,
    LoadTint,
    LoadInp,
    LoadSys(u16),
    LoadSysArr { id: u16, dims: u8 },
    Bin(u8),
    Neg,
    StrVarEqLit { var: u16, span: u16, ne: bool },
    StrVarEqVar { lhs: u16, rhs: u16, ne: bool },
    StrArr1EqLit { var: u16, span: u16, ne: bool },
    StrArr1EqVar { arr: u16, var: u16, ne: bool },
    StrArr1EqArr1 { lhs: u16, rhs: u16, ne: bool },
    StrSysEqLit { which: u8, span: u16, ne: bool },
    StrSysEqVar { which: u8, var: u16, ne: bool },
}

#[derive(Clone, Copy)]
pub(super) enum ExprRef {
    Const(i32),
    Var(VarRef),
    Code { start: u32, len: u16 },
}

#[derive(Clone, Copy)]
pub(super) enum StrPart {
    Lit(u16),
    Var(VarRef),
    Arr1(VarRef, ExprRef),
    Pstr(ExprRef),
    Rstr(ExprRef),
    Tstr(ExprRef),
    Int(ExprRef),
}

#[derive(Clone, Copy)]
pub(super) enum CallArgExpr {
    Int(ExprRef),
    StrLit(u16),
    StrVar(VarRef),
    StrParts { start: u32, len: u8 },
}

#[derive(Clone, Copy)]
pub(super) struct CallArg {
    idx: u8,
    ty: ParamTy,
    expr: CallArgExpr,
}

#[derive(Clone, Copy)]
pub(super) struct CallPlan {
    target: LabelTarget,
    args_start: u32,
    args_len: u8,
}

#[derive(Clone, Copy)]
pub(super) enum VarInfoKind {
    Type,
    DimNum,
    DimSize(u8),
    Length,
    StrType,
    SearchInt {
        needle: ExprRef,
        start: Option<ExprRef>,
    },
    SearchStrLit {
        span: u16,
        start: Option<ExprRef>,
    },
    SearchStrParts {
        parts_start: u32,
        parts_len: u8,
        start: Option<ExprRef>,
    },
}

#[derive(Clone, Copy)]
pub(super) struct VarInfoPlan {
    set: VarRef,
    target: Option<VarRef>,
    kind: VarInfoKind,
}

#[derive(Clone, Copy)]
pub(super) enum LoopFillValue {
    Int(i64),
    Str(u16),
}

#[derive(Clone, Copy)]
pub(super) struct LoopFillPlan {
    limit: ExprRef,
    var: VarRef,
    row: Option<ExprRef>,
    lc_offset: i32,
    value: LoopFillValue,
    let_opcode: u8,
    loopend_opcode: u8,
}

#[derive(Clone, Copy)]
enum Plan {
    Generic,
    Noop,
    Word(WindowRec),
    ReturnCode(Option<WindowRec>),
    IfEnd,
    IfBlend,
    LoopEnd,
    ElseAlways,
    If {
        cond: ExprRef,
        else_pc: u32,
        end_pc: u32,
    },
    ElseCond {
        cond: ExprRef,
        next_pc: u32,
    },
    LoopInf {
        end_pc: u32,
    },
    Loop {
        limit: ExprRef,
        end_pc: u32,
    },
    LoopFill(u32),
    LetScalar {
        var: VarRef,
        op: u8,
        value: ExprRef,
    },
    LetArray {
        var: VarRef,
        dims: u8,
        op: u8,
        code_len: u16,
        code_start: u32,
    },
    LetStrLit {
        var: VarRef,
        span: u16,
    },
    LetStrVar {
        dst: VarRef,
        src: VarRef,
    },
    LetStrParts {
        var: VarRef,
        start: u32,
        len: u8,
    },
    DeclareInt {
        var: VarRef,
        init: ExprRef,
    },
    DeclareFloat {
        var: VarRef,
        pool_idx: u32,
    },
    DeclareStrLit {
        var: VarRef,
        span: u16,
    },
    DeclareStrVar {
        dst: VarRef,
        src: VarRef,
    },
    DeclareStrParts {
        var: VarRef,
        start: u32,
        len: u8,
    },
    Cg {
        id_start: u32,
        id_len: u16,
        idno_start: u32,
        idno_len: u16,
        args_start: u32,
        args_len: u8,
    },
    Go(LabelTarget),
    Gosub(u32),
    Return {
        rets_start: u32,
        rets_len: u8,
    },
    VarInfo(u32),
}

#[derive(Clone, Copy)]
pub(crate) struct Op {
    pub(crate) opcode: u8,
    plan: Plan,
}

impl Op {
    pub(crate) const GENERIC: Op = Op {
        opcode: 0,
        plan: Plan::Generic,
    };
}

// WORD is a raw byte string and RETURNCODE uses only window metadata. Keep
// record-delimited projects on the generic path for their length repairs.
fn text_plan(kind: HandlerKind, mode: WindowPayloadMode, windows: &[WindowRec], pool_len: usize) -> Plan {
    if mode != WindowPayloadMode::Exact {
        return Plan::Generic;
    }
    match windows {
        [] if kind == HandlerKind::ReturnCode => Plan::ReturnCode(None),
        [w] if (w.offset as usize)
            .checked_add(w.length as usize)
            .is_some_and(|end| end <= pool_len) =>
        {
            match kind {
                HandlerKind::Word => Plan::Word(*w),
                HandlerKind::ReturnCode => Plan::ReturnCode(Some(*w)),
                _ => Plan::Generic,
            }
        }
        _ => Plan::Generic,
    }
}

const COMPILE_BLOCK: usize = 64;

// Plans hold indices into append-only pools, so building another block can
// grow the vectors without invalidating previously compiled jumps or operands.
#[derive(Default)]
pub(super) struct CompiledScript {
    pub(super) ops: Box<[Option<Op>]>,
    pub(super) cmds: Box<[Option<Box<Cmd>>]>,
    pub(super) failed: FxHashMap<u32, Diag>,
    exprs: Vec<ExprOp>,
    ints: Vec<i64>,
    strs: Vec<u8>,
    str_spans: Vec<(u32, u32)>,
    str_parts: Vec<StrPart>,
    calls: Vec<CallPlan>,
    call_args: Vec<CallArg>,
    cg_args: Vec<CgArg>,
    varinfos: Vec<VarInfoPlan>,
    loop_fills: Vec<LoopFillPlan>,
}

#[derive(Clone, Copy)]
pub(super) struct CgArg {
    slot: u8,
    comp: u8,
    expr: CallArgExpr,
}

impl CompiledScript {
    pub(super) fn new(count: usize) -> Self {
        Self {
            ops: vec![None; count].into_boxed_slice(),
            cmds: std::iter::repeat_with(|| None).take(count).collect(),
            str_spans: vec![(0, 0)],
            ..Default::default()
        }
    }

    fn fill_block(&mut self, pc: usize, mut compile: impl FnMut(usize, &mut Self) -> Op) -> Op {
        let first = pc / COMPILE_BLOCK * COMPILE_BLOCK;
        for at in first..self.ops.len().min(first + COMPILE_BLOCK) {
            if self.ops[at].is_none() {
                let op = compile(at, self);
                self.ops[at] = Some(op);
            }
        }
        self.ops[pc].expect("requested instruction was compiled")
    }

    #[inline]
    fn str_bytes(&self, span: u16) -> &[u8] {
        let (start, len) = self.str_spans[usize::from(span)];
        let start = start as usize;
        &self.strs[start..start + len as usize]
    }

    fn add_int(&mut self, value: i64) -> Option<ExprOp> {
        if let Ok(small) = i32::try_from(value) {
            return Some(ExprOp::ConstI32(small));
        }
        let idx = u32::try_from(self.ints.len()).ok()?;
        self.ints.push(value);
        Some(ExprOp::ConstPool(idx))
    }

    fn add_str(&mut self, bytes: &[u8]) -> Option<u16> {
        if bytes.is_empty() {
            return Some(0);
        }
        let span = u16::try_from(self.str_spans.len()).ok()?;
        let start = u32::try_from(self.strs.len()).ok()?;
        let len = u32::try_from(bytes.len()).ok()?;
        self.strs.extend_from_slice(bytes);
        self.str_spans.push((start, len));
        Some(span)
    }

    fn checkpoint(&self) -> [usize; 6] {
        [
            self.exprs.len(),
            self.ints.len(),
            self.strs.len(),
            self.str_spans.len(),
            self.str_parts.len(),
            self.call_args.len(),
        ]
    }

    fn rollback(&mut self, mark: [usize; 6]) {
        self.exprs.truncate(mark[0]);
        self.ints.truncate(mark[1]);
        self.strs.truncate(mark[2]);
        self.str_spans.truncate(mark[3]);
        self.str_parts.truncate(mark[4]);
        self.call_args.truncate(mark[5]);
    }
}

#[derive(Clone, Copy)]
enum SymVal {
    Int,
    Ref(VarRef),
    StrVar(u16),
    StrLit(u16),
    StrArr1(u16),
    StrSys(u8),
}

enum StrTerm {
    Parts(SmallVec<[StrPart; 8]>),
    IntSpan(usize, usize),
    Ref(VarRef, usize),
}

const EVAL_STACK_CAP: usize = 16;

impl Vm {
    fn plain_var(&self, var: VarRef) -> bool {
        matches!(var.space, VarSpace::At | VarSpace::Dollar) && var.id >= self.sys_count
    }

    fn int_expr_of(&self, simple: SimpleExpr) -> Option<IntExpr> {
        let plain = |var: VarRef| self.plain_var(var);
        Some(match simple {
            SimpleExpr::Const(value) => IntExpr::Const(value),
            SimpleExpr::Var(var) if plain(var) => IntExpr::Var(var),
            SimpleExpr::VarOpConst { var, op, value } if plain(var) => IntExpr::VarOpConst { var, op, value },
            SimpleExpr::ConstOpVar { value, op, var } if plain(var) => IntExpr::ConstOpVar { value, op, var },
            SimpleExpr::VarOpVar { lhs, op, rhs } if plain(lhs) && plain(rhs) => IntExpr::VarOpVar { lhs, op, rhs },
            _ => return None,
        })
    }

    pub(super) fn window_int_expr(&self, simple: Option<SimpleExpr>) -> Option<IntExpr> {
        self.int_expr_of(simple?)
    }

    fn decode_window_strict(&self, payload: Option<&[u8]>) -> Option<Vec<RawInstr>> {
        let bytes = payload?;
        if self.semantics.window_payload == WindowPayloadMode::RecordDelimited
            && bytes.first() == Some(&0x4d)
            && crate::expr::window_literal_unclosed(bytes, self.script_codec)
        {
            return None;
        }
        crate::expr::decode(bytes).ok()
    }

    fn decode_str_literal(&self, instrs: &[RawInstr]) -> Option<Vec<u8>> {
        let [ins] = instrs else { return None };
        if ins.op != 0x4d {
            return None;
        }
        crate::expr::decode_string_literal_with(&ins.payload, self.script_codec).ok()
    }

    fn str_sys_kind(&self, id: u16) -> Option<u8> {
        match self.tables.boot.sysvars.get(id)?.name.as_str() {
            "_PSTR" => Some(0),
            "_RSTR" => Some(1),
            "_TSTR" => Some(2),
            _ => None,
        }
    }

    fn compile_str_expr_checked(&self, instrs: &[RawInstr], builder: &mut CompiledScript) -> Option<(u32, u8)> {
        let mark = builder.checkpoint();
        let out = self.compile_str_expr(instrs, builder);
        if out.is_none() {
            builder.rollback(mark);
        }
        out
    }

    fn materialize_expr(&self, expr: ExprRef, builder: &mut CompiledScript) -> Option<(u32, u16)> {
        let start = u32::try_from(builder.exprs.len()).ok()?;
        match expr {
            ExprRef::Const(v) => {
                let op = builder.add_int(i64::from(v))?;
                builder.exprs.push(op);
            }
            ExprRef::Var(var) => builder.exprs.push(ExprOp::LoadVar(var)),
            ExprRef::Code { start, len } => return Some((start, len)),
        }
        let len = u16::try_from(builder.exprs.len() - start as usize).ok()?;
        Some((start, len))
    }
    fn compile_str_expr(&self, instrs: &[RawInstr], builder: &mut CompiledScript) -> Option<(u32, u8)> {
        if instrs.is_empty() {
            return None;
        }
        let mark = builder.checkpoint();
        let mut stack: SmallVec<[StrTerm; 16]> = SmallVec::new();

        for (i, ins) in instrs.iter().enumerate() {
            match ins.op {
                0x4d => {
                    let Some(decoded) = crate::expr::decode_string_literal_with(&ins.payload, self.script_codec).ok()
                    else {
                        builder.rollback(mark);
                        return None;
                    };
                    let Some(span) = builder.add_str(&decoded) else {
                        builder.rollback(mark);
                        return None;
                    };
                    stack.push(StrTerm::Parts(smallvec![StrPart::Lit(span)]));
                }
                0x48 => {
                    let Some(var) = var_of_instr(ins) else {
                        builder.rollback(mark);
                        return None;
                    };
                    if var.id >= self.sys_count && var.space == VarSpace::Dollar {
                        stack.push(StrTerm::Parts(smallvec![StrPart::Var(var)]));
                    } else if var.space == VarSpace::At {
                        stack.push(StrTerm::IntSpan(i, i + 1));
                    } else {
                        builder.rollback(mark);
                        return None;
                    }
                }
                0x56 | 0x76 => {
                    let Some(var) = var_of_instr(ins) else {
                        builder.rollback(mark);
                        return None;
                    };
                    stack.push(StrTerm::Ref(var, i));
                }
                0x2c => {}
                0x29 => {
                    let Some(at) = stack.iter().rposition(|t| matches!(t, StrTerm::Ref(_, _))) else {
                        builder.rollback(mark);
                        return None;
                    };
                    let StrTerm::Ref(var, ref_i) = stack[at] else {
                        builder.rollback(mark);
                        return None;
                    };
                    if !stack[at + 1..].iter().all(|t| matches!(t, StrTerm::IntSpan(_, _))) {
                        builder.rollback(mark);
                        return None;
                    }
                    let dims = stack.len() - at - 1;
                    if dims == 0 || dims > 4 {
                        builder.rollback(mark);
                        return None;
                    }
                    if var.space == VarSpace::Dollar {
                        if dims != 1 {
                            builder.rollback(mark);
                            return None;
                        }
                        let Some(idx_expr) = self.compile_expr_instrs(&instrs[ref_i + 1..i], builder) else {
                            builder.rollback(mark);
                            return None;
                        };
                        let part = if var.id < self.sys_count {
                            match self.str_sys_kind(var.id) {
                                Some(0) => StrPart::Pstr(idx_expr),
                                Some(1) => StrPart::Rstr(idx_expr),
                                Some(2) => StrPart::Tstr(idx_expr),
                                _ => {
                                    builder.rollback(mark);
                                    return None;
                                }
                            }
                        } else {
                            StrPart::Arr1(var, idx_expr)
                        };
                        stack.truncate(at);
                        stack.push(StrTerm::Parts(smallvec![part]));
                    } else if var.space == VarSpace::At {
                        stack.truncate(at);
                        stack.push(StrTerm::IntSpan(ref_i, i + 1));
                    } else {
                        builder.rollback(mark);
                        return None;
                    }
                }
                0x73 => {
                    let Some(StrTerm::IntSpan(s, e)) = stack.pop() else {
                        builder.rollback(mark);
                        return None;
                    };
                    let Some(int_expr) = self.compile_expr_instrs(&instrs[s..e], builder) else {
                        builder.rollback(mark);
                        return None;
                    };
                    stack.push(StrTerm::Parts(smallvec![StrPart::Int(int_expr)]));
                }
                0x2b => {
                    let (Some(rhs), Some(lhs)) = (stack.pop(), stack.pop()) else {
                        builder.rollback(mark);
                        return None;
                    };
                    match (lhs, rhs) {
                        (StrTerm::Parts(mut a), StrTerm::Parts(b)) => {
                            a.extend(b);
                            stack.push(StrTerm::Parts(a));
                        }
                        (StrTerm::IntSpan(s, _), StrTerm::IntSpan(_, _)) => {
                            stack.push(StrTerm::IntSpan(s, i + 1));
                        }
                        _ => {
                            builder.rollback(mark);
                            return None;
                        }
                    }
                }
                0x42 | 0x57 | 0x49 | 0x4c => {
                    stack.push(StrTerm::IntSpan(i, i + 1));
                }
                0x21 | 0x25 | 0x26 | 0x2a | 0x2d | 0x2f | 0x3c | 0x3d | 0x3e | 0x41 | 0x4f | 0x53 | 0x5a | 0x5e
                | 0x7c => {
                    let Some(StrTerm::IntSpan(_, _)) = stack.pop() else {
                        builder.rollback(mark);
                        return None;
                    };
                    let Some(StrTerm::IntSpan(s, _)) = stack.pop() else {
                        builder.rollback(mark);
                        return None;
                    };
                    stack.push(StrTerm::IntSpan(s, i + 1));
                }
                0x52 | 0x69 => {
                    let Some(StrTerm::IntSpan(s, _)) = stack.pop() else {
                        builder.rollback(mark);
                        return None;
                    };
                    stack.push(StrTerm::IntSpan(s, i + 1));
                }
                _ => {
                    builder.rollback(mark);
                    return None;
                }
            }
        }

        if stack.len() != 1 {
            builder.rollback(mark);
            return None;
        }
        let Some(StrTerm::Parts(parts)) = stack.pop() else {
            builder.rollback(mark);
            return None;
        };
        let Some(start) = u32::try_from(builder.str_parts.len()).ok() else {
            builder.rollback(mark);
            return None;
        };
        let Some(len) = u8::try_from(parts.len()).ok().filter(|&n| n > 0) else {
            builder.rollback(mark);
            return None;
        };
        builder.str_parts.extend(parts);
        Some((start, len))
    }

    fn compile_rpn_into(&self, instrs: &[RawInstr], builder: &mut CompiledScript, allow_multi: bool) -> Option<usize> {
        if instrs.is_empty() {
            return None;
        }
        let mut sym: SmallVec<[SymVal; 16]> = SmallVec::new();
        let mut rt_depth = 0usize;
        let mut max_rt_depth = 0usize;

        for ins in instrs {
            match ins.op {
                0x42 if ins.payload.len() == 1 => {
                    let op = builder.add_int(i64::from(ins.payload[0] as i8))?;
                    builder.exprs.push(op);
                    sym.push(SymVal::Int);
                    rt_depth += 1;
                }
                0x57 if ins.payload.len() == 2 => {
                    let op = builder.add_int(i64::from(i16::from_le_bytes([ins.payload[0], ins.payload[1]])))?;
                    builder.exprs.push(op);
                    sym.push(SymVal::Int);
                    rt_depth += 1;
                }
                0x49 if ins.payload.len() == 4 => {
                    let op = builder.add_int(i64::from(i32::from_le_bytes([
                        ins.payload[0],
                        ins.payload[1],
                        ins.payload[2],
                        ins.payload[3],
                    ])))?;
                    builder.exprs.push(op);
                    sym.push(SymVal::Int);
                    rt_depth += 1;
                }
                0x4c if ins.payload.len() == 8 => {
                    let op = builder.add_int(i64::from_le_bytes([
                        ins.payload[0],
                        ins.payload[1],
                        ins.payload[2],
                        ins.payload[3],
                        ins.payload[4],
                        ins.payload[5],
                        ins.payload[6],
                        ins.payload[7],
                    ]))?;
                    builder.exprs.push(op);
                    sym.push(SymVal::Int);
                    rt_depth += 1;
                }
                0x4d => {
                    let decoded = crate::expr::decode_string_literal_with(&ins.payload, self.script_codec).ok()?;
                    let span = builder.add_str(&decoded)?;
                    sym.push(SymVal::StrLit(span));
                }
                0x48 => {
                    let var = var_of_instr(ins)?;
                    if var.id < self.sys_count {
                        if var.space != VarSpace::At {
                            return None;
                        }
                        let op = self.sys_scalar_op(var.id)?;
                        builder.exprs.push(op);
                        sym.push(SymVal::Int);
                        rt_depth += 1;
                    } else if var.space == VarSpace::At {
                        builder.exprs.push(ExprOp::LoadVar(var));
                        sym.push(SymVal::Int);
                        rt_depth += 1;
                    } else if var.space == VarSpace::Dollar {
                        sym.push(SymVal::StrVar(var.id));
                    } else {
                        return None;
                    }
                }
                0x56 | 0x76 => {
                    let var = var_of_instr(ins)?;
                    if !matches!(var.space, VarSpace::At | VarSpace::Dollar) {
                        return None;
                    }
                    sym.push(SymVal::Ref(var));
                }
                0x2c => {}
                0x29 => {
                    let at = sym.iter().rposition(|v| matches!(v, SymVal::Ref(_)))?;
                    let var = match sym[at] {
                        SymVal::Ref(v) => v,
                        _ => return None,
                    };
                    let dims = sym.len() - at - 1;
                    if dims == 0 || dims > 4 {
                        return None;
                    }
                    for s in &sym[at + 1..] {
                        if !matches!(s, SymVal::Int) {
                            return None;
                        }
                    }
                    sym.truncate(at);
                    if rt_depth < dims {
                        return None;
                    }
                    if var.id < self.sys_count {
                        if var.space == VarSpace::At {
                            let op = self.sys_array_op(var.id, dims as u8)?;
                            builder.exprs.push(op);
                            rt_depth = rt_depth - dims + 1;
                            sym.push(SymVal::Int);
                        } else if var.space == VarSpace::Dollar && dims == 1 {
                            let which = self.str_sys_kind(var.id)?;
                            sym.push(SymVal::StrSys(which));
                        } else {
                            return None;
                        }
                    } else if var.space == VarSpace::At {
                        let op = match dims {
                            1 => ExprOp::LoadArr1(var),
                            2 => ExprOp::LoadArr2(var),
                            _ => ExprOp::LoadArrN { var, dims: dims as u8 },
                        };
                        builder.exprs.push(op);
                        rt_depth = rt_depth - dims + 1;
                        sym.push(SymVal::Int);
                    } else if var.space == VarSpace::Dollar && dims == 1 {
                        sym.push(SymVal::StrArr1(var.id));
                    } else {
                        return None;
                    }
                }
                0x3d | 0x21 => {
                    let ne = ins.op == 0x21;
                    let rhs = sym.pop()?;
                    let lhs = sym.pop()?;
                    match (lhs, rhs) {
                        (SymVal::Int, SymVal::Int) => {
                            if rt_depth < 2 {
                                return None;
                            }
                            builder.exprs.push(ExprOp::Bin(ins.op));
                            rt_depth -= 1;
                        }
                        (SymVal::StrVar(var), SymVal::StrLit(span)) | (SymVal::StrLit(span), SymVal::StrVar(var)) => {
                            builder.exprs.push(ExprOp::StrVarEqLit { var, span, ne });
                            rt_depth += 1;
                        }
                        (SymVal::StrVar(lhs), SymVal::StrVar(rhs)) => {
                            builder.exprs.push(ExprOp::StrVarEqVar { lhs, rhs, ne });
                            rt_depth += 1;
                        }
                        (SymVal::StrArr1(var), SymVal::StrLit(span)) | (SymVal::StrLit(span), SymVal::StrArr1(var)) => {
                            if rt_depth < 1 {
                                return None;
                            }
                            builder.exprs.push(ExprOp::StrArr1EqLit { var, span, ne });
                        }
                        (SymVal::StrArr1(arr), SymVal::StrVar(var)) | (SymVal::StrVar(var), SymVal::StrArr1(arr)) => {
                            if rt_depth < 1 {
                                return None;
                            }
                            builder.exprs.push(ExprOp::StrArr1EqVar { arr, var, ne });
                        }
                        (SymVal::StrArr1(lhs), SymVal::StrArr1(rhs)) => {
                            if rt_depth < 2 {
                                return None;
                            }
                            builder.exprs.push(ExprOp::StrArr1EqArr1 { lhs, rhs, ne });
                            rt_depth -= 1;
                        }
                        (SymVal::StrSys(which), SymVal::StrLit(span))
                        | (SymVal::StrLit(span), SymVal::StrSys(which)) => {
                            if rt_depth < 1 {
                                return None;
                            }
                            builder.exprs.push(ExprOp::StrSysEqLit { which, span, ne });
                        }
                        (SymVal::StrSys(which), SymVal::StrVar(var)) | (SymVal::StrVar(var), SymVal::StrSys(which)) => {
                            if rt_depth < 1 {
                                return None;
                            }
                            builder.exprs.push(ExprOp::StrSysEqVar { which, var, ne });
                        }
                        _ => return None,
                    }
                    sym.push(SymVal::Int);
                }
                0x25 | 0x26 | 0x2a | 0x2b | 0x2d | 0x2f | 0x3c | 0x3e | 0x41 | 0x4f | 0x53 | 0x5a | 0x5e | 0x7c => {
                    let rhs = sym.pop()?;
                    let lhs = sym.pop()?;
                    if !matches!((lhs, rhs), (SymVal::Int, SymVal::Int)) || rt_depth < 2 {
                        return None;
                    }
                    builder.exprs.push(ExprOp::Bin(ins.op));
                    rt_depth -= 1;
                    sym.push(SymVal::Int);
                }
                0x52 => {
                    let v = sym.pop()?;
                    if !matches!(v, SymVal::Int) || rt_depth < 1 {
                        return None;
                    }
                    builder.exprs.push(ExprOp::Neg);
                    sym.push(SymVal::Int);
                }
                0x69 => {
                    if !matches!(sym.last(), Some(SymVal::Int)) || rt_depth < 1 {
                        return None;
                    }
                }
                _ => return None,
            }
            if rt_depth > max_rt_depth {
                max_rt_depth = rt_depth;
            }
            if max_rt_depth > EVAL_STACK_CAP {
                return None;
            }
        }

        if !sym.iter().all(|v| matches!(v, SymVal::Int)) {
            return None;
        }
        if rt_depth != sym.len() {
            return None;
        }
        if allow_multi {
            if rt_depth == 0 || rt_depth > 4 {
                return None;
            }
            Some(rt_depth)
        } else if rt_depth == 1 {
            Some(1)
        } else {
            None
        }
    }

    fn compile_expr_instrs(&self, instrs: &[RawInstr], builder: &mut CompiledScript) -> Option<ExprRef> {
        let mark = builder.checkpoint();
        let start = builder.exprs.len();
        if self.compile_rpn_into(instrs, builder, false).is_none() {
            builder.rollback(mark);
            return None;
        }
        let len = builder.exprs.len() - start;
        if len == 1 {
            match builder.exprs[start] {
                ExprOp::ConstI32(value) => {
                    builder.exprs.pop();
                    return Some(ExprRef::Const(value));
                }
                ExprOp::LoadVar(var) => {
                    builder.exprs.pop();
                    return Some(ExprRef::Var(var));
                }
                _ => {}
            }
        }
        let start_u32 = u32::try_from(start).ok();
        let len_u16 = u16::try_from(len).ok();
        match (start_u32, len_u16) {
            (Some(start), Some(len)) => Some(ExprRef::Code { start, len }),
            _ => {
                builder.rollback(mark);
                None
            }
        }
    }

    fn compile_expr_payload(&self, payload: Option<&[u8]>, builder: &mut CompiledScript) -> Option<ExprRef> {
        let instrs = self.decode_window_strict(payload)?;
        self.compile_expr_instrs(&instrs, builder)
    }

    fn sys_scalar_op(&self, id: u16) -> Option<ExprOp> {
        let name = self.tables.boot.sysvars.get(id)?.name.as_str();
        Some(match name {
            "_LC" => ExprOp::LoadLc,
            "_MOUSE_X" | "_MOUSE_X0" => ExprOp::LoadMouseX,
            "_MOUSE_Y" | "_MOUSE_Y0" => ExprOp::LoadMouseY,
            _ => {
                if let Some(code) = self.binding.key_code_of_id(id) {
                    ExprOp::LoadKeyCode(code)
                } else if let Some(code) = self.binding.count_code_of_id(id) {
                    ExprOp::LoadCountCode(code)
                } else {
                    ExprOp::LoadSys(id)
                }
            }
        })
    }

    fn sys_array_op(&self, id: u16, dims: u8) -> Option<ExprOp> {
        let name = self.tables.boot.sysvars.get(id)?.name.as_str();
        if dims == 1 {
            match name {
                "_PINT" => return Some(ExprOp::LoadPint),
                "_RINT" => return Some(ExprOp::LoadRint),
                "_PFLG" => return Some(ExprOp::LoadPflg),
                "_RFLG" => return Some(ExprOp::LoadRflg),
                "_TINT" => return Some(ExprOp::LoadTint),
                "_INP" => return Some(ExprOp::LoadInp),
                _ => {}
            }
        }
        Some(ExprOp::LoadSysArr { id, dims })
    }

    #[cold]
    pub(super) fn compile_block(&mut self, script_id: u32, pc: u32) -> Op {
        let index = script_id as usize;
        let script = self.tables.script(script_id).expect("script loaded before op lookup");
        let mut compiled = self.compiled[index].take().expect("script slots allocated");
        let op = compiled.fill_block(pc as usize, |at, builder| {
            self.compile_op_in(script, script_id, at as u32, builder)
        });
        self.compiled[index] = Some(compiled);
        op
    }

    fn compile_op_in(&self, script: &ScriptFile, script_id: u32, pc: u32, builder: &mut CompiledScript) -> Op {
        let mut op = Op::GENERIC;
        let Some(group) = script.group(pc as usize) else {
            return op;
        };
        op.opcode = group.opcode;
        let Some(kind) = self.handler_of.get(usize::from(group.opcode)).copied() else {
            return op;
        };
        if self
            .translation
            .as_ref()
            .is_some_and(|table| table.has_literals(script_id, pc))
        {
            return op;
        }
        let windows = script.group_windows(pc as usize);
        let payload = |w: &WindowRec| -> Option<&[u8]> { script.window_payload(w) };
        op.plan = match kind {
            HandlerKind::Noop => Plan::Noop,
            HandlerKind::Word | HandlerKind::ReturnCode => {
                text_plan(kind, self.semantics.window_payload, windows, script.pool().len())
            }
            HandlerKind::Ifend => Plan::IfEnd,
            HandlerKind::Ifblend => Plan::IfBlend,
            HandlerKind::Loopend => Plan::LoopEnd,
            HandlerKind::If if windows.len() >= 3 => self
                .compile_expr_payload(payload(&windows[0]), builder)
                .map(|cond| Plan::If {
                    cond,
                    else_pc: windows[1].length,
                    end_pc: windows[2].length,
                })
                .unwrap_or(Plan::Generic),
            HandlerKind::Else => {
                if windows.is_empty() {
                    Plan::Noop
                } else if windows.len() >= 3 {
                    if windows[0].length == 0 {
                        Plan::ElseAlways
                    } else {
                        self.compile_expr_payload(payload(&windows[0]), builder)
                            .map(|cond| Plan::ElseCond {
                                cond,
                                next_pc: windows[1].length,
                            })
                            .unwrap_or(Plan::Generic)
                    }
                } else {
                    Plan::Generic
                }
            }
            HandlerKind::Loop if windows.len() >= 2 => {
                if windows[0].length == 0 {
                    Plan::LoopInf {
                        end_pc: windows[1].length,
                    }
                } else if let Some(limit) = self.compile_expr_payload(payload(&windows[0]), builder) {
                    let end_pc = windows[1].length;
                    self.compile_loop_fill(script, script_id, pc, end_pc, limit, builder)
                        .unwrap_or(Plan::Loop { limit, end_pc })
                } else {
                    Plan::Generic
                }
            }
            HandlerKind::Let if windows.len() == 2 => self
                .compile_let(
                    payload(&windows[0]),
                    (windows[0].slot >> 8) as u8,
                    payload(&windows[1]),
                    builder,
                )
                .unwrap_or(Plan::Generic),
            HandlerKind::Declare if !windows.is_empty() => self
                .compile_declare(group.opcode, windows, script, builder)
                .unwrap_or(Plan::Generic),
            HandlerKind::Domain(Domain::Graphics)
                if self
                    .tables
                    .boot
                    .yscm
                    .command(group.opcode)
                    .is_some_and(|d| d.name == "CG")
                    && !windows.is_empty() =>
            {
                self.compile_cg(group.opcode, windows, script, builder)
                    .unwrap_or(Plan::Generic)
            }
            HandlerKind::Go if !windows.is_empty() => (|| {
                let instrs = self.decode_window_strict(payload(&windows[0]))?;
                let name = self.decode_str_literal(&instrs)?;
                if name.is_empty() {
                    return None;
                }
                Some(Plan::Go(self.find_label_target(&name)?))
            })()
            .unwrap_or(Plan::Generic),
            HandlerKind::Gosub if !windows.is_empty() => {
                let call_translated = self
                    .translation
                    .as_ref()
                    .is_some_and(|table| table.has_call(script_id, pc));
                if call_translated {
                    Plan::Generic
                } else {
                    self.compile_gosub(group.opcode, windows, script, builder)
                        .unwrap_or(Plan::Generic)
                }
            }
            HandlerKind::Return => self
                .compile_return(group.opcode, windows, script, builder)
                .unwrap_or(Plan::Generic),
            HandlerKind::Varinfo => self
                .compile_varinfo(group.opcode, windows, script, builder)
                .unwrap_or(Plan::Generic),
            _ => Plan::Generic,
        };
        op
    }

    fn is_lc_instr(&self, ins: &RawInstr) -> bool {
        ins.op == 0x48
            && var_of_instr(ins).is_some_and(|v| {
                v.id < self.sys_count && self.tables.boot.sysvars.get(v.id).is_some_and(|d| d.name == "_LC")
            })
    }

    fn parse_lc_index(&self, instrs: &[RawInstr]) -> Option<i32> {
        match instrs {
            [a] if self.is_lc_instr(a) => Some(0),
            [a, b, op] if self.is_lc_instr(a) && op.op == 0x2b => {
                let Value::Int(v) = crate::expr::const_value_instrs(std::slice::from_ref(b))? else {
                    return None;
                };
                i32::try_from(v).ok()
            }
            [a, b, op] if self.is_lc_instr(a) && op.op == 0x2d => {
                let Value::Int(v) = crate::expr::const_value_instrs(std::slice::from_ref(b))? else {
                    return None;
                };
                i32::try_from(v.checked_neg()?).ok()
            }
            _ => None,
        }
    }

    fn compile_loop_fill(
        &self,
        script: &ScriptFile,
        script_id: u32,
        pc: u32,
        end_pc: u32,
        limit: ExprRef,
        builder: &mut CompiledScript,
    ) -> Option<Plan> {
        if end_pc != pc.checked_add(2)? {
            return None;
        }
        let body_pc = pc + 1;
        let let_group = script.group(body_pc as usize)?;
        let end_group = script.group(end_pc as usize)?;
        if self.handler_of.get(usize::from(let_group.opcode)).copied() != Some(HandlerKind::Let)
            || self.handler_of.get(usize::from(end_group.opcode)).copied() != Some(HandlerKind::Loopend)
        {
            return None;
        }
        if let Some(table) = self.translation.as_ref() {
            if table.has_literals(script_id, body_pc) || table.has_literals(script_id, end_pc) {
                return None;
            }
        }
        let let_windows = script.group_windows(body_pc as usize);
        if let_windows.len() != 2 || (let_windows[0].slot >> 8) != 0 {
            return None;
        }
        let lhs_instrs = self.decode_window_strict(script.window_payload(&let_windows[0]))?;
        let (first, rest) = lhs_instrs.split_first()?;
        if !matches!(first.op, 0x56 | 0x76) {
            return None;
        }
        let var = var_of_instr(first)?;
        if !self.plain_var(var) {
            return None;
        }
        let body = match rest.last() {
            Some(last) if last.op == 0x29 => &rest[..rest.len() - 1],
            _ => rest,
        };

        let mut comma_pos: Option<usize> = None;
        let mut depth = 0usize;
        for (i, ins) in body.iter().enumerate() {
            match ins.op {
                0x56 | 0x76 => depth += 1,
                0x29 => depth = depth.saturating_sub(1),
                0x2c if depth == 0 => {
                    if comma_pos.is_some() {
                        return None;
                    }
                    comma_pos = Some(i);
                }
                _ => {}
            }
        }

        let mark = builder.checkpoint();
        let (row, lc_part) = match comma_pos {
            None => (None, body),
            Some(pos) => {
                let row_instrs = &body[..pos];
                let mentions_lc_or_var = row_instrs
                    .iter()
                    .any(|ins| self.is_lc_instr(ins) || var_of_instr(ins) == Some(var));
                if mentions_lc_or_var {
                    return None;
                }
                let Some(row_expr) = self.compile_expr_instrs(row_instrs, builder) else {
                    builder.rollback(mark);
                    return None;
                };
                (Some(row_expr), &body[pos + 1..])
            }
        };

        let Some(lc_offset) = self.parse_lc_index(lc_part) else {
            builder.rollback(mark);
            return None;
        };

        let Some(rhs_instrs) = self.decode_window_strict(script.window_payload(&let_windows[1])) else {
            builder.rollback(mark);
            return None;
        };
        let value = match var.space {
            VarSpace::At => {
                let v = match rhs_instrs.as_slice() {
                    [a] => match crate::expr::const_value_instrs(std::slice::from_ref(a)) {
                        Some(Value::Int(v)) => Some(v),
                        _ => None,
                    },
                    [a, neg] if neg.op == 0x52 => match crate::expr::const_value_instrs(std::slice::from_ref(a)) {
                        Some(Value::Int(v)) => Some(v.wrapping_neg()),
                        _ => None,
                    },
                    _ => None,
                };
                let Some(v) = v else {
                    builder.rollback(mark);
                    return None;
                };
                LoopFillValue::Int(v)
            }
            VarSpace::Dollar => {
                let Some(bytes) = self.decode_str_literal(&rhs_instrs) else {
                    builder.rollback(mark);
                    return None;
                };
                let Some(span) = builder.add_str(&bytes) else {
                    builder.rollback(mark);
                    return None;
                };
                LoopFillValue::Str(span)
            }
            _ => {
                builder.rollback(mark);
                return None;
            }
        };

        let Some(idx) = u32::try_from(builder.loop_fills.len()).ok() else {
            builder.rollback(mark);
            return None;
        };
        builder.loop_fills.push(LoopFillPlan {
            limit,
            var,
            row,
            lc_offset,
            value,
            let_opcode: let_group.opcode,
            loopend_opcode: end_group.opcode,
        });
        Some(Plan::LoopFill(idx))
    }

    fn compile_cg(
        &self,
        opcode: u8,
        windows: &[WindowRec],
        script: &ScriptFile,
        builder: &mut CompiledScript,
    ) -> Option<Plan> {
        let decl = self.tables.boot.yscm.command(opcode)?;
        let mark = builder.checkpoint();
        let args_start = u32::try_from(builder.cg_args.len()).ok()?;
        let mut id: Option<(u32, u16)> = None;
        let mut idno = (0u32, 0u16);
        for w in windows {
            if w.length == 0 {
                continue;
            }
            let name = decl
                .params
                .get(usize::from(w.kind))
                .map(|p| p.name.as_str())
                .filter(|n| !n.is_empty())?;
            let comp = (w.slot >> 8) as u32;
            if comp > 2 {
                builder.rollback(mark);
                return None;
            }
            let instrs = self.decode_window_strict(script.window_payload(w))?;
            match name {
                "ID" => {
                    let (start, len) = self.compile_str_expr_checked(&instrs, builder)?;
                    id = Some((start, u16::from(len)));
                }
                "IDNO" => idno = self.materialize_expr(self.compile_expr_instrs(&instrs, builder)?, builder)?,
                _ => {
                    let int_mark = builder.checkpoint();
                    let expr = match self.compile_expr_instrs(&instrs, builder) {
                        Some(e) => CallArgExpr::Int(e),
                        None => {
                            builder.rollback(int_mark);
                            if let Some(bytes) = self.decode_str_literal(&instrs) {
                                CallArgExpr::StrLit(builder.add_str(&bytes)?)
                            } else if let Some(var) = crate::expr::single_value_var(&instrs) {
                                if var.space == VarSpace::Dollar && var.id >= self.sys_count {
                                    CallArgExpr::StrVar(var)
                                } else {
                                    builder.rollback(mark);
                                    return None;
                                }
                            } else {
                                let (start, len) = self.compile_str_expr_checked(&instrs, builder)?;
                                CallArgExpr::StrParts { start, len }
                            }
                        }
                    };
                    builder.cg_args.push(CgArg {
                        slot: w.kind,
                        comp: comp as u8,
                        expr,
                    });
                }
            }
        }
        let len = builder.cg_args.len() - args_start as usize;
        let Some(args_len) = u8::try_from(len).ok() else {
            builder.rollback(mark);
            return None;
        };
        let (id_start, id_len) = id?;
        Some(Plan::Cg {
            id_start,
            id_len,
            idno_start: idno.0,
            idno_len: idno.1,
            args_start,
            args_len,
        })
    }

    fn compile_let(
        &self,
        lhs_payload: Option<&[u8]>,
        compound_op: u8,
        rhs_payload: Option<&[u8]>,
        builder: &mut CompiledScript,
    ) -> Option<Plan> {
        if compound_op > 8 {
            return None;
        }
        let lhs_instrs = self.decode_window_strict(lhs_payload)?;
        if let Some(var) = crate::expr::single_var(&lhs_instrs) {
            if !self.plain_var(var) {
                return None;
            }
            if var.space == VarSpace::At {
                let value = self.compile_expr_payload(rhs_payload, builder)?;
                return Some(Plan::LetScalar {
                    var,
                    op: compound_op,
                    value,
                });
            }
            if var.space == VarSpace::Dollar && compound_op == 0 {
                let rhs_instrs = self.decode_window_strict(rhs_payload)?;
                if let Some(bytes) = self.decode_str_literal(&rhs_instrs) {
                    let span = builder.add_str(&bytes)?;
                    return Some(Plan::LetStrLit { var, span });
                }
                if let Some(src) = crate::expr::single_value_var(&rhs_instrs) {
                    if src.space == VarSpace::Dollar && src.id >= self.sys_count {
                        return Some(Plan::LetStrVar { dst: var, src });
                    }
                }
                if let Some((start, len)) = self.compile_str_expr_checked(&rhs_instrs, builder) {
                    return Some(Plan::LetStrParts { var, start, len });
                }
            }
            return None;
        }

        let (first, rest) = lhs_instrs.split_first()?;
        if !matches!(first.op, 0x56 | 0x76) {
            return None;
        }
        let var = var_of_instr(first)?;
        if var.space != VarSpace::At || var.id < self.sys_count {
            return None;
        }
        let body = match rest.last() {
            Some(last) if last.op == 0x29 => &rest[..rest.len() - 1],
            _ => rest,
        };
        let rhs_instrs = self.decode_window_strict(rhs_payload)?;
        let mark = builder.checkpoint();
        let start = builder.exprs.len();
        let dims = match self.compile_rpn_into(body, builder, true) {
            Some(d) => d,
            None => {
                builder.rollback(mark);
                return None;
            }
        };
        if self.compile_rpn_into(&rhs_instrs, builder, false).is_none() {
            builder.rollback(mark);
            return None;
        }
        let len = builder.exprs.len() - start;
        if dims + 1 > EVAL_STACK_CAP {
            builder.rollback(mark);
            return None;
        }
        let code_start = u32::try_from(start).ok();
        let code_len = u16::try_from(len).ok();
        match (code_start, code_len) {
            (Some(code_start), Some(code_len)) => Some(Plan::LetArray {
                var,
                dims: dims as u8,
                op: compound_op,
                code_len,
                code_start,
            }),
            _ => {
                builder.rollback(mark);
                None
            }
        }
    }

    fn compile_declare(
        &self,
        opcode: u8,
        windows: &[WindowRec],
        script: &ScriptFile,
        builder: &mut CompiledScript,
    ) -> Option<Plan> {
        let ty = match self.tables.boot.yscm.command(opcode).map(|decl| decl.name.as_str()) {
            Some("INT" | "S_INT") => ElemType::Int,
            Some("FLT" | "S_FLT") => ElemType::Float,
            Some("STR" | "S_STR") => ElemType::Str,
            _ => return None,
        };
        let w0_instrs = self.decode_window_strict(script.window_payload(&windows[0]))?;
        let var = crate::expr::single_var(&w0_instrs)?;
        if !self.plain_var(var) {
            return None;
        }
        let w1 = windows.get(1).filter(|w| w.length > 0);
        match ty {
            ElemType::Int => match w1 {
                None => Some(Plan::DeclareInt {
                    var,
                    init: ExprRef::Const(0),
                }),
                Some(w) => {
                    let instrs = self.decode_window_strict(script.window_payload(w))?;
                    if self.semantics.ref_int_param == RefIntParamMode::SlotId
                        && crate::expr::lvalue_plan(&instrs).is_some()
                    {
                        return None;
                    }
                    let init = self.compile_expr_instrs(&instrs, builder)?;
                    Some(Plan::DeclareInt { var, init })
                }
            },
            ElemType::Float => {
                let value = match w1 {
                    None => 0.0,
                    Some(w) => {
                        let instrs = self.decode_window_strict(script.window_payload(w))?;
                        match crate::expr::const_value_instrs(&instrs)? {
                            Value::Float(v) => v,
                            Value::Int(v) => v as f64,
                            Value::Str(_) => return None,
                        }
                    }
                };
                let pool_idx = u32::try_from(builder.ints.len()).ok()?;
                builder.ints.push(value.to_bits() as i64);
                Some(Plan::DeclareFloat { var, pool_idx })
            }
            ElemType::Str => match w1 {
                None => Some(Plan::DeclareStrLit { var, span: 0 }),
                Some(w) => {
                    let instrs = self.decode_window_strict(script.window_payload(w))?;
                    if let Some(bytes) = self.decode_str_literal(&instrs) {
                        let span = builder.add_str(&bytes)?;
                        return Some(Plan::DeclareStrLit { var, span });
                    }
                    if let Some(src) = crate::expr::single_value_var(&instrs) {
                        if src.space == VarSpace::Dollar && src.id >= self.sys_count {
                            return Some(Plan::DeclareStrVar { dst: var, src });
                        }
                    }
                    if let Some((start, len)) = self.compile_str_expr_checked(&instrs, builder) {
                        return Some(Plan::DeclareStrParts { var, start, len });
                    }
                    None
                }
            },
        }
    }

    fn compile_call_arg(
        &self,
        opcode: u8,
        w: &WindowRec,
        script: &ScriptFile,
        builder: &mut CompiledScript,
    ) -> Option<CallArg> {
        let (n, ty) = self.param_plan(opcode, w.kind);
        if !(1..=16).contains(&n) {
            return None;
        }
        let idx = (n - 1) as u8;
        let instrs = self.decode_window_strict(script.window_payload(w))?;
        let expr = match ty {
            ParamTy::Int | ParamTy::Raw => CallArgExpr::Int(self.compile_expr_instrs(&instrs, builder)?),
            ParamTy::Str => {
                if let Some(bytes) = self.decode_str_literal(&instrs) {
                    CallArgExpr::StrLit(builder.add_str(&bytes)?)
                } else if let Some(var) = crate::expr::single_value_var(&instrs) {
                    if var.space == VarSpace::Dollar && var.id >= self.sys_count {
                        CallArgExpr::StrVar(var)
                    } else {
                        return None;
                    }
                } else {
                    let (start, len) = self.compile_str_expr_checked(&instrs, builder)?;
                    CallArgExpr::StrParts { start, len }
                }
            }
            ParamTy::Float => return None,
        };
        Some(CallArg { idx, ty, expr })
    }

    fn compile_gosub(
        &self,
        opcode: u8,
        windows: &[WindowRec],
        script: &ScriptFile,
        builder: &mut CompiledScript,
    ) -> Option<Plan> {
        let w0 = self.decode_window_strict(script.window_payload(&windows[0]))?;
        let name = self.decode_str_literal(&w0)?;
        if name.is_empty() {
            return None;
        }
        let target = self.find_label_target(&name)?;
        let mark = builder.checkpoint();
        let args_start = builder.call_args.len();
        for w in &windows[1..] {
            if w.length == 0 {
                continue;
            }
            match self.compile_call_arg(opcode, w, script, builder) {
                Some(arg) => builder.call_args.push(arg),
                None => {
                    builder.call_args.truncate(args_start);
                    builder.rollback(mark);
                    return None;
                }
            }
        }
        let args_len = builder.call_args.len() - args_start;
        if args_len > 16 {
            builder.call_args.truncate(args_start);
            builder.rollback(mark);
            return None;
        }
        let call_idx = u32::try_from(builder.calls.len()).ok()?;
        let args_start_u32 = u32::try_from(args_start).ok()?;
        builder.calls.push(CallPlan {
            target,
            args_start: args_start_u32,
            args_len: args_len as u8,
        });
        Some(Plan::Gosub(call_idx))
    }

    fn compile_return(
        &self,
        opcode: u8,
        windows: &[WindowRec],
        script: &ScriptFile,
        builder: &mut CompiledScript,
    ) -> Option<Plan> {
        let mark = builder.checkpoint();
        let rets_start = builder.call_args.len();
        for w in windows {
            if w.length == 0 {
                continue;
            }
            match self.compile_call_arg(opcode, w, script, builder) {
                Some(arg) => builder.call_args.push(arg),
                None => {
                    builder.call_args.truncate(rets_start);
                    builder.rollback(mark);
                    return None;
                }
            }
        }
        let rets_len = builder.call_args.len() - rets_start;
        if rets_len > 16 {
            builder.call_args.truncate(rets_start);
            builder.rollback(mark);
            return None;
        }
        let rets_start_u32 = u32::try_from(rets_start).ok()?;
        Some(Plan::Return {
            rets_start: rets_start_u32,
            rets_len: rets_len as u8,
        })
    }

    fn compile_varinfo(
        &self,
        opcode: u8,
        windows: &[WindowRec],
        script: &ScriptFile,
        builder: &mut CompiledScript,
    ) -> Option<Plan> {
        let decl = self.tables.boot.yscm.command(opcode)?;
        let sjis_inert = self.semantics.varinfo_sjis == SjisCodeMode::Inert;
        let utf8_active = self.script_codec == yu_format::Codec::Utf8;

        let mut set: Option<VarRef> = None;
        let mut target: Option<VarRef> = None;
        let mut query: Option<&str> = None;
        let mut int_win: Option<&WindowRec> = None;
        let mut str_win: Option<&WindowRec> = None;
        let mut no_win: Option<&WindowRec> = None;

        for w in windows {
            if w.length == 0 {
                continue;
            }
            match w.kind {
                0 => {
                    let instrs = self.decode_window_strict(script.window_payload(w))?;
                    let var = crate::expr::single_var(&instrs)?;
                    if !self.plain_var(var) {
                        return None;
                    }
                    set = Some(var);
                }
                1 => {
                    let instrs = self.decode_window_strict(script.window_payload(w))?;
                    let var = crate::expr::single_var(&instrs)?;
                    if var.space != VarSpace::At || var.id < self.sys_count {
                        return None;
                    }
                    target = Some(var);
                }
                slot => {
                    let name = decl.params.get(usize::from(slot)).map(|p| p.name.as_str())?;
                    match name {
                        "INT" => int_win = Some(w),
                        "STR" => str_win = Some(w),
                        "NO" => no_win = Some(w),
                        "FLT" | "NO2" => return None,
                        _ => {
                            let is_helper = (name == "UTF8CODE" && !utf8_active) || (sjis_inert && name == "SJISCODE");
                            let instrs = self.decode_window_strict(script.window_payload(w))?;
                            let Value::Int(n) = crate::expr::const_value_instrs(&instrs)? else {
                                return None;
                            };
                            if is_helper {
                                if n != 0 {
                                    return None;
                                }
                            } else if query.is_none() && n != 0 {
                                query = Some(name);
                            }
                        }
                    }
                }
            }
        }

        let set = set?;
        let query = query?;
        let mark = builder.checkpoint();
        let kind = match query {
            "TYPE" => VarInfoKind::Type,
            "DIMNUM" => VarInfoKind::DimNum,
            name if name.starts_with("DIMSIZE") => {
                let k = match name.strip_prefix("DIMSIZE") {
                    None | Some("") => 1usize,
                    Some(digits) => digits.parse::<usize>().ok()?,
                };
                let dim = u8::try_from(k.checked_sub(1)?).ok()?;
                VarInfoKind::DimSize(dim)
            }
            "LENGTH" if set.space == VarSpace::Dollar => VarInfoKind::Length,
            "STRTYPE" if set.space == VarSpace::Dollar => VarInfoKind::StrType,
            "SEARCH" => {
                let start = match no_win {
                    None => None,
                    Some(w) => match self.compile_expr_payload(script.window_payload(w), builder) {
                        Some(expr) => Some(expr),
                        None => {
                            builder.rollback(mark);
                            return None;
                        }
                    },
                };
                if set.space == VarSpace::At {
                    let w = int_win?;
                    let needle = match self.compile_expr_payload(script.window_payload(w), builder) {
                        Some(expr) => expr,
                        None => {
                            builder.rollback(mark);
                            return None;
                        }
                    };
                    VarInfoKind::SearchInt { needle, start }
                } else if set.space == VarSpace::Dollar {
                    let w = str_win?;
                    let instrs = match self.decode_window_strict(script.window_payload(w)) {
                        Some(list) => list,
                        None => {
                            builder.rollback(mark);
                            return None;
                        }
                    };
                    if let Some(bytes) = self.decode_str_literal(&instrs) {
                        let Some(span) = builder.add_str(&bytes) else {
                            builder.rollback(mark);
                            return None;
                        };
                        VarInfoKind::SearchStrLit { span, start }
                    } else if let Some((parts_start, parts_len)) = self.compile_str_expr_checked(&instrs, builder) {
                        VarInfoKind::SearchStrParts {
                            parts_start,
                            parts_len,
                            start,
                        }
                    } else {
                        builder.rollback(mark);
                        return None;
                    }
                } else {
                    builder.rollback(mark);
                    return None;
                }
            }
            _ => {
                builder.rollback(mark);
                return None;
            }
        };

        let idx = u32::try_from(builder.varinfos.len()).ok()?;
        builder.varinfos.push(VarInfoPlan { set, target, kind });
        Some(Plan::VarInfo(idx))
    }

    pub(super) fn eval_int_expr(&self, expr: IntExpr) -> Option<i64> {
        let read = |var: VarRef| self.store.scalar_int(var);
        Some(match expr {
            IntExpr::Const(value) => value,
            IntExpr::Var(var) => read(var)?,
            IntExpr::VarOpConst { var, op, value } => int_binary(op, read(var)?, value),
            IntExpr::ConstOpVar { value, op, var } => int_binary(op, value, read(var)?),
            IntExpr::VarOpVar { lhs, op, rhs } => int_binary(op, read(lhs)?, read(rhs)?),
        })
    }

    #[inline]
    fn str_sys_slice<'a>(&self, st: &'a ExecState, which: u8, n: i64) -> Option<&'a [u8]> {
        if !(1..=16).contains(&n) {
            return None;
        }
        let idx = (n - 1) as usize;
        match which {
            0 => {
                if self.other.is_some() {
                    return None;
                }
                let frame = st.frames.last()?;
                match &frame.args[idx] {
                    None => Some(&[]),
                    Some(Value::Str(b)) => Some(b.as_slice()),
                    _ => None,
                }
            }
            1 => {
                if self.other.is_some() {
                    return None;
                }
                let frame = st.frames.last()?;
                match &frame.ret[idx] {
                    None => Some(&[]),
                    Some(Value::Str(b)) => Some(b.as_slice()),
                    _ => None,
                }
            }
            2 => Some(st.task_strs[idx].as_slice()),
            _ => None,
        }
    }

    fn eval_str_parts_into(&self, st: &ExecState, script_id: u32, start: u32, len: u8, buf: &mut Vec<u8>) -> bool {
        buf.clear();
        let Some(table) = self.compiled.get(script_id as usize).and_then(Option::as_ref) else {
            return false;
        };
        let start = start as usize;
        let parts = &table.str_parts[start..start + usize::from(len)];
        for &part in parts {
            match part {
                StrPart::Lit(span) => buf.extend_from_slice(table.str_bytes(span)),
                StrPart::Var(var) => {
                    let Some(bytes) = self.store.scalar_str(var) else {
                        return false;
                    };
                    buf.extend_from_slice(bytes);
                }
                StrPart::Arr1(var, idx_expr) => {
                    let Some(idx) = self.eval_expr_ref(st, script_id, idx_expr) else {
                        return false;
                    };
                    let Some(bytes) = self.store.array_str_1d(var, idx) else {
                        return false;
                    };
                    buf.extend_from_slice(bytes);
                }
                StrPart::Pstr(idx_expr) => {
                    let Some(n) = self.eval_expr_ref(st, script_id, idx_expr) else {
                        return false;
                    };
                    let Some(bytes) = self.str_sys_slice(st, 0, n) else {
                        return false;
                    };
                    buf.extend_from_slice(bytes);
                }
                StrPart::Rstr(idx_expr) => {
                    let Some(n) = self.eval_expr_ref(st, script_id, idx_expr) else {
                        return false;
                    };
                    let Some(bytes) = self.str_sys_slice(st, 1, n) else {
                        return false;
                    };
                    buf.extend_from_slice(bytes);
                }
                StrPart::Tstr(idx_expr) => {
                    let Some(n) = self.eval_expr_ref(st, script_id, idx_expr) else {
                        return false;
                    };
                    let Some(bytes) = self.str_sys_slice(st, 2, n) else {
                        return false;
                    };
                    buf.extend_from_slice(bytes);
                }
                StrPart::Int(expr) => {
                    let Some(value) = self.eval_expr_ref(st, script_id, expr) else {
                        return false;
                    };
                    push_i64_decimal(buf, value);
                }
            }
        }
        true
    }

    #[inline]
    fn eval_expr_stack_at(&self, st: &ExecState, script_id: u32, start: u32, len: u16) -> Option<i64> {
        let mut stack = [0i64; EVAL_STACK_CAP];
        let sp = self.eval_expr_stack(st, script_id, start, len, &mut stack)?;
        (sp == 1).then_some(stack[0])
    }

    #[inline]
    fn eval_expr_ref(&self, st: &ExecState, script_id: u32, expr: ExprRef) -> Option<i64> {
        match expr {
            ExprRef::Const(v) => Some(i64::from(v)),
            ExprRef::Var(var) => self.store.scalar_int(var),
            ExprRef::Code { start, len } => {
                let mut stack = [0i64; EVAL_STACK_CAP];
                let sp = self.eval_expr_stack(st, script_id, start, len, &mut stack)?;
                (sp == 1).then_some(stack[0])
            }
        }
    }

    fn eval_expr_stack(
        &self,
        st: &ExecState,
        script_id: u32,
        start: u32,
        len: u16,
        stack: &mut [i64; EVAL_STACK_CAP],
    ) -> Option<usize> {
        let table = self.compiled.get(script_id as usize)?.as_ref()?;
        let start = start as usize;
        let ops = &table.exprs[start..start + usize::from(len)];
        let mut sp = 0usize;
        for &op in ops {
            match op {
                ExprOp::ConstI32(v) => {
                    stack[sp] = i64::from(v);
                    sp += 1;
                }
                ExprOp::ConstPool(idx) => {
                    stack[sp] = table.ints[idx as usize];
                    sp += 1;
                }
                ExprOp::LoadVar(var) => {
                    stack[sp] = self.store.scalar_int(var)?;
                    sp += 1;
                }
                ExprOp::LoadArr1(var) => {
                    let idx = stack[sp - 1];
                    stack[sp - 1] = self.store.array_int_1d(var, idx)?;
                }
                ExprOp::LoadArr2(var) => {
                    let i1 = stack[sp - 1];
                    let i0 = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = self.store.array_int_2d(var, i0, i1)?;
                }
                ExprOp::LoadArrN { var, dims } => {
                    let d = usize::from(dims);
                    let base = sp - d;
                    let v = self.store.array_int_nd(var, &stack[base..sp])?;
                    stack[base] = v;
                    sp = base + 1;
                }
                ExprOp::LoadLc => {
                    stack[sp] = st.loops.last().map_or(0, |l| l.counter);
                    sp += 1;
                }
                ExprOp::LoadMouseX => {
                    stack[sp] = self.input.cursor().0;
                    sp += 1;
                }
                ExprOp::LoadMouseY => {
                    stack[sp] = self.input.cursor().1;
                    sp += 1;
                }
                ExprOp::LoadKeyCode(code) => {
                    stack[sp] = self.input.counter_code(i64::from(code));
                    sp += 1;
                }
                ExprOp::LoadCountCode(code) => {
                    stack[sp] = self.input.count_code(code);
                    sp += 1;
                }
                ExprOp::LoadPint => {
                    if self.other.is_some() {
                        return None;
                    }
                    let n = stack[sp - 1];
                    if !(1..=16).contains(&n) {
                        return None;
                    }
                    let frame = st.frames.last()?;
                    let v = match &frame.args[(n - 1) as usize] {
                        None => 0,
                        Some(Value::Int(i)) => *i,
                        _ => return None,
                    };
                    stack[sp - 1] = v;
                }
                ExprOp::LoadRint => {
                    if self.other.is_some() {
                        return None;
                    }
                    let n = stack[sp - 1];
                    if !(1..=16).contains(&n) {
                        return None;
                    }
                    let frame = st.frames.last()?;
                    let v = match &frame.ret[(n - 1) as usize] {
                        None => 0,
                        Some(Value::Int(i)) => *i,
                        _ => return None,
                    };
                    stack[sp - 1] = v;
                }
                ExprOp::LoadPflg => {
                    if self.other.is_some() {
                        return None;
                    }
                    let n = stack[sp - 1];
                    if !(1..=16).contains(&n) {
                        return None;
                    }
                    stack[sp - 1] = st.frames.last().map_or(0, |f| i64::from(f.arg_flags[(n - 1) as usize]));
                }
                ExprOp::LoadRflg => {
                    if self.other.is_some() {
                        return None;
                    }
                    let n = stack[sp - 1];
                    if !(1..=16).contains(&n) {
                        return None;
                    }
                    stack[sp - 1] = st.frames.last().map_or(0, |f| i64::from(f.ret_flags[(n - 1) as usize]));
                }
                ExprOp::LoadTint => {
                    let n = stack[sp - 1];
                    if !(1..=16).contains(&n) {
                        return None;
                    }
                    stack[sp - 1] = st.task_ints[(n - 1) as usize];
                }
                ExprOp::LoadInp => {
                    let idx = stack[sp - 1];
                    stack[sp - 1] = self.input.inp(idx).ok()?;
                }
                ExprOp::LoadSys(id) => {
                    if self.other.is_some() {
                        return None;
                    }
                    let v = crate::sysvar::read(self, st, VarRef::new(VarSpace::At, id), &[])
                        .ok()?
                        .as_int()?;
                    stack[sp] = v;
                    sp += 1;
                }
                ExprOp::LoadSysArr { id, dims } => {
                    if self.other.is_some() {
                        return None;
                    }
                    let d = usize::from(dims);
                    let base = sp - d;
                    let v = crate::sysvar::read(self, st, VarRef::new(VarSpace::At, id), &stack[base..sp])
                        .ok()?
                        .as_int()?;
                    stack[base] = v;
                    sp = base + 1;
                }
                ExprOp::Bin(bop) => {
                    let rhs = stack[sp - 1];
                    let lhs = stack[sp - 2];
                    sp -= 1;
                    stack[sp - 1] = int_binary(bop, lhs, rhs);
                }
                ExprOp::Neg => {
                    stack[sp - 1] = stack[sp - 1].wrapping_neg();
                }
                ExprOp::StrVarEqLit { var, span, ne } => {
                    let a = self.store.scalar_str(VarRef::new(VarSpace::Dollar, var))?;
                    let eq = a == table.str_bytes(span);
                    stack[sp] = i64::from(eq ^ ne);
                    sp += 1;
                }
                ExprOp::StrVarEqVar { lhs, rhs, ne } => {
                    let a = self.store.scalar_str(VarRef::new(VarSpace::Dollar, lhs))?;
                    let b = self.store.scalar_str(VarRef::new(VarSpace::Dollar, rhs))?;
                    stack[sp] = i64::from((a == b) ^ ne);
                    sp += 1;
                }
                ExprOp::StrArr1EqLit { var, span, ne } => {
                    let idx = stack[sp - 1];
                    let a = self.store.array_str_1d(VarRef::new(VarSpace::Dollar, var), idx)?;
                    let eq = a == table.str_bytes(span);
                    stack[sp - 1] = i64::from(eq ^ ne);
                }
                ExprOp::StrArr1EqVar { arr, var, ne } => {
                    let idx = stack[sp - 1];
                    let a = self.store.array_str_1d(VarRef::new(VarSpace::Dollar, arr), idx)?;
                    let b = self.store.scalar_str(VarRef::new(VarSpace::Dollar, var))?;
                    stack[sp - 1] = i64::from((a == b) ^ ne);
                }
                ExprOp::StrArr1EqArr1 { lhs, rhs, ne } => {
                    let ridx = stack[sp - 1];
                    let lidx = stack[sp - 2];
                    sp -= 1;
                    let a = self.store.array_str_1d(VarRef::new(VarSpace::Dollar, lhs), lidx)?;
                    let b = self.store.array_str_1d(VarRef::new(VarSpace::Dollar, rhs), ridx)?;
                    stack[sp - 1] = i64::from((a == b) ^ ne);
                }
                ExprOp::StrSysEqLit { which, span, ne } => {
                    let n = stack[sp - 1];
                    let a = self.str_sys_slice(st, which, n)?;
                    let eq = a == table.str_bytes(span);
                    stack[sp - 1] = i64::from(eq ^ ne);
                }
                ExprOp::StrSysEqVar { which, var, ne } => {
                    let n = stack[sp - 1];
                    let a = self.str_sys_slice(st, which, n)?;
                    let b = self.store.scalar_str(VarRef::new(VarSpace::Dollar, var))?;
                    stack[sp - 1] = i64::from((a == b) ^ ne);
                }
            }
        }
        Some(sp)
    }

    fn eval_call_arg_value(&self, st: &mut ExecState, script_id: u32, arg: CallArg) -> Option<Value> {
        let table = self.compiled.get(script_id as usize)?.as_ref()?;
        let _ = arg.ty;
        Some(match arg.expr {
            CallArgExpr::Int(expr) => Value::Int(self.eval_expr_ref(st, script_id, expr)?),
            CallArgExpr::StrLit(span) => {
                let mut buf = st.take_str_buf();
                buf.clear();
                buf.extend_from_slice(table.str_bytes(span));
                Value::Str(buf)
            }
            CallArgExpr::StrVar(var) => {
                let bytes = self.store.scalar_str(var)?;
                let mut buf = st.take_str_buf();
                buf.clear();
                buf.extend_from_slice(bytes);
                Value::Str(buf)
            }
            CallArgExpr::StrParts { start: ps, len: pl } => {
                let mut buf = st.take_str_buf();
                if !self.eval_str_parts_into(st, script_id, ps, pl, &mut buf) {
                    st.recycle_str_buf(buf);
                    return None;
                }
                Value::Str(buf)
            }
        })
    }

    #[inline]
    fn fast_jump(&mut self, st: &mut ExecState, to_script: u32, to_pc: u32, base_a: u8) -> Result<(), VmError> {
        let index = to_script as usize;
        let count = match self.compiled.get(index).and_then(Option::as_ref) {
            Some(table) => table.ops.len(),
            None => {
                self.ensure_script(to_script)?;
                self.compiled[index].as_ref().expect("script compiled above").ops.len()
            }
        };
        if to_pc as usize >= count {
            return Err(diag::fatal(
                code::rt::LABEL,
                Boundary::Script,
                format!("jump target s{to_script} pc={to_pc} exceeds the script's {count} groups"),
            )
            .into());
        }
        st.script_id = to_script;
        st.pc = to_pc;
        st.base_a = base_a;
        Ok(())
    }

    pub(super) fn run_op(
        &mut self,
        st: &mut ExecState,
        script_id: u32,
        pc: u32,
        op: Op,
    ) -> Result<Option<StepOutcome>, VmError> {
        match op.plan {
            Plan::Generic => Ok(None),
            Plan::Noop => Ok(Some(StepOutcome::Continue)),
            Plan::Word(rec) => {
                if self.other.is_some() {
                    return Ok(None);
                }
                let Some(bytes) = self
                    .tables
                    .script(script_id)
                    .and_then(|script| script.window_payload(&rec))
                else {
                    return Ok(None);
                };
                let payload = Self::word_bytes(self.translation.as_mut(), script_id, pc, bytes);
                // Overflow diagnostics must refer to this instruction even in a burst.
                self.cur_script = script_id;
                self.cur_pc = pc;
                self.output_word(script_id, payload).map(Some)
            }
            Plan::ReturnCode(rec) => {
                if self.other.is_some() {
                    return Ok(None);
                }
                self.apply_returncode(st, rec).map(Some)
            }
            Plan::IfEnd => {
                if st.if_stack.pop().is_none() {
                    return Err(diag::fatal(
                        code::rt::CMD_WINDOWS,
                        Boundary::Script,
                        format!("IFEND without a matching IF (s{script_id} pc={pc})"),
                    )
                    .into());
                }
                st.base_a = st.if_stack.len() as u8;
                Ok(Some(StepOutcome::Continue))
            }
            Plan::IfBlend => {
                let top = *st.if_stack.last().ok_or_else(|| {
                    diag::fatal(code::rt::CMD_WINDOWS, Boundary::Script, "IFBLEND without a matching IF")
                })?;
                st.pc = top.end_pc;
                Ok(Some(StepOutcome::Continue))
            }
            Plan::LoopEnd => {
                let Some(top) = st.loops.last().copied() else {
                    return Err(diag::fatal(
                        code::rt::CMD_WINDOWS,
                        Boundary::Script,
                        format!("LOOPEND without a matching LOOP (s{script_id} pc={pc})"),
                    )
                    .into());
                };
                let counter = top.counter + 1;
                if top.limit < 0 || counter <= top.limit {
                    if let Some(f) = st.loops.last_mut() {
                        f.counter = counter;
                    }
                    st.base_a = top.base_a;
                    st.pc = top.body_pc;
                } else {
                    st.loops.pop();
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::ElseAlways => {
                if st.if_stack.is_empty() {
                    return Err(diag::fatal(
                        code::rt::CMD_WINDOWS,
                        Boundary::Script,
                        "ELSE without a matching IF (engine-family error)",
                    )
                    .into());
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::If { cond, else_pc, end_pc } => {
                let Some(truthy) = self.eval_expr_ref(st, script_id, cond).map(|v| v != 0) else {
                    return Ok(None);
                };
                if st.if_stack.len() >= NEST_LIMIT {
                    return Err(crate::task::nesting_error("IF", st.if_stack.len(), NEST_LIMIT).into());
                }
                st.if_stack.push(IfFrame {
                    entry_pc: pc,
                    end_pc,
                    base_a: st.base_a,
                    loop_depth: st.loops.len(),
                });
                st.base_a = st.if_stack.len() as u8;
                if truthy {
                    return Ok(Some(StepOutcome::Continue));
                }
                let to = if else_pc != 0 { else_pc } else { end_pc };
                if to == 0 {
                    return Err(diag::fatal(
                        code::rt::CMD_WINDOWS,
                        Boundary::Script,
                        "the IF false-branch target is 0 (neither an ELSE target nor an exit was given)",
                    )
                    .into());
                }
                st.pc = to;
                Ok(Some(StepOutcome::Continue))
            }
            Plan::ElseCond { cond, next_pc } => {
                let top = *st.if_stack.last().ok_or_else(|| {
                    diag::fatal(
                        code::rt::CMD_WINDOWS,
                        Boundary::Script,
                        "ELSE without a matching IF (engine-family error)",
                    )
                })?;
                let Some(truthy) = self.eval_expr_ref(st, script_id, cond).map(|v| v != 0) else {
                    return Ok(None);
                };
                if !truthy {
                    st.pc = if next_pc != 0 { next_pc } else { top.end_pc };
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::LoopInf { end_pc } => {
                if st.loops.len() >= NEST_LIMIT {
                    return Err(crate::task::nesting_error("LOOP", st.loops.len(), NEST_LIMIT).into());
                }
                st.loops.push(LoopFrame {
                    body_pc: pc + 1,
                    end_pc,
                    limit: -1,
                    counter: 1,
                    if_depth: st.if_stack.len(),
                    base_a: st.base_a,
                });
                Ok(Some(StepOutcome::Continue))
            }
            Plan::Loop { limit, end_pc } => {
                let Some(limit) = self.eval_expr_ref(st, script_id, limit) else {
                    return Ok(None);
                };
                if st.loops.len() >= NEST_LIMIT {
                    return Err(crate::task::nesting_error("LOOP", st.loops.len(), NEST_LIMIT).into());
                }
                st.loops.push(LoopFrame {
                    body_pc: pc + 1,
                    end_pc,
                    limit,
                    counter: 1,
                    if_depth: st.if_stack.len(),
                    base_a: st.base_a,
                });
                if limit == 0 {
                    st.pc = end_pc;
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::LoopFill(idx) => {
                let plan = self.compiled[script_id as usize]
                    .as_ref()
                    .expect("script compiled")
                    .loop_fills[idx as usize];
                let Some(limit) = self.eval_expr_ref(st, script_id, plan.limit) else {
                    return Ok(None);
                };
                if st.loops.len() >= NEST_LIMIT || limit < 0 {
                    return Ok(None);
                }
                if limit == 0 {
                    if let Some(hit) = self.command_hits.get_mut(usize::from(plan.loopend_opcode)) {
                        *hit = hit.saturating_add(1);
                    }
                    st.pc = pc + 3;
                    return Ok(Some(StepOutcome::Continue));
                }
                let Some(first) = 1i64.checked_add(i64::from(plan.lc_offset)) else {
                    return Ok(None);
                };
                let (Ok(start), Ok(count)) = (usize::try_from(first), usize::try_from(limit)) else {
                    return Ok(None);
                };
                let ok = match (plan.row, plan.value) {
                    (None, LoopFillValue::Int(v)) => self.store.fill_1d_int(plan.var, start, count, v),
                    (None, LoopFillValue::Str(span)) => {
                        let table = self.compiled[script_id as usize].as_ref().expect("script compiled");
                        self.store.fill_1d_str(plan.var, start, count, table.str_bytes(span))
                    }
                    (Some(row_expr), LoopFillValue::Int(v)) => {
                        let Some(row) = self.eval_expr_ref(st, script_id, row_expr) else {
                            return Ok(None);
                        };
                        let Ok(row) = usize::try_from(row) else {
                            return Ok(None);
                        };
                        self.store.fill_2d_row_int(plan.var, row, start, count, v)
                    }
                    (Some(row_expr), LoopFillValue::Str(span)) => {
                        let Some(row) = self.eval_expr_ref(st, script_id, row_expr) else {
                            return Ok(None);
                        };
                        let Ok(row) = usize::try_from(row) else {
                            return Ok(None);
                        };
                        let table = self.compiled[script_id as usize].as_ref().expect("script compiled");
                        self.store
                            .fill_2d_row_str(plan.var, row, start, count, table.str_bytes(span))
                    }
                };
                if !ok {
                    return Ok(None);
                }
                let iters = count as u64;
                if let Some(hit) = self.command_hits.get_mut(usize::from(plan.let_opcode)) {
                    *hit = hit.saturating_add(iters);
                }
                if let Some(hit) = self.command_hits.get_mut(usize::from(plan.loopend_opcode)) {
                    *hit = hit.saturating_add(iters);
                }
                st.pc = pc + 3;
                Ok(Some(StepOutcome::Continue))
            }
            Plan::LetScalar {
                var,
                op: compound_op,
                value,
            } => {
                let Some(v) = self.eval_expr_ref(st, script_id, value) else {
                    return Ok(None);
                };
                if !self.store.write_scalar_int_op(var, compound_op, v) {
                    return Ok(None);
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::LetArray {
                var,
                dims,
                op: compound_op,
                code_len,
                code_start,
            } => {
                let mut stack = [0i64; EVAL_STACK_CAP];
                let Some(sp) = self.eval_expr_stack(st, script_id, code_start, code_len, &mut stack) else {
                    return Ok(None);
                };
                let d = usize::from(dims);
                if sp != d + 1 {
                    return Ok(None);
                }
                if !self.store.write_array_int_op(var, &stack[..d], compound_op, stack[d]) {
                    return Ok(None);
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::LetStrLit { var, span } => {
                let Some(table) = self.compiled.get(script_id as usize).and_then(Option::as_ref) else {
                    return Ok(None);
                };
                let bytes = table.str_bytes(span);
                if !self.store.write_scalar_str(var, bytes) {
                    return Ok(None);
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::LetStrVar { dst, src } => {
                if !self.store.copy_scalar_str(dst, src) {
                    return Ok(None);
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::LetStrParts { var, start, len } => {
                let mut scratch = std::mem::take(&mut self.str_scratch);
                let ok = self.eval_str_parts_into(st, script_id, start, len, &mut scratch)
                    && self.store.write_scalar_str(var, &scratch);
                self.str_scratch = scratch;
                if !ok {
                    return Ok(None);
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::DeclareInt { var, init } => {
                let Some(v) = self.eval_expr_ref(st, script_id, init) else {
                    return Ok(None);
                };
                self.store.reset_scalar_int(var, v);
                Ok(Some(StepOutcome::Continue))
            }
            Plan::DeclareFloat { var, pool_idx } => {
                let bits = self.compiled[script_id as usize]
                    .as_ref()
                    .expect("script compiled")
                    .ints[pool_idx as usize] as u64;
                self.store.reset_scalar_float(var, f64::from_bits(bits));
                Ok(Some(StepOutcome::Continue))
            }
            Plan::DeclareStrLit { var, span } => {
                let Some(table) = self.compiled.get(script_id as usize).and_then(Option::as_ref) else {
                    return Ok(None);
                };
                let bytes = table.str_bytes(span);
                self.store.reset_scalar_str(var, bytes);
                Ok(Some(StepOutcome::Continue))
            }
            Plan::DeclareStrVar { dst, src } => {
                if !self.store.reset_scalar_str_from(dst, src) {
                    return Ok(None);
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::DeclareStrParts { var, start, len } => {
                let mut scratch = std::mem::take(&mut self.str_scratch);
                let ok = self.eval_str_parts_into(st, script_id, start, len, &mut scratch);
                if ok {
                    self.store.reset_scalar_str(var, &scratch);
                }
                self.str_scratch = scratch;
                if !ok {
                    return Ok(None);
                }
                Ok(Some(StepOutcome::Continue))
            }
            Plan::Cg {
                id_start,
                id_len,
                idno_start,
                idno_len,
                args_start,
                args_len,
            } => {
                if self.other.is_some() || self.graphics_host.is_none() {
                    return Ok(None);
                }
                let table = self.compiled[script_id as usize].as_ref().expect("script compiled");
                let mut id_buf = std::mem::take(&mut self.str_scratch);
                let built = self.eval_str_parts_into(st, script_id, id_start, id_len as u8, &mut id_buf);
                let idno_value = if idno_len == 0 {
                    Some(None)
                } else {
                    self.eval_expr_stack_at(st, script_id, idno_start, idno_len).map(Some)
                };
                let mut args = std::mem::take(&mut self.domain_args_scratch);
                args.clear();
                let start = args_start as usize;
                let ok = built
                    && idno_value.is_some()
                    && (|| -> Option<()> {
                        for arg in &table.cg_args[start..start + usize::from(args_len)] {
                            let value = match arg.expr {
                                CallArgExpr::Int(expr) => Value::Int(self.eval_expr_ref(st, script_id, expr)?),
                                CallArgExpr::StrLit(span) => Value::Str(table.str_bytes(span).to_vec()),
                                CallArgExpr::StrVar(var) => Value::Str(self.store.scalar_str(var)?.to_vec()),
                                CallArgExpr::StrParts { start: ps, len: pl } => {
                                    let mut buf = Vec::new();
                                    self.eval_str_parts_into(st, script_id, ps, pl, &mut buf)
                                        .then_some(())
                                        .or(None)?;
                                    Value::Str(buf)
                                }
                            };
                            let (value, offset) = match (arg.comp, value) {
                                (2, Value::Int(n)) => (Value::Int(n.wrapping_neg()), true),
                                (2, Value::Float(f)) => (Value::Float(-f), true),
                                (c, other) => (other, c != 0),
                            };
                            args.push(ArgValue {
                                slot: arg.slot,
                                value,
                                reference: None,
                                offset,
                            });
                        }
                        Some(())
                    })()
                    .is_some();
                if !ok {
                    id_buf.clear();
                    self.str_scratch = id_buf;
                    args.clear();
                    self.domain_args_scratch = args;
                    return Ok(None);
                }
                let frame = self.frame;
                if let Some(host) = self.graphics_host.as_mut() {
                    host.apply_cg(&id_buf, idno_value.flatten(), &args, frame, Some(script_id), Some(pc));
                }
                id_buf.clear();
                self.str_scratch = id_buf;
                args.clear();
                self.domain_args_scratch = args;
                Ok(Some(StepOutcome::Continue))
            }
            Plan::Go(label) => {
                let (frame_if_depth, frame_loop_depth) =
                    st.frames.last().map(|f| (f.if_depth, f.loop_depth)).unwrap_or((0, 0));
                let if_depth = usize::from(label.base_a) + frame_if_depth;
                let loop_depth = usize::from(label.base_b) + frame_loop_depth;
                if if_depth >= NEST_LIMIT {
                    return Err(crate::task::nesting_error("GO", if_depth, NEST_LIMIT).into());
                }
                if loop_depth >= NEST_LIMIT {
                    return Err(crate::task::nesting_error("GO", loop_depth, NEST_LIMIT).into());
                }
                if if_depth < st.if_stack.len() {
                    st.if_stack.truncate(if_depth);
                }
                if loop_depth < st.loops.len() {
                    st.loops.truncate(loop_depth);
                }
                self.fast_jump(st, label.script_id, label.pc, if_depth as u8)?;
                Ok(Some(StepOutcome::Continue))
            }
            Plan::Gosub(call_idx) => {
                if self.other.is_some() || sp_trace() {
                    return Ok(None);
                }
                let plan = self.compiled[script_id as usize]
                    .as_ref()
                    .expect("script compiled")
                    .calls[call_idx as usize];
                let mut frame = st.alloc_frame(st.script_id, st.pc, st.base_a);
                if plan.args_len > 0 {
                    let start = plan.args_start as usize;
                    let end = start + usize::from(plan.args_len);
                    for i in start..end {
                        let arg = self.compiled[script_id as usize]
                            .as_ref()
                            .expect("script compiled")
                            .call_args[i];
                        let Some(value) = self.eval_call_arg_value(st, script_id, arg) else {
                            st.recycle_frame(frame);
                            return Ok(None);
                        };
                        frame.set_arg(usize::from(arg.idx), value);
                    }
                }
                if st.frames.len() > GOSUB_MAX_CALLS {
                    st.recycle_frame(frame);
                    return Err(crate::task::nesting_error("GOSUB", st.frames.len() - 1, GOSUB_MAX_CALLS).into());
                }
                frame.if_depth = st.if_stack.len();
                frame.loop_depth = st.loops.len();
                st.frames.push(frame);
                let base_a = st.base_a;
                self.fast_jump(st, plan.target.script_id, plan.target.pc, base_a)?;
                Ok(Some(StepOutcome::Continue))
            }
            Plan::Return { rets_start, rets_len } => {
                if self.other.is_some() {
                    return Ok(None);
                }
                if st.frames.len() <= 1 {
                    return Ok(Some(StepOutcome::Finish));
                }
                if rets_len == 0 {
                    let frame = st.frames.pop().expect("frame count > 1");
                    let return_script = frame.return_script;
                    let return_pc = frame.return_pc;
                    let base_a = frame.base_a;
                    st.if_stack.truncate(frame.if_depth);
                    st.loops.truncate(frame.loop_depth);
                    st.clear_caller_ret();
                    st.recycle_frame(frame);
                    self.fast_jump(st, return_script, return_pc, base_a)?;
                    return Ok(Some(StepOutcome::Continue));
                }
                let mut rets = std::mem::take(&mut self.call_ret_scratch);
                rets.clear();
                let start = rets_start as usize;
                let end = start + usize::from(rets_len);
                let mut ok = true;
                for i in start..end {
                    let arg = self.compiled[script_id as usize]
                        .as_ref()
                        .expect("script compiled")
                        .call_args[i];
                    let Some(value) = self.eval_call_arg_value(st, script_id, arg) else {
                        ok = false;
                        break;
                    };
                    rets.push((arg.idx, value));
                }
                if !ok {
                    for (_, value) in rets.drain(..) {
                        if let Value::Str(buf) = value {
                            st.recycle_str_buf(buf);
                        }
                    }
                    self.call_ret_scratch = rets;
                    return Ok(None);
                }
                let frame = st.frames.pop().expect("frame count > 1");
                let return_script = frame.return_script;
                let return_pc = frame.return_pc;
                let base_a = frame.base_a;
                st.if_stack.truncate(frame.if_depth);
                st.loops.truncate(frame.loop_depth);
                st.clear_caller_ret();
                if let Some(caller) = st.frames.last_mut() {
                    for (idx, value) in rets.drain(..) {
                        caller.set_ret(usize::from(idx), value);
                    }
                } else {
                    rets.clear();
                }
                self.call_ret_scratch = rets;
                st.recycle_frame(frame);
                self.fast_jump(st, return_script, return_pc, base_a)?;
                Ok(Some(StepOutcome::Continue))
            }
            Plan::VarInfo(idx) => {
                let plan = self.compiled[script_id as usize]
                    .as_ref()
                    .expect("script compiled")
                    .varinfos[idx as usize];
                let result: i64 = match plan.kind {
                    VarInfoKind::Type => {
                        let Some((ty, _)) = self.store.shape(plan.set) else {
                            return Ok(None);
                        };
                        match ty {
                            ElemType::Int => 1,
                            ElemType::Float => 2,
                            ElemType::Str => 3,
                        }
                    }
                    VarInfoKind::DimNum => {
                        let Some((_, dims)) = self.store.shape(plan.set) else {
                            return Ok(None);
                        };
                        dims.len() as i64
                    }
                    VarInfoKind::DimSize(dim) => {
                        let Some((_, dims)) = self.store.shape(plan.set) else {
                            return Ok(None);
                        };
                        let Some(&d) = dims.get(usize::from(dim)) else {
                            return Ok(None);
                        };
                        d as i64
                    }
                    VarInfoKind::Length => {
                        let Some(bytes) = self.store.scalar_str(plan.set) else {
                            return Ok(None);
                        };
                        str_char_count_with(self.script_codec, bytes) as i64
                    }
                    VarInfoKind::StrType => {
                        let Some(bytes) = self.store.scalar_str(plan.set) else {
                            return Ok(None);
                        };
                        let Some(&first) = bytes.first() else {
                            return Ok(None);
                        };
                        if self.script_codec.is_lead(first) {
                            2
                        } else {
                            1
                        }
                    }
                    VarInfoKind::SearchInt { needle, start } => {
                        let Some(needle) = self.eval_expr_ref(st, script_id, needle) else {
                            return Ok(None);
                        };
                        let start = match start {
                            None => 0usize,
                            Some(expr) => {
                                let Some(n) = self.eval_expr_ref(st, script_id, expr) else {
                                    return Ok(None);
                                };
                                n.max(0) as usize
                            }
                        };
                        let Some(found) = self.store.search_1d_int(plan.set, start, needle) else {
                            return Ok(None);
                        };
                        found.map_or(-1, |i| i as i64)
                    }
                    VarInfoKind::SearchStrLit { span, start } => {
                        let start = match start {
                            None => 0usize,
                            Some(expr) => {
                                let Some(n) = self.eval_expr_ref(st, script_id, expr) else {
                                    return Ok(None);
                                };
                                n.max(0) as usize
                            }
                        };
                        let table = self.compiled[script_id as usize].as_ref().expect("script compiled");
                        let Some(found) = self.store.search_1d_str(plan.set, start, table.str_bytes(span)) else {
                            return Ok(None);
                        };
                        found.map_or(-1, |i| i as i64)
                    }
                    VarInfoKind::SearchStrParts {
                        parts_start,
                        parts_len,
                        start,
                    } => {
                        let start = match start {
                            None => 0usize,
                            Some(expr) => {
                                let Some(n) = self.eval_expr_ref(st, script_id, expr) else {
                                    return Ok(None);
                                };
                                n.max(0) as usize
                            }
                        };
                        let mut scratch = std::mem::take(&mut self.str_scratch);
                        let built = self.eval_str_parts_into(st, script_id, parts_start, parts_len, &mut scratch);
                        let found = if built {
                            self.store.search_1d_str(plan.set, start, &scratch)
                        } else {
                            None
                        };
                        self.str_scratch = scratch;
                        let Some(found) = found else {
                            return Ok(None);
                        };
                        found.map_or(-1, |i| i as i64)
                    }
                };
                if let Some(target) = plan.target {
                    if !self.store.write_scalar_int_op(target, 0, result) {
                        return Ok(None);
                    }
                }
                Ok(Some(StepOutcome::Continue))
            }
        }
    }
}

#[inline]
fn push_i64_decimal(buf: &mut Vec<u8>, value: i64) {
    if value == 0 {
        buf.push(b'0');
        return;
    }
    let mut tmp = [0u8; 24];
    let mut pos = tmp.len();
    let neg = value < 0;
    let mut n = value.unsigned_abs();
    while n > 0 {
        pos -= 1;
        tmp[pos] = b'0' + (n % 10) as u8;
        n /= 10;
    }
    if neg {
        pos -= 1;
        tmp[pos] = b'-';
    }
    buf.extend_from_slice(&tmp[pos..]);
}

#[inline]
fn var_of_instr(ins: &RawInstr) -> Option<VarRef> {
    if ins.payload.len() != 3 {
        return None;
    }
    Some(VarRef {
        space: VarSpace::from_prefix(ins.payload[0]),
        id: u16::from_le_bytes([ins.payload[1], ins.payload[2]]),
    })
}

#[inline]
fn int_binary(op: u8, lhs: i64, rhs: i64) -> i64 {
    match op {
        0x21 => i64::from(lhs != rhs),
        0x25 => {
            if rhs == 0 {
                0
            } else {
                lhs.wrapping_rem(rhs)
            }
        }
        0x26 => i64::from(lhs != 0 && rhs != 0),
        0x2a => lhs.wrapping_mul(rhs),
        0x2b => lhs.wrapping_add(rhs),
        0x2d => lhs.wrapping_sub(rhs),
        0x2f => {
            if rhs == 0 {
                0
            } else {
                lhs.wrapping_div(rhs)
            }
        }
        0x3c => i64::from(lhs < rhs),
        0x3d => i64::from(lhs == rhs),
        0x3e => i64::from(lhs > rhs),
        0x41 => lhs & rhs,
        0x4f => lhs | rhs,
        0x53 => i64::from(lhs <= rhs),
        0x5a => i64::from(lhs >= rhs),
        0x5e => lhs ^ rhs,
        0x7c => i64::from(lhs != 0 || rhs != 0),
        _ => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lazy_blocks_keep_absolute_pcs_and_pool_indices_across_jumps() {
        let count = 2 * COMPILE_BLOCK + 1;
        let mut table = CompiledScript::new(count);
        let compile = |pc: usize, table: &mut CompiledScript| Op {
            opcode: 7,
            plan: Plan::DeclareStrLit {
                var: VarRef::new(VarSpace::Dollar, 4),
                span: table.add_str(pc.to_string().as_bytes()).unwrap(),
            },
        };
        let last = table.fill_block(count - 1, compile);
        assert_eq!(table.ops.iter().flatten().count(), 1);
        table.fill_block(COMPILE_BLOCK - 1, compile);
        assert_eq!(table.ops.iter().flatten().count(), COMPILE_BLOCK + 1);
        assert!(table.ops[COMPILE_BLOCK].is_none());
        table.fill_block(0, |_, _| panic!("recompiled an existing block"));
        table.fill_block(COMPILE_BLOCK, compile);
        assert_eq!(table.ops.iter().flatten().count(), count);
        assert_eq!(table.str_spans.len(), count + 1);
        let Plan::DeclareStrLit { span, .. } = last.plan else {
            panic!("wrong plan");
        };
        assert_eq!(table.str_bytes(span), (count - 1).to_string().as_bytes());
    }

    #[test]
    fn fast_text_preserves_metadata_and_rejects_nonstandard_windows() {
        use HandlerKind::{ReturnCode, Word};
        use WindowPayloadMode::{Exact, RecordDelimited};
        let win = WindowRec {
            kind: 0x23,
            flag: 0x45,
            slot: 0x6789,
            offset: 2,
            length: 5,
        };
        assert!(matches!(text_plan(Word, Exact, &[win], 7), Plan::Word(w) if w == win));
        assert!(matches!(text_plan(ReturnCode, Exact, &[win], 7), Plan::ReturnCode(Some(w)) if w == win));
        assert!(matches!(text_plan(ReturnCode, Exact, &[], 0), Plan::ReturnCode(None)));
        assert!(matches!(text_plan(Word, Exact, &[], 0), Plan::Generic));
        for kind in [Word, ReturnCode] {
            assert!(matches!(text_plan(kind, Exact, &[win, win], 7), Plan::Generic));
            assert!(matches!(text_plan(kind, Exact, &[win], 6), Plan::Generic));
            assert!(matches!(text_plan(kind, RecordDelimited, &[win], 7), Plan::Generic));
        }
    }

    #[test]
    fn word_uses_runtime_translation_and_original_bytes_on_miss() {
        let mut table = crate::translation::TranslationTable::default();
        let raw = b"\x81\x40";
        table.insert_word(42, 3, b"translated".to_vec());
        assert_eq!(Vm::word_bytes(Some(&mut table), 42, 3, raw), b"translated");
        assert_eq!(Vm::word_bytes(Some(&mut table), 42, 4, raw), raw);
        assert_eq!(Vm::word_bytes(None, 42, 3, raw), raw);
        assert_eq!((table.stats().word_hits, table.stats().word_misses), (1, 1));
    }

    #[test]
    fn push_i64_decimal_matches_std() {
        for &v in &[0i64, 1, -1, 42, -9999, i64::MAX, i64::MIN] {
            let mut buf = Vec::new();
            push_i64_decimal(&mut buf, v);
            assert_eq!(buf, v.to_string().into_bytes());
        }
    }

    #[test]
    fn int_binary_matches_expr_binary() {
        let ops = [
            0x21u8, 0x25, 0x26, 0x2a, 0x2b, 0x2d, 0x2f, 0x3c, 0x3d, 0x3e, 0x41, 0x4f, 0x53, 0x5a, 0x5e, 0x7c,
        ];
        let vals = [-7i64, -1, 0, 1, 2, 13];
        for &op in &ops {
            for &a in &vals {
                for &b in &vals {
                    let expected = match crate::expr::binary(op, &Value::Int(a), &Value::Int(b)).unwrap() {
                        Value::Int(v) => v,
                        other => panic!("expected int, got {other:?}"),
                    };
                    assert_eq!(int_binary(op, a, b), expected, "op={op:#x} a={a} b={b}");
                }
            }
        }
    }

    #[test]
    fn bytecode_types_stay_compact() {
        assert!(std::mem::size_of::<ExprOp>() <= 8);
        assert!(std::mem::size_of::<ExprRef>() <= 8);
        assert!(std::mem::size_of::<Op>() <= 24);
        assert_eq!(std::mem::size_of::<Option<Op>>(), std::mem::size_of::<Op>());
    }
}
