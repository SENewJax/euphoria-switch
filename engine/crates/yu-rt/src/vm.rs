use std::collections::BTreeMap;

use rustc_hash::FxHashMap;
use std::rc::Rc;
use std::time::Instant;

use yu_format::text::{CodecConfig, DisplayConfig};
use yu_log::{Boundary, Diag, LogSink, MemorySink};

use crate::code;
use crate::diag;
use crate::event::VmEvent;
use crate::expr::{Evaluator, LValue, VarAccess};
use crate::input::{InputBinding, InputState, InputTimeline};
use crate::tables::{TableSet, VarRecord, WindowRec};
use crate::task::{
    ChainReport, Effect, Scheduler, StepOutcome, TaskExecutor, TaskNode, TaskSeed, TaskView, MAIN_TASK_ID,
};
use crate::value::{ElemType, Value, VarRef, VarSpace, VariableStore};

use plan::{CompiledScript, IntExpr, Op};

pub(crate) mod handlers;
mod plan;
pub use handlers::HandlerKind;

pub const DEFAULT_EVENT_CAPACITY: usize = 1 << 20;

const GLOBAL_RESTORE_KEYS: usize = 1 << 12;

const DECODE_CACHE_CAP: usize = 200_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostLocalTime {
    pub year: i64,
    pub month: i64,
    pub day: i64,
    pub hour: i64,
    pub minute: i64,
    pub second: i64,
    pub millisecond: i64,
}

impl HostLocalTime {
    #[must_use]
    pub fn new(year: i64, month: i64, day: i64, hour: i64, minute: i64, second: i64, millisecond: i64) -> Option<Self> {
        if !(1..=12).contains(&month)
            || !(1..=31).contains(&day)
            || !(0..=23).contains(&hour)
            || !(0..=59).contains(&minute)
            || !(0..=59).contains(&second)
            || !(0..=999).contains(&millisecond)
        {
            return None;
        }
        Some(Self {
            year,
            month,
            day,
            hour,
            minute,
            second,
            millisecond,
        })
    }
}

#[derive(Clone, Debug)]
pub struct BootConfig {
    pub entry_label: String,

    pub fps: u32,

    pub start_ms: u32,

    pub local_time: Option<HostLocalTime>,

    pub frame_ms: u32,

    pub script_key: [u8; 4],

    pub debug_mode: bool,

    pub argv: Vec<Vec<u8>>,

    pub screen_color: u32,

    pub paths: HostPaths,

    pub save_root: Option<std::path::PathBuf>,

    pub system_root: Option<std::path::PathBuf>,

    pub media_readonly: bool,

    pub os_sound: bool,

    pub dx_mode: u32,

    pub window_init_pos: i64,

    pub save_path_type: i64,

    pub disk_free_bytes: Option<u64>,

    pub rng_seed: u32,

    pub math3d_position_scale: f64,

    pub record_events: bool,

    pub codecs: CodecConfig,

    pub display: DisplayConfig,

    pub translation: Option<crate::translation::TranslationTable>,
}

#[derive(Clone, Debug, Default)]
pub struct HostPaths {
    pub system_path: Option<Vec<u8>>,
    pub save_path: Option<Vec<u8>>,
    pub appdata_path: Option<Vec<u8>>,
    pub personal_path: Option<Vec<u8>>,
    pub project_path: Option<Vec<u8>>,
}

impl Default for BootConfig {
    fn default() -> Self {
        Self {
            entry_label: "SYSTEM_START".to_string(),
            fps: 60,
            start_ms: 0,
            local_time: None,
            frame_ms: 16,
            script_key: crate::tables::DEFAULT_SCRIPT_KEY,
            debug_mode: false,
            argv: Vec::new(),
            screen_color: 32,
            paths: HostPaths::default(),
            save_root: None,
            system_root: None,
            media_readonly: false,
            os_sound: true,
            dx_mode: 0,
            window_init_pos: 0,
            save_path_type: 0,
            disk_free_bytes: None,
            rng_seed: 5489,
            math3d_position_scale: 1.0,

            record_events: true,
            codecs: CodecConfig::default(),
            display: DisplayConfig::default(),
            translation: None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum VmError {
    Fatal(Diag),
    Diag(Diag),
}

impl From<Diag> for VmError {
    fn from(d: Diag) -> Self {
        if matches!(d.severity, yu_log::Severity::Fatal) {
            VmError::Fatal(d)
        } else {
            VmError::Diag(d)
        }
    }
}

impl std::fmt::Display for VmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VmError::Fatal(d) | VmError::Diag(d) => write!(f, "{d}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MovieState {
    pub file: Option<Vec<u8>>,

    pub playing: bool,

    pub geometry: crate::event::MovieGeometry,

    pub volume: i64,
}

impl Default for MovieState {
    fn default() -> Self {
        Self {
            file: None,
            playing: false,
            geometry: crate::event::MovieGeometry::default(),
            volume: 256,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct GosubFrame {
    pub return_script: u32,
    pub return_pc: u32,

    pub base_a: u8,

    pub args: [Option<Value>; 16],
    pub arg_flags: [bool; 16],
    arg_mask: u16,

    pub ret: [Option<Value>; 16],
    pub ret_flags: [bool; 16],
    ret_mask: u16,

    pub if_depth: usize,
    pub loop_depth: usize,
}

impl GosubFrame {
    pub fn new(return_script: u32, return_pc: u32, base_a: u8) -> Self {
        Self {
            return_script,
            return_pc,
            base_a,
            ..Default::default()
        }
    }

    #[inline]
    pub(crate) fn set_arg(&mut self, idx: usize, value: Value) {
        self.args[idx] = Some(value);
        self.arg_flags[idx] = true;
        self.arg_mask |= 1u16 << idx;
    }

    #[inline]
    pub(crate) fn set_ret(&mut self, idx: usize, value: Value) {
        self.ret[idx] = Some(value);
        self.ret_flags[idx] = true;
        self.ret_mask |= 1u16 << idx;
    }

    #[inline]
    pub(crate) fn clear_args_into(&mut self, pool: &mut Vec<Vec<u8>>) {
        let mut mask = self.arg_mask;
        if mask == 0 {
            return;
        }
        self.arg_mask = 0;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(Value::Str(mut buf)) = self.args[i].take() {
                if pool.len() < 32 && buf.capacity() <= 4096 {
                    buf.clear();
                    pool.push(buf);
                }
            }
            self.arg_flags[i] = false;
        }
    }

    #[inline]
    pub(crate) fn clear_ret_into(&mut self, pool: &mut Vec<Vec<u8>>) {
        let mut mask = self.ret_mask;
        if mask == 0 {
            return;
        }
        self.ret_mask = 0;
        while mask != 0 {
            let i = mask.trailing_zeros() as usize;
            mask &= mask - 1;
            if let Some(Value::Str(mut buf)) = self.ret[i].take() {
                if pool.len() < 32 && buf.capacity() <= 4096 {
                    buf.clear();
                    pool.push(buf);
                }
            }
            self.ret_flags[i] = false;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IfFrame {
    pub entry_pc: u32,
    pub end_pc: u32,
    pub base_a: u8,

    pub loop_depth: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoopFrame {
    pub body_pc: u32,
    pub end_pc: u32,

    pub limit: i64,

    pub counter: i64,
    pub if_depth: usize,
    pub base_a: u8,
}

#[derive(Clone, Debug)]
pub struct ExecState {
    pub script_id: u32,
    pub pc: u32,

    pub base_a: u8,

    pub text_line: i64,

    pub next_voice: i64,
    pub frames: Vec<Box<GosubFrame>>,
    free_frames: Vec<Box<GosubFrame>>,
    str_pool: Vec<Vec<u8>>,
    pub if_stack: Vec<IfFrame>,
    pub loops: Vec<LoopFrame>,
    pub task_ints: [i64; 16],
    pub task_floats: [f64; 16],
    pub task_strs: [Vec<u8>; 16],
}

impl ExecState {
    pub fn new(script_id: u32, pc: u32) -> Self {
        Self {
            script_id,
            pc,
            base_a: 0,
            text_line: 0,
            next_voice: 0,
            frames: vec![Box::new(GosubFrame::new(script_id, pc, 0))],
            free_frames: Vec::new(),
            str_pool: Vec::new(),
            if_stack: Vec::new(),
            loops: Vec::new(),
            task_ints: [0; 16],
            task_floats: [0.0; 16],
            task_strs: std::array::from_fn(|_| Vec::new()),
        }
    }

    #[inline]
    pub(crate) fn take_str_buf(&mut self) -> Vec<u8> {
        self.str_pool.pop().unwrap_or_default()
    }

    #[inline]
    pub(crate) fn recycle_str_buf(&mut self, mut buf: Vec<u8>) {
        if self.str_pool.len() < 32 && buf.capacity() <= 4096 {
            buf.clear();
            self.str_pool.push(buf);
        }
    }

    #[inline]
    pub(crate) fn alloc_frame(&mut self, return_script: u32, return_pc: u32, base_a: u8) -> Box<GosubFrame> {
        if let Some(mut frame) = self.free_frames.pop() {
            frame.return_script = return_script;
            frame.return_pc = return_pc;
            frame.base_a = base_a;
            frame.if_depth = 0;
            frame.loop_depth = 0;
            frame
        } else {
            Box::new(GosubFrame::new(return_script, return_pc, base_a))
        }
    }

    #[inline]
    pub(crate) fn clear_caller_ret(&mut self) {
        if let Some(caller) = self.frames.last_mut() {
            caller.clear_ret_into(&mut self.str_pool);
        }
    }

    #[inline]
    pub(crate) fn recycle_frame(&mut self, mut frame: Box<GosubFrame>) {
        if self.free_frames.len() < 16 {
            frame.clear_args_into(&mut self.str_pool);
            frame.clear_ret_into(&mut self.str_pool);
            self.free_frames.push(frame);
        }
    }
}

#[derive(Default)]
pub struct Cmd {
    pub opcode: u8,
    pub name: String,
    pub pc: u32,
    pub windows: Vec<CmdWindow>,

    pub param_names: Rc<[String]>,

    pub varact_plan: Option<VaractPlan>,

    constant_query: Option<Box<ConstantQuery>>,

    pub call_translated: bool,
}

// The destination may contain dynamic indices. Evaluate it on every query,
// even when the graphics command's inputs are entirely constant.
struct ConstantQuery {
    destination: usize,
    args: Box<[crate::event::ArgValue]>,
}

impl ConstantQuery {
    fn from_windows(params: &[String], windows: &[CmdWindow]) -> Option<Box<Self>> {
        let mut destination = None;
        let mut args = Vec::new();
        for (index, w) in windows.iter().enumerate() {
            if w.rec.length == 0 {
                continue;
            }
            let slot = w.rec.kind;
            if params.get(usize::from(slot))?.as_str() == "LET" {
                if destination.replace(index).is_some() {
                    return None;
                }
            } else {
                args.push(crate::event::ArgValue::new(slot, w.const_value.clone()?));
            }
        }
        Some(Box::new(Self {
            destination: destination?,
            args: args.into_boxed_slice(),
        }))
    }
}

#[derive(Clone, Debug, Default)]
pub struct VaractPlan {
    pub type_slot: Option<u8>,
    pub init_slot: Option<u8>,
    pub dimsize_slot: Option<u8>,

    pub dimsize_code: u8,
    pub push_slot: Option<u8>,
    pub pop_slot: Option<u8>,
    pub copy_slot: Option<u8>,
    pub cut_slot: Option<u8>,

    pub pos_slot: Option<u8>,
    pub length_slot: Option<u8>,
    pub upper_slot: Option<u8>,
    pub upper2_slot: Option<u8>,
    pub lower_slot: Option<u8>,
    pub lower2_slot: Option<u8>,
    pub hantozen_slot: Option<u8>,
    pub zentohan_slot: Option<u8>,

    pub g_slots: Vec<(u8, Option<(u8, u8)>)>,
}

pub struct CmdWindow {
    pub rec: WindowRec,
    pub payload: Vec<u8>,

    pub instrs: Option<Rc<[crate::expr::RawInstr]>>,

    pub const_value: Option<Value>,

    pub lvalue_plan: Option<crate::expr::LValuePlan>,

    pub simple: Option<crate::expr::SimpleExpr>,

    pub eval_fails: bool,

    pub label_const: bool,

    pub label: Option<LabelTarget>,

    pub int_expr: Option<IntExpr>,
}

impl CmdWindow {
    pub fn is_empty(&self) -> bool {
        self.payload.is_empty()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LabelTarget {
    pub script_id: u32,
    pub pc: u32,
    pub base_a: u8,
    pub base_b: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct HostClock {
    anchor: std::time::Instant,
    base_ms: u32,
}

impl HostClock {
    pub fn new(anchor: std::time::Instant, base_ms: u32) -> Self {
        Self { anchor, base_ms }
    }

    pub fn now_ms(&self) -> u32 {
        let elapsed = std::time::Instant::now()
            .saturating_duration_since(self.anchor)
            .as_millis();
        self.base_ms.saturating_add(u32::try_from(elapsed).unwrap_or(u32::MAX))
    }
}

#[derive(Clone)]
enum PrefetchTarget {
    Asset(Rc<[u8]>),
    Label(u16, u32),
}

// Script bytes and the boot label table are immutable for the life of a VM.
// Keep only static references. Traversal still checks which scripts are loaded.
#[derive(Clone, Default)]
struct PrefetchIndex {
    scanned: usize,
    refs: Vec<(usize, PrefetchTarget)>,
}

impl PrefetchIndex {
    fn visit(
        &self,
        range: std::ops::Range<usize>,
        budget: &mut usize,
        mut visit: impl FnMut(&PrefetchTarget, &mut usize),
    ) {
        // Charge gaps, too: recursive GO/GOSUB scans share the caller's instruction budget.
        let mut charged = range.start;
        let first = if charged == 0 {
            0
        } else {
            self.refs.partition_point(|(pc, _)| *pc < charged)
        };
        for (pc, target) in &self.refs[first..] {
            if *pc >= range.end {
                break;
            }
            let cost = pc + 1 - charged;
            if cost > *budget {
                *budget = 0;
                return;
            }
            *budget -= cost;
            charged = pc + 1;
            visit(target, budget);
        }
        *budget = budget.saturating_sub(range.end - charged);
    }
}

#[derive(Default)]
struct TaskSnapshot {
    entries: Vec<TaskView>,
    // Only large task sets queried by ID pay for this index.
    index: std::cell::OnceCell<FxHashMap<String, usize>>,
}

impl TaskSnapshot {
    fn refresh(&mut self, nodes: &[TaskNode], pending: &[TaskNode]) {
        let len = nodes.len() + pending.len();
        let mut rebuild = self.entries.len() != len;
        self.entries.resize_with(len, TaskView::default);
        for (view, node) in self.entries.iter_mut().zip(nodes.iter().chain(pending)) {
            if view.id != node.id {
                view.id.clone_from(&node.id);
                rebuild = true;
            }
            rebuild |= view.finished != node.finished;
            view.enabled = node.enabled;
            view.active = node.active;
            view.priority = node.priority;
            view.finished = node.finished;
            view.script_id = node.script_id;
            view.pc = node.pc;
            view.main = node.main;
        }
        if rebuild {
            self.index.take();
        }
    }

    fn live(&self, id: &str) -> Option<&TaskView> {
        if self.entries.len() < 16 {
            return self.entries.iter().find(|v| v.id == id && !v.finished);
        }
        let index = self.index.get_or_init(|| {
            let mut index = FxHashMap::default();
            for (i, entry) in self.entries.iter().enumerate().filter(|(_, v)| !v.finished) {
                index.entry(entry.id.clone()).or_insert(i);
            }
            index
        });
        self.entries.get(*index.get(id)?)
    }
}

pub struct Vm {
    src: Box<dyn yu_vfs::DataSource>,

    aux: Option<Box<dyn yu_vfs::DataSource>>,
    tables: TableSet,

    semantics: crate::semantics::SemanticProfile,

    pub(crate) label_cache: rustc_hash::FxHashMap<(u32, u32), LabelTarget>,
    prefetch_indices: std::cell::RefCell<FxHashMap<u32, Rc<PrefetchIndex>>>,
    local_indices: Option<FxHashMap<u16, Vec<usize>>>,
    scheduler: Scheduler,
    store: VariableStore,

    exec: rustc_hash::FxHashMap<String, Box<ExecState>>,

    exec_slot: Option<(String, Box<ExecState>)>,

    exec_slot_seq: u64,
    input: InputState,
    binding: InputBinding,

    graphics_host: Option<Box<dyn crate::event::GraphicsHost>>,

    sound_host: Option<Box<dyn crate::event::SoundHost>>,

    save_host: Option<Box<dyn crate::event::SaveHost>>,

    scriptpos_wire: crate::scriptpos::ScriptPosWire,

    registry_host: Option<Box<dyn crate::event::RegistryHost>>,
    events: Vec<VmEvent>,
    diags: MemorySink,
    pending_effects: Vec<Effect>,
    script_errors: Vec<String>,
    frame: u64,
    now_ms: u32,

    live_clock: Option<HostClock>,
    start_ms: u32,

    local_time: Option<HostLocalTime>,
    frame_ms: u32,
    fps: u32,
    skip: bool,
    sys_count: u16,

    text_total: i64,
    screen: (u32, u32),
    debug_mode: bool,
    argv: Vec<Vec<u8>>,
    screen_color: u32,
    paths: HostPaths,

    save_root: Option<std::path::PathBuf>,
    system_root: Option<std::path::PathBuf>,
    media_readonly: bool,
    os_sound: bool,
    dx_mode: u32,

    math3d_position_scale: f64,
    window_init_pos: i64,

    save_path_type: i64,

    disk_free_bytes: Option<u64>,

    rng: crate::rng::Mt19937,
    record_events: bool,

    handler_of: Vec<crate::vm::handlers::HandlerKind>,

    param_plans: Vec<Vec<(usize, crate::expr::ParamTy)>>,
    param_names_by_opcode: Vec<Option<Rc<[String]>>>,

    compiled: Vec<Option<CompiledScript>>,

    eval_scratch: Vec<crate::expr::Slot>,

    str_scratch: Vec<u8>,

    call_ret_scratch: Vec<(u8, Value)>,

    domain_args_scratch: Vec<crate::event::ArgValue>,

    decode_cache: rustc_hash::FxHashMap<u64, Vec<DecodedWindow>>,
    decode_cache_entries: usize,
    texts: BTreeMap<String, Vec<u8>>,

    text: crate::text::TextState,

    text_layer_probe: Option<Box<dyn FnMut(&[u8]) -> Option<(i64, i64)>>>,

    script_codec: yu_format::Codec,

    sjis_lead_remap: Option<u16>,

    name_codec: yu_format::Codec,

    display: DisplayConfig,

    pub(crate) translation: Option<crate::translation::TranslationTable>,

    menu_code: i64,

    window_exec_max: i64,
    window_exec_min: i64,
    window_exec_close: i64,

    window_exec_caption: i64,
    executed: u64,

    command_hits: Vec<u64>,

    hit_mark: Vec<u64>,

    prof_commands: bool,

    prof_ns: Vec<u64>,

    prof_calls: u64,

    prof_sample: u64,

    prof_hits: Vec<u64>,

    globals_restore: Vec<GlobalRestore>,

    last_global_restore: Vec<Option<u64>>,

    varact_calls: u64,
    varact_init_calls: u64,
    varact_type_calls: u64,
    restore_skips: u64,
    restore_rows: u64,

    prof_varact_sites: BTreeMap<(u32, u32), u64>,

    prof_sites: rustc_hash::FxHashMap<(u8, u32, u32), u64>,

    varact_ops: [u64; 8],

    varact_bytes: u64,

    script_slot_hits: u64,

    script_error_reported: bool,

    dialogs: Vec<crate::dialog::DialogRequest>,
    next_dialog_id: u64,

    clipboard: Vec<u8>,

    pub(crate) other: Option<crate::other::State>,

    drop_files: Vec<Vec<u8>>,

    last_text_lines: usize,

    command_enable: Vec<u8>,
    unimplemented_cmds: BTreeMap<String, u64>,
    unimplemented_reported: std::collections::BTreeSet<String>,

    aligned_stub_reported: std::collections::BTreeSet<String>,

    taskinfo_type_reported: std::collections::BTreeSet<String>,

    window_payload_reported: std::collections::BTreeSet<(u32, u32, u16)>,

    event_capacity: usize,

    events_dropped: u64,

    cur_script: u32,
    cur_pc: u32,

    pub(crate) cur_task: String,

    cur_task_seq: u64,

    task_view: TaskSnapshot,

    asset_size_cache: FxHashMap<Vec<u8>, Option<(u32, u32)>>,

    movie_meta_cache: FxHashMap<Vec<u8>, Option<crate::event::MovieInfo>>,

    movie: MovieState,

    movie_host: Option<Box<dyn crate::event::MovieHost>>,
}

struct DecodedWindow {
    payload: Vec<u8>,
    instrs: Rc<[crate::expr::RawInstr]>,
}

#[derive(Clone, Debug)]
struct GlobalRestore {
    var: VarRef,
    ty: ElemType,
    dims: Vec<usize>,
    init: Value,

    group: u8,

    family: usize,
}

fn window_hash(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h ^= bytes.len() as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

impl Vm {
    pub fn boot(src: Box<dyn yu_vfs::DataSource>, cfg: BootConfig) -> Result<Self, Diag> {
        Self::boot_with_aux(src, None, cfg)
    }

    pub fn boot_with_aux(
        src: Box<dyn yu_vfs::DataSource>,
        aux: Option<Box<dyn yu_vfs::DataSource>>,
        cfg: BootConfig,
    ) -> Result<Self, Diag> {
        Self::boot_inner(src, aux, cfg)
    }

    fn boot_inner(
        src: Box<dyn yu_vfs::DataSource>,
        aux: Option<Box<dyn yu_vfs::DataSource>>,
        cfg: BootConfig,
    ) -> Result<Self, Diag> {
        let mut tables = TableSet::load_from(src.as_ref(), aux.as_deref(), cfg.script_key)?;
        let semantics = crate::semantics::SemanticProfile::from_boot(&tables.boot);
        let handler_of = crate::vm::handlers::build_handler_table(&tables.boot.yscm, &semantics);
        let param_plans = build_param_plans(&tables.boot.yscm);

        let entry_name = match yu_format::Codec::Cp932.encode(&cfg.entry_label, b"entry") {
            Ok(bytes) => bytes,
            Err(_) => cfg.entry_label.as_bytes().to_vec(),
        };
        let label = tables
            .boot
            .labels
            .get_bytes(&entry_name)
            .ok_or_else(|| {
                diag::fatal(
                    code::rt::LABEL,
                    Boundary::Script,
                    format!(
                        "entry label `{}` is not in the project's ysl.ybn (refusing to start)",
                        cfg.entry_label
                    ),
                )
                .at_table("ysl.ybn")
            })?
            .clone();
        let script_id = label.script_id as u32;
        let pc = label.pc;
        {
            let script = tables.load_script(src.as_ref(), script_id)?;
            if pc as usize >= script.group_count() {
                return Err(diag::fatal(
                    code::rt::LABEL,
                    Boundary::Script,
                    format!(
                        "entry label `{}` points to s{script_id} pc={pc}, but the script has only {} groups",
                        cfg.entry_label,
                        script.group_count()
                    ),
                )
                .at_table("ysl.ybn"));
            }
        }

        let sys_count = tables.boot.sysvars.len() as u16;
        let screen = (tables.boot.config.width, tables.boot.config.height);
        let binding = InputBinding::from_sysvars(&tables.boot.sysvars);

        let text_total: i64 = {
            let total: u64 = tables
                .boot
                .scripts
                .entries
                .iter()
                .map(|e| u64::from(e.text_count))
                .filter(|n| *n != u64::from(u32::MAX))
                .sum();
            total.min(i64::MAX as u64) as i64
        };

        let command_hits = vec![0u64; handler_of.len()];
        let handler_len = command_hits.len();

        let mut vm = Vm {
            src,
            aux,
            tables,
            semantics,
            label_cache: rustc_hash::FxHashMap::default(),
            prefetch_indices: std::cell::RefCell::new(FxHashMap::default()),
            local_indices: None,
            scheduler: Scheduler::new(),
            store: {
                let mut store = VariableStore::new();
                store.partial_index = semantics.partial_index;
                store
            },
            exec: rustc_hash::FxHashMap::default(),
            exec_slot: None,
            exec_slot_seq: u64::MAX,
            input: InputState::new(),
            binding,
            graphics_host: None,
            sound_host: None,
            scriptpos_wire: crate::scriptpos::WIRE_GOSUB_U8,
            save_host: None,
            registry_host: None,
            events: Vec::new(),
            diags: MemorySink::new(),
            pending_effects: Vec::new(),
            script_errors: Vec::new(),
            frame: 0,
            now_ms: cfg.start_ms,
            live_clock: None,
            start_ms: cfg.start_ms,
            local_time: cfg.local_time,
            frame_ms: cfg.frame_ms,
            fps: cfg.fps,
            skip: false,
            sys_count,
            text_total,
            screen,
            debug_mode: cfg.debug_mode,
            argv: cfg.argv,
            screen_color: cfg.screen_color,
            paths: cfg.paths,
            save_root: cfg.save_root,
            system_root: cfg.system_root,
            media_readonly: cfg.media_readonly,
            os_sound: cfg.os_sound,
            dx_mode: cfg.dx_mode,
            math3d_position_scale: cfg.math3d_position_scale,
            window_init_pos: cfg.window_init_pos,
            save_path_type: cfg.save_path_type,
            disk_free_bytes: cfg.disk_free_bytes,
            rng: crate::rng::Mt19937::new(cfg.rng_seed),
            record_events: cfg.record_events,
            handler_of,
            param_names_by_opcode: vec![None; param_plans.len()],
            param_plans,
            compiled: Vec::new(),
            eval_scratch: Vec::new(),
            str_scratch: Vec::new(),
            call_ret_scratch: Vec::new(),
            domain_args_scratch: Vec::new(),
            decode_cache: rustc_hash::FxHashMap::default(),
            decode_cache_entries: 0,
            texts: BTreeMap::new(),
            text: crate::text::TextState::with_codec(cfg.display.default),
            text_layer_probe: None,
            script_codec: cfg.codecs.script,
            sjis_lead_remap: None,
            name_codec: cfg.codecs.name,
            display: cfg.display,
            translation: cfg.translation,
            menu_code: 0,
            window_exec_max: 0,
            window_exec_min: 0,
            window_exec_close: 0,
            window_exec_caption: 0,
            executed: 0,
            command_hits,
            hit_mark: vec![0u64; handler_len],
            prof_commands: false,
            prof_ns: vec![0u64; handler_len],
            prof_calls: 0,
            prof_sample: 32,
            prof_hits: vec![0u64; handler_len],
            globals_restore: Vec::new(),
            last_global_restore: vec![None; GLOBAL_RESTORE_KEYS],
            varact_calls: 0,
            varact_init_calls: 0,
            varact_type_calls: 0,
            restore_skips: 0,
            restore_rows: 0,
            prof_varact_sites: BTreeMap::new(),
            prof_sites: rustc_hash::FxHashMap::default(),
            varact_ops: [0; 8],
            varact_bytes: 0,
            script_slot_hits: 0,
            script_error_reported: false,
            dialogs: Vec::new(),
            next_dialog_id: 1,
            clipboard: Vec::new(),
            other: None,
            drop_files: Vec::new(),
            last_text_lines: 0,
            command_enable: vec![1u8; 128],
            unimplemented_cmds: BTreeMap::new(),
            unimplemented_reported: std::collections::BTreeSet::new(),
            aligned_stub_reported: std::collections::BTreeSet::new(),
            taskinfo_type_reported: std::collections::BTreeSet::new(),
            window_payload_reported: std::collections::BTreeSet::new(),
            event_capacity: DEFAULT_EVENT_CAPACITY,
            events_dropped: 0,
            cur_script: script_id,
            cur_pc: pc,
            cur_task: MAIN_TASK_ID.to_string(),
            cur_task_seq: u64::MAX,
            task_view: TaskSnapshot::default(),
            asset_size_cache: FxHashMap::default(),
            movie_meta_cache: FxHashMap::default(),
            movie: MovieState::default(),
            movie_host: None,
        };
        vm.apply_global_initial_values();
        let restore = vm.build_globals_restore();
        vm.globals_restore = restore;
        vm.apply_script_locals(script_id);
        vm.detect_legacy_cp932_lexer();

        vm.exec
            .insert(MAIN_TASK_ID.to_string(), Box::new(ExecState::new(script_id, pc)));
        vm.scheduler.spawn(TaskSeed::main(script_id, pc));
        vm.events.push(VmEvent::TaskSpawn {
            frame: 0,
            id: MAIN_TASK_ID.to_string(),
            script: script_id,
            pc,
            enabled: true,
            main: true,
        });

        if vm.tables.boot.ycd.is_none() {
            vm.emit_diag(
                diag::info(
                    code::table::FALLBACK,
                    Boundary::Table,
                    format!(
                        "the project has no system/YSCom/YSCom.ycd (normal for commercial releases): picking the system-variable ABI family {} by the ysv.ybn fingerprint (all prefixes verified item by item, DIV-RT-016; the table comes from the official ycd or is derived from the project's ysv, see the profile docs). Command table/argument names come from ysc.ybn, with no version fallback.",
                        vm.tables.boot.sysvars.describe()
                    ),
                )
                .at_table("YSCom.ycd"),
            );
        }
        Ok(vm)
    }

    fn ysv_init_value(&mut self, r: &VarRecord, ty: ElemType, script_id: u32) -> Value {
        if let Some(raw) = r.str_init_bytes().filter(|_| r.str_init_needs_eval()) {
            return match self.eval_init_expr(raw, script_id) {
                Ok(v) => crate::expr::ParamTy::Str.coerce(v),
                Err(d) => {
                    self.report(d);
                    Value::Str(Vec::new())
                }
            };
        }
        r.init_value().unwrap_or_else(|| ty.default_value())
    }

    fn eval_init_expr(&mut self, raw: &[u8], script_id: u32) -> Result<Value, Diag> {
        let instrs = self.decoded_window(raw)?;
        if let Some(var) = crate::expr::single_value_var(&instrs) {
            let st = ExecState::new(script_id, 0);
            let mut access = VmAccess { vm: self, st: &st };
            return access.read(var, &[]);
        }
        let mut stack = std::mem::take(&mut self.eval_scratch);
        let st = ExecState::new(script_id, 0);
        let mut access = VmAccess { vm: self, st: &st };
        let r = Evaluator::with_codec(&mut access, self.script_codec).eval_value_instrs(&instrs, &mut stack);
        self.eval_scratch = stack;
        r
    }

    fn apply_global_initial_values(&mut self) {
        let sys_count = self.sys_count;
        let records: Vec<_> = self
            .tables
            .boot
            .vars
            .records
            .iter()
            .filter(|r| matches!(r.kind, 1 | 3))
            .cloned()
            .collect();
        for r in records {
            let Some(ty) = r.elem_type() else { continue };
            if r.var_id < sys_count {
                continue;
            }
            let dims: Vec<usize> = r.dims.iter().map(|&d| d as usize).collect();
            let init = self.ysv_init_value(&r, ty, 0);
            self.store
                .declare(VarRef::new(VarSpace::for_elem(ty), r.var_id), ty, &dims, &init);
        }
    }

    fn build_globals_restore(&mut self) -> Vec<GlobalRestore> {
        let sys_count = self.sys_count;
        let records: Vec<_> = self
            .tables
            .boot
            .vars
            .records
            .iter()
            .filter(|r| r.kind == 1 && r.var_id >= sys_count)
            .cloned()
            .collect();
        let mut out = Vec::with_capacity(records.len());
        for r in records {
            let Some(ty) = r.elem_type() else { continue };
            let init = self.ysv_init_value(&r, ty, 0);
            let family = match r.value_type {
                2 => 1,
                3 => 2,
                _ => 0,
            };
            out.push(GlobalRestore {
                var: VarRef::new(VarSpace::for_elem(ty), r.var_id),
                ty,
                dims: r.dims.iter().map(|&d| d as usize).collect(),
                init,
                group: r.group,
                family,
            });
        }
        out
    }

    fn apply_script_locals(&mut self, script_id: u32) {
        // Preserve declaration order and evaluate initializers only on entry.
        let indices = self.local_indices.get_or_insert_with(|| {
            let mut map = FxHashMap::<u16, Vec<usize>>::default();
            for (index, r) in self.tables.boot.vars.records.iter().enumerate() {
                if r.kind == 2 {
                    map.entry(r.script_id).or_default().push(index);
                }
            }
            map
        });
        let Some(indices) = indices.get(&(script_id as u16)).cloned() else {
            return;
        };
        for index in indices {
            let r = &self.tables.boot.vars.records[index];
            let Some(ty) = r.elem_type() else { continue };
            let var = VarRef::new(VarSpace::for_elem(ty), r.var_id);
            let dims: smallvec::SmallVec<[usize; 4]> = r.dims.iter().map(|&d| d as usize).collect();
            let init = if r.str_init_bytes().is_some() {
                self.ysv_init_value(&r.clone(), ty, script_id)
            } else {
                r.init_value().unwrap_or_else(|| ty.default_value())
            };
            self.store.declare_if_absent(var, ty, &dims, &init);
        }
    }

    pub fn tables(&self) -> &TableSet {
        &self.tables
    }

    pub fn semantics(&self) -> crate::semantics::SemanticProfile {
        self.semantics
    }

    pub fn tables_mut(&mut self) -> &mut TableSet {
        self.local_indices = None;
        self.prefetch_indices.get_mut().clear();
        &mut self.tables
    }

    pub fn events(&self) -> &[VmEvent] {
        &self.events
    }

    pub fn take_events(&mut self) -> Vec<VmEvent> {
        std::mem::take(&mut self.events)
    }

    /// Hosts that have already consumed the events can keep the queue allocation.
    pub fn discard_events(&mut self) -> usize {
        let count = self.events.len();
        self.events.clear();
        count
    }

    pub fn drain_events(&mut self, out: &mut Vec<VmEvent>) {
        out.append(&mut self.events);
    }

    pub fn with_event_capacity(mut self, cap: usize) -> Self {
        self.event_capacity = cap.max(1);
        self.events.truncate(self.event_capacity);
        self
    }

    pub fn set_graphics_host(&mut self, host: Box<dyn crate::event::GraphicsHost>) {
        self.graphics_host = Some(host);
    }

    pub fn take_graphics_host(&mut self) -> Option<Box<dyn crate::event::GraphicsHost>> {
        self.graphics_host.take()
    }

    pub fn set_movie_host(&mut self, host: Box<dyn crate::event::MovieHost>) {
        self.movie_host = Some(host);
    }

    pub fn take_movie_host(&mut self) -> Option<Box<dyn crate::event::MovieHost>> {
        self.movie_host.take()
    }

    pub fn movie_host_mut(&mut self) -> Option<&mut (dyn crate::event::MovieHost + 'static)> {
        self.movie_host.as_deref_mut()
    }

    pub fn movie_mode(&self) -> bool {
        self.movie.file.is_some()
    }

    pub fn movie_state(&self) -> &MovieState {
        &self.movie
    }

    pub fn set_sound_host(&mut self, host: Box<dyn crate::event::SoundHost>) {
        self.sound_host = Some(host);
    }

    pub fn set_scriptpos_wire(&mut self, wire: crate::scriptpos::ScriptPosWire) {
        self.scriptpos_wire = wire;
    }

    pub fn scriptpos_wire(&self) -> crate::scriptpos::ScriptPosWire {
        self.scriptpos_wire
    }

    pub fn take_sound_host(&mut self) -> Option<Box<dyn crate::event::SoundHost>> {
        self.sound_host.take()
    }

    pub fn set_save_host(&mut self, host: Box<dyn crate::event::SaveHost>) {
        self.save_host = Some(host);
    }

    pub fn install_other_runtime(&mut self) {
        crate::other::install(self);
        crate::other::apply_initial_script_statics(self);
    }

    pub(crate) fn main_script_id(&self) -> Option<u32> {
        self.exec.get(MAIN_TASK_ID).map(|st| st.script_id)
    }

    pub fn take_save_host(&mut self) -> Option<Box<dyn crate::event::SaveHost>> {
        self.save_host.take()
    }

    pub fn set_registry_host(&mut self, host: Box<dyn crate::event::RegistryHost>) {
        self.registry_host = Some(host);
    }

    pub fn events_dropped(&self) -> u64 {
        self.events_dropped
    }

    pub fn event_jsonl(&self) -> String {
        crate::json::to_jsonl(&self.events)
    }

    pub fn diags(&self) -> &[Diag] {
        self.diags.records()
    }

    pub fn take_diags(&mut self) -> Vec<Diag> {
        self.diags.take()
    }

    pub fn clear_diags(&mut self) {
        self.diags.clear();
    }

    pub fn script_errors(&self) -> &[String] {
        &self.script_errors
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.scheduler
    }

    pub fn store(&self) -> &VariableStore {
        &self.store
    }

    pub fn store_mut(&mut self) -> &mut VariableStore {
        &mut self.store
    }

    pub fn input(&self) -> &InputState {
        &self.input
    }

    pub fn binding(&self) -> &InputBinding {
        &self.binding
    }

    pub fn fps(&self) -> u32 {
        self.fps
    }

    pub fn skip(&self) -> bool {
        self.skip
    }

    pub fn now_ms(&self) -> u32 {
        self.live_clock.map_or(self.now_ms, |clock| clock.now_ms())
    }

    pub fn set_live_clock(&mut self, clock: Option<HostClock>) {
        self.live_clock = clock;
    }

    pub fn tick_now_ms(&self) -> u32 {
        self.now_ms
    }

    pub fn start_ms(&self) -> u32 {
        self.start_ms
    }

    pub fn debug_sysvar(&self, id: u16, indices: &[i64]) -> Result<Value, yu_log::Diag> {
        let st = ExecState::new(0, 0);
        let result = crate::sysvar::read(
            self,
            &st,
            crate::value::VarRef::new(crate::value::VarSpace::At, id),
            indices,
        );

        if let Some(state) = self.other.as_ref() {
            state.read_diags.borrow_mut().clear();
        }
        result
    }

    pub fn local_time(&self) -> Option<HostLocalTime> {
        self.local_time
    }

    pub fn debug_mode(&self) -> bool {
        self.debug_mode
    }

    pub fn argv(&self) -> &[Vec<u8>] {
        &self.argv
    }

    #[must_use]
    pub fn drop_files_len(&self) -> usize {
        self.other
            .as_ref()
            .map_or(self.drop_files.len(), |state| state.drop_files.len())
    }

    #[must_use]
    pub fn drop_file(&self, index: usize) -> Option<&[u8]> {
        match self.other.as_ref() {
            Some(state) => state.drop_files.get(index).map(Vec::as_slice),
            None => self.drop_files.get(index).map(Vec::as_slice),
        }
    }

    #[must_use]
    pub fn last_text_lines(&self) -> usize {
        self.other
            .as_ref()
            .map_or(self.last_text_lines, |state| state.last_text_lines)
    }

    #[must_use]
    pub fn live_tasks(&self) -> usize {
        self.scheduler.live_tasks()
    }

    #[must_use]
    pub fn task_positions(&self) -> Vec<(String, u32, u32)> {
        let mut out: Vec<(String, u32, u32)> = self
            .exec
            .iter()
            .map(|(name, state)| (name.clone(), state.script_id, state.pc))
            .collect();
        out.sort();
        out
    }

    pub(crate) fn current_task(&self) -> &str {
        &self.cur_task
    }

    pub(crate) fn list_asset_dir(&self, prefix: &[u8]) -> Vec<Vec<u8>> {
        let Ok(key) = yu_vfs::LookupKey::new(prefix, yu_vfs::Codec::Cp932) else {
            return Vec::new();
        };
        let entries = match self.src.list(&key) {
            Ok(entries) => entries,
            Err(_) => match self.aux.as_ref().map(|aux| aux.list(&key)) {
                Some(Ok(entries)) => entries,
                _ => return Vec::new(),
            },
        };
        entries
            .into_iter()
            .filter(|e| !matches!(e.kind, yu_vfs::EntryKind::Dir))
            .map(|e| e.name)
            .take(0x2000)
            .collect()
    }

    pub fn screen(&self) -> (u32, u32) {
        self.screen
    }

    pub fn set_screen(&mut self, width: u32, height: u32) {
        self.screen = (width, height);
    }

    pub(crate) fn exec_of(&self, id: &str) -> Option<&ExecState> {
        if let Some((slot_id, st)) = &self.exec_slot {
            if slot_id == id {
                return Some(st);
            }
        }
        self.exec.get(id).map(|st| &**st)
    }

    fn flush_exec_slot(&mut self) {
        if let Some((id, st)) = self.exec_slot.take() {
            self.exec.insert(id, st);
        }
        self.exec_slot_seq = u64::MAX;
    }

    pub fn input_state_mut(&mut self) -> &mut InputState {
        &mut self.input
    }

    pub fn screen_color(&self) -> u32 {
        self.screen_color
    }

    pub fn host_paths(&self) -> &HostPaths {
        &self.paths
    }

    pub fn media_readonly(&self) -> bool {
        self.media_readonly
    }

    pub fn os_sound(&self) -> bool {
        self.os_sound
    }

    pub fn dx_mode(&self) -> u32 {
        self.dx_mode
    }

    pub fn window_init_pos(&self) -> i64 {
        self.window_init_pos
    }

    pub fn save_path_type(&self) -> i64 {
        self.save_path_type
    }

    pub fn disk_free_bytes(&self) -> Option<u64> {
        self.disk_free_bytes
    }

    pub fn text_total(&self) -> i64 {
        self.text_total
    }

    pub fn engine_version(&self) -> u32 {
        self.semantics.ysc_version
    }

    pub fn sysvars(&self) -> &crate::sysvar_abi::SysVarTable {
        &self.tables.boot.sysvars
    }

    pub fn table_provenance(&self) -> Vec<String> {
        let mut out = vec![
            format!(
                "ysc: v{} ({} 命令)",
                self.tables.boot.yscm.version,
                self.tables.boot.yscm.len()
            ),
            format!(
                "ysl: v{} ({} 标签)",
                self.tables.boot.labels.version,
                self.tables.boot.labels.len()
            ),
            format!(
                "ysv: v{} ({} 记录)",
                self.tables.boot.vars.version,
                self.tables.boot.vars.records.len()
            ),
            format!(
                "yst_list: v{} ({} 条)",
                self.tables.boot.scripts.version,
                self.tables.boot.scripts.len()
            ),
            format!(
                "yscfg: v{} ({}x{})",
                self.tables.boot.config.version, self.tables.boot.config.width, self.tables.boot.config.height
            ),
            format!(
                "sysvars: {} 项 <- {}",
                self.tables.boot.sysvars.len(),
                self.tables.boot.sysvars.source.describe()
            ),
        ];
        if let Some(ycd) = &self.tables.boot.ycd {
            out.push(format!("ycd: v{} ({} 命令)", ycd.version, ycd.commands.len()));
        } else {
            out.push("ycd: 不存在(商业发行版;系统变量改用引擎 ABI 表 + ysv 校验)".to_string());
        }
        out
    }

    pub fn texts(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.texts
    }

    pub fn current_text(&self) -> Vec<u8> {
        self.text.bytes.clone()
    }

    pub fn text_flags(&self) -> Vec<u8> {
        self.text.flags.clone()
    }

    pub fn text_bytes(&self) -> &[u8] {
        &self.text.bytes
    }

    pub fn text_flags_ref(&self) -> &[u8] {
        &self.text.flags
    }

    pub fn text_output_mode(&self) -> u8 {
        self.text.output_mode
    }

    pub(crate) fn text_window_none(&self) -> bool {
        self.text.window().is_none()
    }

    pub(crate) fn text_line_complete_now(&self) -> bool {
        self.text.line_complete()
    }

    pub fn text_state(&self) -> crate::text::TextSnapshot {
        crate::text::TextSnapshot::from(&self.text)
    }

    pub fn text_frame(&self, since: usize) -> crate::text::TextFrame {
        self.text.text_frame(since)
    }

    pub fn update_text_frame(&self, frame: &mut crate::text::TextFrame) {
        self.text.update_text_frame(frame);
    }

    pub fn text_steps_len(&self) -> usize {
        self.text.steps_len()
    }

    pub fn text_page_clear_seq(&self) -> u64 {
        self.text.page_clear_seq
    }

    fn text_advance_buttons(&self) -> (bool, bool) {
        (
            self.input.text_click_requested(&self.text.click_buttons),
            self.input.text_skip_requested(&self.text.skip_buttons),
        )
    }

    pub fn text_layer_id(&self) -> &[u8] {
        &self.text.layer_id
    }

    pub fn set_text_layer_probe(&mut self, probe: Option<Box<dyn FnMut(&[u8]) -> Option<(i64, i64)>>>) {
        self.text_layer_probe = probe;
    }

    pub fn set_translation(&mut self, translation: Option<crate::translation::TranslationTable>) {
        self.translation = translation;

        self.compiled.clear();
    }

    #[must_use]
    pub fn translation_stats(&self) -> Option<crate::translation::TranslationStats> {
        self.translation
            .as_ref()
            .map(crate::translation::TranslationTable::stats)
    }

    #[must_use]
    pub fn translation_counts(&self) -> Option<(usize, usize, usize)> {
        self.translation
            .as_ref()
            .map(|table| (table.word_count(), table.scenario_count(), table.call_count()))
    }

    pub fn set_text_window(&mut self, size: Option<(i64, i64)>) {
        self.text.set_window(size);
    }

    pub fn set_text_click(&mut self, click: bool) {
        self.text.click = click;
    }

    pub(crate) fn append_text_for_script(&mut self, script_id: u32, bytes: &[u8]) -> yu_format::Codec {
        let _ = script_id;
        let codec = self.display.codec();
        self.text.append_text_with_codec(codec, bytes);
        codec
    }

    pub(crate) fn script_text_codec(&self, _script_id: u32) -> yu_format::Codec {
        self.script_codec
    }

    fn detect_legacy_cp932_lexer(&mut self) {
        use crate::semantics::SjisCodeMode;
        if self.semantics.varinfo_sjis != SjisCodeMode::FirstChar || self.script_codec == yu_format::Codec::Cp932 {
            return;
        }
        let entries: Vec<(u32, Vec<u8>)> = self
            .tables
            .boot
            .scripts
            .entries
            .iter()
            .map(|e| (e.index, e.path.clone()))
            .collect();
        let mut hit = None;
        'outer: for pass in 0..2 {
            for (sid, path) in &entries {
                let lower = String::from_utf8_lossy(path).to_ascii_lowercase();
                let wanted = if pass == 0 {
                    lower.contains("lexer")
                } else {
                    lower.contains("scenario")
                };
                if !wanted {
                    continue;
                }
                let Ok(script) = self.tables.load_script(self.src.as_ref(), *sid).map(|s| s.clone()) else {
                    continue;
                };
                let style = script_lead_range_style(&script, &self.tables.boot.yscm);
                if style != LeadRangeStyle::None {
                    hit = Some((style, self.tables.script_path(*sid)));
                    break 'outer;
                }
            }
        }
        let Some((style, path)) = hit else { return };
        if style == LeadRangeStyle::Cp932 {
            self.sjis_lead_remap = Some(0x824F);
            self.emit_diag(diag::info(
                code::rt::SYSVAR_COMPAT,
                Boundary::Script,
                format!(
                    "CN-patch compat: runtime text codec={:?}, but the script lexer {path} stays CP932 \
                     前导范围编译;`VARINFO[SJISCODE]` 按官方汉化 exe 补丁返回 0x824F\
                     (证据:VA 0x455b10 mov eax,0x824F)",
                    self.script_codec
                ),
            ));
        }
    }

    pub(crate) fn name_text_codec(&self) -> yu_format::Codec {
        self.name_codec
    }

    pub(crate) fn set_text(&mut self, bytes: Vec<u8>) {
        self.text.bytes = bytes;
    }

    pub(crate) fn clear_text(&mut self) {
        self.text.clear();
    }

    pub(crate) fn set_text_flags(&mut self, bytes: Vec<u8>) {
        self.text.flags = bytes;
    }

    pub(crate) fn menu_code(&self) -> i64 {
        self.menu_code
    }

    pub fn set_menu_code(&mut self, code: i64) {
        self.menu_code = code;
    }

    pub(crate) fn window_exec(&self, which: &str) -> i64 {
        match which {
            "MAX" => self.window_exec_max,
            "MIN" => self.window_exec_min,
            "CAPTION" => self.window_exec_caption,

            _ => self.window_exec_close,
        }
    }

    pub(crate) fn set_window_exec(&mut self, which: &str, v: i64) {
        let v = i64::from(v as i8);
        match which {
            "MAX" => self.window_exec_max = v,
            "MIN" => self.window_exec_min = v,
            "CAPTION" => self.window_exec_caption = v,
            _ => self.window_exec_close = v,
        }
    }

    pub fn request_window_close(&mut self) {
        self.set_window_exec("CLOSE", 1);
    }

    pub fn request_window_maximize(&mut self) {
        self.set_window_exec("MAX", 1);
    }

    pub fn request_window_minimize(&mut self) {
        self.set_window_exec("MIN", 1);
    }

    pub fn request_window_caption(&mut self) {
        self.set_window_exec("CAPTION", 1);
    }

    pub fn pending_dialogs(&self) -> &[crate::dialog::DialogRequest] {
        &self.dialogs
    }

    pub fn dialog_of_task(&self, task: &str) -> Option<u64> {
        self.dialogs.iter().find(|d| d.task == task).map(|d| d.id)
    }

    pub fn clipboard(&self) -> &[u8] {
        &self.clipboard
    }

    pub fn set_clipboard(&mut self, bytes: Vec<u8>) {
        self.clipboard = bytes;
    }

    pub fn command_enable(&self) -> &[u8] {
        &self.command_enable
    }

    pub fn answer_dialog(&mut self, id: u64, button: u8, text: Option<&[u8]>) -> Result<(), yu_log::Diag> {
        let Some(pos) = self.dialogs.iter().position(|d| d.id == id) else {
            return Err(diag::recoverable(
                code::rt::CMD_SLOT,
                Boundary::Script,
                format!("DIALOG#{id} does not exist or is already answered"),
            ));
        };
        let request = &self.dialogs[pos];
        if !request.accepts_button(button) {
            return Err(diag::recoverable(
                code::rt::CMD_SLOT,
                Boundary::Script,
                format!(
                    "DIALOG#{id} button ordinal {button} out of range (valid 1..={} for {})",
                    request.buttons.as_str(),
                    request.buttons.count()
                ),
            ));
        }
        if request.requires_text() && text.is_none() {
            return Err(diag::recoverable(
                code::rt::CMD_SLOT,
                Boundary::Script,
                format!("DIALOG#{id} 是文本输入框,回答必须带文本(空串用 Some(b\"\"))"),
            ));
        }
        let request = self.dialogs.remove(pos);

        if let Some(target) = &request.let_target {
            let var = self.canonical_var(target.var);
            self.store
                .write(var, &target.indices, &Value::Int(i64::from(button)))
                .map_err(|d| self.locate(d))?;
        }

        if request.input {
            if let (Some(target), Some(bytes)) = (&request.letstr_target, text) {
                let var = self.canonical_var(target.var);
                self.store
                    .write(var, &target.indices, &Value::Str(bytes.to_vec()))
                    .map_err(|d| self.locate(d))?;
            }
        }

        Ok(())
    }

    pub fn input_settings(&self) -> &crate::input::InputSettings {
        self.input.settings()
    }

    pub fn unimplemented_cmds(&self) -> &BTreeMap<String, u64> {
        &self.unimplemented_cmds
    }

    pub fn executed_commands(&self) -> u64 {
        self.executed
    }

    pub fn command_hits(&self) -> &[u64] {
        &self.command_hits
    }

    pub fn script_slot_hits(&self) -> u64 {
        self.script_slot_hits
    }

    pub fn script_error_reported(&self) -> bool {
        self.script_error_reported
    }

    pub(crate) fn note_script_slot(&mut self) {
        self.script_slot_hits = self.script_slot_hits.saturating_add(1);
    }

    pub(crate) fn mark_script_error_reported(&mut self) {
        self.script_error_reported = true;
    }

    pub fn top_commands(&self, limit: usize) -> Vec<(String, u64)> {
        let mut out: Vec<(String, u64)> = self
            .command_hits
            .iter()
            .enumerate()
            .filter(|(_, hits)| **hits > 0)
            .map(|(index, hits)| {
                let name = u8::try_from(index)
                    .ok()
                    .and_then(|index| self.tables.boot.yscm.command(index))
                    .map(|decl| decl.name.clone())
                    .unwrap_or_else(|| format!("#{index}"));
                (name, *hits)
            })
            .collect();
        out.sort_by_key(|x| std::cmp::Reverse(x.1));
        out.truncate(limit);
        out
    }

    pub fn handler_kind(&self, opcode: u8) -> Option<HandlerKind> {
        self.handler_of.get(opcode as usize).copied()
    }

    pub fn take_command_hit_deltas(&mut self) -> Vec<(u8, u64)> {
        let mut out = Vec::new();
        for (index, total) in self.command_hits.iter().copied().enumerate() {
            let Some(mark) = self.hit_mark.get_mut(index) else {
                continue;
            };
            if total != *mark {
                let delta = total.saturating_sub(*mark);
                *mark = total;
                if let Ok(opcode) = u8::try_from(index) {
                    out.push((opcode, delta));
                }
            }
        }
        out
    }

    pub fn command_name(&self, opcode: u8) -> String {
        self.tables
            .boot
            .yscm
            .command(opcode)
            .map(|decl| decl.name.clone())
            .unwrap_or_else(|| format!("#{opcode}"))
    }

    pub fn varact_stats(&self) -> [u64; 6] {
        let other = self
            .varact_calls
            .saturating_sub(self.varact_init_calls)
            .saturating_sub(self.varact_type_calls);
        [
            self.varact_calls,
            self.varact_init_calls,
            self.varact_type_calls,
            other,
            self.restore_skips,
            self.restore_rows,
        ]
    }

    pub fn take_varact_sites(&mut self, limit: usize) -> Vec<((u32, u32), u64)> {
        let mut out: Vec<((u32, u32), u64)> = self.prof_varact_sites.iter().map(|(k, v)| (*k, *v)).collect();
        out.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        out.truncate(limit);
        self.prof_varact_sites.clear();
        out
    }

    pub fn varact_op_stats(&self) -> ([u64; 8], u64) {
        (self.varact_ops, self.varact_bytes)
    }

    pub fn set_command_profile_sample(&mut self, sample: u64) {
        self.prof_sample = sample.max(1);
    }

    pub fn set_command_profile(&mut self, on: bool) {
        self.prof_commands = on;
    }

    pub fn reset_command_profile(&mut self) {
        self.prof_ns.fill(0);
        self.prof_hits.fill(0);
        self.prof_calls = 0;
        self.prof_varact_sites.clear();
        self.prof_sites.clear();
        self.varact_calls = 0;
        self.varact_init_calls = 0;
        self.varact_type_calls = 0;
        self.restore_skips = 0;
        self.restore_rows = 0;
        self.varact_ops = [0; 8];
        self.varact_bytes = 0;
    }

    pub fn take_command_profile(&mut self, limit: usize) -> (Vec<(String, u64, u64)>, u64) {
        let total_ns = self.prof_ns.iter().copied().fold(0u64, u64::saturating_add);
        let mut rows: Vec<(String, u64, u64)> = self
            .prof_ns
            .iter()
            .enumerate()
            .filter(|(_, ns)| **ns > 0)
            .map(|(index, ns)| {
                let name = u8::try_from(index)
                    .ok()
                    .and_then(|index| self.tables.boot.yscm.command(index))
                    .map(|decl| decl.name.clone())
                    .unwrap_or_else(|| format!("#{index}"));
                let hits = self.prof_hits.get(index).copied().unwrap_or(0);
                (name, hits, *ns)
            })
            .collect();
        rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        rows.truncate(limit);
        self.prof_ns.fill(0);
        self.prof_hits.fill(0);
        self.prof_calls = 0;
        (rows, total_ns)
    }

    pub fn tick(&mut self, timeline: &InputTimeline) -> ChainReport {
        let next_frame = self.scheduler.frame().wrapping_add(1);
        self.input.advance(next_frame, timeline);
        self.frame = next_frame;
        let now = self.now_ms;
        if let Some(host) = self.sound_host.as_mut() {
            host.advance(now);
        }
        let mut sched = std::mem::take(&mut self.scheduler);
        let report = sched.tick_frame(self, now);
        self.scheduler = sched;

        let step = 1000u32.checked_div(self.fps).unwrap_or(self.frame_ms);

        self.now_ms = self.now_ms.wrapping_add(step);
        report
    }

    pub fn set_pump_cap(&mut self, cap: Option<usize>) {
        self.scheduler.set_pump_cap(cap);
    }

    pub fn tick_at(&mut self, now_ms: u32, timeline: &InputTimeline) -> ChainReport {
        let next_frame = self.scheduler.frame().wrapping_add(1);
        self.input.advance(next_frame, timeline);
        self.now_ms = now_ms;
        if let Some(host) = self.sound_host.as_mut() {
            host.advance(now_ms);
        }

        if self.scheduler.text_waiting() {
            let (click, skip) = self.text_advance_buttons();
            if let Some(bad) = self.text.advance_reveal(now_ms, click, skip) {
                self.report(diag::recoverable(
                    code::rt::TEXT_FLAG,
                    Boundary::Script,
                    format!(
                        "`_TEXT_FLAG` contains an unknown control byte 0x{bad:02x};\
                         official `FUN_00404914` reports error 0xdbbaa and stops the layout"
                    ),
                ));
            }
        }
        let mut sched = std::mem::take(&mut self.scheduler);
        let report = sched.tick_frame(self, now_ms);
        self.scheduler = sched;
        report
    }

    pub(crate) fn emit_domain(
        &mut self,
        domain: crate::event::Domain,
        name: impl Into<String>,
        args: Vec<crate::event::ArgValue>,
    ) {
        let frame = self.frame();
        let script = Some(self.cur_script);
        let pc = Some(self.cur_pc);
        self.emit(VmEvent::DomainCall {
            frame,
            domain,
            name: name.into(),
            args,
            script,
            pc,
        });
    }

    pub(crate) fn emit_domain_borrowed(
        &mut self,
        domain: crate::event::Domain,
        name: &str,
        args: Vec<crate::event::ArgValue>,
    ) {
        if !self.record_events
            && matches!(domain, crate::event::Domain::Graphics | crate::event::Domain::Window)
            && self.graphics_host.is_some()
        {
            let frame = self.frame;
            let script = Some(self.cur_script);
            let pc = Some(self.cur_pc);
            if let Some(host) = self.graphics_host.as_mut() {
                host.apply_domain(domain, name, &args, frame, script, pc);
            }
            return;
        }
        self.emit_domain(domain, name, args);
    }

    pub(crate) fn emit_domain_slice(
        &mut self,
        domain: crate::event::Domain,
        name: &str,
        args: &[crate::event::ArgValue],
    ) {
        let frame = self.frame;
        let script = Some(self.cur_script);
        let pc = Some(self.cur_pc);
        if let Some(host) = self.graphics_host.as_mut() {
            host.apply_domain(domain, name, args, frame, script, pc);
        }
    }

    pub(crate) fn emit_flow(&mut self, ev: VmEvent) {
        if self.record_events {
            self.emit(ev);
        }
    }

    pub(crate) fn emit(&mut self, ev: VmEvent) {
        let graphics_relevant = matches!(
            &ev,
            VmEvent::FrameStart { .. }
                | VmEvent::FrameEnd { .. }
                | VmEvent::Text { .. }
                | VmEvent::DomainCall {
                    domain: crate::event::Domain::Graphics | crate::event::Domain::Window | crate::event::Domain::Movie,
                    ..
                }
        );
        let mut consumed_by_host = false;
        if graphics_relevant {
            if let Some(host) = self.graphics_host.as_mut() {
                host.apply_event(&ev);

                consumed_by_host = true;
            }
        }

        if !self.record_events
            && consumed_by_host
            && matches!(
                &ev,
                VmEvent::DomainCall {
                    domain: crate::event::Domain::Graphics | crate::event::Domain::Window,
                    ..
                }
            )
        {
            return;
        }
        let sound_relevant = matches!(
            &ev,
            VmEvent::FrameStart { .. }
                | VmEvent::FrameEnd { .. }
                | VmEvent::DomainCall {
                    domain: crate::event::Domain::Sound,
                    ..
                }
        );
        if sound_relevant {
            if let Some(host) = self.sound_host.as_mut() {
                host.apply_event(&ev);
            }
        }

        let save_relevant = matches!(
            &ev,
            VmEvent::DomainCall {
                domain: crate::event::Domain::Save | crate::event::Domain::File,
                ..
            }
        );
        if save_relevant {
            if let Some(host) = self.save_host.as_mut() {
                host.apply_event(&ev);
            }
        }
        if self.events.len() >= self.event_capacity {
            let batch = (self.event_capacity / 4).max(1);
            let n = batch.min(self.events.len());
            self.events.drain(..n);
            self.events_dropped += n as u64;
        }
        self.events.push(ev);
    }

    pub(crate) fn emit_diag(&mut self, d: Diag) {
        let _ = self.diags.emit(&d);
    }

    pub(crate) fn report(&mut self, d: Diag) {
        let d = self.locate(d);
        let code = d.code.to_string();
        let detail = d.detail.clone();
        self.emit(VmEvent::Diag {
            frame: self.frame,
            code,
            detail,
        });
        self.emit_diag(d);
    }

    fn current_cmd(&self) -> Option<&Cmd> {
        let table = self.compiled.get(self.cur_script as usize)?.as_ref()?;
        table.cmds.get(self.cur_pc as usize)?.as_deref()
    }

    pub(crate) fn locate(&self, d: Diag) -> Diag {
        if !matches!(d.where_, yu_log::Loc::None) {
            return d;
        }
        let file = self.script_name(self.cur_script);
        let task = (!self.cur_task.is_empty()).then(|| self.cur_task.clone());
        let cmd = self.current_cmd().map(|cmd| cmd.name.clone());
        diag::at_script_task(d, file, task, self.cur_pc, cmd)
    }

    pub(crate) fn report_unimplemented(&mut self, name: &str, detail: &str) {
        match self.unimplemented_cmds.get_mut(name) {
            Some(hit) => *hit += 1,
            None => {
                self.unimplemented_cmds.insert(name.to_string(), 1);
            }
        }
        if !self.unimplemented_reported.contains(name) {
            self.unimplemented_reported.insert(name.to_string());
            self.report(diag::cmd_unimplemented(name, detail.to_string()));
        }
    }

    pub(crate) fn report_unimplemented_variant(&mut self, command: &str, variant: &str, detail: &str) {
        match self.unimplemented_cmds.get_mut(command) {
            Some(hit) => *hit += 1,
            None => {
                self.unimplemented_cmds.insert(command.to_string(), 1);
            }
        }
        let key = format!("{command}/{variant}");
        if self.unimplemented_reported.insert(key) {
            self.report(diag::cmd_unimplemented(command, detail.to_string()));
        }
    }

    pub(crate) fn report_aligned_stub(&mut self, name: &str, detail: &str) {
        if !self.aligned_stub_reported.contains(name) {
            self.aligned_stub_reported.insert(name.to_string());
            self.report(diag::info(
                code::rt::CMD_ALIGNED_STUB,
                Boundary::Script,
                format!("{name}: {detail}"),
            ));
        }
    }

    pub(crate) fn note_unimplemented(&mut self, name: &str) {
        match self.unimplemented_cmds.get_mut(name) {
            Some(hit) => *hit += 1,
            None => {
                self.unimplemented_cmds.insert(name.to_string(), 1);
            }
        }
    }

    fn ensure_script(&mut self, script_id: u32) -> Result<(), Diag> {
        if self.tables.script(script_id).is_some() {
            if let Some(result) = self.other_on_script_loaded(script_id) {
                result?;
            }
            self.ensure_compiled(script_id);
            return Ok(());
        }
        self.tables.load_script(self.src.as_ref(), script_id)?;
        self.apply_script_locals(script_id);
        if let Some(result) = self.other_on_script_loaded(script_id) {
            result?;
        }
        self.ensure_compiled(script_id);
        Ok(())
    }

    fn ensure_compiled(&mut self, script_id: u32) {
        if self.compiled.get(script_id as usize).is_some_and(Option::is_some) {
            return;
        }
        let count = self.tables.script(script_id).expect("loaded script").group_count();
        let compiled = CompiledScript::new(count);
        let index = script_id as usize;
        if self.compiled.len() <= index {
            self.compiled.resize_with(index + 1, || None);
        }
        self.compiled[index] = Some(compiled);
    }

    fn fill_cmd(&mut self, script_id: u32, pc: u32, cmd: &mut Cmd) -> Result<(), Diag> {
        let literal_entries = self
            .translation
            .as_ref()
            .map(|table| table.literal_slice(script_id, pc))
            .unwrap_or_default();
        let mut literal_applied = 0usize;
        let mut literal_missing = 0usize;
        let mut literal_errors: Vec<String> = Vec::new();
        let script = self.tables.script(script_id).expect("just loaded");
        let Some(group) = script.group(pc as usize) else {
            return Err(diag::fatal(
                code::rt::SCRIPT_ERROR,
                Boundary::Script,
                format!(
                    "s{} pc={} out of range (script has {} groups)",
                    script_id,
                    pc,
                    script.group_count()
                ),
            ));
        };

        let name = match self.tables.boot.yscm.command(group.opcode) {
            Some(decl) => {
                let names = self.param_names_by_opcode[usize::from(group.opcode)]
                    .get_or_insert_with(|| decl.params.iter().map(|p| p.name.clone()).collect());
                cmd.param_names = Rc::clone(names);
                decl.name.as_str()
            }
            None => {
                return Err(diag::fatal(
                    code::rt::CMD_UNKNOWN,
                    Boundary::Script,
                    format!(
                        "s{} pc={}: opcode {} is not in the project's ysc.ybn ({} commands)",
                        script_id,
                        pc,
                        group.opcode,
                        self.tables.boot.yscm.len()
                    ),
                ))
            }
        };
        cmd.windows.clear();
        let record_delimited = self.semantics.window_payload == crate::semantics::WindowPayloadMode::RecordDelimited;
        let window_codec = self.script_codec;

        let mut stale_windows: Vec<(u8, u32, u32)> = Vec::new();
        for (window_index, rec) in script.group_windows(pc as usize).iter().enumerate() {
            let strict = script.window_payload(rec).ok_or_else(|| {
                diag::fatal(
                    code::fmt::OUT_OF_BOUNDS,
                    Boundary::Format,
                    format!(
                        "s{} pc={}: window payload {}+{} exceeds the shared pool",
                        script_id, pc, rec.offset, rec.length
                    ),
                )
            })?;
            let mut instrs = crate::expr::decode(strict)
                .ok()
                .map(Rc::<[crate::expr::RawInstr]>::from);
            let mut extended: Option<Vec<u8>> = None;
            if record_delimited {
                let retry = strict.first() == Some(&0x4d)
                    && match &instrs {
                        Some(_) => crate::expr::window_literal_unclosed(strict, window_codec),
                        None => true,
                    };
                if retry {
                    if let Some((window, tail)) = script.window_payload_with_tail(rec) {
                        if let Some((records, new_len)) = crate::expr::decode_self_delimited(window, tail, window_codec)
                        {
                            if new_len > window.len() {
                                let start = rec.offset as usize;
                                if let Some(bytes) = script.pool().get(start..start + new_len) {
                                    extended = Some(bytes.to_vec());
                                    stale_windows.push((rec.kind, rec.length, new_len as u32));
                                }
                            }
                            instrs = Some(Rc::<[crate::expr::RawInstr]>::from(records));
                        }
                    }
                }
            }
            let mut payload: &[u8] = extended.as_deref().unwrap_or(strict);

            let mut rewritten_payload: Option<Vec<u8>> = None;
            if let Some(entries) = literal_entries
                .iter()
                .find(|(window, _)| usize::from(*window) == window_index)
                .map(|(_, entries)| entries)
            {
                let replacements: Vec<yu_format::literal::Replacement<'_>> = entries
                    .iter()
                    .map(|entry| yu_format::literal::Replacement {
                        segment: entry.segment,
                        bytes: &entry.bytes,
                    })
                    .collect();
                match yu_format::literal::rewrite_payload(window_codec, payload, &replacements) {
                    Ok(result) => {
                        literal_applied += result.applied;
                        literal_missing += result.missing;
                        if let Some(bytes) = result.payload {
                            instrs = crate::expr::decode(&bytes)
                                .ok()
                                .map(Rc::<[crate::expr::RawInstr]>::from);
                            rewritten_payload = Some(bytes);
                        }
                    }
                    Err(error) => literal_errors.push(format!(
                        "s{} pc{} window {window_index} translated-constant rewrite failed: {error} (keeping the original text)",
                        script_id, pc
                    )),
                }
            }
            if let Some(bytes) = rewritten_payload.as_deref() {
                payload = bytes;
            }
            let const_value = instrs.as_deref().and_then(crate::expr::const_value_instrs);
            let lvalue_plan = instrs.as_deref().and_then(crate::expr::lvalue_plan);
            let simple = instrs.as_deref().and_then(crate::expr::simple_expr);

            let eval_fails = match &instrs {
                None => !payload.is_empty(),
                Some(instrs) => !instrs.iter().all(crate::expr::instr_supported),
            };
            let label_const = instrs
                .as_deref()
                .is_some_and(|list| list.iter().all(|i| !matches!(i.op, 0x48 | 0x56 | 0x76)));
            let label = match (&const_value, label_const) {
                (Some(crate::value::Value::Str(name)), true) if !name.is_empty() => self.find_label_target(name),
                _ => None,
            };
            cmd.windows.push(CmdWindow {
                rec: *rec,
                payload: payload.to_vec(),
                instrs,
                const_value,
                lvalue_plan,
                simple,
                eval_fails,
                label_const,
                label,
                int_expr: self.window_int_expr(simple),
            });
        }
        cmd.opcode = group.opcode;
        cmd.name.clear();
        cmd.name.push_str(name);
        cmd.pc = pc;

        cmd.varact_plan = (name == "VARACT").then(|| handlers::build_varact_plan(&cmd.param_names, &cmd.windows));
        if !self.record_events && name == "CGINFO" {
            cmd.constant_query = ConstantQuery::from_windows(&cmd.param_names, &cmd.windows);
        }
        cmd.call_translated = self
            .translation
            .as_ref()
            .is_some_and(|table| table.has_call(script_id, pc));
        if literal_applied > 0 || literal_missing > 0 {
            if let Some(table) = self.translation.as_mut() {
                table.note_literal_rewrite(literal_applied, literal_missing);
            }
        }
        for error in literal_errors {
            self.report(diag::verbose(code::rt::SCRIPT_ERROR, Boundary::Script, error));
        }
        for (kind, declared, actual) in stale_windows {
            let key = (script_id, pc, u16::from(kind));
            if self.window_payload_reported.insert(key) {
                self.report(diag::verbose(
                    code::rt::WINDOW_LENGTH_STALE,
                    Boundary::Format,
                    format!(
                        "s{} pc={}: window argument {kind} has length={declared} smaller than the record's self-delimiting \
                         {actual} 字节;已按界定符补读(v555;汉化/重打包遗留元数据,\
                         见 DIV-RT-068)",
                        script_id, pc
                    ),
                ));
            }
        }
        Ok(())
    }

    pub(crate) fn read_var(&self, st: &ExecState, var: VarRef, indices: &[i64]) -> Result<Value, Diag> {
        if var.id < self.sys_count {
            return crate::sysvar::read(self, st, var, indices);
        }
        self.store.read(var, indices)
    }

    #[inline]
    pub(crate) fn canonical_var(&self, var: VarRef) -> VarRef {
        if !var.space.is_legacy() {
            return var;
        }

        let ty = if self.store.shape(VarRef::new(VarSpace::At, var.id)).is_some() {
            crate::value::ElemType::Int
        } else if self.store.shape(VarRef::new(VarSpace::Dollar, var.id)).is_some() {
            crate::value::ElemType::Str
        } else if var.id < self.sys_count {
            match self.sysvars().get(var.id).map(|d| d.value_type) {
                Some(3) => crate::value::ElemType::Str,
                Some(2) => crate::value::ElemType::Float,
                _ => crate::value::ElemType::Int,
            }
        } else {
            match var.space {
                VarSpace::LegacyStr => crate::value::ElemType::Str,
                _ => crate::value::ElemType::Int,
            }
        };
        VarRef::new(VarSpace::for_elem(ty), var.id)
    }

    #[inline]
    pub(crate) fn script_is_v2(&self, script_id: u32) -> bool {
        self.tables
            .script(script_id)
            .is_some_and(crate::tables::ScriptFile::is_v2)
    }

    pub(crate) fn var_shape_into(
        &self,
        var: VarRef,
        out: &mut smallvec::SmallVec<[usize; 8]>,
    ) -> Option<crate::value::ElemType> {
        if var.id < self.sys_count {
            let d = self.sysvars().get(var.id)?;
            let ty = match d.value_type {
                2 => crate::value::ElemType::Float,
                3 => crate::value::ElemType::Str,
                _ => crate::value::ElemType::Int,
            };
            out.clear();
            out.extend(d.dims.iter().map(|&x| x as usize));
            return Some(ty);
        }
        let target = if var.space.is_legacy() {
            self.canonical_var(var)
        } else {
            var
        };
        let (ty, dims) = self.store.shape(target)?;
        out.clear();
        out.extend_from_slice(dims);
        Some(ty)
    }

    pub(crate) fn var_type(&self, var: VarRef) -> Option<crate::value::ElemType> {
        if var.id < self.sys_count {
            let d = self.sysvars().get(var.id)?;
            return Some(match d.value_type {
                2 => crate::value::ElemType::Float,
                3 => crate::value::ElemType::Str,
                _ => crate::value::ElemType::Int,
            });
        }
        let target = if var.space.is_legacy() {
            self.canonical_var(var)
        } else {
            var
        };
        self.store.shape(target).map(|(ty, _)| ty)
    }

    pub(crate) fn var_shape(&self, var: VarRef) -> Option<(crate::value::ElemType, Vec<usize>)> {
        let mut out: smallvec::SmallVec<[usize; 8]> = smallvec::SmallVec::new();
        let ty = self.var_shape_into(var, &mut out)?;
        Some((ty, out.into_vec()))
    }

    fn decoded_window(&mut self, payload: &[u8]) -> Result<Rc<[crate::expr::RawInstr]>, Diag> {
        let key = window_hash(payload);
        if let Some(bucket) = self.decode_cache.get(&key) {
            if let Some(hit) = bucket.iter().find(|entry| entry.payload == payload) {
                return Ok(Rc::clone(&hit.instrs));
            }
        }
        let decoded: Rc<[crate::expr::RawInstr]> = crate::expr::decode(payload)?.into();
        if self.decode_cache_entries >= DECODE_CACHE_CAP {
            self.decode_cache.clear();
            self.decode_cache_entries = 0;
        }
        self.decode_cache.entry(key).or_default().push(DecodedWindow {
            payload: payload.to_vec(),
            instrs: Rc::clone(&decoded),
        });
        self.decode_cache_entries += 1;
        Ok(decoded)
    }

    pub(crate) fn eval_window(&mut self, st: &ExecState, w: &CmdWindow) -> Result<Value, Diag> {
        if let Some(value) = &w.const_value {
            return Ok(value.clone());
        }
        if let Some(expr) = w.int_expr {
            if let Some(value) = self.eval_int_expr(expr) {
                return Ok(Value::Int(value));
            }
        }
        if let Some(simple) = w.simple {
            let codec = self.script_codec;
            let mut access = VmAccess { vm: self, st };
            return Evaluator::with_codec(&mut access, codec).eval_simple(&simple);
        }
        let instrs = match &w.instrs {
            Some(instrs) => Rc::clone(instrs),
            None => self.decoded_window(&w.payload)?,
        };
        if let Some(var) = crate::expr::single_value_var(&instrs) {
            let mut access = VmAccess { vm: self, st };
            return access.read(var, &[]);
        }
        let mut stack = std::mem::take(&mut self.eval_scratch);
        let mut access = VmAccess { vm: self, st };
        let r = Evaluator::with_codec(&mut access, self.script_codec).eval_value_instrs(&instrs, &mut stack);
        self.eval_scratch = stack;
        r
    }

    pub(crate) fn eval_window_int(&mut self, st: &ExecState, w: &CmdWindow) -> Result<i64, Diag> {
        if let Some(value) = &w.const_value {
            return value.to_int_param();
        }
        if let Some(expr) = w.int_expr {
            if let Some(value) = self.eval_int_expr(expr) {
                return Ok(value);
            }
        }
        if let Some(simple) = w.simple {
            let codec = self.script_codec;
            let mut access = VmAccess { vm: self, st };
            return Evaluator::with_codec(&mut access, codec)
                .eval_simple(&simple)?
                .to_int_param();
        }
        let instrs = match &w.instrs {
            Some(instrs) => Rc::clone(instrs),
            None => self.decoded_window(&w.payload)?,
        };
        if let Some(var) = crate::expr::single_value_var(&instrs) {
            let mut access = VmAccess { vm: self, st };
            return access.read(var, &[])?.to_int_param();
        }
        let mut stack = std::mem::take(&mut self.eval_scratch);
        let mut access = VmAccess { vm: self, st };
        let r = Evaluator::with_codec(&mut access, self.script_codec)
            .with_int_flavor()
            .eval_value_instrs(&instrs, &mut stack)
            .and_then(|v| v.to_int_param());
        self.eval_scratch = stack;
        r
    }

    pub(crate) fn eval_window_ref<'a>(
        &mut self,
        st: &ExecState,
        w: &'a CmdWindow,
    ) -> Result<std::borrow::Cow<'a, Value>, Diag> {
        if let Some(value) = &w.const_value {
            return Ok(std::borrow::Cow::Borrowed(value));
        }
        Ok(std::borrow::Cow::Owned(self.eval_window(st, w)?))
    }

    pub(crate) fn eval_lvalue_window(&mut self, st: &ExecState, w: &CmdWindow) -> Result<LValue, Diag> {
        if let Some(plan) = &w.lvalue_plan {
            let codec = self.script_codec;
            let mut access = VmAccess { vm: self, st };
            return Evaluator::with_codec(&mut access, codec).eval_lvalue_plan(plan);
        }
        let instrs = match &w.instrs {
            Some(instrs) => Rc::clone(instrs),
            None => self.decoded_window(&w.payload)?,
        };
        if let Some(var) = crate::expr::single_var(&instrs) {
            return Ok(crate::expr::LValue {
                var,
                indices: smallvec::SmallVec::new(),
            });
        }
        let mut stack = std::mem::take(&mut self.eval_scratch);
        let mut access = VmAccess { vm: self, st };
        let r = Evaluator::with_codec(&mut access, self.script_codec).eval_lvalue_instrs_with(&instrs, &mut stack);
        self.eval_scratch = stack;
        r
    }

    pub(crate) fn param_plan(&self, opcode: u8, slot: u8) -> (usize, crate::expr::ParamTy) {
        self.param_plans
            .get(usize::from(opcode))
            .and_then(|plan| plan.get(usize::from(slot)))
            .copied()
            .unwrap_or((1, crate::expr::ParamTy::Raw))
    }

    pub(crate) fn param_name(&self, opcode: u8, slot: u8) -> Option<String> {
        self.tables.boot.yscm.param(opcode, slot).map(|p| p.name.clone())
    }

    pub fn script_name(&self, script_id: u32) -> String {
        self.tables.script_path(script_id)
    }

    pub fn debug_jump_task(&mut self, task: &str, script_id: u32, pc: u32) -> Result<bool, VmError> {
        self.ensure_script(script_id)?;
        let count = self.tables.script(script_id).map_or(0, |script| script.group_count());
        if pc as usize >= count {
            return Err(diag::fatal(
                code::rt::LABEL,
                Boundary::Script,
                format!("debug jump target s{script_id} pc={pc} exceeds the script's {count} groups"),
            )
            .into());
        }
        let Some(st) = self.exec.get_mut(task) else {
            return Ok(false);
        };
        let from = (st.script_id, st.pc);
        **st = ExecState::new(script_id, pc);
        self.emit_flow(VmEvent::Jump {
            frame: self.frame(),
            script: from.0,
            pc: from.1,
            to_pc: pc,
            to_script: script_id,
            kind: crate::event::JumpKind::Gosub,
        });
        Ok(true)
    }

    pub fn script_position(&self, script_id: u32, pc: u32) -> Option<u32> {
        self.tables
            .script(script_id)
            .and_then(|script| script.source_position(pc as usize))
    }

    pub fn active_script_ids(&self, out: &mut Vec<u32>) {
        out.clear();
        for node in self.scheduler.nodes() {
            if !node.finished {
                out.push(node.script_id);
            }
        }
        out.sort_unstable();
        out.dedup();
    }

    #[must_use]
    pub fn prefetch_declarations(&self, window: usize) -> Vec<Vec<u8>> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        if window == 0 {
            return out;
        }
        let mut seen_keys = std::collections::BTreeSet::new();
        let mut seen_scripts = std::collections::BTreeSet::new();
        let mut seen_labels = std::collections::BTreeSet::new();
        for node in self.scheduler.nodes() {
            if node.finished {
                continue;
            }

            let mut budget = 4096usize;
            self.scan_prefetch(
                node.script_id,
                window,
                0,
                &mut budget,
                &mut seen_scripts,
                &mut seen_labels,
                &mut seen_keys,
                &mut out,
            );
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn scan_prefetch(
        &self,
        script_id: u32,
        window: usize,
        depth: u32,
        budget: &mut usize,
        seen_scripts: &mut std::collections::BTreeSet<u32>,
        seen_labels: &mut std::collections::BTreeSet<(u16, u32)>,
        seen_keys: &mut std::collections::BTreeSet<Rc<[u8]>>,
        out: &mut Vec<Vec<u8>>,
    ) {
        if depth > 4 || *budget == 0 {
            return;
        }
        let Some(script) = self.tables.script(script_id) else {
            return;
        };
        if !seen_scripts.insert(script_id) {
            return;
        }
        let limit = window.min(script.group_count());
        let mut start = 0;
        while start < limit && *budget > 0 {
            let end = limit.min(start + *budget);
            let index = {
                let mut indices = self.prefetch_indices.borrow_mut();
                let entry = indices.entry(script_id).or_default();
                if entry.scanned == start {
                    self.extend_prefetch_index(script, Rc::make_mut(entry), end);
                }
                Rc::clone(entry)
            };
            let end = end.min(index.scanned);
            index.visit(start..end, budget, |target, remaining| match target {
                PrefetchTarget::Asset(key) => {
                    if seen_keys.insert(Rc::clone(key)) {
                        out.push(key.to_vec());
                    }
                }
                PrefetchTarget::Label(sid, pc) => {
                    if seen_labels.insert((*sid, *pc)) {
                        self.scan_prefetch(
                            u32::from(*sid),
                            window,
                            depth + 1,
                            remaining,
                            seen_scripts,
                            seen_labels,
                            seen_keys,
                            out,
                        );
                    }
                }
            });
            start = end;
        }
    }

    fn extend_prefetch_index(&self, script: &crate::tables::ScriptFile, index: &mut PrefetchIndex, end: usize) {
        for pc in index.scanned..end {
            let Some(group) = script.group(pc) else {
                break;
            };
            let Some(decl) = self.tables.boot.yscm.command(group.opcode) else {
                continue;
            };
            match decl.name.as_str() {
                "CG" => {
                    for rec in script.group_windows(pc) {
                        let Some(param) = decl.params.get(rec.slot as usize) else {
                            continue;
                        };
                        if param.name != "FILE" {
                            continue;
                        }
                        let Some(payload) = script.window_payload(rec) else {
                            continue;
                        };
                        let value = crate::expr::decode(payload)
                            .ok()
                            .and_then(|instrs| crate::expr::const_value_instrs(&instrs));
                        let Some(Value::Str(key)) = value else {
                            continue;
                        };
                        if !key.is_empty() {
                            index.refs.push((pc, PrefetchTarget::Asset(key.into())));
                        }
                    }
                }
                "GOSUB" | "GO" => {
                    if let Some(label) = self.static_label(script, pc) {
                        index.refs.push((pc, PrefetchTarget::Label(label.script_id, label.pc)));
                        // The callee may exhaust the remaining budget. Resume cold
                        // indexing only after that recursive visit returns.
                        index.scanned = pc + 1;
                        return;
                    }
                }
                _ => {}
            }
        }
        index.scanned = end;
    }

    fn static_label(&self, script: &crate::tables::ScriptFile, pc: usize) -> Option<crate::tables::Label> {
        let rec = script.group_windows(pc).first()?;
        let payload = script.window_payload(rec)?;
        let value = crate::expr::decode(payload)
            .ok()
            .and_then(|instrs| crate::expr::const_value_instrs(&instrs))?;
        let Value::Str(name) = value else {
            return None;
        };
        self.find_label(&name)
    }

    pub fn current_position(&self) -> (String, u32, String) {
        (self.script_name(self.cur_script), self.cur_pc, self.cur_task.clone())
    }

    pub fn take_profile_sites(&mut self, limit: usize) -> Vec<(String, u32, u32, u64)> {
        let mut rows: Vec<(String, u32, u32, u64)> = self
            .prof_sites
            .iter()
            .map(|(&(opcode, script, pc), &hits)| {
                let name = self
                    .tables
                    .boot
                    .yscm
                    .command(opcode)
                    .map(|decl| decl.name.clone())
                    .unwrap_or_else(|| format!("#{opcode}"));
                (name, script, pc, hits)
            })
            .collect();
        rows.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| a.0.cmp(&b.0)));
        rows.truncate(limit);
        self.prof_sites.clear();
        rows
    }

    pub fn has_aux_source(&self) -> bool {
        self.aux.is_some()
    }

    pub(crate) fn find_label(&self, name: &[u8]) -> Option<crate::tables::Label> {
        self.tables.boot.labels.get_bytes(name).cloned()
    }

    pub(crate) fn find_label_target(&self, name: &[u8]) -> Option<LabelTarget> {
        let label = self.tables.boot.labels.get_bytes(name)?;
        Some(LabelTarget {
            script_id: u32::from(label.script_id),
            pc: label.pc,
            base_a: label.base_a,
            base_b: label.base_b,
        })
    }

    pub(crate) fn record_command(&mut self, st: &ExecState, cmd: &Cmd, args: Vec<crate::event::ArgValue>) {
        if let Some(hit) = self.command_hits.get_mut(cmd.opcode as usize) {
            *hit += 1;
        }
        if !self.record_events {
            return;
        }
        self.executed += 1;
        self.emit(VmEvent::Command {
            frame: self.frame,
            script: st.script_id,
            pc: cmd.pc,
            name: cmd.name.clone(),
            args,
        });
    }

    pub(crate) fn push_effect(&mut self, e: Effect) {
        self.pending_effects.push(e);
    }

    pub(crate) fn set_fps(&mut self, fps: u32, skip: bool) {
        self.fps = fps;
        self.skip = skip;
    }

    pub(crate) fn frame(&self) -> u64 {
        self.frame
    }
}

struct VmAccess<'a> {
    vm: &'a Vm,
    st: &'a ExecState,
}

impl VarAccess for VmAccess<'_> {
    fn read(&mut self, var: VarRef, indices: &[i64]) -> Result<Value, Diag> {
        let dollar_at = var.space == VarSpace::LegacyStr && self.vm.script_is_v2(self.st.script_id);
        let var = if var.space.is_legacy() {
            self.vm.canonical_var(var)
        } else {
            var
        };
        if matches!(var.space, VarSpace::Other(_)) {
            return Err(diag::unimplemented(
                code::rt::EXPR_UNSUPPORTED,
                Boundary::Script,
                format!(
                    "variable space prefix {:#04x} ({}) not evidenced: the manual defines only `@`/`$` (DIV-RT-017)",
                    var.space.prefix(),
                    var.display()
                ),
            ));
        }

        let value = if var.id < self.vm.sys_count {
            crate::sysvar::read(self.vm, self.st, var, indices)?
        } else {
            self.vm.store.read(var, indices)?
        };
        if dollar_at {
            Ok(Value::Str(value.to_event_repr().into_bytes()))
        } else {
            Ok(value)
        }
    }

    fn read_scalar_int(&mut self, var: VarRef) -> Result<Option<i64>, Diag> {
        if var.space == VarSpace::LegacyStr && self.vm.script_is_v2(self.st.script_id) {
            return Ok(None);
        }
        let var = if var.space.is_legacy() {
            self.vm.canonical_var(var)
        } else {
            var
        };
        if matches!(var.space, VarSpace::Other(_)) {
            return Err(diag::unimplemented(
                code::rt::EXPR_UNSUPPORTED,
                Boundary::Script,
                format!(
                    "variable space prefix {:#04x} ({}) not evidenced: the manual defines only `@`/`$` (DIV-RT-017)",
                    var.space.prefix(),
                    var.display()
                ),
            ));
        }
        if var.id < self.vm.sys_count {
            return Ok(crate::sysvar::read(self.vm, self.st, var, &[])?.as_int());
        }
        Ok(self.vm.store.scalar_int(var))
    }
}

impl TaskExecutor for Vm {
    fn begin_logical_frame(&mut self, frame: u64) {
        self.frame = frame;
        let (x, y) = self.input.cursor();
        if let Some(host) = self.graphics_host.as_mut() {
            host.set_pointer(x, y);
        }
        self.emit(VmEvent::FrameStart { frame });
    }

    fn end_logical_frame(&mut self, frame: u64) {
        self.emit(VmEvent::FrameEnd { frame });
    }

    fn step_command(&mut self, task: &mut TaskNode) -> Result<StepOutcome, String> {
        self.step_burst(task, 1).1
    }

    fn step_burst(&mut self, task: &mut TaskNode, limit: usize) -> (usize, Result<StepOutcome, String>) {
        let cached = self.exec_slot.is_some() && self.exec_slot_seq == task.seq;
        if !cached {
            self.flush_exec_slot();
            let Some((id, st)) = self.exec.remove_entry(&task.id) else {
                return (1, Ok(StepOutcome::Finish));
            };
            self.exec_slot = Some((id, st));
            self.exec_slot_seq = task.seq;
        }

        if self.cur_task_seq != task.seq {
            self.cur_task_seq = task.seq;
            self.cur_task.clear();
            self.cur_task.push_str(&task.id);
        }

        let (id, mut st) = self.exec_slot.take().expect("just filled");
        let fast_mode = !self.record_events && !self.prof_commands && self.other.is_none();
        let mut ran = 0usize;
        let mut last_site;

        let res = loop {
            last_site = (st.script_id, st.pc);
            let step_res = if fast_mode {
                self.step_one_fast(&mut st, task)
            } else {
                self.step_one(&mut st, task)
            };
            match step_res {
                Ok(StepOutcome::Continue) => {
                    ran += 1;
                    if ran >= limit || !self.pending_effects.is_empty() {
                        break Ok(StepOutcome::Continue);
                    }
                }
                Ok(other) => {
                    ran += 1;
                    break Ok(other);
                }
                Err(e) => {
                    self.cur_script = last_site.0;
                    self.cur_pc = last_site.1;
                    let (VmError::Fatal(d) | VmError::Diag(d)) = &e;
                    let code = d.code.to_string();
                    let detail = d.detail.clone();
                    let recoverable = matches!(
                        d.severity,
                        yu_log::Severity::Unimplemented | yu_log::Severity::Recoverable
                    );
                    if matches!(d.severity, yu_log::Severity::Unimplemented) {
                        let name = self.current_cmd().map(|cmd| cmd.name.clone()).unwrap_or_default();
                        self.note_unimplemented(&name);
                    }
                    let positioned = self.locate(d.clone());
                    self.events.push(VmEvent::Diag {
                        frame: self.frame,
                        code,
                        detail,
                    });
                    self.emit_diag(positioned);
                    if recoverable {
                        ran += 1;
                        if ran >= limit || !self.pending_effects.is_empty() {
                            break Ok(StepOutcome::Continue);
                        }
                    } else {
                        ran += 1;
                        break Err(e.to_string());
                    }
                }
            }
        };

        self.cur_script = last_site.0;
        self.cur_pc = last_site.1;
        task.pc = st.pc;
        task.script_id = st.script_id;

        match res {
            Ok(out) => {
                let finishing = matches!(out, StepOutcome::Finish | StepOutcome::ExitProgram { .. });
                if !finishing {
                    self.exec_slot = Some((id, st));
                } else {
                    self.emit(VmEvent::TaskFinish {
                        frame: self.frame,
                        id: id.clone(),
                    });
                }
                (ran, Ok(out))
            }
            Err(msg) => {
                self.events.push(VmEvent::TaskFinish {
                    frame: self.frame,
                    id: id.clone(),
                });
                (ran, Err(msg))
            }
        }
    }

    fn drain_effects(&mut self) -> Vec<Effect> {
        std::mem::take(&mut self.pending_effects)
    }

    fn task_removed(&mut self, id: &str) {
        let cached_hit = matches!(&self.exec_slot, Some((slot_id, _)) if slot_id == id);
        if cached_hit {
            self.exec_slot = None;
            self.exec_slot_seq = u64::MAX;
        }
        if cached_hit || self.exec.remove(id).is_some() {
            self.emit(VmEvent::TaskFinish {
                frame: self.frame,
                id: id.to_string(),
            });
        }
    }

    fn text_advance_requested(&self) -> bool {
        self.input
            .text_advance_requested(&self.text.click_buttons, &self.text.skip_buttons)
    }

    fn text_auto_mode(&self) -> bool {
        self.text.output_mode == 1
    }

    fn consume_text_clear_request(&mut self) {
        self.text.consume_clear_request();
    }

    fn text_reveal_complete(&self) -> bool {
        if let Some(v) = self.other_text_reveal_complete() {
            return v;
        }
        self.text.line_complete()
    }

    fn dialog_pending(&self, task: &str) -> bool {
        self.dialogs.iter().any(|d| d.task == task)
    }

    fn sync_task_view(&mut self, view: Vec<TaskView>) {
        self.task_view.entries = view;
        self.task_view.index.take();
    }

    fn sync_task_nodes(&mut self, nodes: &[TaskNode], pending: &[TaskNode]) {
        self.task_view.refresh(nodes, pending);
    }
}

impl Vm {
    #[inline]
    fn step_one_fast(&mut self, st: &mut ExecState, task: &mut TaskNode) -> Result<StepOutcome, VmError> {
        let script_id = st.script_id;
        let pc = st.pc;
        let Some(entry) = self.op_at_fast(script_id, pc) else {
            return self.step_one(st, task);
        };
        st.pc = pc.wrapping_add(1);
        match self.run_op(st, script_id, pc, entry)? {
            Some(outcome) => {
                if let Some(hit) = self.command_hits.get_mut(usize::from(entry.opcode)) {
                    *hit = hit.saturating_add(1);
                }
                Ok(outcome)
            }
            None => {
                self.cur_script = script_id;
                self.cur_pc = pc;
                self.step_generic(st, task, (script_id, pc))
            }
        }
    }

    fn step_one(&mut self, st: &mut ExecState, task: &mut TaskNode) -> Result<StepOutcome, VmError> {
        let site = (st.script_id, st.pc);
        let entry = self.op_at(site.0, site.1)?;

        self.cur_script = site.0;
        self.cur_pc = site.1;

        st.pc = st.pc.wrapping_add(1);

        let rate = self.prof_sample;
        let sample = self.prof_commands && self.prof_calls % rate == 0;
        let opcode = usize::from(entry.opcode);
        if self.prof_commands {
            self.prof_calls = self.prof_calls.wrapping_add(1);
            if let Some(slot) = self.prof_hits.get_mut(opcode) {
                *slot = slot.saturating_add(1);
            }
            if sample {
                *self.prof_sites.entry((entry.opcode, site.0, site.1)).or_insert(0) += 1;
            }
        }
        let profile_started = sample.then(Instant::now);

        let out = if self.record_events {
            self.step_generic(st, task, site)
        } else {
            match self.run_op(st, site.0, site.1, entry)? {
                Some(outcome) => {
                    if let Some(hit) = self.command_hits.get_mut(opcode) {
                        *hit = hit.saturating_add(1);
                    }
                    Ok(outcome)
                }
                None => self.step_generic(st, task, site),
            }
        };

        self.drain_other_read_diags();
        if let Some(started) = profile_started {
            let ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
            if let Some(slot) = self.prof_ns.get_mut(opcode) {
                *slot = slot.saturating_add(ns.saturating_mul(rate));
            }
        }
        out
    }

    fn step_generic(
        &mut self,
        st: &mut ExecState,
        task: &mut TaskNode,
        site: (u32, u32),
    ) -> Result<StepOutcome, VmError> {
        let owned = self.command(site.0, site.1)?;
        let out = self.dispatch(st, task, &owned);
        self.restore_cmd(site.0, site.1, owned);
        out
    }

    #[inline]
    fn op_at_fast(&self, script_id: u32, pc: u32) -> Option<Op> {
        let table = self.compiled.get(script_id as usize)?.as_ref()?;
        table.ops.get(pc as usize).copied().flatten()
    }

    fn op_at(&mut self, script_id: u32, pc: u32) -> Result<Op, Diag> {
        let index = script_id as usize;
        if self.compiled.get(index).is_none_or(Option::is_none) {
            self.ensure_script(script_id)?;
        }
        let table = self.compiled[index].as_ref().expect("script compiled above");
        match table.ops.get(pc as usize) {
            Some(Some(op)) => Ok(*op),
            Some(None) => Ok(self.compile_block(script_id, pc)),
            None => Err(diag::fatal(
                code::rt::SCRIPT_ERROR,
                Boundary::Script,
                format!(
                    "s{script_id} pc={pc} out of range (script has {} groups)",
                    table.ops.len()
                ),
            )),
        }
    }

    fn command(&mut self, script_id: u32, pc: u32) -> Result<Box<Cmd>, Diag> {
        let index = script_id as usize;
        if self.compiled.get(index).is_none_or(Option::is_none) {
            self.ensure_script(script_id)?;
        }
        let table = self.compiled[index].as_mut().expect("script compiled above");
        if let Some(cmd) = table.cmds.get_mut(pc as usize).and_then(Option::take) {
            return Ok(cmd);
        }
        if let Some(diag) = table.failed.get(&pc) {
            return Err(diag.clone());
        }
        let mut cmd = Box::new(Cmd::default());
        match self.fill_cmd(script_id, pc, &mut cmd) {
            Ok(()) => Ok(cmd),
            Err(diag) => {
                if let Some(table) = self.compiled.get_mut(index).and_then(Option::as_mut) {
                    table.failed.insert(pc, diag.clone());
                }
                Err(diag)
            }
        }
    }

    fn restore_cmd(&mut self, script_id: u32, pc: u32, cmd: Box<Cmd>) {
        if let Some(Some(table)) = self.compiled.get_mut(script_id as usize) {
            if let Some(slot) = table.cmds.get_mut(pc as usize) {
                if slot.is_none() {
                    *slot = Some(cmd);
                }
            }
        }
    }
}

fn param_index_bytes(name: &[u8]) -> usize {
    let mut end = name.len();
    while end > 0 && name[end - 1].is_ascii_digit() {
        end -= 1;
    }
    if end == name.len() {
        return 1;
    }
    let mut n: u128 = 0;
    for &b in &name[end..] {
        n = n * 10 + u128::from(b - b'0');
        if n > usize::MAX as u128 {
            return 1;
        }
    }
    n as usize
}

fn build_param_plans(yscm: &crate::tables::YscmTable) -> Vec<Vec<(usize, crate::expr::ParamTy)>> {
    (0..yscm.len())
        .map(|index| {
            let Ok(opcode) = u8::try_from(index) else {
                return Vec::new();
            };
            let Some(decl) = yscm.command(opcode) else {
                return Vec::new();
            };
            decl.params
                .iter()
                .map(|param| {
                    let name = param.name.as_str();
                    let n = param_index_bytes(name.as_bytes());
                    let ty = if name.starts_with("PFLT") || name.starts_with("RFLT") {
                        crate::expr::ParamTy::Float
                    } else if name.starts_with("PSTR") || name.starts_with("RSTR") {
                        crate::expr::ParamTy::Str
                    } else if name.starts_with("PINT") || name.starts_with("RINT") {
                        crate::expr::ParamTy::Int
                    } else {
                        crate::expr::ParamTy::Raw
                    };
                    (n, ty)
                })
                .collect()
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeadRangeStyle {
    None,
    Cp932,
    Gbk,
}

fn script_lead_range_style(script: &crate::tables::ScriptFile, yscm: &crate::tables::YscmTable) -> LeadRangeStyle {
    let mut nums = Vec::new();
    let mut has_sjis = false;
    for pc in 0..script.group_count() {
        if let Some(group) = script.group(pc) {
            if let Some(cmd) = yscm.command(group.opcode) {
                if cmd.name == "VARINFO" {
                    for w in script.group_windows(pc) {
                        if cmd.params.get(w.kind as usize).is_some_and(|p| p.name == "SJISCODE") {
                            has_sjis = true;
                        }
                    }
                }
            }
        }
        for w in script.group_windows(pc) {
            let Some(payload) = script.window_payload(w) else {
                continue;
            };
            let Ok(instrs) = crate::expr::decode(payload) else {
                continue;
            };
            for ins in &instrs {
                if let Some(n) = int_immediate(ins) {
                    nums.push(n);
                }
            }
        }
    }
    if !has_sjis {
        return LeadRangeStyle::None;
    }
    lead_range_style_from_numbers(nums)
}

fn lead_range_style_from_numbers<I: IntoIterator<Item = i64>>(nums: I) -> LeadRangeStyle {
    let mut n129 = false;
    let mut n159 = false;
    let mut n198 = false;
    let mut n201 = false;
    let mut n224 = false;
    let mut n252 = false;
    for n in nums {
        match n {
            129 => n129 = true,
            159 => n159 = true,
            198 => n198 = true,
            201 => n201 = true,
            224 => n224 = true,
            252 => n252 = true,
            _ => {}
        }
    }
    let cp932 = n129 && n252 && n159 && n224;
    let gbk = n129 && n252 && n198 && n201;
    match (cp932, gbk) {
        (true, false) => LeadRangeStyle::Cp932,
        (false, true) => LeadRangeStyle::Gbk,

        _ => LeadRangeStyle::None,
    }
}

fn int_immediate(ins: &crate::expr::RawInstr) -> Option<i64> {
    match (ins.op, ins.payload.len()) {
        (0x42, 1) => Some(i64::from(ins.payload[0] as i8)),
        (0x57, 2) => Some(i64::from(i16::from_le_bytes([ins.payload[0], ins.payload[1]]))),
        (0x49, 4) => Some(i64::from(i32::from_le_bytes([
            ins.payload[0],
            ins.payload[1],
            ins.payload[2],
            ins.payload[3],
        ]))),
        (0x4c, 8) => Some(i64::from_le_bytes([
            ins.payload[0],
            ins.payload[1],
            ins.payload[2],
            ins.payload[3],
            ins.payload[4],
            ins.payload[5],
            ins.payload[6],
            ins.payload[7],
        ])),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cginfo_keeps_only_constant_inputs_and_dynamic_destination() {
        let names = ["ID".to_string(), "LET".to_string(), "X".to_string()];
        let window = |kind, const_value| CmdWindow {
            rec: WindowRec {
                kind,
                flag: 0,
                slot: u16::from(kind),
                length: 1,
                offset: 0,
            },
            payload: Vec::new(),
            instrs: None,
            const_value,
            lvalue_plan: None,
            simple: None,
            eval_fails: false,
            label_const: false,
            label: None,
            int_expr: None,
        };
        let mut windows = vec![
            window(0, Some(Value::Str(b"sprite".to_vec()))),
            window(1, None),
            window(2, Some(Value::Int(1))),
        ];
        let query = ConstantQuery::from_windows(&names, &windows).unwrap();
        assert_eq!(query.destination, 1);
        assert_eq!(query.args.len(), 2);
        assert_eq!(query.args[0].value, Value::Str(b"sprite".to_vec()));
        assert_eq!(query.args[1].slot, 2);
        windows.push(window(1, None));
        assert!(ConstantQuery::from_windows(&names, &windows).is_none());
        windows.pop();
        windows[0].const_value = None;
        assert!(ConstantQuery::from_windows(&names, &windows).is_none());
    }

    #[test]
    fn task_snapshot_keeps_order_and_drops_stale_names() {
        let mut sched = Scheduler::new();
        for i in 0..20 {
            sched.spawn(TaskSeed {
                id: format!("id{i}"),
                ..TaskSeed::main(0, i)
            });
        }
        let mut view = TaskSnapshot::default();
        let (nodes, pending) = sched.nodes().split_at(15);
        view.refresh(nodes, pending);
        assert!(view.index.get().is_none());
        let id_address = view.live("id17").unwrap().id.as_ptr();
        assert!(view.index.get().is_some());
        sched.node_mut("id17").unwrap().pc = 81;
        view.refresh(sched.nodes(), &[]);
        let current = view.live("id17").unwrap();
        assert_eq!(current.id.as_ptr(), id_address);
        assert_eq!(current.pc, 81);
        sched.node_mut("id17").unwrap().finished = true;
        sched.node_mut("id16").unwrap().id = "new".to_string();
        view.refresh(sched.nodes(), &[]);
        assert!(view.live("id17").is_none());
        assert!(view.live("id16").is_none());
        assert_eq!(view.live("new").unwrap().pc, 16);
        view.refresh(&sched.nodes()[..1], &[]);
        assert!(view.live("new").is_none());
        assert!(view.live("id0").is_some());
    }

    #[test]
    fn prefetch_index_preserves_window_and_shared_traversal_budget() {
        let index = PrefetchIndex {
            scanned: 10,
            refs: vec![
                (1, PrefetchTarget::Label(2, 4)),
                (4, PrefetchTarget::Asset(Rc::from(&b"a"[..]))),
                (4, PrefetchTarget::Asset(Rc::from(&b"b"[..]))),
                (7, PrefetchTarget::Asset(Rc::from(&b"c"[..]))),
            ],
        };
        let visit = |end, mut budget| {
            let mut out = Vec::new();
            index.visit(0..end, &mut budget, |target, left| match target {
                PrefetchTarget::Label(..) => *left = left.saturating_sub(2),
                PrefetchTarget::Asset(key) => out.extend_from_slice(key),
            });
            (out, budget)
        };
        assert_eq!(visit(4, 10), (vec![], 4));
        assert_eq!(visit(10, 6), (vec![], 0));
        assert_eq!(visit(10, 7), (b"ab".to_vec(), 0));
        assert_eq!(visit(10, 20), (b"abc".to_vec(), 8));
        let mut remaining = 7;
        let mut tail = Vec::new();
        index.visit(2..10, &mut remaining, |target, _| {
            if let PrefetchTarget::Asset(key) = target {
                tail.extend_from_slice(key);
            }
        });
        assert_eq!(tail, b"abc");
        assert_eq!(remaining, 0);
    }

    #[test]
    fn exec_state_starts_with_one_frame() {
        let st = ExecState::new(3, 7);
        assert_eq!(st.frames.len(), 1);
        assert_eq!(st.pc, 7);
        assert_eq!(st.script_id, 3);
    }

    #[test]
    fn host_clock_advances_with_wall_time() {
        let anchor = std::time::Instant::now() - std::time::Duration::from_millis(50);
        let clock = HostClock::new(anchor, 1_000);
        let now = clock.now_ms();
        assert!(
            (1_050..1_500).contains(&now),
            "the anchor should add 50ms of wall clock to base_ms; got {now}"
        );
    }

    #[test]
    fn lead_range_style_distinguishes_cp932_and_gbk_lexers() {
        assert_eq!(
            lead_range_style_from_numbers([129, 159, 224, 252, 7, 256]),
            LeadRangeStyle::Cp932
        );
        assert_eq!(
            lead_range_style_from_numbers([129, 198, 201, 252, 7, 256]),
            LeadRangeStyle::Gbk
        );
        assert_eq!(
            lead_range_style_from_numbers([129, 159, 198, 201, 224, 252]),
            LeadRangeStyle::None,
            "both ranges at once = the lexer form is ambiguous; patch compat stays off"
        );
        assert_eq!(lead_range_style_from_numbers([129, 252, 159]), LeadRangeStyle::None);
    }

    #[test]
    fn int_immediate_decodes_all_integer_widths() {
        let ins = |op, payload: Vec<u8>| crate::expr::RawInstr { offset: 0, op, payload };
        assert_eq!(int_immediate(&ins(0x42, vec![0x7f])), Some(127));
        assert_eq!(int_immediate(&ins(0x42, vec![0xff])), Some(-1));
        assert_eq!(int_immediate(&ins(0x57, vec![0x81, 0x00])), Some(129));
        assert_eq!(int_immediate(&ins(0x57, vec![0xc6, 0x00])), Some(198));
        assert_eq!(int_immediate(&ins(0x49, vec![0xfc, 0x00, 0x00, 0x00])), Some(252));
        assert_eq!(int_immediate(&ins(0x4d, vec![0x22])), None);
    }
}
