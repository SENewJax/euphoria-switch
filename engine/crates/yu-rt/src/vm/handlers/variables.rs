use super::helpers::*;
use super::*;

impl Vm {
    pub(super) fn op_let(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        if (cmd.windows[0].rec.slot >> 8) == 0 {
            if let Some(plan) = &cmd.windows[0].lvalue_plan {
                let space = plan.var.space;
                if matches!(space, crate::value::VarSpace::At | crate::value::VarSpace::Dollar)
                    && plan.var.id >= self.sys_count
                {
                    if let Some(value) = &cmd.windows[1].const_value {
                        if let Some(indices) = self.lvalue_indices_fast(plan) {
                            self.store.write_owned(plan.var, &indices, value.clone())?;
                            return Ok(StepOutcome::Continue);
                        }
                    }
                }
            }
        }
        if cmd.windows.len() != 2 {
            return Err(diag::fatal(
                code::rt::CMD_WINDOWS,
                Boundary::Script,
                format!("LET window count {} != 2", cmd.windows.len()),
            )
            .into());
        }
        let mut lval = self.eval_lvalue_window(st, &cmd.windows[0])?;

        lval.var = self.canonical_var(lval.var);
        if matches!(lval.var.space, VarSpace::Other(_)) {
            return Err(diag::unimplemented(
                code::rt::EXPR_UNSUPPORTED,
                Boundary::Script,
                format!(
                    "write to the unevidenced variable space {:#04x} ({}); this write is ignored (DIV-RT-017)",
                    lval.var.space.prefix(),
                    lval.var.display()
                ),
            )
            .into());
        }

        if lval.var.id < self.sys_count {
            if let Some(code) = self.binding().key_code_of_id(lval.var.id) {
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let v = rhs.as_int().unwrap_or(0);
                self.input_state_mut().set_counter_code(i64::from(code), v);
                return Ok(StepOutcome::Continue);
            }

            let button_family = {
                let name = self.sysvars().get(lval.var.id).map(|d| d.name.as_str()).unwrap_or("");
                button_family_rest(name).is_some()
            };
            if button_family {
                let button_name = self
                    .sysvars()
                    .get(lval.var.id)
                    .map(|d| d.name.trim_start_matches('_').to_string())
                    .unwrap_or_default();
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let v = rhs.to_int_lossy();
                self.input_state_mut().set_counter(&button_name, v);
                return Ok(StepOutcome::Continue);
            }

            let name: String = self
                .sysvars()
                .get(lval.var.id)
                .map(|d| d.name.clone())
                .unwrap_or_default();

            if name == "_INP" {
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let v = rhs.as_int().unwrap_or(0);

                let code = lval.indices.first().copied().unwrap_or(0);

                self.input_state_mut().set_counter_code(code, v);
                return Ok(StepOutcome::Continue);
            }

            if name == "_KEYLAST" || name == "_MOUSELAST" {
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let v = rhs.as_int().unwrap_or(0);

                self.input_state_mut().set_last(name == "_KEYLAST", v);
                return Ok(StepOutcome::Continue);
            }

            if name == "_MENUCODE" {
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let v = rhs.as_int().unwrap_or(0);
                self.set_menu_code(v);
                return Ok(StepOutcome::Continue);
            }
            if name == "_WINDOW_EXEC_MAX"
                || name == "_WINDOW_EXEC_MIN"
                || name == "_WINDOW_EXEC_CLOSE"
                || name == "_WINDOW_EXEC_CAPTION"
            {
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let v = rhs.as_int().unwrap_or(0);
                let which = name.rsplit('_').next().unwrap_or("").to_string();
                self.set_window_exec(&which, v);
                return Ok(StepOutcome::Continue);
            }

            if name == "_TEXT" {
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let bytes = into_str_bytes(rhs)?;
                self.set_text(bytes);
                return Ok(StepOutcome::Continue);
            }

            if name == "_TEXT_FLAG" {
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let bytes = into_str_bytes(rhs)?;
                self.set_text_flags(bytes);
                return Ok(StepOutcome::Continue);
            }

            if name.starts_with("_CODE_") {
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let v = rhs.as_int().unwrap_or(0);
                let id = lval.var.id;
                self.input_state_mut().set_code(id, v);
                return Ok(StepOutcome::Continue);
            }

            if name.starts_with("_PADNUM_") || name.starts_with("_PAD_") {
                let is_num = name.starts_with("_PADNUM_");
                let base = name
                    .strip_prefix("_PADNUM_")
                    .or_else(|| name.strip_prefix("_PAD_"))
                    .unwrap_or("");
                let idx: Vec<i64> = lval.indices.iter().copied().collect();
                let code = match (base, idx.as_slice()) {
                    ("UP", [n]) | ("DOWN", [n]) | ("LEFT", [n]) | ("RIGHT", [n]) => {
                        let dir = match base {
                            "UP" => 0,
                            "DOWN" => 1,
                            "LEFT" => 2,
                            _ => 3,
                        };
                        crate::input::pad_dir_code(dir, *n)
                    }
                    ("BUTTON", [n, m]) => crate::input::pad_button_code(*n, *m),
                    _ => {
                        return Err(diag::fatal(
                            code::rt::SYSVAR_WRITE,
                            Boundary::Script,
                            format!("{name}: write index shape mismatch"),
                        )
                        .into())
                    }
                };
                let rhs = self.eval_window(st, &cmd.windows[1])?;
                let v = rhs.as_int().unwrap_or(0);
                self.input_state_mut().set_pad_counter(code, v, is_num);
                return Ok(StepOutcome::Continue);
            }

            if self.other.is_some() {
                if name == "_DROPFILE_NUM" {
                    let rhs = self.eval_window(st, &cmd.windows[1])?;

                    self.note_lossy_int_rhs("_DROPFILE_NUM", &rhs);
                    let v = rhs.to_int_lossy();
                    if let Some(state) = self.other.as_mut() {
                        state.drop_file_num = v as i32;
                    }
                    return Ok(StepOutcome::Continue);
                }

                if name == "_INT" {
                    let (slot, index) = match lval.indices.as_slice() {
                        [slot] => (*slot, 0i64),
                        [slot, index] => (*slot, *index),
                        _ => {
                            self.report(diag::recoverable(
                                code::rt::SYSVAR_WRITE,
                                Boundary::Script,
                                format!(
                                    "_INT writes need 1..2 indices (slot[, element]); got {}",
                                    lval.indices.len()
                                ),
                            ));
                            return Ok(StepOutcome::Continue);
                        }
                    };

                    if !(0..=i64::from(u16::MAX)).contains(&slot) {
                        self.report(diag::recoverable(
                            code::rt::SYSVAR_WRITE,
                            Boundary::Script,
                            format!("_INT target slot {slot} exceeds the variable id width 0..={}", u16::MAX),
                        ));
                        return Ok(StepOutcome::Continue);
                    }
                    let Some(var) = self.store().find_by_id(slot as u16, VarSpace::At) else {
                        self.report(diag::recoverable(
                            code::rt::VAR_UNDECLARED,
                            Boundary::Script,
                            format!("_INT target variable @{slot} is not declared (official 0x1a6c6)"),
                        ));
                        return Ok(StepOutcome::Continue);
                    };
                    let Some(shape) = self.store().slot(var) else {
                        self.report(diag::recoverable(
                            code::rt::VAR_UNDECLARED,
                            Boundary::Script,
                            format!("_INT target variable @{slot} is not declared (official 0x1a6c6)"),
                        ));
                        return Ok(StepOutcome::Continue);
                    };
                    if shape.ty != ElemType::Int {
                        self.report(diag::recoverable(
                            code::rt::VAR_TYPE,
                            Boundary::Script,
                            format!("_INT target @{slot} is not an int (official 0x1a6c6)"),
                        ));
                        return Ok(StepOutcome::Continue);
                    }
                    let scalar = shape.dims.is_empty();

                    let write_index: &[i64] = if scalar {
                        if index != 0 {
                            self.report(diag::recoverable(
                                code::rt::VAR_SHAPE,
                                Boundary::Script,
                                format!("_INT target @{slot} is a scalar; element index {index} out of bounds"),
                            ));
                            return Ok(StepOutcome::Continue);
                        }
                        &[]
                    } else {
                        core::slice::from_ref(&index)
                    };
                    let rhs = self.eval_window(st, &cmd.windows[1])?;
                    self.note_lossy_int_rhs("_INT", &rhs);
                    let rhs = Value::Int(rhs.to_int_lossy());
                    let op = (cmd.windows[0].rec.slot >> 8) as u8;
                    let cur = self.store().read(var, write_index).unwrap_or(Value::Int(0));
                    let value = if op == 0 { rhs } else { compound(op, &cur, &rhs)? };
                    self.store.write(var, write_index, &value)?;
                    return Ok(StepOutcome::Continue);
                }

                if name == "_PINT" {
                    let Some(&n) = lval.indices.first() else {
                        self.report(diag::recoverable(
                            code::rt::SYSVAR_WRITE,
                            Boundary::Script,
                            "_PINT write missing the parameter number (official missing-argument behavior not evidenced; no guessing)",
                        ));
                        return Ok(StepOutcome::Continue);
                    };
                    if !(1..=16).contains(&n) {
                        self.report(diag::recoverable(
                            code::rt::SYSVAR_WRITE,
                            Boundary::Script,
                            format!("_PINT parameter number {n} outside 1..16"),
                        ));
                        return Ok(StepOutcome::Continue);
                    }
                    if lval.indices.len() > 1 {
                        self.report(diag::recoverable(
                            code::rt::SYSVAR_WRITE,
                            Boundary::Script,
                            format!(
                                "_PINT writes accept exactly one parameter number; got {} indices",
                                lval.indices.len()
                            ),
                        ));
                        return Ok(StepOutcome::Continue);
                    }
                    let idx = (n - 1) as usize;
                    let task = self.current_task().to_string();
                    let frame = self
                        .other
                        .as_ref()
                        .and_then(|s| s.gosub_frames.get(&task))
                        .and_then(|f| f.last());
                    let Some(frame) = frame else {
                        self.report(diag::recoverable(
                            code::rt::SYSVAR_WRITE,
                            Boundary::Script,
                            "_PINT write outside a GOSUB frame (official 0x18b1e)",
                        ));
                        return Ok(StepOutcome::Continue);
                    };
                    let cur = frame.args_int[idx].clone().unwrap_or(Value::Int(0));
                    let rhs = self.eval_window(st, &cmd.windows[1])?;
                    self.note_lossy_int_rhs("_PINT", &rhs);
                    let rhs = Value::Int(rhs.to_int_lossy());
                    let op = (cmd.windows[0].rec.slot >> 8) as u8;
                    let value = if op == 0 { rhs } else { compound(op, &cur, &rhs)? };
                    if let Some(state) = self.other.as_mut() {
                        if let Some(frame) = state.gosub_frames.get_mut(&task).and_then(|f| f.last_mut()) {
                            frame.args_int[idx] = Some(value);
                        }
                    }
                    return Ok(StepOutcome::Continue);
                }
            }
        }

        if lval.var.id < self.sys_count {
            let name = self
                .sysvars()
                .get(lval.var.id)
                .map(|d| d.name.clone())
                .unwrap_or_else(|| lval.var.display());
            return Err(diag::unimplemented(
                code::rt::SYSVAR_WRITE,
                Boundary::Script,
                format!(
                    "write to system variable {name} (manually assignable, but the write semantics are not evidenced); this write is ignored (DIV-RT-007)"
                ),
            )
            .into());
        }
        let rhs = self.eval_window(st, &cmd.windows[1])?;
        let code = (cmd.windows[0].rec.slot >> 8) as u8;
        if code == 0 {
            self.store.write_owned(lval.var, &lval.indices, rhs)?;
        } else {
            let cur = self.read_lvalue(&lval)?;
            let value = compound(code, &cur, &rhs)?;
            self.store.write(lval.var, &lval.indices, &value)?;
        }
        Ok(StepOutcome::Continue)
    }

    fn lvalue_indices_fast(&self, plan: &crate::expr::LValuePlan) -> Option<smallvec::SmallVec<[i64; 4]>> {
        let mut indices: smallvec::SmallVec<[i64; 4]> = smallvec::SmallVec::new();
        for expr in &plan.indices {
            let value = match *expr {
                crate::expr::IndexExpr::Const(v) => v,
                crate::expr::IndexExpr::Var(var) => {
                    if var.space != crate::value::VarSpace::At || var.id < self.sys_count {
                        return None;
                    }
                    self.store.scalar_int(var)?
                }
                crate::expr::IndexExpr::VarOpConst { var, op, value } => {
                    if var.space != crate::value::VarSpace::At || var.id < self.sys_count {
                        return None;
                    }
                    let lhs = self.store.scalar_int(var)?;
                    match op {
                        0x2b => lhs.wrapping_add(value),
                        0x2d => lhs.wrapping_sub(value),
                        0x2a => lhs.wrapping_mul(value),
                        0x41 => lhs & value,
                        0x4f => lhs | value,
                        0x5e => lhs ^ value,
                        _ => return None,
                    }
                }
            };
            indices.push(value);
        }
        Some(indices)
    }

    pub(super) fn op_declare(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        if cmd.windows.is_empty() {
            return Err(windows_error(cmd, "the declare command is missing its variable window").into());
        }
        let ty = match cmd.name.as_str() {
            "INT" | "S_INT" => ElemType::Int,
            "FLT" | "S_FLT" => ElemType::Float,
            "STR" | "S_STR" => ElemType::Str,
            _ => unreachable!(),
        };

        if let Some(plan) = &cmd.windows[0].lvalue_plan {
            let init = match cmd.windows.get(1) {
                None => Some(ty.default_value()),
                Some(w) if w.payload.is_empty() => Some(ty.default_value()),
                Some(w) => w.const_value.clone(),
            };
            if plan.indices.is_empty() {
                if let Some(init) = init {
                    self.store.reset_declared(plan.var, ty, &[], &init);
                    return Ok(StepOutcome::Continue);
                }
            }
        }
        let target = self.decl_target(st, &cmd.windows[0])?;
        let dims: smallvec::SmallVec<[usize; 8]> = target.iter().map(|&d| d.max(0) as usize).collect();
        let init = match cmd.windows.get(1) {
            Some(w) if !w.payload.is_empty() => {
                let string_array_ref = ty == ElemType::Int
                    && self.semantics().ref_int_param == crate::semantics::RefIntParamMode::SlotId
                    && w.lvalue_plan.is_some();
                if string_array_ref {
                    let lv = self.eval_lvalue_window(st, w)?;
                    let slot_ty = self.store.slot(lv.var).map(|s| s.ty);
                    let is_str_array = slot_ty.is_some_and(|t| matches!(t, ElemType::Str));
                    if !lv.indices.is_empty() && is_str_array {
                        self.report(diag::verbose(
                            code::rt::PARAM_SLOT_TRACE,
                            Boundary::Script,
                            format!(
                                "INT declare reference -> slot: {} index{:?} -> id {}",
                                lv.var.display(),
                                lv.indices,
                                lv.var.id
                            ),
                        ));
                        Value::Int(i64::from(lv.var.id))
                    } else {
                        self.eval_window(st, w)?
                    }
                } else {
                    self.eval_window(st, w)?
                }
            }
            _ => ty.default_value(),
        };

        let decl_target = target_var(&cmd.windows[0])?;
        self.store.reset_declared(decl_target, ty, &dims, &init);
        Ok(StepOutcome::Continue)
    }

    pub(super) fn decl_target(
        &mut self,
        st: &ExecState,
        w: &CmdWindow,
    ) -> Result<smallvec::SmallVec<[i64; 4]>, VmError> {
        let lv = self.eval_lvalue_window(st, w)?;
        Ok(lv.indices)
    }

    pub(super) fn op_varinfo(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        let varinfo_names: &[String] = &cmd.param_names;
        let mut target: Option<crate::expr::LValue> = None;
        let mut set: Option<crate::expr::LValue> = None;
        let mut op: Option<(u8, i64)> = None;

        let sjis_inert = self.semantics().varinfo_sjis == crate::semantics::SjisCodeMode::Inert;

        let utf8_active = self.script_text_codec(st.script_id) == yu_format::Codec::Utf8;
        let mut inert_stub: Option<&'static str> = None;

        let mut flags: smallvec::SmallVec<[(u8, i64); 8]> = smallvec::SmallVec::new();
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            match w.rec.kind {
                0 => set = Some(self.eval_lvalue_window(st, w)?),
                1 => target = Some(self.eval_lvalue_window(st, w)?),
                slot => {
                    let v = self.eval_window_ref(st, w)?;
                    if let Some(n) = v.as_int() {
                        flags.push((slot, n));

                        let name = varinfo_names.get(usize::from(slot)).map(String::as_str);
                        let is_helper = matches!(name, Some("INT" | "FLT" | "STR" | "NO" | "NO2"))
                            || (name == Some("UTF8CODE") && !utf8_active)
                            || (sjis_inert && name == Some("SJISCODE"));
                        if n != 0 {
                            match name {
                                Some("SJISCODE") if sjis_inert => inert_stub = Some("VARINFO.SJISCODE"),
                                Some("UTF8CODE") if !utf8_active => inert_stub = Some("VARINFO.UTF8CODE"),

                                Some("NO2") => inert_stub = Some("VARINFO.NO2"),
                                _ => {}
                            }
                        }
                        if op.is_none() && n != 0 && !is_helper {
                            op = Some((slot, n));
                        }
                    }
                }
            }
        }
        let (slot, _) = match op {
            Some(op) => op,
            None => {
                if let Some(name) = inert_stub {
                    let detail = if name == "VARINFO.NO2" {
                        "VARINFO: NO2 is STRFIRST's end-index subordinate; when it appears alone\
                         没有查询项,按无操作对齐(v555 REA 0x455200)"
                    } else {
                        "VARINFO: the official 0.495 handler does not read that slot (0x456050..0x456ae4 for \
                         0x68416f/0x684170 零引用),按无操作对齐(no-manual;REA)"
                    };
                    self.report_aligned_stub(name, detail);
                    return Ok(StepOutcome::Continue);
                }
                return Err(diag::fatal(
                    code::rt::CMD_SLOT,
                    Boundary::Script,
                    "VARINFO has no query item (manual: give at least TYPE/LENGTH/DIMNUM/DIMSIZE*)",
                )
                .into());
            }
        };
        let set = set.ok_or_else(|| {
            diag::fatal(
                code::rt::CMD_SLOT,
                Boundary::Script,
                "VARINFO missing SET (the queried variable)",
            )
        })?;
        let set_var = set.var;
        let mut shape_dims: smallvec::SmallVec<[usize; 8]> = smallvec::SmallVec::new();
        let shape_ty = match self.var_shape_into(set_var, &mut shape_dims) {
            Some(ty) => ty,
            None => {
                return Err(diag::unimplemented(
                    code::rt::VAR_UNDECLARED,
                    Boundary::Script,
                    format!("VARINFO queries the undeclared variable {}", set_var.display()),
                )
                .into())
            }
        };
        let shape = (shape_ty, shape_dims.as_slice());

        let query = varinfo_names.get(usize::from(slot)).map(String::as_str);
        let mut result_val = match query {
            Some("TYPE") => Value::Int(match shape.0 {
                ElemType::Int => 1,
                ElemType::Float => 2,
                ElemType::Str => 3,
            }),
            Some("DIMNUM") => Value::Int(shape.1.len() as i64),

            Some(name) if name.starts_with("DIMSIZE") => {
                let k = match name.strip_prefix("DIMSIZE") {
                    None | Some("") => 1,
                    Some(digits) => digits.parse::<usize>().map_err(|_| {
                        diag::fatal(
                            code::rt::CMD_SLOT,
                            Boundary::Script,
                            format!("VARINFO: the dimension ordinal of argument `{name}` is unparseable"),
                        )
                    })?,
                };
                match shape.1.get(k - 1) {
                    Some(&d) => Value::Int(d as i64),
                    None => {
                        return Err(diag::fatal(
                            code::rt::VAR_SHAPE,
                            Boundary::Script,
                            format!("VARINFO {name} exceeds the dimension count {}", shape.1.len()),
                        )
                        .into())
                    }
                }
            }
            Some("LENGTH") => {
                let idx: smallvec::SmallVec<[i64; 4]> = if set.indices.is_empty() {
                    smallvec::smallvec![0; shape.1.len()]
                } else {
                    set.indices.clone()
                };
                let v = self.read_var(st, set_var, &idx)?;
                match v {
                    Value::Str(bytes) => {
                        Value::Int(str_char_count_with(self.script_text_codec(st.script_id), &bytes) as i64)
                    }
                    other => {
                        return Err(diag::fatal(
                            code::rt::VAR_TYPE,
                            Boundary::Script,
                            format!("VARINFO LENGTH needs a string variable; got {}", other.type_name()),
                        )
                        .into())
                    }
                }
            }

            Some("STRTYPE") => {
                let idx: smallvec::SmallVec<[i64; 4]> = if set.indices.is_empty() {
                    smallvec::smallvec![0; shape.1.len()]
                } else {
                    set.indices.clone()
                };
                let v = self.read_var(st, set_var, &idx)?;
                match v {
                    Value::Str(bytes) if bytes.is_empty() => return Err(diag::fatal(
                        code::rt::VAR_TYPE,
                        Boundary::Script,
                        "VARINFO STRTYPE: the string is empty (the official handler errors when the first byte is 0 \
                             0x18c4a 并返回 -1;REA 0x45674e)",
                    )
                    .into()),
                    Value::Str(bytes) => Value::Int(if self.script_text_codec(st.script_id).is_lead(bytes[0]) {
                        2
                    } else {
                        1
                    }),
                    other => {
                        return Err(diag::fatal(
                            code::rt::VAR_TYPE,
                            Boundary::Script,
                            format!("VARINFO STRTYPE needs a string variable; got {}", other.type_name()),
                        )
                        .into())
                    }
                }
            }

            Some("UTF8CODE") => {
                let idx: smallvec::SmallVec<[i64; 4]> = if set.indices.is_empty() {
                    smallvec::smallvec![0; shape.1.len()]
                } else {
                    set.indices.clone()
                };
                let v = self.read_var(st, set_var, &idx)?;
                match v {
                    Value::Str(bytes) if bytes.is_empty() => Value::Int(0),
                    Value::Str(bytes) => {
                        let width = yu_format::Codec::Utf8
                            .next_char(&bytes, 0)
                            .map_or(1, |(_, width)| width)
                            .min(bytes.len());
                        let mut code: i64 = 0;
                        for byte in &bytes[..width] {
                            code = (code << 8) | i64::from(*byte);
                        }
                        Value::Int(code)
                    }
                    other => {
                        return Err(diag::fatal(
                            code::rt::VAR_TYPE,
                            Boundary::Script,
                            format!("VARINFO UTF8CODE needs a string variable; got {}", other.type_name()),
                        )
                        .into())
                    }
                }
            }

            Some("SJISCODE") => {
                if self.semantics().varinfo_sjis == crate::semantics::SjisCodeMode::Inert {
                    self.report_aligned_stub(
                        "VARINFO.SJISCODE",
                        "the 0.495 handler does not read the SJISCODE slot (0x456050..0x456ae4 for \
                         0x68416f/0x684170 零引用),按无操作对齐;v555(ysc 555)\
                         才计算首字符码",
                    );
                    return Ok(StepOutcome::Continue);
                }
                let idx: smallvec::SmallVec<[i64; 4]> = if set.indices.is_empty() {
                    smallvec::smallvec![0; shape.1.len()]
                } else {
                    set.indices.clone()
                };
                let v = self.read_var(st, set_var, &idx)?;
                match v {
                    Value::Str(bytes) if bytes.is_empty() => Value::Int(0),
                    Value::Str(bytes) => {
                        let first = bytes[0];
                        let codec = self.script_text_codec(st.script_id);
                        if codec.is_lead(first) {
                            if let Some(fake) = self.sjis_lead_remap {
                                Value::Int(i64::from(fake))
                            } else {
                                let trail = bytes.get(1).copied().unwrap_or(0);
                                Value::Int((i64::from(first) << 8) | i64::from(trail))
                            }
                        } else {
                            Value::Int(i64::from(first))
                        }
                    }
                    other => {
                        return Err(diag::fatal(
                            code::rt::VAR_TYPE,
                            Boundary::Script,
                            format!("VARINFO SJISCODE needs a string variable; got {}", other.type_name()),
                        )
                        .into())
                    }
                }
            }

            Some("SEARCH") => {
                let need = array_needle(&varinfo_names, self, cmd, st, set_var)?;
                let (ty, dims) = shape;
                let (ty, dims) = (ty, dims.to_vec());
                if dims.len() != 1 {
                    return Err(diag::fatal(
                        code::rt::VAR_SHAPE,
                        Boundary::Script,
                        format!(
                            "VARINFO SEARCH supports one-dimensional arrays only; target has {} dimensions",
                            dims.len()
                        ),
                    )
                    .into());
                }

                let no_slot = varinfo_no_slot(&varinfo_names);
                let start = no_slot.and_then(|s| flags_get(&flags, s)).unwrap_or(0).max(0);
                let found = match &need {
                    Some(want) => self
                        .store
                        .search_1d(set_var, start as usize, want, ty)
                        .map(|index| index as i64)
                        .unwrap_or(-1),
                    None => -1,
                };
                Value::Int(found)
            }

            Some("STRFIRST") => {
                let (ty, dims) = shape;
                if ty != ElemType::Str || dims.len() != 1 {
                    return Err(diag::fatal(
                        code::rt::VAR_SHAPE,
                        Boundary::Script,
                        format!(
                            "VARINFO STRFIRST needs a one-dimensional string array; target {} = {}{:?}",
                            set_var.display(),
                            ty.as_str(),
                            dims
                        ),
                    )
                    .into());
                }
                let len = dims[0];
                if len == 0 {
                    Value::Int(0)
                } else {
                    let start = varinfo_slot(&varinfo_names, "NO")
                        .and_then(|s| flags_get(&flags, s))
                        .unwrap_or(0)
                        .max(0) as usize;
                    let end = varinfo_slot(&varinfo_names, "NO2")
                        .and_then(|s| flags_get(&flags, s))
                        .unwrap_or(len as i64 - 1)
                        .max(0) as usize;
                    let end = end.min(len - 1);
                    if start > end || start >= len {
                        Value::Int(0)
                    } else {
                        let mut best = start;
                        let mut best_val = self.read_var(st, set_var, &[best as i64])?;
                        for i in start + 1..=end {
                            let v = self.read_var(st, set_var, &[i as i64])?;
                            let better = match (&v, &best_val) {
                                (Value::Str(a), Value::Str(b)) => str_less_ci(a, b),
                                _ => false,
                            };
                            if better {
                                best = i;
                                best_val = v;
                            }
                        }
                        Value::Int(best as i64)
                    }
                }
            }
            other => {
                return Err(diag::unimplemented(
                    code::rt::CMD_UNIMPLEMENTED,
                    Boundary::Script,
                    format!(
                        "VARINFO argument `{}` (slot {slot}) is not implemented (no manual page / no REA evidence)",
                        other.unwrap_or("<not in the project ysc table>")
                    ),
                )
                .into())
            }
        };

        if let (Value::Int(n), Some(t)) = (&result_val, &target) {
            if matches!(self.var_type(t.var), Some(ElemType::Float)) {
                result_val = Value::Float(*n as f64);
            }
        }
        if let Some(t) = target {
            self.write_target(st, &t, &result_val)?;
        }
        Ok(StepOutcome::Continue)
    }

    pub(crate) fn write_target(
        &mut self,
        _st: &ExecState,
        target: &crate::expr::LValue,
        v: &Value,
    ) -> Result<(), VmError> {
        let var = self.canonical_var(target.var);
        if var.id < self.sys_count {
            return Err(diag::unimplemented(
                code::rt::SYSVAR_WRITE,
                Boundary::Script,
                format!(
                    "write to system variable {} (semantics not evidenced; DIV-RT-007)",
                    var.display()
                ),
            )
            .into());
        }
        self.store.write(var, &target.indices, v)?;
        Ok(())
    }

    pub(crate) fn write_target_owned(
        &mut self,
        _st: &ExecState,
        target: &crate::expr::LValue,
        v: Value,
    ) -> Result<(), VmError> {
        let var = self.canonical_var(target.var);
        if var.id < self.sys_count {
            return Err(diag::unimplemented(
                code::rt::SYSVAR_WRITE,
                Boundary::Script,
                format!(
                    "write to system variable {} (semantics not evidenced; DIV-RT-007)",
                    var.display()
                ),
            )
            .into());
        }
        self.store.write_owned(var, &target.indices, v)?;
        Ok(())
    }

    pub(super) fn op_varact(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        self.varact_calls = self.varact_calls.saturating_add(1);
        if self.prof_commands {
            *self
                .prof_varact_sites
                .entry((self.cur_script, self.cur_pc))
                .or_insert(0) += 1;
        }
        let mut set: Option<crate::expr::LValue> = None;
        let mut letv: Option<crate::expr::LValue> = None;
        let mut flags: smallvec::SmallVec<[(u8, i64); 8]> = smallvec::SmallVec::new();
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            match w.rec.kind {
                0 => set = Some(self.eval_lvalue_window(st, w)?),
                1 => letv = Some(self.eval_lvalue_window(st, w)?),
                slot => {
                    let v = self.eval_window_ref(st, w)?;
                    if let Some(n) = v.as_int() {
                        flags.push((slot, n));
                    }
                }
            }
        }

        let fallback_plan;
        let plan = match &cmd.varact_plan {
            Some(plan) => plan,
            None => {
                fallback_plan = build_varact_plan(&cmd.param_names, &cmd.windows);
                &fallback_plan
            }
        };
        let present = |slot: u8| flags.iter().any(|(s, _)| *s == slot);
        let flag_slot = |slot: Option<u8>| slot.is_some_and(present);
        let num = |slot: Option<u8>| {
            slot.and_then(|slot| flags.iter().find(|(s, _)| *s == slot).map(|(_, v)| *v))
                .unwrap_or(0)
        };

        let set_missing = set.is_none();

        let set_lvalue = set.clone();
        let set = set.unwrap_or(crate::expr::LValue {
            var: VarRef::new(VarSpace::At, 0),
            indices: smallvec::SmallVec::new(),
        });
        let set_var = set.var;

        if let Some(t) = &letv {
            if t.var.id < self.sys_count {
                return Err(diag::unimplemented(
                    code::rt::SYSVAR_WRITE,
                    Boundary::Script,
                    format!(
                        "VARACT target is the system variable {} (write semantics not evidenced; DIV-RT-007)",
                        t.var.display()
                    ),
                )
                .into());
            }
        }
        if flag_slot(plan.type_slot) {
            self.varact_type_calls = self.varact_type_calls.saturating_add(1);

            let target = letv
                .as_ref()
                .or(set_lvalue.as_ref())
                .ok_or_else(|| diag::fatal(code::rt::CMD_SLOT, Boundary::Script, "VARACT missing SET/LET"))?;
            let ty = self.var_shape(target.var).map(|s| s.0).ok_or_else(|| {
                diag::unimplemented(
                    code::rt::VAR_UNDECLARED,
                    Boundary::Script,
                    format!("VARACT target not declared: {}", target.var.display()),
                )
            })?;
            let v = self.read_var(st, set_var, &set.indices)?;
            let converted = match ty {
                ElemType::Int => v.cast_to_int()?,
                ElemType::Float => Value::Float(v.as_f64().unwrap_or(0.0)),
                ElemType::Str => v.cast_to_str()?,
            };
            self.write_target(st, &target, &converted)?;
            return Ok(StepOutcome::Continue);
        }

        let any_g = plan.g_slots.iter().any(|(slot, _)| present(*slot));
        if flag_slot(plan.init_slot) || any_g {
            self.varact_init_calls = self.varact_init_calls.saturating_add(1);
            if !flag_slot(plan.init_slot) {
                return Ok(StepOutcome::Continue);
            }
            let mut masks = [0u8; 3];

            for (slot, mask) in &plan.g_slots {
                if let Some((family, bit)) = mask {
                    if present(*slot) {
                        masks[usize::from(*family)] |= 1 << bit;
                    }
                }
            }
            self.restore_globals(st, &masks)?;
            return Ok(StepOutcome::Continue);
        }
        if set_missing {
            return Err(diag::fatal(
                code::rt::CMD_SLOT,
                Boundary::Script,
                "VARACT missing SET (the source variable)",
            )
            .into());
        }

        if flag_slot(plan.dimsize_slot) {
            let code = plan.dimsize_code;
            let operand = num(plan.dimsize_slot);
            let (ty, dims) = self.var_shape(set_var).ok_or_else(|| {
                diag::unimplemented(
                    code::rt::VAR_UNDECLARED,
                    Boundary::Script,
                    format!("DIMSIZE target not declared: {}", set_var.display()),
                )
            })?;
            if dims.len() != 1 {
                return Err(diag::fatal(
                    code::rt::VAR_SHAPE,
                    Boundary::Script,
                    format!(
                        "DIMSIZE supports one-dimensional arrays only; target has {} dimensions",
                        dims.len()
                    ),
                )
                .into());
            }
            let old = dims[0] as i64;
            let new_len = match code {
                0 => operand,
                1 => old + operand,
                2 => old - operand,
                3 => old * operand,
                4 => {
                    if operand == 0 {
                        return Err(diag::fatal(code::rt::EXPR_DIV_ZERO, Boundary::Script, "DIMSIZE /= 0").into());
                    }
                    old / operand
                }
                other => {
                    return Err(diag::unimplemented(
                        code::rt::CMD_UNIMPLEMENTED,
                        Boundary::Script,
                        format!("DIMSIZE compound code {other} is not implemented"),
                    )
                    .into())
                }
            };
            self.resize_1d(set_var, ty, new_len.max(0) as usize)?;
            return Ok(StepOutcome::Continue);
        }
        if flag_slot(plan.push_slot) || flag_slot(plan.pop_slot) {
            let push = flag_slot(plan.push_slot);
            let pos = num(if push { plan.push_slot } else { plan.pop_slot }).max(0) as usize;
            self.shift_1d(set_var, pos, push)?;
            return Ok(StepOutcome::Continue);
        }

        let target = letv
            .or(set_lvalue)
            .ok_or_else(|| diag::fatal(code::rt::CMD_SLOT, Boundary::Script, "VARACT missing SET/LET"))?;
        // System variables can be computed. Ordinary strings can be borrowed until
        // the output is complete, including when the destination aliases the source.
        let system_value;
        let src = if set_var.id < self.sys_count {
            system_value = self.read_var(st, set_var, &set.indices)?;
            &system_value
        } else {
            self.store.read_ref(set_var, &set.indices)?
        };
        let Value::Str(bytes) = src else {
            return Err(diag::fatal(
                code::rt::VAR_TYPE,
                Boundary::Script,
                "VARACT string ops need a string source variable",
            )
            .into());
        };
        let out;
        let codec = self.script_text_codec(st.script_id);
        self.varact_bytes = self.varact_bytes.saturating_add(bytes.len() as u64);
        if flag_slot(plan.copy_slot) || flag_slot(plan.cut_slot) {
            let pos = num(plan.pos_slot).max(1) as usize;
            let len = num(plan.length_slot).max(0) as usize;
            out = if flag_slot(plan.copy_slot) {
                self.varact_ops[0] = self.varact_ops[0].saturating_add(1);
                copy_chars(bytes, pos, len, codec)
            } else {
                self.varact_ops[1] = self.varact_ops[1].saturating_add(1);
                cut_chars(bytes, pos, len, codec)
            };
        } else if flag_slot(plan.upper_slot) {
            self.varact_ops[2] = self.varact_ops[2].saturating_add(1);
            out = ascii_case(bytes, true, codec);
        } else if flag_slot(plan.upper2_slot) {
            self.varact_ops[3] = self.varact_ops[3].saturating_add(1);
            out = fullwidth_case(bytes, true, codec);
        } else if flag_slot(plan.lower_slot) {
            self.varact_ops[4] = self.varact_ops[4].saturating_add(1);
            out = ascii_case(bytes, false, codec);
        } else if flag_slot(plan.lower2_slot) {
            self.varact_ops[5] = self.varact_ops[5].saturating_add(1);
            out = fullwidth_case(bytes, false, codec);
        } else if flag_slot(plan.hantozen_slot) {
            self.varact_ops[6] = self.varact_ops[6].saturating_add(1);

            out = crate::case_tables::hantozen_with(bytes, codec);
        } else if flag_slot(plan.zentohan_slot) {
            self.varact_ops[7] = self.varact_ops[7].saturating_add(1);

            out = crate::case_tables::zentohan_with(bytes, codec);
        } else {
            return Err(diag::unimplemented(
                code::rt::CMD_UNIMPLEMENTED,
                Boundary::Script,
                "VARACT has no recognized operation item (INIT/G_* have no manual page; DIV-RT-011)",
            )
            .into());
        }
        self.write_target_owned(st, &target, Value::Str(out))?;
        Ok(StepOutcome::Continue)
    }

    fn note_lossy_int_rhs(&mut self, name: &str, rhs: &Value) {
        if matches!(rhs, Value::Str(_)) {
            self.report(diag::recoverable(
                code::rt::SYSVAR_WRITE,
                Boundary::Script,
                format!(
                    "{name}: the string RHS is parsed as decimal and written to the int (official v555 string->int \
                     分支未取证,DIV-RT-077)"
                ),
            ));
        }
    }

    pub(super) fn read_lvalue(&self, lval: &crate::expr::LValue) -> Result<Value, yu_log::Diag> {
        self.store.read(lval.var, &lval.indices)
    }

    pub(super) fn restore_globals(&mut self, st: &ExecState, masks: &[u8; 3]) -> Result<(), VmError> {
        let _ = st;

        let key = usize::from(masks[0]) | (usize::from(masks[1]) << 4) | (usize::from(masks[2]) << 8);
        let generation = self.store.generation();
        if self
            .last_global_restore
            .get(key)
            .copied()
            .flatten()
            .is_some_and(|last| last == generation)
        {
            self.restore_skips = self.restore_skips.saturating_add(1);
            return Ok(());
        }
        let mut rows = 0u64;

        for g in &self.globals_restore {
            if (1..=4).contains(&g.group) {
                let bit = 1u8 << (g.group - 1);
                if masks[g.family] & bit == 0 {
                    continue;
                }
            }
            rows += 1;

            self.store.reset_declared(g.var, g.ty, &g.dims, &g.init);
        }
        self.restore_rows = self.restore_rows.saturating_add(rows);
        if let Some(slot) = self.last_global_restore.get_mut(key) {
            *slot = Some(self.store.generation());
        }
        Ok(())
    }

    pub(super) fn resize_1d(&mut self, var: VarRef, _ty: ElemType, new_len: usize) -> Result<(), VmError> {
        if new_len == 0 {
            self.store.resize_1d(var, 0)?;
            return Ok(());
        }
        self.store.resize_1d(var, new_len)?;
        Ok(())
    }

    pub(super) fn shift_1d(&mut self, var: VarRef, pos: usize, push: bool) -> Result<(), VmError> {
        self.store.shift_1d(var, pos, push)?;
        Ok(())
    }

    pub(super) fn op_math(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        let mut target: Option<LValue> = None;
        let mut set_raw: Option<Value> = None;
        let mut set: f64 = 0.0;
        let mut set2: f64 = 0.0;
        let mut setstr: Option<Vec<u8>> = None;
        let mut flags: Vec<u8> = Vec::new();
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            match w.rec.kind {
                0 => target = Some(self.eval_lvalue_window(st, w)?),
                1 => {
                    let v = self.eval_window(st, w)?;
                    set = v.as_f64().unwrap_or(0.0);
                    set_raw = Some(v);
                }
                2 => set2 = self.eval_window(st, w)?.as_f64().unwrap_or(0.0),
                3 => {
                    if let Value::Str(b) = self.eval_window(st, w)? {
                        setstr = Some(b);
                    }
                }
                slot => {
                    let v = self.eval_window_ref(st, w)?;
                    if v.as_int().is_some() {
                        flags.push(slot);
                    }
                }
            }
        }
        let target = target.ok_or_else(|| diag::fatal(code::rt::CMD_SLOT, Boundary::Script, "MATH missing LET"))?;

        const MATH_CHAIN: [u8; 18] = [4, 7, 10, 5, 8, 6, 9, 13, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21];
        let Some(slot) = MATH_CHAIN.into_iter().find(|s| flags.contains(s)) else {
            self.store.write(target.var, &target.indices, &Value::Float(set))?;
            return Ok(StepOutcome::Continue);
        };

        let fname = self.param_name(cmd.opcode, slot).unwrap_or_default();

        let r: Value = match fname.as_str() {
            "SIN" => Value::Float(set.sin()),
            "ASIN" => Value::Float(set.asin()),
            "SINH" => Value::Float(set.sinh()),
            "COS" => Value::Float(set.cos()),
            "ACOS" => Value::Float(set.acos()),
            "COSH" => Value::Float(set.cosh()),
            "TAN" => Value::Float(set.tan()),
            "ATAN" => Value::Float(set.atan()),
            "ATAN2" => Value::Float(set.atan2(set2)),
            "TANH" => Value::Float(set.tanh()),
            "SQRT" => Value::Float(set.sqrt()),
            "ABS" => match set_raw {
                Some(Value::Int(i)) => Value::Int(i.abs()),
                _ => Value::Float(set.abs()),
            },
            "EXP" => Value::Float(set.exp()),
            "LOG" => Value::Float(set.ln()),
            "LOG10" => Value::Float(set.log10()),
            "POW" => Value::Float(set.powf(set2)),
            "RND" => {
                let a = set.trunc() as i64;
                let b = set2.trunc() as i64;
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                let span = (hi as i128 - lo as i128 + 1) as u128;
                let r = if span == 0 {
                    0i128
                } else {
                    i128::from(self.rng.next_u32()) % i128::try_from(span).unwrap_or(i128::MAX)
                };
                Value::Int((lo as i128 + r) as i64)
            }
            "HASH" => Value::Int(i64::from(crate::hash::crc32(setstr.as_deref().unwrap_or_default()))),
            other => {
                return Err(diag::fatal(
                    code::rt::CMD_SLOT,
                    Boundary::Script,
                    format!("MATH undeclared argument `{other}`"),
                )
                .into())
            }
        };
        self.store.write(target.var, &target.indices, &r)?;
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_task(
        &mut self,
        st: &mut ExecState,
        task: &crate::task::TaskNode,
        cmd: &Cmd,
    ) -> Result<StepOutcome, VmError> {
        let mut id: Option<String> = None;
        let mut enabled = true;
        let mut active = true;

        let mut enabled_param = false;
        let mut active_param = false;
        let mut priority: i64 = 1;
        let mut label: Option<crate::tables::Label> = None;

        let names = std::rc::Rc::clone(&cmd.param_names);
        let mut tints = [0i64; 16];
        let mut tflts = [0f64; 16];
        let mut tstrs: [Vec<u8>; 16] = std::array::from_fn(|_| Vec::new());

        let mut script_pos: Option<Vec<u8>> = None;

        let mut request_restart = false;
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }

            let pname = names.get(usize::from(w.rec.kind)).map(String::as_str);
            match pname {
                Some("ID") => {
                    if let Value::Str(bytes) = self.eval_window(st, w)? {
                        id = Some(cp932_lossy(&bytes));
                    }
                }
                Some("E") => {
                    enabled = self.eval_window(st, w)?.as_int().unwrap_or(1) != 0;
                    enabled_param = true;
                }





                Some("A") => {
                    active = self.eval_window(st, w)?.as_int().unwrap_or(1) != 0;
                    active_param = true;
                }
                Some("Z") => priority = self.eval_window(st, w)?.as_int().unwrap_or(1),




                Some("SCRIPTPOS") => {
                    if let Value::Str(bytes) = self.eval_window(st, w)? {
                        script_pos = Some(bytes);
                    }
                }



                Some("#" | "") => {
                    if let Value::Str(bytes) = self.eval_window(st, w)? {
                        label = Some(self.find_label(&bytes).ok_or_else(|| {
                            diag::fatal(
                                code::rt::LABEL,
                                Boundary::Script,
                                format!("TASK entry label does not exist: {}", cp932_lossy(&bytes)),
                            )
                        })?);
                    }
                }
                Some(name) if name.starts_with("TINT") => {
                    if let Some(i) = family_index(name, "TINT") {
                        tints[i] = self.eval_window(st, w)?.as_int().unwrap_or(0);
                    }
                }
                Some(name) if name.starts_with("TFLT") => {
                    if let Some(i) = family_index(name, "TFLT") {
                        tflts[i] = self.eval_window(st, w)?.as_f64().unwrap_or(0.0);
                    }
                }
                Some(name) if name.starts_with("TSTR") => {
                    if let Some(i) = family_index(name, "TSTR") {
                        if let Value::Str(bytes) = self.eval_window(st, w)? {
                            tstrs[i] = bytes;
                        }
                    }
                }














                Some("RESTART") => {
                    let on = self.eval_window(st, w)?.as_int().unwrap_or(0) != 0;
                    if on {
                        request_restart = true;
                    }
                }



                Some("TEXTPOS") => {
                    let _ = self.eval_window(st, w)?;
                }
                other => {
                    return Err(diag::unimplemented(
                        code::rt::CMD_UNIMPLEMENTED,
                        Boundary::Script,
                        format!(
                            "TASK argument `{}` (slot {}) is not implemented (DIV-RT-015; the 0.495 handler has no branch for that slot)",
                            other.unwrap_or("<not in the project ysc table>"),
                            w.rec.kind
                        ),
                    )
                    .into())
                }
            }
        }

        let target_id = id.unwrap_or_else(|| task.id.clone());

        let decoded = match script_pos {
            Some(bytes) => Some(self.decode_scriptpos_compat(&bytes)?),
            None => None,
        };
        let mut decoded_pos = decoded.as_ref().map(|(sp, _)| sp.clone());
        let decoded_sid = decoded.as_ref().and_then(|(_, sid)| *sid);
        match label {
            Some(label) => {
                let seed = TaskSeed {
                    id: target_id,
                    script_id: label.script_id as u32,
                    pc: label.pc,
                    enabled,
                    active,
                    priority,
                    main: false,
                };
                let mut fresh = ExecState::new(seed.script_id, seed.pc);
                fresh.task_ints = tints;
                fresh.task_floats = tflts;
                fresh.task_strs = tstrs.clone();
                if seed.id == task.id {
                    fresh.text_line = st.text_line;
                    fresh.next_voice = st.next_voice;
                    if let (Some(sp), Some(sid)) = (decoded_pos.take(), decoded_sid) {
                        Self::apply_scriptpos(&mut fresh, sp, sid);
                    }
                    *st = fresh;
                } else {
                    if let Some(old) = self.exec.get(&seed.id) {
                        fresh.text_line = old.text_line;
                        fresh.next_voice = old.next_voice;
                    }
                    if let (Some(sp), Some(sid)) = (decoded_pos.take(), decoded_sid) {
                        Self::apply_scriptpos(&mut fresh, sp, sid);
                    }
                    self.exec.insert(seed.id.clone(), Box::new(fresh));
                }
                self.emit(VmEvent::TaskSpawn {
                    frame: self.frame(),
                    id: seed.id.clone(),
                    script: seed.script_id,
                    pc: seed.pc,
                    enabled,
                    main: false,
                });
                self.push_effect(Effect::SpawnTask(seed));
                self.push_effect(Effect::RequestExtraFrame);
            }
            None => {
                if let (Some(sp), Some(sid)) = (decoded_pos.take(), decoded_sid) {
                    if target_id == task.id {
                        Self::apply_scriptpos(st, sp, sid);
                    } else if let Some(target_st) = self.exec.get_mut(&target_id) {
                        Self::apply_scriptpos(target_st, sp, sid);
                    } else if self.task_view().iter().any(|n| n.id == target_id && !n.finished) {
                        let mut fresh = ExecState::new(sid, sp.pc);
                        Self::apply_scriptpos(&mut fresh, sp, sid);
                        self.exec.insert(target_id.clone(), Box::new(fresh));
                    } else {
                        return Err(diag::fatal(
                            code::rt::TASK,
                            Boundary::Script,
                            format!("TASK SCRIPTPOS: target task `{target_id}` does not exist"),
                        )
                        .into());
                    }
                }

                if enabled_param {
                    self.push_effect(Effect::SetEnabled(target_id.clone(), enabled));
                }
                if active_param {
                    self.push_effect(Effect::SetActive(target_id, active));
                }
            }
        }
        if request_restart {
            self.push_effect(Effect::RequestExtraFrame);
        }
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_taskend(
        &mut self,
        st: &mut ExecState,
        task: &crate::task::TaskNode,
        cmd: &Cmd,
    ) -> Result<StepOutcome, VmError> {
        let mut id: Option<String> = None;
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            if w.rec.kind == 0 {
                if let Value::Str(bytes) = self.eval_window(st, w)? {
                    id = Some(cp932_lossy(&bytes));
                }
            }
        }
        let target = id.unwrap_or_else(|| task.id.clone());
        if target == task.id {
            return Ok(StepOutcome::Finish);
        }
        self.push_effect(Effect::FinishTask(target));
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_taskinfo(
        &mut self,
        st: &mut ExecState,
        task: &crate::task::TaskNode,
        cmd: &Cmd,
    ) -> Result<StepOutcome, VmError> {
        let names = std::rc::Rc::clone(&cmd.param_names);
        let mut id: Option<String> = None;
        let mut target: Option<crate::expr::LValue> = None;

        let mut present: smallvec::SmallVec<[u8; 16]> = smallvec::SmallVec::new();
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            match names.get(usize::from(w.rec.kind)).map(String::as_str) {
                Some("ID") => {
                    if let Value::Str(bytes) = self.eval_window(st, w)? {
                        id = Some(cp932_lossy(&bytes));
                    }
                }
                Some("LET") => target = Some(self.eval_lvalue_window(st, w)?),
                Some(_) => {
                    let _ = self.eval_window(st, w)?;
                    present.push(w.rec.kind);
                }
                None => {
                    let _ = self.eval_window(st, w)?;
                    present.push(w.rec.kind);
                }
            }
        }

        let id = id.unwrap_or_else(|| task.id.clone());

        let node_facts = self
            .task_view()
            .iter()
            .find(|n| n.id == id && !n.finished)
            .map(|n| (n.enabled, n.active, n.priority));

        let Some((enabled, active, priority)) = node_facts else {
            if let Some(t) = &target {
                match self.taskinfo_default(t) {
                    Some(v) => self.write_target(st, t, &v)?,

                    None => {
                        self.write_target(st, t, &Value::Int(0))?;
                    }
                }
            }
            return Ok(StepOutcome::Continue);
        };

        const ORDER: [&str; 16] = [
            "EXIST",
            "E",
            "A",
            "Z",
            "FILE",
            "FILE0",
            "LINE",
            "LINE0",
            "TEXTLINE",
            "NEXTVOICE",
            "IFNEST",
            "GOSUBNEST",
            "LOOPNEST",
            "FILENO",
            "FILENO0",
            "SCRIPTPOS",
        ];

        let mut best: Option<usize> = None;
        for &slot in &present {
            let Some(name) = names.get(usize::from(slot)).map(String::as_str) else {
                continue;
            };
            if let Some(pos) = ORDER.iter().position(|q| *q == name) {
                best = Some(best.map_or(pos, |cur| cur.min(pos)));
            }
        }
        let Some(query) = best.map(|pos| ORDER[pos]) else {
            for &slot in &present {
                match names.get(usize::from(slot)).map(String::as_str) {
                    Some(name) => {
                        if !ORDER.contains(&name) {
                            self.report_aligned_stub(
                                &format!("TASKINFO[{name}]"),
                                "the 0.495 handler 0x4523fc has no branch for that query slot; official no-op (no LET write)",
                            );
                        }
                    }
                    None => {
                        self.report_aligned_stub(
                            &format!("TASKINFO[#{slot}]"),
                            "the 0.495 handler 0x4523fc has no branch for that query slot; official no-op (no LET write)",
                        );
                    }
                }
            }
            return Ok(StepOutcome::Continue);
        };
        let is_self = id == task.id;

        let facts = {
            let exec: Option<&ExecState> = if is_self { Some(&*st) } else { self.exec_of(&id) };
            match exec {
                Some(exec) => TaskinfoFacts {
                    sid: exec.script_id,
                    pc: exec.pc,

                    origin: exec
                        .frames
                        .get(1)
                        .map(|f| (f.return_script, f.return_pc))
                        .unwrap_or((exec.script_id, exec.pc)),
                    text_line: exec.text_line,
                    next_voice: exec.next_voice,
                    if_nest: exec.if_stack.len() as i64,
                    gosub_nest: exec.frames.len().saturating_sub(1) as i64,
                    loop_nest: exec.loops.len() as i64,
                },
                None => TaskinfoFacts::default(),
            }
        };
        let value = match query {
            "EXIST" => Value::Int(1),
            "E" => Value::Int(enabled as i64),

            "A" => Value::Int(active as i64),
            "Z" => Value::Int(priority),

            "FILE" => Value::Str(self.script_path_bytes(facts.sid)),
            "FILENO" => Value::Int(i64::from(facts.sid)),

            "LINE" => Value::Int(self.script_line(facts.sid, facts.pc)),

            "FILE0" => Value::Str(self.script_path_bytes(facts.origin.0)),
            "FILENO0" => Value::Int(i64::from(facts.origin.0)),
            "LINE0" => Value::Int(self.script_line(facts.origin.0, facts.origin.1)),

            "TEXTLINE" => Value::Int(facts.text_line),
            "NEXTVOICE" => Value::Int(facts.next_voice),
            "IFNEST" => Value::Int(facts.if_nest),
            "GOSUBNEST" => Value::Int(facts.gosub_nest),
            "LOOPNEST" => Value::Int(facts.loop_nest),

            "SCRIPTPOS" => {
                let exec = if is_self { Some(&*st) } else { self.exec_of(&id) };
                self.scriptpos_value(exec, facts.sid, facts.pc)?
            }
            _ => unreachable!("ORDER covers every branch"),
        };
        if let Some(t) = &target {
            self.write_taskinfo_value(st, t, query, &value)?;

            let scriptpos_present = names
                .iter()
                .position(|n| n == "SCRIPTPOS")
                .and_then(|i| u8::try_from(i).ok())
                .is_some_and(|slot| present.contains(&slot));
            if query == "FILENO0" && scriptpos_present {
                let blob = {
                    let exec = if is_self { Some(&*st) } else { self.exec_of(&id) };
                    self.scriptpos_value(exec, facts.sid, facts.pc)?
                };
                self.write_taskinfo_value(st, t, "SCRIPTPOS", &blob)?;
            }
        }
        Ok(StepOutcome::Continue)
    }

    pub(super) fn scriptpos_value(&self, exec: Option<&ExecState>, sid: u32, pc: u32) -> Result<Value, VmError> {
        Ok(Value::Str(self.encode_scriptpos(exec, sid, pc)?))
    }

    pub(super) fn encode_scriptpos(&self, exec: Option<&ExecState>, sid: u32, pc: u32) -> Result<Vec<u8>, VmError> {
        let fallback;
        let exec = match exec {
            Some(e) => e,
            None => {
                fallback = ExecState::new(sid, pc);
                &fallback
            }
        };
        let sid = exec.script_id;
        let name = u16::try_from(sid)
            .ok()
            .and_then(|s| self.tables().boot.scripts.path_of(s))
            .map(|p| p.to_vec())
            .ok_or_else(|| -> VmError {
                diag::fatal(
                    code::rt::SCRIPT_POS,
                    Boundary::Script,
                    format!("SCRIPTPOS: script id {sid} is not in the yst_list name table"),
                )
                .into()
            })?;

        let to_code = |script_sid: u32, pc: u32| -> u32 {
            self.tables
                .script(script_sid)
                .and_then(|s| s.code_offset_at(pc as usize))
                .unwrap_or(pc)
        };
        let sp = scriptpos::ScriptPos {
            if_entries: exec
                .if_stack
                .iter()
                .map(|f| scriptpos::IfEntry {
                    loop_depth: f.loop_depth as u8,
                    entry_pc: to_code(sid, f.entry_pc),
                    end_pc: to_code(sid, f.end_pc),
                })
                .collect(),
            gosub_entries: exec
                .frames
                .iter()
                .skip(1)
                .map(|f| scriptpos::GosubEntry {
                    if_depth: f.if_depth as u8,
                    loop_depth: f.loop_depth as u8,
                    return_pc: to_code(f.return_script as u32, f.return_pc),
                    return_script: f.return_script as u16,
                })
                .collect(),
            loop_entries: exec
                .loops
                .iter()
                .map(|f| scriptpos::LoopEntry {
                    if_depth: f.if_depth as u8,
                    body_pc: to_code(sid, f.body_pc),
                    end_pc: to_code(sid, f.end_pc),
                    counter: f.counter,
                    limit: f.limit,
                })
                .collect(),
            text_line: exec.text_line as i32 as u32,
            pc: to_code(sid, exec.pc),
            script_name: name,
            tail_byte: 0,
        };

        sp.encode_with_wire(self.scriptpos_wire())
            .map_err(|e| -> VmError { diag::fatal(code::rt::SCRIPT_POS, Boundary::Script, e).into() })
    }

    pub(super) fn decode_scriptpos(&self, blob: &[u8]) -> Result<scriptpos::ScriptPos, VmError> {
        scriptpos::ScriptPos::decode_for_wire(blob, self.scriptpos_wire())
            .map(|(sp, _)| sp)
            .map_err(|e| -> VmError { diag::fatal(code::rt::SCRIPT_POS, Boundary::Script, e).into() })
    }

    pub(super) fn decode_scriptpos_compat(&self, bytes: &[u8]) -> Result<(scriptpos::ScriptPos, Option<u32>), VmError> {
        if bytes.len() == 8 && bytes != scriptpos::MAGIC.as_slice() {
            let sid = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let pc = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
            let known = u16::try_from(sid)
                .ok()
                .and_then(|s| self.tables().boot.scripts.path_of(s))
                .is_some();
            if !known {
                return Err(diag::fatal(
                    code::rt::SCRIPT_POS,
                    Boundary::Script,
                    format!("SCRIPTPOS: the legacy-kernel blob's script id {sid} is not in the yst_list manifest"),
                )
                .into());
            }

            return Ok((
                scriptpos::ScriptPos {
                    pc,
                    ..Default::default()
                },
                Some(sid),
            ));
        }
        let sp = self.decode_scriptpos(bytes)?;
        let sid = self.script_id_by_path(&sp.script_name)?;
        Ok((self.scriptpos_wire_to_pc(sp, sid), Some(sid)))
    }

    fn scriptpos_wire_to_pc(&self, mut sp: scriptpos::ScriptPos, sid: u32) -> scriptpos::ScriptPos {
        let to_pc = |script_sid: u32, offset: u32| -> u32 {
            self.tables
                .script(script_sid)
                .and_then(|s| s.pc_covering_code_offset(offset))
                .unwrap_or(offset)
        };
        sp.pc = to_pc(sid, sp.pc);
        for e in &mut sp.if_entries {
            e.entry_pc = to_pc(sid, e.entry_pc);
            e.end_pc = to_pc(sid, e.end_pc);
        }
        for e in &mut sp.gosub_entries {
            e.return_pc = to_pc(e.return_script as u32, e.return_pc);
        }
        for e in &mut sp.loop_entries {
            e.body_pc = to_pc(sid, e.body_pc);
            e.end_pc = to_pc(sid, e.end_pc);
        }
        sp
    }

    pub(super) fn script_id_by_path(&self, name: &[u8]) -> Result<u32, VmError> {
        self.tables()
            .boot
            .scripts
            .entries
            .iter()
            .find(|e| e.path.as_slice() == name)
            .map(|e| e.index)
            .ok_or_else(|| -> VmError {
                diag::fatal(
                    code::rt::SCRIPT_POS,
                    Boundary::Script,
                    format!(
                        "SCRIPTPOS: script name not in the yst_list manifest: {}",
                        cp932_lossy(name)
                    ),
                )
                .into()
            })
    }

    pub(super) fn apply_scriptpos(exec: &mut ExecState, sp: scriptpos::ScriptPos, sid: u32) {
        let base_a = sp.if_entries.len() as u8;
        exec.script_id = sid;
        exec.pc = sp.pc;
        exec.base_a = base_a;
        exec.text_line = i64::from(sp.text_line as i32);
        exec.if_stack = sp
            .if_entries
            .iter()
            .enumerate()
            .map(|(i, e)| IfFrame {
                entry_pc: e.entry_pc,
                end_pc: e.end_pc,

                base_a: i as u8,
                loop_depth: e.loop_depth as usize,
            })
            .collect();
        exec.loops = sp
            .loop_entries
            .iter()
            .map(|e| LoopFrame {
                body_pc: e.body_pc,
                end_pc: e.end_pc,
                limit: e.limit,
                counter: e.counter,
                if_depth: e.if_depth as usize,
                base_a: e.if_depth,
            })
            .collect();
        exec.frames.clear();
        exec.frames.push(Box::new(GosubFrame::new(sid, sp.pc, base_a)));
        for e in &sp.gosub_entries {
            let mut f = Box::new(GosubFrame::new(e.return_script as u32, e.return_pc, e.if_depth));
            f.if_depth = e.if_depth as usize;
            f.loop_depth = e.loop_depth as usize;
            exec.frames.push(f);
        }
    }

    pub(super) fn script_line(&self, sid: u32, pc: u32) -> i64 {
        self.tables
            .script(sid)
            .and_then(|s| s.source_position(pc.saturating_sub(1) as usize))
            .map(|v| v as i64)
            .unwrap_or(-1)
    }

    pub(super) fn script_path_bytes(&self, sid: u32) -> Vec<u8> {
        u16::try_from(sid)
            .ok()
            .and_then(|s| self.tables().boot.scripts.path_of(s))
            .map(|p| p.to_vec())
            .unwrap_or_default()
    }

    pub(super) fn taskinfo_default(&self, target: &crate::expr::LValue) -> Option<Value> {
        let (ty, _) = self.var_shape(target.var)?;
        Some(match ty {
            ElemType::Int => Value::Int(0),
            ElemType::Float => Value::Float(0.0),
            ElemType::Str => Value::Str(Vec::new()),
        })
    }

    pub(super) fn write_taskinfo_value(
        &mut self,
        st: &ExecState,
        target: &crate::expr::LValue,
        query: &str,
        value: &Value,
    ) -> Result<(), VmError> {
        if target.var.id < self.sys_count {
            return self.write_target(st, target, value);
        }
        let Some((ty, _)) = self.var_shape(target.var) else {
            return self.write_target(st, target, value);
        };
        let compatible = match value {
            Value::Str(_) => matches!(ty, ElemType::Str),
            Value::Int(_) | Value::Float(_) => matches!(ty, ElemType::Int | ElemType::Float),
        };
        if compatible {
            self.write_target(st, target, value)?;
        } else {
            let key = format!("{query}:{ty:?}");
            if self.taskinfo_type_reported.insert(key) {
                self.report(diag::recoverable(
                    code::rt::VAR_TYPE,
                    Boundary::Script,
                    format!("TASKINFO[{query}] LET target type {ty:?} disagrees with the query value type; the engine does not write"),
                ));
            }
        }
        Ok(())
    }
}
