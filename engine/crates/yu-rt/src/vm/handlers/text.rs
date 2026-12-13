use super::helpers::*;
use super::*;

impl Vm {
    pub(super) fn apply_text_font(&mut self, cmd: &Cmd, args: &[ArgValue]) {
        let names = &cmd.param_names;
        for a in args {
            let Some(name) = names.get(usize::from(a.slot)).map(String::as_str) else {
                continue;
            };
            let mut v = a.value.as_int().unwrap_or(0);

            if a.offset {
                if let Some(current) = self.text.font_param(name) {
                    v = current.wrapping_add(v);
                }
            }
            self.text.apply_font_param(name, v);
        }
    }

    pub(super) fn op_text(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        use crate::text::flag as tflag;

        let names: &[String] = &cmd.param_names;
        let mut vals: smallvec::SmallVec<[(u8, Value); 8]> = smallvec::SmallVec::new();
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            let v = self.eval_window(st, w)?;
            vals.push((w.rec.kind, v));
        }
        let get = |n: &str| -> Option<&Value> {
            let slot = names.iter().position(|name| name == n)? as u8;
            vals.iter().rev().find(|(s, _)| *s == slot).map(|(_, v)| v)
        };

        if let Some(Value::Str(b)) = get("ID") {
            let id = b.clone();
            match self.text_layer_probe.as_mut() {
                Some(probe) => match probe(&id) {
                    Some((w, h)) => {
                        if self.text.layer_id != id {
                            self.text.reset_surface_epoch();
                            self.text.layer_id = id;
                        }
                        self.text.set_window(Some((w, h)));
                    }
                    None => {
                        self.report(diag::recoverable(
                            code::rt::TEXT_LAYER,
                            Boundary::Script,
                            format!(
                                "TEXT[ID] did not hit an existing layer {:?};\
                                 官方 FUN_00414559 报错并返回 -1(保留旧层,\
                                 后续参数跳过)",
                                String::from_utf8_lossy(&id)
                            ),
                        ));
                        return Ok(StepOutcome::Yield);
                    }
                },
                None => self.text.layer_id = id,
            }
        }

        if let Some(v) = get("OUTPUTMODE") {
            self.text.set_output_mode(v.as_int().unwrap_or(0));
        }

        const CLICK_BUTTONS: [&str; 4] = ["CLICKBUTTON", "CLICKBUTTON2", "CLICKBUTTON3", "CLICKBUTTON4"];
        const SKIP_BUTTONS: [&str; 4] = ["SKIPBUTTON", "SKIPBUTTON2", "SKIPBUTTON3", "SKIPBUTTON4"];
        for (i, name) in CLICK_BUTTONS.iter().enumerate() {
            if let Some(v) = get(name) {
                crate::text::TextState::set_button(&mut self.text.click_buttons[i], v.as_int().unwrap_or(0));
            }
        }
        for (i, name) in SKIP_BUTTONS.iter().enumerate() {
            if let Some(v) = get(name) {
                crate::text::TextState::set_button(&mut self.text.skip_buttons[i], v.as_int().unwrap_or(0));
            }
        }

        if let Some(v) = get("WAIT") {
            self.text.wait_ms = v.as_int().unwrap_or(0);
        }

        if get("CLICK").and_then(|v| v.as_int()) == Some(1) {
            self.text.push_flag_sized(tflag::CLICK);
            if self.text.output_mode != 0 {
                self.emit(VmEvent::SystemCall {
                    frame: self.frame(),
                    name: "TEXT".to_string(),
                    args: Vec::new(),
                });
                return Ok(StepOutcome::Yield);
            }
        }

        for (name, flag) in [
            ("RETURN", tflag::RETURN),
            ("PAGE", tflag::PAGE),
            ("CLICKRETURN", tflag::CLICK_RETURN),
            ("CLICKPAGE", tflag::CLICK_PAGE),
        ] {
            if get(name).and_then(|v| v.as_int()) == Some(1) {
                self.text.push_flag_sized(flag);
            }
        }

        if get("CLEAR").and_then(|v| v.as_int()) == Some(1) {
            self.text.clear();
        }

        for name in ["AUTORETURN", "AUTOPAGE", "AUTOCLICK"] {
            if let Some(v) = get(name) {
                let n = v.as_int().unwrap_or(0);
                match name {
                    "AUTORETURN" => self.text.autoreturn = n,
                    "AUTOPAGE" => self.text.autopage = n,
                    _ => self.text.autoclick = n,
                }
            }
        }
        self.emit(VmEvent::SystemCall {
            frame: self.frame(),
            name: "TEXT".to_string(),
            args: Vec::new(),
        });
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_textinfo(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        let names: &[String] = &cmd.param_names;
        let mut target: Option<crate::expr::LValue> = None;

        let mut present: smallvec::SmallVec<[u8; 8]> = smallvec::SmallVec::new();
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            match names.get(usize::from(w.rec.kind)).map(String::as_str) {
                Some("LET") => target = Some(self.eval_lvalue_window(st, w)?),
                Some("") | None => {}

                Some(_) => present.push(w.rec.kind),
            }
        }
        let Some(target) = target else {
            self.report(diag::recoverable(
                code::rt::CMD_SLOT,
                Boundary::Script,
                "TEXTINFO missing the LET target",
            ));
            return Ok(StepOutcome::Continue);
        };
        for name in ["OUTPUTMODE", "CX", "CY", "CLICK", "AUTORETURN", "AUTOPAGE", "AUTOCLICK"] {
            let slot = names
                .iter()
                .position(|n| n == name)
                .and_then(|index| u8::try_from(index).ok());
            if !slot.is_some_and(|slot| present.contains(&slot)) {
                continue;
            }
            let v = match name {
                "OUTPUTMODE" => i64::from(self.text.output_mode),
                "CX" => self.text.cursor_x,
                "CY" => self.text.cursor_y,
                "CLICK" => i64::from(self.text.click),
                "AUTORETURN" => self.text.autoreturn,
                "AUTOPAGE" => self.text.autopage,
                _ => self.text.autoclick,
            };
            self.write_target(st, &target, &Value::Int(v))?;
            return Ok(StepOutcome::Continue);
        }
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_text_out(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }

            let bytes = into_str_bytes(self.eval_window(st, w)?)?;

            if self.text.bytes.len() + bytes.len() >= 0x1FFE {
                self.report(diag::recoverable(
                    code::rt::TEXT_OUT_LIMIT,
                    Boundary::Script,
                    format!(
                        "`_` 写入后 _TEXT 达 {} 字节 >= 0x1FFE(官方 0x18e70,返回 -1 让出)",
                        self.text.bytes.len() + bytes.len()
                    ),
                ));
                return Ok(StepOutcome::Yield);
            }
            if bytes.len() > 0x400 {
                self.report(diag::recoverable(
                    code::rt::TEXT_OUT_LIMIT,
                    Boundary::Script,
                    format!("`_` 源串 {} 字节 > 0x400(官方 0x18e8e,返回 -1 让出)", bytes.len()),
                ));
                return Ok(StepOutcome::Yield);
            }
            let codec = self.display.codec();
            let folded = crate::text::TextState::fold_text_out_bytes(codec, &bytes);
            self.append_text_for_script(st.script_id, &folded);
            self.emit(VmEvent::Text {
                frame: self.frame(),
                id: self.text.layer_id.clone(),
                bytes: folded,
            });
        }
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_word(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        let Some(w) = cmd.windows.first() else {
            return Err(diag::fatal(code::rt::CMD_WINDOWS, Boundary::Script, "WORD 缺文本窗口").into());
        };

        let payload = Self::word_bytes(self.translation.as_mut(), st.script_id, cmd.pc, &w.payload);
        self.output_word(st.script_id, payload)
    }

    pub(in crate::vm) fn word_bytes(
        table: Option<&mut crate::translation::TranslationTable>,
        script_id: u32,
        pc: u32,
        original: &[u8],
    ) -> Vec<u8> {
        table
            .and_then(|table| table.lookup_word(script_id, pc))
            .unwrap_or_else(|| original.to_vec())
    }

    pub(in crate::vm) fn output_word(&mut self, script_id: u32, payload: Vec<u8>) -> Result<StepOutcome, VmError> {
        if self.text.bytes.len() + payload.len() > 0x1FFE {
            self.report(diag::recoverable(
                code::rt::TEXT_OUT_LIMIT,
                Boundary::Script,
                format!(
                    "WORD 写入后 _TEXT 达 {} 字节 > 0x1FFE(官方 0x18e70,返回 -1 让出)",
                    self.text.bytes.len() + payload.len()
                ),
            ));
            return Ok(StepOutcome::Yield);
        }
        self.append_text_for_script(script_id, &payload);
        self.emit(VmEvent::Text {
            frame: self.frame(),
            id: self.text.layer_id.clone(),
            bytes: payload,
        });
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_returncode(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        self.apply_returncode(st, cmd.windows.first().map(|w| w.rec))
    }

    pub(in crate::vm) fn apply_returncode(
        &mut self,
        st: &mut ExecState,
        rec: Option<crate::tables::WindowRec>,
    ) -> Result<StepOutcome, VmError> {
        use crate::text::flag as tflag;

        let (line_id, packed_line, next_voice) = match rec {
            Some(w) => {
                let id = u32::from(w.kind) | (u32::from(w.flag) << 8);
                (id, id | (u32::from(w.slot) << 16), w.length)
            }
            None => (0, 0, 0),
        };
        st.text_line = i64::from(packed_line as i32);
        st.next_voice = i64::from(next_voice as i32);

        match self.semantics().returncode {
            crate::semantics::ReturnCodeMode::Legacy => {
                if self.text.output_mode != 0 {
                    if self.text.autoclick != 0 {
                        self.text.push_flag_sized(tflag::CLICK);
                    }
                    if self.text.autoreturn != 0 {
                        self.text.push_flag_sized(tflag::RETURN);
                    }
                    if self.text.autopage != 0 {
                        self.text.push_flag(tflag::PAGE);
                    }
                } else {
                    self.text.clear_pending = true;
                }
            }
            crate::semantics::ReturnCodeMode::EndOnly => {
                self.text.clear_pending = true;
            }
        }
        self.text.push_flag(tflag::END);
        self.emit(VmEvent::ReturnCode {
            frame: self.frame(),
            line: line_id,
        });
        Ok(StepOutcome::TextYield)
    }
}
