use super::helpers::*;
use super::*;

impl Vm {
    pub(super) fn movie_int_arg(&self, params: &[String], args: &[ArgValue], name: &str) -> Option<i64> {
        let slot = params.iter().position(|p| p == name)?;
        args.iter()
            .find(|a| usize::from(a.slot) == slot)
            .and_then(|a| match &a.value {
                Value::Int(v) => Some(*v),
                Value::Float(v) => Some(v.round() as i64),
                _ => None,
            })
    }

    pub(super) fn movie_float_arg(&self, params: &[String], args: &[ArgValue], name: &str) -> Option<f64> {
        let slot = params.iter().position(|p| p == name)?;
        args.iter()
            .find(|a| usize::from(a.slot) == slot)
            .and_then(|a| match &a.value {
                Value::Int(v) => Some(*v as f64),
                Value::Float(v) => Some(*v),
                _ => None,
            })
    }

    pub(super) fn probe_movie_codec(&mut self, file: &[u8]) -> yu_format::movie::MovieCodec {
        match self.open_asset_prefix(file, yu_format::movie::PROBE_BYTES) {
            Some(bytes) => {
                let head = &bytes[..bytes.len().min(yu_format::movie::PROBE_BYTES)];
                yu_format::movie::probe_codec(head)
            }
            None => yu_format::movie::MovieCodec::Missing,
        }
    }

    pub(super) fn op_movieinfo(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        let params: &[String] = &cmd.param_names;
        let mut targets: Vec<crate::expr::LValue> = Vec::new();
        let mut event_args: Vec<ArgValue> = Vec::new();
        let mut flags: smallvec::SmallVec<[&str; 8]> = smallvec::SmallVec::new();

        let mut codec_file: Option<Vec<u8>> = None;
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            let pname = params.get(usize::from(w.rec.kind)).map(String::as_str).unwrap_or("");
            if pname == "LET" {
                let lv = self.eval_lvalue_window(st, w)?;
                let var = self.canonical_var(lv.var);
                if let Ok(v) = self.read_var(st, var, &lv.indices) {
                    event_args.push(ArgValue::with_ref(w.rec.kind, v, var));
                }
                targets.push(lv);
                continue;
            }

            flags.push(pname);
            if let Ok(v) = self.eval_window(st, w) {
                if pname == "CODEC" {
                    if let Value::Str(bytes) = &v {
                        codec_file = Some(bytes.clone());
                    }
                }
                event_args.push(ArgValue::new(w.rec.kind, v));
            }
        }
        self.emit_domain(Domain::Movie, cmd.name.clone(), event_args);
        if targets.is_empty() {
            self.report(diag::recoverable(
                code::rt::CMD_SLOT,
                Boundary::Script,
                "MOVIEINFO missing the LET target".to_string(),
            ));
            return Ok(StepOutcome::Continue);
        }

        let flag = ["PLAY", "X", "Y", "SX", "SY", "VOLUME", "CODEC"]
            .into_iter()
            .find(|name| flags.contains(name));
        let Some(flag) = flag else {
            return Ok(StepOutcome::Continue);
        };
        let value = match flag {
            "PLAY" => Value::Int(i64::from(self.movie_playing())),
            "X" => Value::Int(self.movie.geometry.x.round() as i64),
            "Y" => Value::Int(self.movie.geometry.y.round() as i64),
            "SX" => Value::Int(self.movie.geometry.sx.round() as i64),
            "SY" => Value::Int(self.movie.geometry.sy.round() as i64),
            "VOLUME" => Value::Int(self.movie.volume),
            _ => {
                let code = match codec_file {
                    Some(file) => self.probe_movie_codec(&file).official_code(),
                    None => 0,
                };
                Value::Int(code)
            }
        };
        for t in &targets {
            self.write_target(st, t, &value)?;
        }
        Ok(StepOutcome::Continue)
    }

    pub(super) fn movie_playing(&mut self) -> bool {
        match self.movie_host.as_mut() {
            Some(host) => host.is_playing(),
            None => self.movie.playing,
        }
    }

    pub(super) fn op_movie(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        let args = self.eval_arg_windows(st, cmd);
        let params: &[String] = &cmd.param_names;

        let geometry = crate::event::MovieGeometry {
            x: self.movie_float_arg(params, &args, "X").unwrap_or(0.0),

            y: self.movie_float_arg(params, &args, "Y").unwrap_or(0.0),

            sx: self.movie_float_arg(params, &args, "SX").unwrap_or(0.0),

            sy: self.movie_float_arg(params, &args, "SY").unwrap_or(0.0),
        };
        self.movie.geometry = geometry;
        if let Some(host) = self.movie_host.as_mut() {
            host.set_geometry(geometry);
        }

        if let Some(slot) = params.iter().position(|p| p == "FILE") {
            let file = args
                .iter()
                .find(|a| usize::from(a.slot) == slot)
                .and_then(|a| match &a.value {
                    Value::Str(bytes) if !bytes.is_empty() => Some(bytes),
                    _ => None,
                });
            if let Some(file) = file {
                // MOVIE accepts every readable container. Only MOVIEINFO asks
                // for a codec. Let the playback host consume the same read.
                let bytes = if self.movie_host.is_some() {
                    self.open_asset(file)
                } else {
                    self.open_asset_prefix(file, yu_format::movie::PROBE_BYTES)
                };
                match bytes {
                    None => {
                        self.report(diag::recoverable(
                            code::rt::MOVIE_FILE,
                            Boundary::Script,
                            format!(
                                "the MOVIE movie does not exist or is unreadable: {}",
                                String::from_utf8_lossy(file)
                            ),
                        ));
                    }
                    Some(bytes) => {
                        self.movie.file = Some(file.clone());
                        self.movie.playing = false;
                        if let Some(host) = self.movie_host.as_mut() {
                            if let Err(d) = host.open_owned(file, bytes) {
                                let d = self.locate(d);
                                self.report(d);
                            }
                        }
                    }
                }
            }
        }

        if let Some(volume) = self.movie_int_arg(params, &args, "VOLUME") {
            self.movie.volume = volume;
            if let Some(host) = self.movie_host.as_mut() {
                host.set_volume(volume);
            }
        }

        if let Some(play) = self.movie_int_arg(params, &args, "PLAY") {
            let playing = play != 0;
            self.movie.playing = playing;
            if let Some(host) = self.movie_host.as_mut() {
                if let Err(d) = host.set_playing(playing) {
                    let d = self.locate(d);
                    self.report(d);
                }
            }
        }
        self.emit_domain(Domain::Movie, cmd.name.clone(), args);
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_movieend(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        let args = self.eval_arg_windows(st, cmd);
        self.emit_domain(Domain::Movie, cmd.name.clone(), args);
        if let Some(host) = self.movie_host.as_mut() {
            host.close();
        }
        self.movie.file = None;
        self.movie.playing = false;
        self.movie.volume = 256;
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_ymv(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        let args = self.eval_arg_windows(st, cmd);

        let file_slot = self
            .tables()
            .boot
            .yscm
            .command(cmd.opcode)
            .and_then(|c| c.params.iter().position(|p| p.name == "FILE"))
            .map(|i| i as u8);
        if let Some(slot) = file_slot {
            let key = args.iter().find(|a| a.slot == slot).and_then(|a| match &a.value {
                Value::Str(bytes) if !bytes.is_empty() => Some(bytes.clone()),
                _ => None,
            });
            if let Some(key) = key {
                match self.resolve_movie_meta(&key) {
                    Some(info) => {
                        if let Some(host) = self.graphics_host.as_mut() {
                            host.note_movie(&key, info);
                        }
                    }
                    None => {
                        self.report(diag::recoverable(
                            code::rt::MOVIE_ASSET,
                            Boundary::Script,
                            format!(
                                "the YMV movie `{}` is unavailable (asset missing or not YSMV); the layer is unchanged",
                                String::from_utf8_lossy(&key)
                            ),
                        ));
                    }
                }
            }
        }
        self.emit_domain(Domain::Movie, cmd.name.clone(), args);
        Ok(StepOutcome::Continue)
    }

    pub(crate) fn open_asset(&mut self, path: &[u8]) -> Option<Vec<u8>> {
        let lookup = yu_vfs::LookupKey::new(path, yu_vfs::Codec::Cp932).ok()?;
        match self.src.open(&lookup) {
            Ok(bytes) => Some(bytes),
            Err(_) => self.aux.as_ref().and_then(|aux| aux.open(&lookup).ok()),
        }
    }

    pub(super) fn open_asset_prefix(&mut self, path: &[u8], max: usize) -> Option<Vec<u8>> {
        let lookup = yu_vfs::LookupKey::new(path, yu_vfs::Codec::Cp932).ok()?;
        match self.src.open_prefix(&lookup, max) {
            Ok(bytes) => Some(bytes),
            Err(_) => self.aux.as_ref().and_then(|aux| aux.open_prefix(&lookup, max).ok()),
        }
    }

    pub(super) fn resolve_movie_meta(&mut self, key: &[u8]) -> Option<crate::event::MovieInfo> {
        if let Some(hit) = self.movie_meta_cache.get(key) {
            return *hit;
        }
        let mut candidates: Vec<Vec<u8>> = vec![key.to_vec()];
        let mut with_ext = key.to_vec();
        with_ext.extend_from_slice(b".ymv");
        candidates.push(with_ext);
        let mut found = None;
        'probe: for path in candidates {
            let Some(bytes) = self.open_asset(&path) else {
                continue;
            };
            match yu_format::ymv::Ymv::parse(&bytes, &path) {
                Ok(ymv) => {
                    let info = ymv.info();
                    found = Some(crate::event::MovieInfo {
                        frames: info.frames,
                        width: info.width,
                        height: info.height,
                        fps: info.fps,
                        has_alpha: info.has_alpha,
                    });
                    break 'probe;
                }
                Err(err) => {
                    self.report(diag::recoverable(
                        code::rt::MOVIE_ASSET,
                        Boundary::Script,
                        format!("`{}`:{} {}", String::from_utf8_lossy(&path), err.code, err.detail),
                    ));
                    break 'probe;
                }
            }
        }
        self.movie_meta_cache.insert(key.to_vec(), found);
        found
    }

    pub(super) fn resolve_asset_size(&mut self, key: &[u8]) -> Option<(u32, u32)> {
        if let Some(hit) = self.asset_size_cache.get(key) {
            return *hit;
        }
        let mut found = None;
        let ext_order = self.tables.boot.config.image_ext_order;

        let v500 = self.tables.boot.yscm.version == 500;
        let mut candidates: Vec<Vec<u8>> = Vec::new();
        if has_image_extension_with(key, self.name_text_codec()) {
            candidates.push(key.to_vec());
        }
        for &code in ext_order.iter() {
            if code == 0 {
                break;
            }
            let Some(ext) = yu_format::image_ext::extension(code, v500) else {
                continue;
            };
            let mut path = key.to_vec();
            path.extend_from_slice(ext.as_bytes());
            if !candidates.contains(&path) {
                candidates.push(path);
            }
        }

        if !has_image_extension_with(key, self.name_text_codec()) {
            let mut path = key.to_vec();
            path.extend_from_slice(b".webp");
            if !candidates.contains(&path) {
                candidates.push(path);
            }
        }
        'probe: for path in candidates {
            let size = match self.open_asset_prefix(&path, IMAGE_HEADER_PROBE) {
                Some(prefix) => match crate::image::pixel_size(&prefix) {
                    Some(size) => Some(size),
                    None => self.open_asset(&path).and_then(|full| crate::image::pixel_size(&full)),
                },
                None => None,
            };
            if let Some(size) = size {
                found = Some(size);
                break 'probe;
            }
        }
        self.asset_size_cache.insert(key.to_vec(), found);
        found
    }

    pub(super) fn op_math3d(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        if cmd.windows.len() < 2 {
            return Err(diag::fatal(
                code::rt::CMD_WINDOWS,
                Boundary::Script,
                format!("MATH3D needs both INT+FLT array windows; got {}", cmd.windows.len()),
            )
            .into());
        }
        let mut int_var = None;
        let mut flt_var = None;
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            let name = self.param_name(cmd.opcode, w.rec.kind).unwrap_or_default();
            let var = self.eval_lvalue_window(st, w)?.var;
            match name.as_str() {
                "INT" => int_var = Some(var),
                "FLT" => flt_var = Some(var),
                _ => {}
            }
        }
        let (Some(int_var), Some(flt_var)) = (int_var, flt_var) else {
            return Err(diag::fatal(
                code::rt::CMD_SLOT,
                Boundary::Script,
                "MATH3D missing the INT/FLT array arguments",
            )
            .into());
        };

        let rd_i = |store: &crate::value::VariableStore, i: i64| -> i64 {
            store.read(int_var, &[i]).ok().and_then(|v| v.as_int()).unwrap_or(0)
        };
        let rd_f = |store: &crate::value::VariableStore, i: i64| -> f64 {
            store.read(flt_var, &[i]).ok().and_then(|v| v.as_f64()).unwrap_or(0.0)
        };
        let i1 = rd_i(&self.store, 1);
        let i2 = rd_i(&self.store, 2);
        let i4 = rd_i(&self.store, 4);
        let wsx = rd_i(&self.store, 5) as f64;
        let wsy = rd_i(&self.store, 6) as f64;
        let tip = rd_i(&self.store, 7);
        let (x, y, zx, zy) = math3d_project(i1, i2, i4, wsx, wsy, tip, self.math3d_position_scale, &|n| {
            rd_f(&self.store, n)
        });
        let out_ty = self
            .store
            .shape(flt_var)
            .map(|(t, _)| t)
            .unwrap_or(crate::value::ElemType::Float);
        for (idx, value) in [(31i64, x), (32, y), (33, zx), (34, zy)] {
            let stored = if out_ty == crate::value::ElemType::Int {
                Value::Int(value.round() as i64)
            } else {
                Value::Float(value)
            };

            let _ = self.store.write(flt_var, &[idx], &stored);
        }
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_info(&mut self, st: &mut ExecState, cmd: &Cmd, name: &str) -> Result<StepOutcome, VmError> {
        let params: &[String] = &cmd.param_names;
        if let Some(query) = cmd.constant_query.as_ref().filter(|_| !self.record_events) {
            let dest = self.eval_lvalue_window(st, &cmd.windows[query.destination])?;
            return self.query_info_into(st, name, params, &query.args, std::slice::from_ref(&dest));
        }

        let mut targets: smallvec::SmallVec<[crate::expr::LValue; 1]> = smallvec::SmallVec::new();

        let mut event_args: Option<Vec<ArgValue>> = self.record_events.then(Vec::new);
        let mut query_args: smallvec::SmallVec<[ArgValue; 8]> = smallvec::SmallVec::new();
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            let pname = params.get(usize::from(w.rec.kind)).map(String::as_str).unwrap_or("");
            if pname == "LET" {
                let lv = self.eval_lvalue_window(st, w)?;

                if let Some(args) = event_args.as_mut() {
                    let var = self.canonical_var(lv.var);
                    if let Ok(v) = self.read_var(st, var, &lv.indices) {
                        args.push(ArgValue::with_ref(w.rec.kind, v, var));
                    }
                }
                targets.push(lv);
                continue;
            }
            if let Ok(v) = self.eval_window(st, w) {
                if let Some(args) = event_args.as_mut() {
                    args.push(ArgValue::new(w.rec.kind, v.clone()));
                }
                query_args.push(ArgValue::new(w.rec.kind, v));
            }
        }

        let domain = if name == "WINDOWINFO" {
            Domain::Window
        } else {
            Domain::Graphics
        };
        if let Some(event_args) = event_args {
            self.emit_domain(domain, name.to_string(), event_args);
        }
        if targets.is_empty() {
            self.report(diag::recoverable(
                code::rt::CMD_SLOT,
                Boundary::Script,
                format!("{name} missing the LET target"),
            ));
            return Ok(StepOutcome::Continue);
        }
        self.query_info_into(st, name, params, &query_args, &targets)
    }

    fn query_info_into(
        &mut self,
        st: &ExecState,
        name: &str,
        params: &[String],
        query_args: &[ArgValue],
        targets: &[crate::expr::LValue],
    ) -> Result<StepOutcome, VmError> {
        let Some(mut host) = self.graphics_host.take() else {
            self.report_unimplemented(
                name,
                "no GraphicsHost installed: INFO queries cannot read graphics state during script execution",
            );
            return Ok(StepOutcome::Continue);
        };

        let result = host.query(name, query_args);
        let value = match result {
            Ok(v) => Some(v),
            Err(d) => {
                let wanted = query_args.iter().find_map(|a| {
                    params
                        .get(usize::from(a.slot))
                        .map(String::as_str)
                        .filter(|n| matches!(*n, "SX" | "SY" | "COLOR" | "ONMOUSE" | "ONMOUSE2" | "ONMOUSE3"))
                });
                let mut resolved = None;
                if name == "CGINFO" && wanted.is_some() {
                    let slot_of = |want: &str| params.iter().position(|p| p == want).map(|i| i as u8);
                    if let (Some(mfile_slot), Some(id_slot)) = (slot_of("MFILE"), slot_of("ID")) {
                        let idno_slot = slot_of("IDNO").or_else(|| slot_of("NO"));
                        let mut ask: smallvec::SmallVec<[ArgValue; 3]> = query_args
                            .iter()
                            .filter(|a| a.slot == id_slot || Some(a.slot) == idno_slot)
                            .cloned()
                            .collect();
                        ask.push(ArgValue::new(mfile_slot, Value::Int(1)));
                        if let Ok(Value::Str(key)) = host.query("CGINFO", &ask) {
                            if !key.is_empty() {
                                let (w, h) = self.resolve_asset_size(&key).unwrap_or((0, 0));

                                host.note_asset_size(&key, w, h);
                                resolved = match wanted {
                                    Some("SX") => Some(Value::Int(i64::from(w))),
                                    Some("SY") => Some(Value::Int(i64::from(h))),

                                    _ => host.query(name, query_args).ok(),
                                };
                            }
                        }
                    }
                }
                match resolved {
                    Some(v) => Some(v),
                    None => {
                        self.graphics_host = Some(host);
                        self.report(d);
                        return Ok(StepOutcome::Continue);
                    }
                }
            }
        };
        self.graphics_host = Some(host);
        if let (Some(v), Some((last, others))) = (value, targets.split_last()) {
            for t in others {
                self.write_target(st, t, &v)?;
            }
            self.write_target_owned(st, last, v)?;
        }
        Ok(StepOutcome::Continue)
    }

    pub(super) fn op_soundinfo(&mut self, st: &mut ExecState, cmd: &Cmd) -> Result<StepOutcome, VmError> {
        let params: &[String] = &cmd.param_names;
        let mut targets: Vec<crate::expr::LValue> = Vec::new();
        let mut event_args: Vec<ArgValue> = Vec::new();
        let mut query_args: Vec<ArgValue> = Vec::new();
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            let pname = params.get(usize::from(w.rec.kind)).map(String::as_str).unwrap_or("");
            if pname == "LET" {
                let lv = self.eval_lvalue_window(st, w)?;
                let var = self.canonical_var(lv.var);
                if let Ok(v) = self.read_var(st, var, &lv.indices) {
                    event_args.push(ArgValue::with_ref(w.rec.kind, v, var));
                }
                targets.push(lv);
                continue;
            }
            if let Ok(v) = self.eval_window(st, w) {
                event_args.push(ArgValue::new(w.rec.kind, v.clone()));
                query_args.push(ArgValue::new(w.rec.kind, v));
            }
        }
        self.emit_domain(Domain::Sound, "SOUNDINFO", event_args);
        if targets.is_empty() {
            self.report(diag::recoverable(
                code::rt::CMD_SLOT,
                Boundary::Script,
                "SOUNDINFO missing the LET target".to_string(),
            ));
            return Ok(StepOutcome::Continue);
        }
        let Some(mut host) = self.sound_host.take() else {
            self.report_unimplemented(
                "SOUNDINFO",
                "no SoundHost installed: sound queries cannot read layer state during script execution",
            );
            return Ok(StepOutcome::Continue);
        };
        let result = host.query("SOUNDINFO", &query_args);
        self.sound_host = Some(host);
        match result {
            Ok(v) => {
                for t in &targets {
                    self.write_target(st, t, &v)?;
                }
            }
            Err(d) => self.report(d),
        }
        Ok(StepOutcome::Continue)
    }
}

#[cfg(test)]
mod math3d_tests {
    use super::helpers::math3d_project;

    fn sample(fill: impl Fn(&mut [f64])) -> Vec<f64> {
        let mut f = vec![0.0; 40];
        f[3] = 0.0;
        f[4] = 0.0;
        f[5] = 0.0;
        f[6] = 0.0;
        f[7] = 0.0;
        f[8] = 200.0;
        f[9] = 400.0;
        f[10] = 300.0;
        f[13] = 0.0;
        f[14] = 0.0;
        f[15] = 200.0;
        f[16] = 100.0;
        f[17] = 100.0;
        f[18] = 0.0;
        f[19] = 0.0;
        f[20] = 100.0;
        f[21] = 100.0;
        f[27] = 200.0;
        fill(&mut f);
        f
    }

    #[test]
    fn background_is_centered_and_unscaled() {
        let f = sample(|_| {});
        let (x, y, zx, zy) = math3d_project(2, 2, 0, 800.0, 600.0, 0, 1.0, &|n| f[n as usize]);
        assert_eq!((x, y), (0.0, 0.0));
        assert_eq!((zx, zy), (100.0, 100.0));
    }

    #[test]
    fn sprite_uses_layer_offset_center_and_zoom() {
        let f = sample(|f| {
            f[13] = 100.0;

            f[14] = 50.0;

            f[18] = 200.0;

            f[19] = 150.0;
        });
        let (x, y, zx, zy) = math3d_project(6, 2, 0, 800.0, 600.0, 0, 1.0, &|n| f[n as usize]);

        assert_eq!((x, y), (300.0, 200.0));
        assert_eq!((zx, zy), (100.0, 100.0));
    }

    #[test]
    fn tip_branch_skips_perspective() {
        let f = sample(|f| {
            f[13] = 10.0;
            f[14] = 20.0;
            f[18] = 200.0;
            f[19] = 150.0;
        });
        let (x, y, zx, zy) = math3d_project(6, 2, 0, 800.0, 600.0, 1, 1.0, &|n| f[n as usize]);
        assert_eq!((x, y), (10.0 - 200.0, 20.0 - 150.0));
        assert_eq!((zx, zy), (100.0, 100.0));
    }

    #[test]
    fn hd_build_scales_positions_by_1_28() {
        let f = sample(|f| {
            f[13] = 400.0;
            f[14] = 300.0;
            f[18] = 512.0;
            f[19] = 384.0;
        });
        let (x, y, zx, zy) = math3d_project(1, 2, 0, 1024.0, 768.0, 1, 1.28, &|n| f[n as usize]);
        assert!((x - 0.0).abs() < 1e-9, "x={x}");
        assert!((y - 0.0).abs() < 1e-9, "y={y}");
        assert_eq!((zx, zy), (100.0, 100.0));
    }
}
