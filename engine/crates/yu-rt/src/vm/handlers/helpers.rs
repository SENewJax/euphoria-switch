use super::*;

pub(crate) fn sp_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("YU_SP_TRACE").is_some())
}

impl Vm {
    pub(super) fn named_command_values<'a>(
        &mut self,
        st: &mut ExecState,
        cmd: &'a Cmd,
    ) -> Result<smallvec::SmallVec<[(u8, &'a str, Value); 8]>, VmError> {
        let names: &[String] = &cmd.param_names;
        let mut out = smallvec::SmallVec::new();
        for w in &cmd.windows {
            if w.rec.length == 0 {
                continue;
            }
            let name = names.get(usize::from(w.rec.kind)).map(String::as_str).unwrap_or("");

            let value = self.eval_window(st, w)?;
            out.push((w.rec.kind, name, value));
        }
        Ok(out)
    }

    pub(super) fn emit_domain_from_values(
        &mut self,
        name: &str,
        domain: Domain,
        vals: smallvec::SmallVec<[(u8, &str, Value); 8]>,
    ) {
        let args = vals
            .into_iter()
            .map(|(slot, _, value)| ArgValue::new(slot, value))
            .collect();
        self.emit_domain(domain, name.to_string(), args);
    }
}

#[derive(Default)]
pub(super) struct TaskinfoFacts {
    pub(super) sid: u32,
    pub(super) pc: u32,
    pub(super) origin: (u32, u32),
    pub(super) text_line: i64,
    pub(super) next_voice: i64,
    pub(super) if_nest: i64,
    pub(super) gosub_nest: i64,
    pub(super) loop_nest: i64,
}

pub(super) fn family_index(name: &str, prefix: &str) -> Option<usize> {
    let rest = name.strip_prefix(prefix)?;
    let n = match rest {
        "" => 1,
        digits => digits.parse::<usize>().ok()?,
    };
    let idx = n.checked_sub(1)?;
    (idx < 16).then_some(idx)
}

pub(crate) fn build_varact_plan(names: &[String], windows: &[CmdWindow]) -> VaractPlan {
    let slot_of = |want: &str| names.iter().position(|n| n == want).map(|i| i as u8);
    let mut plan = VaractPlan {
        type_slot: slot_of("TYPE"),
        init_slot: slot_of("INIT"),
        dimsize_slot: slot_of("DIMSIZE"),
        dimsize_code: 0,
        push_slot: slot_of("PUSH"),
        pop_slot: slot_of("POP"),
        copy_slot: slot_of("COPY"),
        cut_slot: slot_of("CUT"),
        pos_slot: slot_of("POS"),
        length_slot: slot_of("LENGTH"),
        upper_slot: slot_of("UPPER"),
        upper2_slot: slot_of("UPPER2"),
        lower_slot: slot_of("LOWER"),
        lower2_slot: slot_of("LOWER2"),
        hantozen_slot: slot_of("HANTOZEN"),
        zentohan_slot: slot_of("ZENTOHAN"),
        g_slots: Vec::new(),
    };
    if let Some(slot) = plan.dimsize_slot {
        plan.dimsize_code = windows
            .iter()
            .find(|w| w.rec.kind == slot)
            .map(|w| (w.rec.slot >> 8) as u8)
            .unwrap_or(0);
    }
    for (index, name) in names.iter().enumerate() {
        let Ok(slot) = u8::try_from(index) else {
            break;
        };
        let family = if name.starts_with("G_INT") {
            Some(0u8)
        } else if name.starts_with("G_FLT") {
            Some(1u8)
        } else if name.starts_with("G_STR") {
            Some(2u8)
        } else {
            None
        };
        let Some(family) = family else { continue };
        let mask = ["G_INT", "G_FLT", "G_STR"]
            .get(usize::from(family))
            .and_then(|prefix| family_index(name, prefix))
            .filter(|idx| *idx < 4)
            .map(|idx| (family, idx as u8));
        plan.g_slots.push((slot, mask));
    }
    plan
}

pub(super) fn flags_get(flags: &[(u8, i64)], slot: u8) -> Option<i64> {
    flags.iter().find(|(s, _)| *s == slot).map(|(_, v)| *v)
}

pub(super) fn array_needle(
    varinfo_names: &[String],
    vm: &mut Vm,
    cmd: &Cmd,
    st: &ExecState,
    set: VarRef,
) -> Result<Option<Value>, VmError> {
    let ty = vm.store.shape(set).map(|s| s.0);
    let want = match ty {
        Some(ElemType::Str) => "STR",
        Some(ElemType::Float) => "FLT",
        Some(ElemType::Int) => "INT",
        None => return Ok(None),
    };
    let Some(slot) = varinfo_names.iter().position(|n| n == want).map(|i| i as u8) else {
        return Ok(None);
    };
    for w in &cmd.windows {
        if w.rec.length == 0 || w.rec.kind != slot {
            continue;
        }
        return Ok(Some(vm.eval_window(st, w)?));
    }
    let _ = cmd;
    Ok(None)
}

pub(super) fn varinfo_no_slot(varinfo_names: &[String]) -> Option<u8> {
    varinfo_slot(varinfo_names, "NO")
}

pub(super) fn varinfo_slot(varinfo_names: &[String], name: &str) -> Option<u8> {
    varinfo_names.iter().position(|n| n == name).map(|i| i as u8)
}

pub(super) fn str_less_ci(a: &[u8], b: &[u8]) -> bool {
    a.iter()
        .map(u8::to_ascii_lowercase)
        .cmp(b.iter().map(u8::to_ascii_lowercase))
        .is_lt()
}

pub(crate) fn windows_error(cmd: &Cmd, detail: &str) -> yu_log::Diag {
    diag::fatal(
        code::rt::CMD_WINDOWS,
        Boundary::Script,
        format!("{}: {detail} (actually got {} windows)", cmd.name, cmd.windows.len()),
    )
}

pub(crate) fn checked_param_index(
    n: usize,
    opcode: u8,
    slot: u8,
    vm: &crate::vm::Vm,
    command: &str,
) -> Result<usize, VmError> {
    if (1..=16).contains(&n) {
        return Ok(n - 1);
    }
    let pname = vm.param_name(opcode, slot).unwrap_or_default();

    param_slot_index(&pname, slot, command)
}

pub(crate) fn param_slot_index(name: &str, slot: u8, command: &str) -> Result<usize, VmError> {
    let n = param_index_of(name).unwrap_or(1);
    if !(1..=16).contains(&n) {
        return Err(diag::fatal(
            code::rt::CMD_WINDOWS,
            Boundary::Script,
            format!(
                "{command} argument `{name}` (slot {slot}) number {n} outside 1..16 (project ysc table anomaly; DIV-RT-034)"
            ),
        )
        .into());
    }
    Ok(n - 1)
}

pub(crate) fn param_index_of(name: &str) -> Option<usize> {
    let digits: String = name
        .chars()
        .rev()
        .take_while(|c| c.is_ascii_digit())
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    if digits.is_empty() {
        Some(1)
    } else {
        digits.parse().ok()
    }
}

pub(super) fn compose_window_arg(comp: u16, value: Value) -> (Value, bool) {
    let value = if comp == 2 {
        match value {
            Value::Int(n) => Value::Int(n.wrapping_neg()),
            Value::Float(f) => Value::Float(-f),
            other => other,
        }
    } else {
        value
    };
    (value, comp != 0)
}

#[cfg(test)]
pub(super) fn has_image_extension(key: &[u8]) -> bool {
    has_image_extension_with(key, yu_format::Codec::Cp932)
}

pub(super) fn has_image_extension_with(key: &[u8], codec: yu_format::Codec) -> bool {
    let mut start = 0;
    let mut i = 0;
    while i < key.len() {
        let step = codec.char_len_at(key, i);
        if step == 1 && (key[i] == b'/' || key[i] == b'\\') {
            start = i + 1;
        }
        i += step;
    }
    let name = &key[start..];
    match name.iter().rposition(|&b| b == b'.') {
        Some(0) | None => false,
        Some(_) => true,
    }
}

#[allow(dead_code)]
pub(super) fn coerce_param(name: &str, v: Value) -> Value {
    if name.starts_with("PFLT") || name.starts_with("RFLT") {
        Value::Float(v.as_f64().unwrap_or(0.0))
    } else if name.starts_with("PSTR") || name.starts_with("RSTR") {
        match v {
            Value::Str(_) => v,
            other => Value::Str(other.to_event_repr().into_bytes()),
        }
    } else if name.starts_with("PINT") || name.starts_with("RINT") {
        Value::Int(v.as_int().unwrap_or_else(|| v.as_f64().unwrap_or(0.0) as i64))
    } else {
        v
    }
}

pub(super) fn compound(code: u8, cur: &Value, rhs: &Value) -> Result<Value, yu_log::Diag> {
    Ok(match code {
        0 => rhs.clone(),
        1 => cur.add(rhs)?,
        2 => cur.sub(rhs)?,
        3 => cur.mul(rhs)?,
        4 => cur.div(rhs)?,
        5 => cur.rem(rhs)?,
        6 => cur.bitand(rhs)?,
        7 => cur.bitor(rhs)?,
        8 => cur.bitxor(rhs)?,
        other => {
            return Err(diag::fatal(
                code::rt::CMD_SLOT,
                Boundary::Script,
                format!("LET compound-assign code {other} exceeds the corpus-observed range 0..8"),
            ))
        }
    })
}

pub(super) fn target_var(w: &CmdWindow) -> Result<VarRef, yu_log::Diag> {
    let decoded;
    let instrs: &[crate::expr::RawInstr] = match &w.instrs {
        Some(instrs) => instrs,
        None => {
            decoded = crate::expr::decode(&w.payload)?;
            &decoded
        }
    };
    let first = instrs
        .iter()
        .find(|i| matches!(i.op, 0x48 | 0x56 | 0x76))
        .ok_or_else(|| {
            diag::fatal(
                code::rt::EXPR_MALFORMED,
                Boundary::Script,
                "the declare window has no variable reference",
            )
        })?;
    if first.payload.len() != 3 {
        return Err(diag::fatal(
            code::rt::EXPR_MALFORMED,
            Boundary::Script,
            "the variable reference payload is not 3 bytes",
        ));
    }
    Ok(VarRef::new(
        VarSpace::from_prefix(first.payload[0]),
        u16::from_le_bytes([first.payload[1], first.payload[2]]),
    ))
}

pub fn str_char_count_with(codec: yu_format::Codec, bytes: &[u8]) -> usize {
    let mut i = 0;
    let mut n = 0;
    while i < bytes.len() {
        i += codec.char_len_at(bytes, i);
        n += 1;
    }
    n
}

// Positions are one-based character offsets in the script codec. Stop at the
// end of the requested span instead of indexing the whole string for each op.
fn char_range(bytes: &[u8], pos: usize, len: usize, codec: yu_format::Codec) -> std::ops::Range<usize> {
    if len == 0 {
        return 0..0;
    }
    let mut i = 0;
    let mut advance = |count: usize| {
        for _ in 0..count {
            if i >= bytes.len() {
                break;
            }
            i += codec.char_len_at(bytes, i);
        }
        i.min(bytes.len())
    };
    advance(pos.saturating_sub(1))..advance(len)
}

pub(super) fn copy_chars(bytes: &[u8], pos: usize, len: usize, codec: yu_format::Codec) -> Vec<u8> {
    bytes[char_range(bytes, pos, len, codec)].to_vec()
}

pub(super) fn cut_chars(bytes: &[u8], pos: usize, len: usize, codec: yu_format::Codec) -> Vec<u8> {
    let removed = char_range(bytes, pos, len, codec);
    let mut out = Vec::with_capacity(bytes.len() - removed.len());
    out.extend_from_slice(&bytes[..removed.start]);
    out.extend_from_slice(&bytes[removed.end..]);
    out
}

pub(super) fn ascii_case(bytes: &[u8], upper: bool, codec: yu_format::Codec) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let step = codec.char_len_at(bytes, i);
        if step == 2 {
            out.extend_from_slice(&bytes[i..i + step]);
            i += step;
            continue;
        }
        out.push(if upper {
            bytes[i].to_ascii_uppercase()
        } else {
            bytes[i].to_ascii_lowercase()
        });
        i += 1;
    }
    out
}

pub(super) fn fullwidth_case(bytes: &[u8], upper: bool, codec: yu_format::Codec) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if codec == yu_format::Codec::Cp932 && i + 1 < bytes.len() && bytes[i] == 0x82 {
            let t = bytes[i + 1];
            let mapped = if upper && (0x81..=0x9A).contains(&t) {
                Some(0x82u8)
            } else if !upper && (0x60..=0x79).contains(&t) {
                Some(0x81u8)
            } else {
                None
            };
            if let Some(marker) = mapped {
                let tt = if marker == 0x82 {
                    0x60 + (t - 0x81)
                } else {
                    0x81 + (t - 0x60)
                };
                out.push(0x82);
                out.push(tt);
                i += 2;
                continue;
            }
        }
        let step = codec.char_len_at(bytes, i);
        if step == 2 {
            out.extend_from_slice(&bytes[i..i + step]);
            i += step;
            continue;
        }
        let b = bytes[i];
        out.push(if upper {
            b.to_ascii_uppercase()
        } else {
            b.to_ascii_lowercase()
        });
        i += 1;
    }
    out
}

pub(super) fn into_str_bytes(v: Value) -> Result<Vec<u8>, yu_log::Diag> {
    match v {
        Value::Str(bytes) => Ok(bytes),
        other => match other.cast_to_str()? {
            Value::Str(bytes) => Ok(bytes),
            _ => Ok(Vec::new()),
        },
    }
}

pub(super) fn button_family_rest(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("_KEY_").or_else(|| name.strip_prefix("_MOUSE_"))?;
    let excluded = matches!(rest, "LAST" | "X" | "Y")
        || rest
            .strip_suffix(['0', '1', '2', '3'])
            .map(|base| matches!(base, "X" | "Y"))
            .unwrap_or(false)
        || rest.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(true);
    (!excluded).then_some(rest)
}

pub(super) fn cp932_lossy(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut s = String::with_capacity(bytes.len());
    for &b in bytes {
        if (0x20..0x7F).contains(&b) {
            s.push(b as char);
        } else {
            let _ = write!(s, "\\x{b:02x}");
        }
    }
    s
}

pub(super) fn flat_indices(dims: &[usize], flat: usize) -> Vec<i64> {
    if dims.is_empty() {
        return Vec::new();
    }
    let mut idx = vec![0i64; dims.len()];
    let mut rest = flat;
    for k in (0..dims.len()).rev() {
        let dim = dims[k].max(1);
        idx[k] = (rest % dim) as i64;
        rest /= dim;
    }
    idx
}

pub(super) fn parse_csv_cells(bytes: &[u8], codec: yu_format::Codec) -> Vec<Vec<u8>> {
    parse_csv_cells_lined(bytes, codec)
        .into_iter()
        .map(|(_, cell)| cell)
        .collect()
}

pub(super) fn parse_csv_cells_lined(bytes: &[u8], codec: yu_format::Codec) -> Vec<(u32, Vec<u8>)> {
    let mut buf = Vec::with_capacity(bytes.len() + 2);
    buf.extend_from_slice(bytes);
    buf.extend_from_slice(b"\r\n");
    let mut cells = Vec::new();
    let mut pos = 0usize;
    let mut field_start = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut seen_nonspace = false;
    let mut empty = true;
    let mut saw_comma = false;
    let mut line = 1u32;
    while pos < buf.len() {
        let ch = buf[pos];
        if ch == b',' && !in_double && !in_single {
            cells.push((line, buf[field_start..pos].to_vec()));
            pos += 1;
            field_start = pos;
            seen_nonspace = false;
            empty = false;
            saw_comma = true;
            continue;
        }
        if ch == b'\r' || ch == b'\n' {
            let advance = if ch == b'\r' && buf.get(pos + 1) == Some(&b'\n') {
                2
            } else {
                1
            };
            if saw_comma {
                cells.push((line, buf[field_start..pos].to_vec()));
            } else if empty {
                cells.push((line, Vec::new()));
            }
            pos += advance;
            field_start = pos;
            in_double = false;

            seen_nonspace = false;
            empty = true;
            saw_comma = false;
            line += 1;
            continue;
        }
        if ch == b'"' {
            in_double = !in_double;
            pos += 1;
            continue;
        }
        if ch == b'\'' {
            in_single = !in_single;
            pos += 1;
            continue;
        }
        if !in_double && !in_single && !seen_nonspace && (ch == b' ' || ch == b'\t') {
            pos += 1;
            field_start = pos;
            continue;
        }
        pos += codec.char_len_at(&buf, pos);
        seen_nonspace = true;
        empty = false;
    }
    cells
}

pub(super) fn count_csv_cells_0466(bytes: &[u8], codec: yu_format::Codec, line: Option<i64>) -> usize {
    let target = line.filter(|n| *n > 0);
    let mut count = 0usize;
    let mut pos = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut seen = false;
    let mut cur = 1i64;
    let hit = |ln: i64| target.is_none_or(|t| t == ln);
    while pos < bytes.len() {
        let ch = bytes[pos];
        if ch == b',' && !in_double && !in_single {
            if hit(cur) {
                count += 1;
            }
            pos += 1;
            seen = true;
            continue;
        }
        if ch == b'\r' || ch == b'\n' {
            let advance = if ch == b'\r' && bytes.get(pos + 1) == Some(&b'\n') {
                2
            } else {
                1
            };
            if seen && hit(cur) {
                count += 1;
            }
            pos += advance;
            in_double = false;

            seen = false;
            cur += 1;
            continue;
        }
        if ch == b'"' {
            in_double = !in_double;
            pos += 1;
            continue;
        }
        if ch == b'\'' {
            in_single = !in_single;
            pos += 1;
            continue;
        }
        if !in_double && !in_single && !seen && (ch == b' ' || ch == b'\t') {
            pos += 1;
            continue;
        }
        pos += codec.char_len_at(bytes, pos);
        seen = true;
    }
    if seen && hit(cur) {
        count += 1;
    }
    count
}

pub(super) fn csv_line_count_0466(bytes: &[u8]) -> usize {
    let mut lines = 1usize;
    let mut pos = 0usize;
    while pos < bytes.len() {
        match bytes[pos] {
            b'\r' => {
                pos += if bytes.get(pos + 1) == Some(&b'\n') { 2 } else { 1 };
                lines += 1;
            }
            b'\n' => {
                pos += 1;
                lines += 1;
            }
            _ => pos += 1,
        }
    }
    lines
}

pub(super) fn count_csv_cells(bytes: &[u8], codec: yu_format::Codec) -> usize {
    let mut count = 0usize;
    let mut pos = 0usize;
    let mut in_double = false;
    let mut in_single = false;
    let mut seen = false;
    while pos < bytes.len() {
        let ch = bytes[pos];
        if ch == b',' && !in_double && !in_single {
            count += 1;
            pos += 1;
            seen = true;
            continue;
        }
        if ch == b'\r' || ch == b'\n' {
            let advance = if ch == b'\r' && bytes.get(pos + 1) == Some(&b'\n') {
                2
            } else {
                1
            };
            if seen {
                count += 1;
            }
            pos += advance;
            in_double = false;

            seen = false;
            continue;
        }
        if ch == b'"' {
            in_double = !in_double;
            pos += 1;
            continue;
        }
        if ch == b'\'' {
            in_single = !in_single;
            pos += 1;
            continue;
        }
        if !in_double && !in_single && !seen && (ch == b' ' || ch == b'\t') {
            pos += 1;
            continue;
        }
        pos += codec.char_len_at(bytes, pos);
        seen = true;
    }
    count
}

pub(super) fn domain_of(name: &str) -> Domain {
    if name.starts_with("CG") {
        Domain::Graphics
    } else if name.starts_with("SOUND") || name == "CDDA" || name == "MIDI" || name == "MIDIEND" || name == "MIDIINFO" {
        Domain::Sound
    } else if name == "SAVE" || name == "LOAD" || name.starts_with("SAVEINFO") || name == "SAVEEND" {
        Domain::Save
    } else if name.starts_with("FILE") {
        Domain::File
    } else if name.starts_with("MENU") {
        Domain::Menu
    } else if name.starts_with("WINDOW") {
        Domain::Window
    } else if name.starts_with("MOVIE") {
        Domain::Movie
    } else if name.starts_with("FLASH") {
        Domain::Flash
    } else if name.starts_with("EMOTE") {
        Domain::Emote
    } else if name.starts_with("SYSTEM") || name == "INPUT" || name == "MOUSE" {
        Domain::System
    } else if name.starts_with("FONT") {
        Domain::Graphics
    } else {
        Domain::Other
    }
}

pub(super) fn math3d_project(
    lno: i64,
    lbg: i64,
    parent: i64,
    wsx: f64,
    wsy: f64,
    tip: i64,
    pos_scale: f64,
    f: &dyn Fn(i64) -> f64,
) -> (f64, f64, f64, f64) {
    let cam_x = f(3) * pos_scale + f(28);
    let cam_y = f(4) * pos_scale + f(29);
    let cam_z = f(5) + f(30);
    let def_z = f(27);
    let mx = f(20) / 100.0;
    let my = f(21) / 100.0;
    if tip != 0 {
        let x = f(13) * pos_scale - f(18) * f(16) / 100.0;
        let y = f(14) * pos_scale - f(19) * f(17) / 100.0;
        return (x, y, f(16), f(17));
    }

    let z_bg = ((cam_z + def_z - f(8)) / 100.0).exp2();
    let mut z_layer = ((cam_z + def_z - f(15)) / 100.0).exp2();
    let mut x = ((f(6) - f(9)) - cam_x * mx) * z_bg + f(11) * mx + wsx * 0.5;
    let mut y = f(12) * my + wsy * 0.5 + ((f(7) - f(10)) - cam_y * my) * z_bg;
    if lno != lbg {
        let bx = f(9) * z_bg + x;
        let by = y + f(10) * z_bg;
        if parent == 0 {
            x = bx + (f(13) * pos_scale * mx - f(18)) * z_layer;
            y = by + (f(14) * pos_scale * my - f(19)) * z_layer;
        } else {
            z_layer = ((cam_z + def_z - f(24)) / 100.0).exp2();
            x = bx + (((f(13) + f(22)) * pos_scale * mx - f(18)) - f(25)) * z_layer;
            y = by + (((f(14) + f(23)) * pos_scale * my - f(19)) - f(26)) * z_layer;
        }
    }
    x += f(18) * (100.0 - f(16)) * z_layer / 100.0;
    y += f(19) * (100.0 - f(17)) * z_layer / 100.0;
    (x, y, f(16) * z_layer, f(17) * z_layer)
}

#[cfg(test)]
mod varact_tests {
    use super::{copy_chars, cut_chars};
    use yu_format::Codec;

    #[test]
    fn copy_and_cut_follow_one_based_codec_boundaries() {
        for codec in Codec::ALL {
            let sample: &[u8] = match codec {
                Codec::Utf8 => "A日b文😀".as_bytes(),
                Codec::Gbk => b"A\xc4\xe3b\xba\xc3\xbc",
                _ => b"A\x82\xa0b\x82\xa2\x82",
            };
            for n in 0..=sample.len() {
                let bytes = &sample[..n];
                let mut offsets = vec![0];
                while offsets.last().copied().unwrap() < n {
                    let offset = *offsets.last().unwrap();
                    offsets.push((offset + codec.char_len_at(bytes, offset)).min(n));
                }
                for pos in 0usize..=n + 2 {
                    for len in (0..=n + 2).chain([usize::MAX]) {
                        let start = pos.saturating_sub(1).min(offsets.len() - 1);
                        let end = start.saturating_add(len).min(offsets.len() - 1);
                        let range = offsets[start]..offsets[end];
                        assert_eq!(copy_chars(bytes, pos, len, codec), &bytes[range.clone()]);
                        let mut expected = bytes.to_vec();
                        expected.drain(range);
                        assert_eq!(cut_chars(bytes, pos, len, codec), expected);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod window_ops_tests {
    use super::compose_window_arg;
    use crate::value::Value;

    #[test]
    fn plus_and_minus_operators_are_distinct() {
        assert_eq!(
            compose_window_arg(1, Value::Int(8)),
            (Value::Int(8), true),
            "+= is a positive increment"
        );
        assert_eq!(
            compose_window_arg(2, Value::Int(8)),
            (Value::Int(-8), true),
            "-= must negate"
        );
        assert_eq!(
            compose_window_arg(2, Value::Float(2.5)),
            (Value::Float(-2.5), true),
            "-= negates floats the same way"
        );
        assert_eq!(
            compose_window_arg(0, Value::Int(256)),
            (Value::Int(256), false),
            "plain assignment sets no increment flag"
        );
    }
}

#[cfg(test)]
mod image_extension_tests {
    use super::has_image_extension;

    #[test]
    fn cp932_trail_backslash_is_not_a_path_separator() {
        assert!(has_image_extension(b"cg/\x83\x5c.png"));
        assert!(has_image_extension(b"cg\\\x83\x5c.png"));
        assert!(!has_image_extension(b"cg/\x83\x5c"));
    }

    #[test]
    fn leading_dot_is_not_an_extension() {
        assert!(!has_image_extension(b"cg/.hidden"));
        assert!(has_image_extension(b"cg/a.png"));
        assert!(!has_image_extension(b"cg/a"));
    }

    #[test]
    fn trail_backslash_never_splits_last_component() {
        for lead in (0x81u8..=0x9f).chain(0xe0..=0xfc) {
            let mut key = b"cg/".to_vec();
            key.push(lead);
            key.push(0x5c);
            assert!(!has_image_extension(&key), "lead={lead:#04x}");
            key.extend_from_slice(b".png");
            assert!(has_image_extension(&key), "lead={lead:#04x}");
        }
    }
}

#[cfg(test)]
mod csv_parse_tests {
    use super::{count_csv_cells, count_csv_cells_0466, csv_line_count_0466, parse_csv_cells, parse_csv_cells_lined};
    use yu_format::Codec;

    #[test]
    fn comma_inside_quotes_is_not_a_separator() {
        let cells = parse_csv_cells(b"a,\"b,c\"\r\n", Codec::Cp932);
        assert_eq!(cells, vec![b"a".to_vec(), b"\"b,c\"".to_vec(), Vec::new()]);
    }

    #[test]
    fn newline_terminates_even_inside_quotes() {
        let cells = parse_csv_cells(b"a,\"b\nc\"\r\n", Codec::Cp932);
        assert_eq!(
            cells,
            vec![b"a".to_vec(), b"\"b".to_vec(), Vec::new()],
            "a newline inside quotes still breaks the line; the second line without a comma is dropped"
        );
    }

    #[test]
    fn single_quote_state_persists_across_lines() {
        let cells = parse_csv_cells(b"a,'b\r\nc,d\r\n", Codec::Cp932);
        assert_eq!(
            cells,
            vec![b"a".to_vec(), b"'b".to_vec(), Vec::new()],
            "an unclosed quote means the second line's comma does not split"
        );
    }

    #[test]
    fn csvinfo_does_not_count_unterminated_last_cell() {
        assert_eq!(count_csv_cells(b"a,b\r\nc,d", Codec::Cp932), 3);
        assert_eq!(count_csv_cells(b"a,\"b,c\"\r\n", Codec::Cp932), 2);
    }

    #[test]
    fn lined_cells_carry_one_based_line_numbers() {
        let cells = parse_csv_cells_lined(b"a,b\r\nc,d\r\n", Codec::Cp932);
        assert_eq!(
            cells,
            vec![
                (1, b"a".to_vec()),
                (1, b"b".to_vec()),
                (2, b"c".to_vec()),
                (2, b"d".to_vec()),
                (3, Vec::new()),
            ]
        );
    }

    #[test]
    fn csvinfo_0466_counts_eof_cell_and_filters_line() {
        assert_eq!(count_csv_cells_0466(b"a,b\r\nc,d", Codec::Cp932, None), 4);
        assert_eq!(count_csv_cells_0466(b"a,b\r\nc,d", Codec::Cp932, Some(1)), 2);
        assert_eq!(count_csv_cells_0466(b"a,b\r\nc,d", Codec::Cp932, Some(2)), 2);
        assert_eq!(count_csv_cells_0466(b"a,b\r\nc,d", Codec::Cp932, Some(3)), 0);

        assert_eq!(count_csv_cells_0466(b"a\r\n\r\n", Codec::Cp932, None), 1);
    }

    #[test]
    fn csvinfo_0466_line_count_counts_all_newlines() {
        assert_eq!(csv_line_count_0466(b""), 1);
        assert_eq!(csv_line_count_0466(b"a,b"), 1);
        assert_eq!(csv_line_count_0466(b"a,b\r\n"), 2);
        assert_eq!(csv_line_count_0466(b"a,b\r\nc,d"), 2);
        assert_eq!(csv_line_count_0466(b"a,\"b\nc\""), 2);
    }
}
