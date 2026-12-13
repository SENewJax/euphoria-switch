pub mod flag {

    pub const HALF: u8 = b'1';

    pub const FULL: u8 = b'2';

    pub const RETURN: u8 = b'R';

    pub const PAGE: u8 = b'P';

    pub const CLICK_RETURN: u8 = b'r';

    pub const CLICK_PAGE: u8 = b'p';

    pub const CLICK: u8 = b'C';

    pub const END: u8 = b'E';
}

pub const KINSOKU_LINE_END: [[u8; 2]; 3] = [[0x81, 0x75], [0x81, 0x77], [0x81, 0x69]];

pub const KINSOKU_LINE_START: [[u8; 2]; 23] = [
    [0x82, 0x9f],
    [0x82, 0xa1],
    [0x82, 0xa3],
    [0x82, 0xa5],
    [0x82, 0xa7],
    [0x82, 0xe1],
    [0x82, 0xe3],
    [0x82, 0xe5],
    [0x82, 0xc1],
    [0x83, 0x40],
    [0x83, 0x42],
    [0x83, 0x44],
    [0x83, 0x46],
    [0x83, 0x48],
    [0x83, 0x83],
    [0x83, 0x85],
    [0x83, 0x87],
    [0x83, 0x62],
    [0x81, 0x42],
    [0x81, 0x41],
    [0x81, 0x76],
    [0x81, 0x78],
    [0x81, 0x6a],
];

pub const KINSOKU_PAIR_HEAD: [u8; 2] = [0x81, 0x49];

pub const KINSOKU_PAIR_TAIL: [u8; 2] = [0x81, 0x48];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextCell {
    pub width: i16,

    pub height: i16,

    pub delay: i16,

    pub fg: u32,

    pub bg: u32,

    pub antialias: u8,

    pub gradation: u8,

    pub bold: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextFontState {
    pub sx: i32,
    pub sy: i32,
    pub color: u32,
    pub color2: u32,
    pub antialias: u8,
    pub gradation: u8,
    pub bold: u8,
    pub draw_mode: u8,
    pub bno: u8,
}

impl Default for TextFontState {
    fn default() -> Self {
        Self {
            sx: 0x14,
            sy: 0x14,
            color: 0x00FF_FFFF,
            color2: 0x00FF_FFFF,
            antialias: 1,
            gradation: 0,
            bold: 0,
            draw_mode: 0,
            bno: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextGlyphStyle {
    pub fg: u32,
    pub bg: u32,
    pub antialias: bool,
    pub gradation: u8,
    pub bold: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextGlyphDraw {
    pub codec: yu_format::Codec,

    pub bytes: smallvec::SmallVec<[u8; 2]>,

    pub full: bool,

    pub x: i64,
    pub y: i64,

    pub width: i16,
    pub height: i16,

    pub style: TextGlyphStyle,

    pub draw_mode: u8,

    pub bno: u8,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextStep {
    Glyph(TextGlyphDraw),
    PageClear,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextState {
    pub codec: yu_format::Codec,

    pub layer_id: Vec<u8>,

    pub bytes: Vec<u8>,

    pub flags: Vec<u8>,

    pub cells: Vec<TextCell>,

    pub font: TextFontState,

    pub output_mode: u8,

    pub wait_ms: i64,

    pub autoreturn: i64,

    pub autopage: i64,

    pub autoclick: i64,

    pub click: bool,

    pub clear_pending: bool,

    pub clear_seq: u64,

    pub page_clear_seq: u64,

    pub reveal_flags: usize,

    pub reveal_bytes: usize,

    pub timer_reset: bool,

    pub skip_mode: bool,

    pub cursor_x: i64,
    pub cursor_y: i64,

    pub click_buttons: [i64; 4],

    pub skip_buttons: [i64; 4],

    window: Option<(i64, i64)>,

    last_char_ms: u32,

    steps: Vec<TextStep>,
}

impl Default for TextState {
    fn default() -> Self {
        Self {
            codec: yu_format::Codec::Cp932,
            layer_id: Vec::new(),
            bytes: Vec::new(),
            flags: Vec::new(),
            cells: Vec::new(),
            font: TextFontState::default(),

            output_mode: 1,
            wait_ms: 0,
            autoreturn: 1,
            autopage: 1,
            autoclick: 1,
            click: false,
            clear_pending: false,
            clear_seq: 0,
            page_clear_seq: 0,
            reveal_flags: 0,
            reveal_bytes: 0,
            timer_reset: true,
            skip_mode: false,
            cursor_x: 0,
            cursor_y: 0,

            click_buttons: [1, 13, 0x3ff, 0x3ff],
            skip_buttons: [17, 0x3ff, 0x3ff, 0x3ff],
            window: None,
            last_char_ms: 0,
            steps: Vec::new(),
        }
    }
}

impl TextState {
    #[must_use]
    pub fn with_codec(codec: yu_format::Codec) -> Self {
        Self {
            codec,
            ..Self::default()
        }
    }

    #[must_use]
    pub fn window(&self) -> Option<(i64, i64)> {
        self.window
    }

    pub fn set_window(&mut self, size: Option<(i64, i64)>) {
        self.window = size;
    }

    #[must_use]
    pub fn steps_len(&self) -> usize {
        self.steps.len()
    }

    #[must_use]
    pub fn steps(&self) -> &[TextStep] {
        &self.steps
    }

    #[must_use]
    pub fn text_frame(&self, since: usize) -> TextFrame {
        let mut frame = TextFrame::default();
        self.write_frame(&mut frame, since);
        frame
    }

    /// Reuse the consumer's buffers. Only glyph steps are append-only within
    /// a page. A pending text clear or a control byte can change either byte
    /// stream without advancing the glyph count or changing the page.
    pub fn update_text_frame(&self, frame: &mut TextFrame) {
        let same_page = frame.page_clear_seq == self.page_clear_seq && frame.layer_id == self.layer_id;
        let since = if same_page { frame.total_steps } else { 0 };
        self.write_frame(frame, since);
    }

    fn write_frame(&self, frame: &mut TextFrame, since: usize) {
        let since = since.min(self.steps.len());
        if frame.layer_id != self.layer_id {
            frame.layer_id.clone_from(&self.layer_id);
        }
        if frame.bytes != self.bytes {
            frame.bytes.clone_from(&self.bytes);
        }
        if frame.flags != self.flags {
            frame.flags.clone_from(&self.flags);
        }
        frame.output_mode = self.output_mode;
        frame.page_clear_seq = self.page_clear_seq;
        frame.cursor_x = self.cursor_x;
        frame.cursor_y = self.cursor_y;
        frame.click = self.click;
        frame.font = self.font;
        frame.first_step = since;
        frame.total_steps = self.steps.len();
        frame.steps.clear();
        frame.steps.extend_from_slice(&self.steps[since..]);
    }

    pub fn append_text(&mut self, bytes: &[u8]) {
        self.append_text_with_codec(self.codec, bytes);
    }

    #[must_use]
    pub fn fold_text_out_bytes(codec: yu_format::Codec, bytes: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bytes.len());
        let mut i = 0usize;
        while i < bytes.len() {
            let width = if codec == yu_format::Codec::Utf8 {
                codec.unit_len_at(bytes, i).max(1)
            } else {
                1 + usize::from(codec.is_lead(bytes[i]))
            };
            let end = (i + width).min(bytes.len());
            let b = bytes[i];
            if width > 1 {
                out.extend_from_slice(&bytes[i..end]);
            } else {
                out.push(if (0x20..=0x7E).contains(&b) { b } else { 0x20 });
            }
            i = end;
        }
        out
    }

    pub fn append_text_with_codec(&mut self, codec: yu_format::Codec, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.bytes.extend_from_slice(bytes);
        let wait = self.wait_ms as i32;
        let mut i = 0;
        while i < bytes.len() {
            let unit_len = if codec == yu_format::Codec::Utf8 {
                codec.unit_len_at(bytes, i).max(1)
            } else {
                1 + usize::from(codec.is_lead(bytes[i]))
            };
            let lead = unit_len > 1;
            let delay = if lead { wait } else { wait / 2 };
            self.flags.push(if lead { flag::FULL } else { flag::HALF });
            self.cells.push(TextCell {
                width: self.font.sx.clamp(0, 0x100) as i16,
                height: self.font.sy.clamp(0, 0x100) as i16,
                delay: delay as i16,
                fg: self.font.color,
                bg: self.font.color2,
                antialias: self.font.antialias,
                gradation: self.font.gradation,
                bold: self.font.bold,
            });
            i += unit_len;
        }
    }

    pub fn push_flag(&mut self, byte: u8) {
        self.flags.push(byte);
        self.cells.push(TextCell::default());
    }

    pub fn push_flag_sized(&mut self, byte: u8) {
        self.flags.push(byte);
        self.cells.push(TextCell {
            width: self.font.sx.clamp(0, 0x100) as i16,
            height: self.font.sy.clamp(0, 0x100) as i16,
            ..TextCell::default()
        });
    }

    pub fn reset_surface_epoch(&mut self) {
        self.page_clear_seq = self.page_clear_seq.wrapping_add(1);
        self.steps.clear();
    }

    pub fn clear(&mut self) {
        self.reset_pending();
        self.clear_pending = false;
        self.clear_seq = self.clear_seq.wrapping_add(1);
    }

    pub fn consume_clear_request(&mut self) {
        if self.clear_pending {
            self.reset_pending();
            self.clear_pending = false;
        }
    }

    fn reset_pending(&mut self) {
        self.bytes.clear();
        self.flags.clear();
        self.cells.clear();
        self.reveal_flags = 0;
        self.reveal_bytes = 0;
        self.timer_reset = true;
    }

    #[must_use]
    pub fn line_complete(&self) -> bool {
        self.reveal_flags >= self.flags.len()
    }

    pub fn advance_reveal(&mut self, now_ms: u32, click: bool, skip: bool) -> Option<u8> {
        if self.output_mode != 1 {
            return None;
        }

        self.window?;
        self.apply_advance(skip);
        let bad = self.layout(now_ms);
        self.apply_advance(click || skip);
        if bad.is_none() && self.line_complete() && self.reveal_flags > 0 {
            self.clear_pending = true;
        }
        bad
    }

    fn apply_advance(&mut self, advance: bool) {
        if !advance {
            return;
        }
        if self.click {
            self.timer_reset = true;
            self.click = false;
            self.reveal_flags = self.reveal_flags.saturating_add(1);
        } else if !self.line_complete() {
            self.skip_mode = true;
        }
    }

    fn layout(&mut self, now_ms: u32) -> Option<u8> {
        loop {
            if self.reveal_flags >= self.flags.len() {
                self.skip_mode = false;
                return None;
            }
            if self.timer_reset {
                self.timer_reset = false;
                self.last_char_ms = now_ms;
            }
            let idx = self.reveal_flags;
            match self.flags[idx] {
                flag::HALF | flag::FULL => {
                    if !self.timing_gate(now_ms) {
                        return None;
                    }
                    if self.wrap_or_stop() {
                        self.reveal_flags += 1;
                        continue;
                    }
                    if !self.draw_current() {
                        return None;
                    }
                    self.reveal_flags += 1;
                }

                flag::CLICK => {
                    self.click = true;
                    self.skip_mode = false;
                    return None;
                }

                flag::END => self.reveal_flags += 1,

                flag::PAGE | flag::CLICK_PAGE => {
                    self.cursor_x = 0;
                    self.cursor_y = 0;
                    self.page_clear_seq = self.page_clear_seq.wrapping_add(1);
                    self.steps.clear();
                    self.steps.push(TextStep::PageClear);
                    self.reveal_flags += 1;
                }

                flag::RETURN | flag::CLICK_RETURN => {
                    self.cursor_x = 0;
                    self.cursor_y += i64::from(self.cell(idx).height);
                    self.reveal_flags += 1;
                }
                other => return Some(other),
            }
        }
    }

    fn timing_gate(&mut self, now_ms: u32) -> bool {
        if self.skip_mode || self.reveal_bytes == 0 {
            return true;
        }
        let delay = i32::from(self.cell(self.reveal_flags).delay) as u32;
        if now_ms.wrapping_sub(self.last_char_ms) < delay {
            return false;
        }
        self.last_char_ms = self.last_char_ms.wrapping_add(delay);
        true
    }

    fn cell(&self, idx: usize) -> TextCell {
        self.cells.get(idx).copied().unwrap_or_default()
    }

    fn bytes_at(&self, off: usize) -> [u8; 2] {
        [
            self.bytes.get(off).copied().unwrap_or(0),
            self.bytes.get(off.wrapping_add(1)).copied().unwrap_or(0),
        ]
    }

    fn advance(cell: &TextCell, full: bool) -> i64 {
        let sx = i64::from(cell.width.max(0));
        if full {
            sx
        } else {
            sx / 2
        }
    }

    fn glyph_style(cell: &TextCell) -> TextGlyphStyle {
        TextGlyphStyle {
            fg: cell.fg,
            bg: cell.bg,
            antialias: cell.antialias != 0,
            gradation: cell.gradation,
            bold: cell.bold != 0,
        }
    }

    fn draw_span(&mut self, len: usize, style_idx: usize) -> bool {
        let start = self.reveal_bytes;
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        if end > self.bytes.len() {
            return false;
        }

        let full = len > 1;
        let cell = self.cell(style_idx);
        let mut bytes = smallvec::SmallVec::new();
        bytes.extend_from_slice(&self.bytes[start..end]);
        self.steps.push(TextStep::Glyph(TextGlyphDraw {
            codec: self.codec,
            bytes,
            full,
            x: self.cursor_x,
            y: self.cursor_y,
            width: cell.width,
            height: cell.height,
            style: Self::glyph_style(&cell),
            draw_mode: self.font.draw_mode,
            bno: self.font.bno,
        }));
        self.cursor_x += Self::advance(&cell, full);
        self.reveal_bytes = end;
        true
    }

    fn draw_current(&mut self) -> bool {
        let idx = self.reveal_flags;

        let len = if self.codec == yu_format::Codec::Utf8 {
            self.codec.unit_len_at(&self.bytes, self.reveal_bytes).max(1)
        } else {
            1 + usize::from(self.flags[idx] == flag::FULL)
        };
        self.draw_span(len, idx)
    }

    fn wrap_or_stop(&mut self) -> bool {
        let Some((win_w, win_h)) = self.window else {
            return true;
        };
        let idx = self.reveal_flags;
        if self.reveal_bytes > self.bytes.len() {
            self.reveal_bytes = self.bytes.len();
        }
        let cur = self.cell(idx);
        let next_h = i64::from(self.cell(idx.saturating_add(1)).height);

        if win_h <= self.cursor_y + 2 + next_h {
            self.reveal_bytes = self.bytes.len();
            return true;
        }

        let w = if self.codec == yu_format::Codec::Utf8 {
            Self::advance(&cur, self.flags[idx] == flag::FULL).max(0)
        } else {
            i64::from(cur.width)
        };
        if self.cursor_x + 2 + w >= win_w {
            return self.wrap_line(idx);
        }
        if self.cursor_x + 2 + 2 * w < win_w {
            if win_w <= self.cursor_x + 2 + 4 * w && self.flags[idx] == flag::FULL {
                if self.bytes_at(self.reveal_bytes) == KINSOKU_PAIR_HEAD
                    && self.flags.get(idx + 2) == Some(&flag::FULL)
                    && self.bytes_at(self.reveal_bytes + 2) == KINSOKU_PAIR_TAIL
                {
                    let _ = self.draw_span(2, idx);
                    let _ = self.draw_span(2, idx);
                    return true;
                }
                if KINSOKU_LINE_END.contains(&self.bytes_at(self.reveal_bytes)) {
                    return self.wrap_line(idx);
                }
            }
            return false;
        }

        if self.flags[idx] == flag::FULL && KINSOKU_LINE_START.contains(&self.bytes_at(self.reveal_bytes)) {
            let _ = self.draw_span(2, idx);
            return true;
        }
        self.wrap_line(idx)
    }

    fn wrap_line(&mut self, idx: usize) -> bool {
        let Some((_, win_h)) = self.window else {
            return true;
        };
        self.cursor_x = 0;
        self.cursor_y += i64::from(self.cell(idx).height);
        let next_h = i64::from(self.cell(idx.saturating_add(1)).height);
        if win_h <= self.cursor_y + 2 + next_h {
            self.reveal_bytes = self.bytes.len();
            return true;
        }
        false
    }

    pub fn set_output_mode(&mut self, v: i64) {
        self.output_mode = v as u8;
    }

    pub fn set_button(slot: &mut i64, v: i64) {
        *slot = if v == 0 { 0x3ff } else { v };
    }

    #[must_use]
    pub fn font_param(&self, name: &str) -> Option<i64> {
        Some(match name {
            "SX" => i64::from(self.font.sx),
            "SY" => i64::from(self.font.sy),
            "COLOR" => i64::from(self.font.color),
            "COLOR2" => i64::from(self.font.color2),
            "ANTIALIASING" => i64::from(self.font.antialias),
            "GRADATION" => i64::from(self.font.gradation),
            "BOLD" => i64::from(self.font.bold),
            "DRAWMODE" => i64::from(self.font.draw_mode),
            "BNO" => i64::from(self.font.bno),
            _ => return None,
        })
    }

    pub fn apply_font_param(&mut self, name: &str, value: i64) {
        match name {
            "SX" => self.font.sx = value.clamp(0, 0x100) as i32,
            "SY" => self.font.sy = value.clamp(0, 0x100) as i32,
            "COLOR" => self.font.color = (value as u32) & 0x00FF_FFFF,
            "COLOR2" => self.font.color2 = (value as u32) & 0x00FF_FFFF,
            "ANTIALIASING" => self.font.antialias = value as u8,
            "GRADATION" => self.font.gradation = value.clamp(0, 8) as u8,
            "BOLD" => self.font.bold = value as u8,
            "DRAWMODE" => self.font.draw_mode = value.clamp(0, 1) as u8,
            "BNO" => self.font.bno = value as u8,
            _ => {}
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextFrame {
    pub layer_id: Vec<u8>,
    pub output_mode: u8,
    pub page_clear_seq: u64,
    pub cursor_x: i64,
    pub cursor_y: i64,
    pub click: bool,

    pub bytes: Vec<u8>,
    pub flags: Vec<u8>,

    pub font: TextFontState,
    pub first_step: usize,
    pub total_steps: usize,
    pub steps: Vec<TextStep>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextSnapshot {
    pub layer_id: Vec<u8>,
    pub bytes: Vec<u8>,
    pub flags: Vec<u8>,
    pub cells: Vec<TextCell>,
    pub font: TextFontState,

    pub codec: yu_format::Codec,
    pub output_mode: u8,
    pub wait_ms: i64,
    pub autoreturn: i64,
    pub autopage: i64,
    pub autoclick: i64,
    pub click: bool,
    pub clear_pending: bool,
    pub clear_seq: u64,
    pub page_clear_seq: u64,

    pub reveal_flags: usize,

    pub reveal_bytes: usize,

    pub skip_mode: bool,
    pub cursor_x: i64,
    pub cursor_y: i64,
    pub click_buttons: [i64; 4],
    pub skip_buttons: [i64; 4],
    pub window: Option<(i64, i64)>,
}

impl From<&TextState> for TextSnapshot {
    fn from(s: &TextState) -> Self {
        Self {
            layer_id: s.layer_id.clone(),
            bytes: s.bytes.clone(),
            flags: s.flags.clone(),
            cells: s.cells.clone(),
            font: s.font,
            codec: s.codec,
            output_mode: s.output_mode,
            wait_ms: s.wait_ms,
            autoreturn: s.autoreturn,
            autopage: s.autopage,
            autoclick: s.autoclick,
            click: s.click,
            clear_pending: s.clear_pending,
            clear_seq: s.clear_seq,
            page_clear_seq: s.page_clear_seq,
            reveal_flags: s.reveal_flags,
            reveal_bytes: s.reveal_bytes,
            skip_mode: s.skip_mode,
            cursor_x: s.cursor_x,
            cursor_y: s.cursor_y,
            click_buttons: s.click_buttons,
            skip_buttons: s.skip_buttons,
            window: s.window,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_window(w: i64, h: i64) -> TextState {
        let mut t = TextState::default();
        t.set_window(Some((w, h)));
        t
    }

    #[test]
    fn text_frame_reuses_storage_without_losing_control_or_page_changes() {
        let mut state = with_window(640, 480);
        state.layer_id = b"text".to_vec();
        state.append_text(b"Hi");
        state.steps.push(TextStep::PageClear);
        let mut frame = TextFrame::default();
        state.update_text_frame(&mut frame);
        assert_eq!(frame, state.text_frame(0));
        let storage = (frame.layer_id.as_ptr(), frame.bytes.as_ptr(), frame.flags.as_ptr());
        state.update_text_frame(&mut frame);
        assert_eq!(
            storage,
            (frame.layer_id.as_ptr(), frame.bytes.as_ptr(), frame.flags.as_ptr())
        );
        assert_eq!(frame, state.text_frame(1));
        state.font.bold = 1;
        state.cursor_x = 12;
        state.click = true;
        state.flags[0] = flag::FULL;
        state.bytes[1] = b'o';
        state.update_text_frame(&mut frame);
        assert_eq!(frame, state.text_frame(1));
        assert_eq!(frame.flags, state.flags);
        assert_eq!(frame.bytes, b"Ho");
        state.clear();
        state.update_text_frame(&mut frame);
        assert!(frame.bytes.is_empty() && frame.flags.is_empty());
        state.layer_id = b"next".to_vec();
        state.update_text_frame(&mut frame);
        assert_eq!(frame.steps, [TextStep::PageClear]);
        state.reset_surface_epoch();
        state.steps.push(TextStep::PageClear);
        state.update_text_frame(&mut frame);
        assert_eq!(frame.first_step, 0);
        assert_eq!(frame.steps, [TextStep::PageClear]);
    }

    #[test]
    fn append_text_flags_and_cells_match_cp932() {
        let mut t = TextState::default();
        t.font.sx = 24;
        t.font.sy = 30;
        t.font.color = 0x11_2233;
        t.font.color2 = 0x44_5566;
        t.font.antialias = 1;
        t.font.gradation = 3;
        t.font.bold = 1;
        t.wait_ms = 15;

        t.append_text(b"A\x82\xB1B");
        assert_eq!(t.bytes, b"A\x82\xB1B");
        assert_eq!(t.flags, vec![flag::HALF, flag::FULL, flag::HALF]);
        assert_eq!(t.cells.len(), 3);
        assert_eq!(t.cells[0].width, 24);
        assert_eq!(t.cells[0].height, 30);
        assert_eq!(t.cells[0].delay, 7, "half-width WAIT/2");
        assert_eq!(t.cells[1].delay, 15, "full-width WAIT");
        assert_eq!(t.cells[2].fg, 0x11_2233);
        assert_eq!(t.cells[2].bg, 0x44_5566);
        assert_eq!((t.cells[2].antialias, t.cells[2].gradation, t.cells[2].bold), (1, 3, 1));
    }

    #[test]
    fn legacy_fold_preserves_undecodable_pairs_and_dangling_leads() {
        for codec in [yu_format::Codec::Cp932, yu_format::Codec::Gbk, yu_format::Codec::Big5] {
            let bytes = b"A\x82\x01\x82\x7f\x82";
            assert_eq!(TextState::fold_text_out_bytes(codec, bytes), bytes, "{codec:?}");
        }
    }

    #[test]
    fn legacy_flags_and_delays_depend_on_leads_not_decodability() {
        let mut t = with_window(800, 600);
        t.wait_ms = 15;
        t.append_text(b"\x82\x01A\x82");
        assert_eq!(t.flags, b"212");
        assert_eq!(t.cells.iter().map(|cell| cell.delay).collect::<Vec<_>>(), [15, 7, 15]);
        t.advance_reveal(100, false, true);
        let glyphs: Vec<_> = t
            .steps
            .iter()
            .filter_map(|step| match step {
                TextStep::Glyph(glyph) => Some((glyph.bytes.as_slice(), glyph.full)),
                _ => None,
            })
            .collect();
        assert_eq!(glyphs, [(b"\x82\x01".as_slice(), true), (b"A".as_slice(), false)]);
        assert_eq!(
            (t.reveal_bytes, t.reveal_flags),
            (3, 2),
            "an isolated FULL has no two bytes to draw"
        );
    }

    #[test]
    fn long_ascii_text_draws_every_byte() {
        let mut t = with_window(800, 600);
        t.wait_ms = 15;
        let text = "Los textos de prueba recorren la ventana completa sin perder ningun byte: \
                    cada palabra, coma y punto debe aparecer una sola vez en el flujo de dibujo, \
                    incluso cuando la linea supera el ancho visible y el motor la divide en \
                    varios tramos consecutivos.";
        t.append_text(text.as_bytes());
        t.advance_reveal(1_000_000, false, true);
        let drawn: Vec<u8> = t
            .steps
            .iter()
            .filter_map(|step| match step {
                TextStep::Glyph(glyph) => Some(glyph.bytes.as_slice()),
                _ => None,
            })
            .flatten()
            .copied()
            .collect();
        assert_eq!(String::from_utf8_lossy(&drawn), text);
    }

    #[test]
    fn legacy_draw_keeps_flag_width_after_pair_cursor_asymmetry() {
        let mut t = with_window(45, 600);
        t.font.sx = 11;
        t.wait_ms = 15;
        t.append_text(b"\x81\x49\x81\x48\x82\xa0AB\x82\xa0C");
        t.advance_reveal(0, false, false);
        assert_eq!((t.reveal_bytes, t.reveal_flags), (4, 1));

        t.set_window(Some((800, 600)));
        t.advance_reveal(1000, false, false);
        let glyphs: Vec<_> = t
            .steps
            .iter()
            .filter_map(|step| match step {
                TextStep::Glyph(glyph) => Some((glyph.bytes.as_slice(), glyph.full)),
                _ => None,
            })
            .collect();
        assert_eq!(
            glyphs,
            [
                (b"\x81\x49".as_slice(), true),
                (b"\x81\x48".as_slice(), true),
                (b"\x82\xa0".as_slice(), true),
                (b"AB".as_slice(), true),
                (b"\x82".as_slice(), false),
                (b"\xa0".as_slice(), false),
            ]
        );
        assert_eq!((t.reveal_bytes, t.reveal_flags), (10, 5));
    }

    #[test]
    fn utf8_fold_append_and_draw_keep_two_three_four_byte_characters() {
        let text = "Aé終😀B";
        let bytes = TextState::fold_text_out_bytes(yu_format::Codec::Utf8, text.as_bytes());
        assert_eq!(bytes, text.as_bytes());
        let mut t = TextState::with_codec(yu_format::Codec::Utf8);
        t.set_window(Some((800, 600)));
        t.wait_ms = 15;
        t.append_text(&bytes);
        assert_eq!(t.flags, b"12221");
        assert_eq!(
            t.cells.iter().map(|cell| cell.delay).collect::<Vec<_>>(),
            [7, 15, 15, 15, 7]
        );
        t.advance_reveal(0, false, true);
        let glyphs: Vec<_> = t
            .steps
            .iter()
            .filter_map(|step| match step {
                TextStep::Glyph(glyph) => Some((glyph.bytes.as_slice(), glyph.full, glyph.x)),
                _ => None,
            })
            .collect();
        assert_eq!(
            glyphs,
            [
                (b"A".as_slice(), false, 0),
                ("é".as_bytes(), true, 10),
                ("終".as_bytes(), true, 30),
                ("😀".as_bytes(), true, 50),
                (b"B".as_slice(), false, 70),
            ]
        );
        assert_eq!((t.reveal_bytes, t.reveal_flags), (bytes.len(), 5));
    }

    #[test]
    fn utf8_ascii_keeps_existing_wrap_behavior() {
        let mut t = TextState::with_codec(yu_format::Codec::Utf8);
        t.set_window(Some((44, 600)));
        t.font.sx = 16;
        t.font.sy = 16;
        t.append_text(b"ABCDE");
        t.advance_reveal(0, false, false);
        let positions: Vec<_> = t
            .steps
            .iter()
            .filter_map(|step| match step {
                TextStep::Glyph(glyph) => Some((glyph.x, glyph.y)),
                _ => None,
            })
            .collect();
        assert_eq!(positions, [(0, 0), (8, 0), (16, 0), (24, 0), (0, 16)]);
    }

    #[test]
    fn control_flags_and_clear_keep_cursor_and_surface() {
        let mut t = TextState::default();
        t.push_flag_sized(flag::RETURN);
        t.push_flag(flag::END);
        assert_eq!(t.flags, vec![b'R', b'E']);
        assert_eq!(t.cells[0].height, 20, "RETURN with SX/SY");
        assert_eq!(t.cells[1].height, 0, "E does not write width/height");
        t.cursor_x = 7;
        t.cursor_y = 9;
        t.click = true;
        t.steps.push(TextStep::PageClear);
        t.clear();
        assert!(t.flags.is_empty() && t.bytes.is_empty());
        assert_eq!(t.cursor_x, 7, "engine CLEAR does not reset the cursor at +0x14");
        assert_eq!(t.cursor_y, 9, "engine CLEAR does not reset the cursor at +0x18");
        assert!(t.click, "engine CLEAR does not reset the click state at +0x35");
        assert_eq!(t.steps.len(), 1, "CLEAR does not clear committed glyphs");
    }

    #[test]
    fn output_mode_is_low_byte() {
        let mut t = TextState::default();
        t.set_output_mode(1);
        assert_eq!(t.output_mode, 1);
        t.set_output_mode(0);
        assert_eq!(t.output_mode, 0);
        t.set_output_mode(-1);
        assert_eq!(t.output_mode, 0xff);
    }

    #[test]
    fn default_buttons_match_manual_assignments() {
        let t = TextState::default();
        assert_eq!(t.click_buttons, [1, 13, 0x3ff, 0x3ff]);
        assert_eq!(t.skip_buttons, [17, 0x3ff, 0x3ff, 0x3ff]);
    }

    #[test]
    fn reveal_uses_full_half_delays_and_click_stops() {
        let mut t = with_window(800, 600);
        t.wait_ms = 15;
        t.append_text(b"A\x82\xa0");

        t.push_flag(flag::CLICK);
        t.push_flag_sized(flag::RETURN);
        t.push_flag(flag::END);
        assert_eq!(t.cells[0].delay, 7);
        assert_eq!(t.cells[1].delay, 15);

        t.advance_reveal(0, false, false);
        assert_eq!((t.reveal_flags, t.reveal_bytes), (1, 1));
        t.advance_reveal(14, false, false);
        assert_eq!(t.reveal_bytes, 1, "full-width 15ms delay not reached");
        t.advance_reveal(15, false, false);
        assert_eq!((t.reveal_flags, t.reveal_bytes), (2, 3));
        assert!(t.click, "on 'C' set click-wait and stop");
        assert_eq!(t.steps.len(), 2);
        match &t.steps[0] {
            TextStep::Glyph(g) => assert_eq!((g.x, g.y, g.full), (0, 0, false)),
            other => panic!("first step = {other:?}"),
        }
        match &t.steps[1] {
            TextStep::Glyph(g) => assert_eq!((g.x, g.y, g.full), (10, 0, true)),
            other => panic!("second step = {other:?}"),
        }
        assert_eq!(t.cursor_x, 30);

        t.advance_reveal(15, true, false);
        assert!(!t.click);
        assert!(
            !t.line_complete(),
            "a click consumes only 'C'; R/E stay for the next frame"
        );
        t.advance_reveal(15, false, false);
        assert_eq!(t.cursor_x, 0);
        assert_eq!(t.cursor_y, 20, "R uses that flag's line height (SY=20)");
        assert!(t.line_complete());
        assert!(t.clear_pending);
    }

    #[test]
    fn p_clears_cursor_and_pushes_page_clear() {
        let mut t = with_window(800, 600);
        t.append_text(b"AB");
        t.push_flag_sized(flag::PAGE);
        t.advance_reveal(0, false, false);

        assert_eq!(t.steps, vec![TextStep::PageClear]);
        assert_eq!((t.cursor_x, t.cursor_y), (0, 0));
        assert_eq!(t.page_clear_seq, 1);
    }

    #[test]
    fn wrap_moves_to_next_line_before_drawing() {
        let mut t = with_window(70, 600);
        t.font.sx = 20;
        t.font.sy = 20;

        t.append_text(b"\x82\xa0\x82\xa0\x82\xa0");
        t.advance_reveal(0, false, false);
        let pos: Vec<(i64, i64)> = t
            .steps
            .iter()
            .filter_map(|s| match s {
                TextStep::Glyph(g) => Some((g.x, g.y)),
                _ => None,
            })
            .collect();

        assert_eq!(pos, vec![(0, 0), (20, 0), (0, 20)]);
    }

    #[test]
    fn legacy_half_width_advances_half_but_wraps_at_full_sx() {
        let mut t = with_window(44, 600);
        t.font.sx = 16;
        t.font.sy = 16;
        t.append_text(b"ABC");
        t.advance_reveal(0, false, false);
        let positions: Vec<_> = t
            .steps
            .iter()
            .filter_map(|step| match step {
                TextStep::Glyph(glyph) => Some((glyph.x, glyph.y)),
                _ => None,
            })
            .collect();

        assert_eq!(positions, [(0, 0), (8, 0), (0, 16)]);
    }

    #[test]
    fn line_end_prohibition_wraps_before_open_bracket() {
        let mut t = with_window(44, 600);
        t.font.sx = 20;

        t.append_text(b"A\x81\x75");
        t.advance_reveal(0, false, false);
        let glyphs: Vec<(i64, i64)> = t
            .steps
            .iter()
            .filter_map(|s| match s {
                TextStep::Glyph(g) => Some((g.x, g.y)),
                _ => None,
            })
            .collect();

        assert_eq!(glyphs, vec![(0, 0), (0, 20)]);
    }

    #[test]
    fn hanging_punctuation_stays_on_line() {
        let mut t = with_window(45, 600);
        t.font.sx = 20;
        t.append_text(b"A\x81\x42");

        t.advance_reveal(0, false, false);
        let glyphs: Vec<(i64, i64)> = t
            .steps
            .iter()
            .filter_map(|s| match s {
                TextStep::Glyph(g) => Some((g.x, g.y)),
                _ => None,
            })
            .collect();

        assert_eq!(glyphs, vec![(0, 0), (10, 0)]);
    }

    #[test]
    fn pair_kinsoku_draws_two_glyphs_with_one_flag() {
        let mut t = with_window(45, 600);
        t.font.sx = 11;
        t.wait_ms = 15;

        t.append_text(b"\x81\x49\x81\x48\x82\xa0");
        t.advance_reveal(0, false, false);
        let glyphs: Vec<(i64, i64)> = t
            .steps
            .iter()
            .filter_map(|s| match s {
                TextStep::Glyph(g) => Some((g.x, g.y)),
                _ => None,
            })
            .collect();

        assert_eq!(glyphs, vec![(0, 0), (11, 0)]);

        assert_eq!((t.reveal_bytes, t.reveal_flags), (4, 1));
    }

    #[test]
    fn switching_surface_epoch_clears_journal_but_not_buffer() {
        let mut t = with_window(800, 600);
        t.append_text(b"A");
        t.advance_reveal(0, false, false);
        assert_eq!(t.steps.len(), 1);
        let seq = t.page_clear_seq;
        t.reset_surface_epoch();
        assert_eq!(t.steps.len(), 0, "a new layer starts from an empty surface");
        assert_eq!(t.page_clear_seq, seq.wrapping_add(1));
        assert_eq!(
            t.bytes, b"A",
            "the pending display buffer is not cleared (official only swaps state+0x00)"
        );
    }

    #[test]
    fn no_target_layer_does_not_advance() {
        let mut t = TextState::default();
        t.append_text(b"A");
        t.push_flag(flag::END);
        t.advance_reveal(1000, false, false);
        assert_eq!(t.reveal_flags, 0, "state+0x00==0: official returns immediately");
        assert!(t.steps.is_empty());
    }

    #[test]
    fn manual_mode_does_not_advance_reveal() {
        let mut t = with_window(800, 600);
        t.set_output_mode(0);
        t.append_text(b"A");
        t.advance_reveal(1000, false, false);
        assert_eq!(t.reveal_flags, 0, "manual mode has no engine auto-advance");
    }

    #[test]
    fn unknown_flag_stops_and_reports() {
        let mut t = with_window(800, 600);
        t.push_flag(b'X');
        assert_eq!(t.advance_reveal(0, false, false), Some(b'X'));
        assert_eq!(t.reveal_flags, 0);
    }

    #[test]
    fn text_out_fold_keeps_lead_pairs_and_spaces_controls() {
        use yu_format::Codec;
        let bytes = [0x41u8, 0x01, 0x7F, 0x82, 0xB1, 0x20, 0x7E];
        assert_eq!(
            TextState::fold_text_out_bytes(Codec::Cp932, &bytes),
            vec![0x41, 0x20, 0x20, 0x82, 0xB1, 0x20, 0x7E],
            "0x01/0x7F fold to space; CP932 0x82B1 passes through; 0x20/0x7E kept"
        );

        assert_eq!(
            TextState::fold_text_out_bytes(Codec::Big5, &[0xA1, 0x41]),
            vec![0xA1, 0x41]
        );
    }
}
