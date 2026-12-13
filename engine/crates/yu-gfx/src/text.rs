use yu_format::Codec;

use crate::layer::LayerId;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextStyle {
    pub name: Option<Vec<u8>>,

    pub font_no: Option<i64>,

    pub color: u32,

    pub color2: Option<u32>,

    pub size_x: i64,

    pub size_y: i64,

    pub bold: bool,

    pub antialias: bool,

    pub draw_mode: i64,

    pub gradation: i64,

    pub rotation: i64,

    pub line_spacing: Option<i64>,

    pub stroke: Option<TextStroke>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextStroke {
    pub color: u32,

    pub width: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextGlyphStyle {
    pub fg: u32,
    pub bg: u32,
    pub antialias: bool,
    pub gradation: u8,
    pub bold: bool,
}

impl Default for TextGlyphStyle {
    fn default() -> Self {
        Self {
            fg: 0x00FF_FFFF,
            bg: 0x00FF_FFFF,
            antialias: true,
            gradation: 0,
            bold: false,
        }
    }
}

const DEFAULT_FONT_SIZE: i64 = 20;

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            name: None,
            font_no: None,
            color: 0x00FF_FFFF,
            color2: Some(0x00FF_FFFF),
            size_x: DEFAULT_FONT_SIZE,
            size_y: DEFAULT_FONT_SIZE,
            bold: false,
            antialias: true,
            draw_mode: 0,
            gradation: 1,
            rotation: 0,
            line_spacing: None,
            stroke: None,
        }
    }
}

impl TextStyle {
    pub fn clamp(&mut self) {
        self.color &= 0x00FF_FFFF;
        if let Some(c) = &mut self.color2 {
            *c &= 0x00FF_FFFF;
        }
        self.size_x = self.size_x.clamp(0, 0x100);
        self.size_y = self.size_y.clamp(0, 0x100);
        self.gradation = self.gradation.clamp(0, 8);
        self.rotation = self.rotation.clamp(0, 8);
        self.draw_mode = self.draw_mode.clamp(0, 1);
    }

    pub fn cell_width(&self, full: bool) -> i64 {
        let sx = if self.size_x == 0 {
            DEFAULT_FONT_SIZE
        } else {
            self.size_x
        };
        if full {
            sx
        } else {
            sx / 2
        }
    }

    pub fn line_height(&self) -> i64 {
        if let Some(v) = self.line_spacing {
            return v;
        }
        if self.size_y == 0 {
            20
        } else {
            self.size_y
        }
    }

    pub fn font_request(&self) -> TextFontRequest {
        if let Some(name) = &self.name {
            TextFontRequest::Name(name.clone())
        } else if let Some(no) = self.font_no {
            TextFontRequest::No(no)
        } else {
            TextFontRequest::Default
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextFontRequest {
    Name(Vec<u8>),

    No(i64),

    Default,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GlyphAtlasRef {
    pub key: Vec<u8>,

    pub version: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextRun {
    pub id: LayerId,

    pub bytes: Vec<u8>,

    pub flags: Option<Vec<u8>>,

    pub style: TextStyle,

    pub origin: Option<(i64, i64)>,

    pub atlas: Option<GlyphAtlasRef>,

    pub frame: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextGlyph {
    pub bytes: smallvec::SmallVec<[u8; 4]>,

    pub codec: yu_format::Codec,

    pub full: bool,

    pub x: i64,

    pub y: i64,

    pub width: i16,
    pub height: i16,

    pub style: TextGlyphStyle,

    pub draw_mode: u8,

    pub bno: u8,
}

// Frames and save snapshots share sealed pages. Extending a visible line only
// copies the partial page. The prefix fingerprints cover position and style as
// well as bytes; a replay using the same script revision can still change any of them.
const GLYPHS_PER_PAGE: usize = 32;
type GlyphPage = std::sync::Arc<Vec<(TextGlyph, u64)>>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextGlyphs(std::sync::Arc<Vec<GlyphPage>>);

impl TextGlyphs {
    pub fn len(&self) -> usize {
        self.0
            .last()
            .map_or(0, |tail| (self.0.len() - 1) * GLYPHS_PER_PAGE + tail.len())
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn clear(&mut self) {
        *self = Self::default();
    }

    pub fn prefix_hash(&self, len: usize) -> u64 {
        if len == 0 {
            return 0;
        }
        let i = len - 1;
        self.0[i / GLYPHS_PER_PAGE][i % GLYPHS_PER_PAGE].1
    }

    pub fn push(&mut self, glyph: TextGlyph) {
        use std::hash::{Hash, Hasher};
        use std::sync::Arc;
        let mut h = rustc_hash::FxHasher::default();
        self.prefix_hash(self.len()).hash(&mut h);
        glyph.hash(&mut h);
        let pages = Arc::make_mut(&mut self.0);
        if pages.last().is_none_or(|page| page.len() == GLYPHS_PER_PAGE) {
            pages.push(Arc::new(Vec::with_capacity(GLYPHS_PER_PAGE)));
        }
        Arc::make_mut(pages.last_mut().unwrap()).push((glyph, h.finish()));
    }

    pub fn iter(&self) -> impl ExactSizeIterator<Item = &TextGlyph> + DoubleEndedIterator {
        (0..self.len()).map(|index| &self[index])
    }
}

impl std::ops::Index<usize> for TextGlyphs {
    type Output = TextGlyph;
    fn index(&self, index: usize) -> &Self::Output {
        &self.0[index / GLYPHS_PER_PAGE][index % GLYPHS_PER_PAGE].0
    }
}

impl FromIterator<TextGlyph> for TextGlyphs {
    fn from_iter<I: IntoIterator<Item = TextGlyph>>(iter: I) -> Self {
        let mut result = Self::default();
        for glyph in iter {
            result.push(glyph);
        }
        result
    }
}

impl From<Vec<TextGlyph>> for TextGlyphs {
    fn from(value: Vec<TextGlyph>) -> Self {
        value.into_iter().collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextLayoutFrame {
    pub target: Option<LayerId>,

    pub origin: (i64, i64),

    pub style: TextStyle,

    pub glyphs: TextGlyphs,

    pub line_height: i64,

    pub chars: usize,

    pub flags_source: TextFlagsSource,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextFlagsSource {
    TextFlag,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextDraw {
    pub target: LayerId,

    pub bytes: Vec<u8>,

    pub codec: yu_format::Codec,

    pub x: i64,

    pub y: i64,

    pub style: TextStyle,

    pub set: i64,

    pub bno: Option<i64>,

    pub image: Option<TextImage>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextImage {
    pub asset: Vec<u8>,

    pub cell: Option<(u32, u32, u32, u32)>,

    pub width: u32,
    pub height: u32,

    pub tint: Option<u32>,
}

impl TextDraw {
    pub fn composite_offsets(&self) -> ([(i32, i32); 9], usize) {
        let mut out = [(0i32, 0i32); 9];
        if self.set == 0 {
            return (out, 1);
        }
        if self.set < 11 {
            let step = self.set.max(1) as i32;
            let mut n = 0;
            for dy in [-step, 0, step] {
                for dx in [-step, 0, step] {
                    out[n] = (dx, dy);
                    n += 1;
                }
            }
            return (out, n);
        }
        let d = (self.set - 10) as i32;
        out[0] = (d, 0);
        out[1] = (0, d);
        out[2] = (d, d);
        (out, 3)
    }

    pub fn composite_passes(&self) -> u32 {
        self.composite_offsets().1 as u32
    }

    #[must_use]
    pub fn fingerprint(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = rustc_hash::FxHasher::default();
        self.bytes.hash(&mut h);
        self.codec.hash(&mut h);
        self.x.hash(&mut h);
        self.y.hash(&mut h);
        self.set.hash(&mut h);
        self.bno.hash(&mut h);
        self.style.hash(&mut h);
        self.image.hash(&mut h);
        h.finish()
    }

    pub fn dedup_key(&self) -> TextDrawKey {
        TextDrawKey {
            bytes: self.bytes.clone(),
            codec: self.codec,
            x: self.x,
            y: self.y,
            set: self.set,
            bno: self.bno,
            style: self.style.clone(),
            image: self.image.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TextDrawKey {
    bytes: Vec<u8>,
    codec: Codec,
    x: i64,
    y: i64,
    set: i64,
    bno: Option<i64>,
    style: TextStyle,
    image: Option<TextImage>,
}

impl TextDrawKey {
    #[must_use]
    pub fn matches_draw(&self, draw: &TextDraw) -> bool {
        self.bytes == draw.bytes
            && self.codec == draw.codec
            && self.x == draw.x
            && self.y == draw.y
            && self.set == draw.set
            && self.bno == draw.bno
            && self.style == draw.style
            && self.image == draw.image
    }
}

pub const MAX_TEXT_DRAWS_PER_LAYER: usize = 16_384;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_snapshots_share_completed_pages_and_keep_their_own_prefixes() {
        let make = |x| TextGlyph {
            bytes: b"A".as_slice().into(),
            codec: yu_format::Codec::Cp932,
            full: false,
            x,
            y: 0,
            width: 8,
            height: 12,
            style: Default::default(),
            draw_mode: 0,
            bno: 0,
        };
        let mut glyphs: TextGlyphs = (0..45).map(make).collect();
        let frozen = glyphs.clone();
        glyphs.push(make(45));
        assert_eq!(frozen.len(), 45);
        assert_eq!(frozen.prefix_hash(45), glyphs.prefix_hash(45));
        assert!(std::sync::Arc::ptr_eq(&frozen.0[0], &glyphs.0[0]));
        assert!(!std::sync::Arc::ptr_eq(&frozen.0[1], &glyphs.0[1]));
        let mut edited = frozen.clone();
        let mut tail = make(45);
        tail.style.bold = true;
        edited.push(tail);
        assert_ne!(edited.prefix_hash(46), glyphs.prefix_hash(46));
        glyphs.clear();
        assert_eq!(frozen.iter().skip(32).next().unwrap().x, 32);
        assert!(glyphs.is_empty());
    }

    fn style() -> TextStyle {
        TextStyle {
            size_x: 12,
            size_y: 12,
            ..TextStyle::default()
        }
    }

    #[test]
    fn composite_passes_follow_rea_branches() {
        let mut d = TextDraw {
            target: LayerId::new(b"T".to_vec()),
            bytes: vec![b'A'],
            codec: yu_format::Codec::Cp932,
            x: 0,
            y: 0,
            style: style(),
            set: 0,
            bno: None,
            image: None,
        };

        assert_eq!(d.composite_passes(), 1);
        let (off, n) = d.composite_offsets();
        assert_eq!((n, off[0]), (1, (0, 0)));

        d.set = 1;
        assert_eq!(d.composite_passes(), 9);
        let (off, n) = d.composite_offsets();
        assert_eq!(n, 9);
        assert!(off[..9].contains(&(-1, -1)));
        assert!(off[..9].contains(&(0, 0)));
        assert!(off[..9].contains(&(1, 1)));

        d.set = 10;
        assert_eq!(d.composite_passes(), 9);
        let (off, _) = d.composite_offsets();
        assert!(off[..9].contains(&(-10, 10)));

        d.set = 11;
        assert_eq!(d.composite_passes(), 3);
        let (off, n) = d.composite_offsets();
        assert_eq!(n, 3);
        assert_eq!((off[0], off[1], off[2]), ((1, 0), (0, 1), (1, 1)));
    }
}
