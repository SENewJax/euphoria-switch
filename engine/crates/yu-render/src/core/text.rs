use std::collections::BTreeMap;
use std::hash::{Hash, Hasher};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use rustc_hash::FxHashMap;

use yu_font::cache::CacheLimits;
use yu_font::{cp932, AaMode, DrawMode, FontRenderer, FontSource, Gradation, Rgb, Rotation, ENGINE_DEFAULT_FAMILIES};
use yu_font::{StylePolicy, TextStyle as FontStyle};
use yu_format::text::{TextCodec, TextTransform, TunnelTable};
use yu_format::Codec;
use yu_gfx::{LayerId, TextDraw, TextDrawKey, TextLayoutFrame, TextureRef};

use crate::core::texture::Texture;
use crate::core::tuning::RenderTuning;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl TextRect {
    fn union(self, other: TextRect) -> TextRect {
        TextRect {
            x0: self.x0.min(other.x0),
            y0: self.y0.min(other.y0),
            x1: self.x1.max(other.x1),
            y1: self.y1.max(other.y1),
        }
    }
}

fn touch_rect(dirty: &mut Option<TextRect>, x: i32, y: i32, w: i32, h: i32, sw: u32, sh: u32) {
    if w <= 0 || h <= 0 || sw == 0 || sh == 0 {
        return;
    }
    let x0 = x.max(0).min(sw as i32);
    let y0 = y.max(0).min(sh as i32);
    let x1 = x.saturating_add(w).max(0).min(sw as i32);
    let y1 = y.saturating_add(h).max(0).min(sh as i32);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let r = TextRect {
        x0: x0 as u32,
        y0: y0 as u32,
        x1: x1 as u32,
        y1: y1 as u32,
    };
    *dirty = Some(match *dirty {
        None => r,
        Some(d) => d.union(r),
    });
}

fn incremental_identity(prev: u64, revision: u64, content: u64, base_key: u64) -> u64 {
    let mut h = prev ^ 0x9e37_79b9_7f4a_7c15;
    h = (h ^ revision).wrapping_mul(0x100_0000_01b3);
    h = (h ^ content).wrapping_mul(0x100_0000_01b3);
    (h ^ base_key).wrapping_mul(0x100_0000_01b3)
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TextPaintStats {
    pub draws: usize,

    pub glyphs: usize,

    pub missing: usize,

    pub diags: Vec<String>,

    pub dirty: Option<TextRect>,
}

impl TextPaintStats {
    fn note(&mut self, what: &str) {
        if !self.diags.iter().any(|d| d == what) {
            self.diags.push(what.to_string());
            self.diags.sort();
        }
    }

    fn merge(&mut self, other: TextPaintStats) {
        self.draws += other.draws;
        self.glyphs += other.glyphs;
        self.missing += other.missing;
        for d in other.diags {
            self.note(&d);
        }
    }
}

struct BaseCacheEntry {
    texture: Rc<Texture>,
    last_use: u64,
    bytes: u64,
}

const BASE_CACHE_BUDGET_BYTES: u64 = 64 * 1024 * 1024;
const BASE_CACHE_MAX_ENTRIES: usize = 32;

pub struct TextComposer {
    renderer: Option<FontRenderer>,

    failure: Option<String>,

    faces: FxHashMap<FaceKey, Option<(yu_font::FaceId, FaceFallback)>>,

    ascent_cache: FxHashMap<(yu_font::FaceId, u16), Option<i32>>,

    decode_cache: FxHashMap<(Codec, u64), Rc<DecodedDisplay>>,

    load_ms: Option<u128>,

    compose_cache: BTreeMap<LayerId, ComposeCacheEntry>,

    source_summary: Option<String>,

    force_font: Option<String>,

    default_font: Option<String>,

    catalog_cache: Option<Vec<Vec<u8>>>,

    catalog_faces: Option<Vec<yu_font::FaceId>>,

    tunnel: Option<TunnelTable>,

    transform: Option<Arc<TextTransform>>,

    cache_bytes: u64,

    base_cache: BTreeMap<(LayerId, u64), BaseCacheEntry>,
    base_cache_bytes: u64,

    base_cache_enabled: bool,

    tuning: RenderTuning,

    host_font_bytes: Vec<Vec<u8>>,

    cache_clock: u64,

    frame_stats: ComposeFrameStats,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ComposeFrameStats {
    pub hits: u32,
    pub incremental: u32,
    pub full_bakes: u32,
    pub bake_ms: f64,
    pub hash_ms: f64,
    pub paint_ms: f64,
    pub base_ms: f64,

    pub max_dims: (u32, u32),

    pub base_cache_hits: u32,

    pub base_cache_stores: u32,
}

struct ComposeCacheEntry {
    revision: u64,
    base_key: u64,
    texture: Rc<Texture>,

    kind: CachedKind,

    hash: u64,

    last_use: u64,

    bytes: u64,
}

enum CachedKind {
    Draws {
        baked: Vec<TextDrawKey>,
    },

    Layout {
        underlay: Vec<TextDrawKey>,
        header: u64,
        prefix: u64,
        visible: usize,
        stats: LayoutStats,
    },
}

#[derive(Clone, Default)]
struct LayoutStats {
    glyphs: usize,
    missing: usize,
    diags: Vec<String>,
}

impl LayoutStats {
    fn of(stats: &TextPaintStats) -> Self {
        Self {
            glyphs: stats.glyphs,
            missing: stats.missing,
            diags: stats
                .diags
                .iter()
                .filter(|d| !d.starts_with("text.font_init: "))
                .cloned()
                .collect(),
        }
    }

    fn paint_stats(&self, chars: usize) -> TextPaintStats {
        TextPaintStats {
            draws: chars,
            glyphs: self.glyphs,
            missing: self.missing,
            diags: self.diags.clone(),
            dirty: None,
        }
    }
}

const COMPOSE_CACHE_BUDGET_BYTES: u64 = 256 * 1024 * 1024;

const COMPOSE_CACHE_MAX_ENTRIES: usize = 8192;

const DECODE_CACHE_MAX_ENTRIES: usize = 4096;

struct DecodedDisplay {
    source: Vec<u8>,
    chars: Vec<char>,
    invalid: usize,
}

fn decode_fingerprint(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

#[must_use]
pub fn content_hash_rgba(width: u32, height: u32, rgba: &[u8]) -> u64 {
    const PRIME: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ (u64::from(width) << 32) ^ u64::from(height);
    let mut chunks = rgba.chunks_exact(8);
    for chunk in &mut chunks {
        let word = u64::from_le_bytes(chunk.try_into().expect("chunks_exact(8) yields length 8"));
        h = (h ^ word).wrapping_mul(PRIME);
        h ^= h >> 32;
    }
    let rest = chunks.remainder();
    if !rest.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rest.len()].copy_from_slice(rest);
        h = (h ^ u64::from_le_bytes(tail)).wrapping_mul(PRIME);
        h ^= h >> 32;
    }

    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^= h >> 33;
    h
}

pub fn texture_content_hash(texture: &Texture) -> u64 {
    content_hash_rgba(texture.width, texture.height, &texture.rgba)
}

pub fn text_base_key(texture: &TextureRef, override_hash: Option<u64>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;

    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    };
    match texture {
        TextureRef::Asset(key) => {
            feed(b"A");
            feed(key);
        }
        TextureRef::SolidBlack1x1 => feed(b"B"),
        TextureRef::Movie { asset, frame } => {
            feed(b"Y");
            feed(asset);
            feed(&frame.to_le_bytes());
        }
        TextureRef::Snapshot(id) => {
            feed(b"S");
            feed(&id.0.to_le_bytes());
        }
        TextureRef::Offscreen(id) => {
            feed(b"O");
            feed(id.as_bytes());
        }
        TextureRef::None => feed(b"E"),
    }
    if let Some(hash) = override_hash {
        feed(b"X");
        feed(&hash.to_le_bytes());
    }
    h
}

pub(crate) fn layout_header(layout: &TextLayoutFrame) -> u64 {
    let mut hasher = rustc_hash::FxHasher::default();
    layout.origin.hash(&mut hasher);
    layout.style.hash(&mut hasher);
    layout.line_height.hash(&mut hasher);
    hasher.finish()
}

fn layout_prefix(layout: &TextLayoutFrame, len: usize) -> u64 {
    layout.glyphs.prefix_hash(len)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FaceFallback {
    None,

    Name(Vec<u8>),
}

fn font_source_summary(source: &FontSource, elapsed_ms: u128) -> String {
    let head = format!(
        "[font] system fonts: {} faces enumerated in {elapsed_ms}ms",
        source.len()
    );
    match source.default_face() {
        Ok(face) => format!(
            "{head}; engine default family \"{}\" -> {}",
            source.default_family_hit().unwrap_or("<unresolved>"),
            source.describe_face(face)
        ),
        Err(_) => format!(
            "{head}; none of the engine default families is installed: {}",
            ENGINE_DEFAULT_FAMILIES.join(", ")
        ),
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum FaceKey {
    Name(Vec<u8>),

    No(i64),

    Default,
}

impl FaceKey {
    fn of_style(style: &yu_gfx::TextStyle) -> Self {
        if let Some(name) = &style.name {
            FaceKey::Name(name.clone())
        } else if let Some(no) = style.font_no {
            FaceKey::No(no)
        } else {
            FaceKey::Default
        }
    }

    fn describe(&self) -> String {
        match self {
            FaceKey::Name(bytes) => {
                let text: String = cp932::decode(bytes).chars.into_iter().collect();
                format!("NAME=\"{text}\"")
            }
            FaceKey::No(no) => format!("NO={no}"),
            FaceKey::Default => "Default(script gave no font)".to_string(),
        }
    }
}

impl Default for TextComposer {
    fn default() -> Self {
        Self::new()
    }
}

fn text_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("YU_TEXT_TRACE").is_some())
}

impl TextComposer {
    #[must_use]
    pub fn new() -> Self {
        Self::with_tuning(RenderTuning::default())
    }

    #[must_use]
    pub fn with_tuning(tuning: RenderTuning) -> Self {
        Self {
            renderer: None,
            failure: None,
            faces: FxHashMap::default(),
            ascent_cache: FxHashMap::default(),
            decode_cache: FxHashMap::default(),
            load_ms: None,
            compose_cache: BTreeMap::new(),
            source_summary: None,
            force_font: None,
            default_font: None,
            catalog_cache: None,
            catalog_faces: None,
            tunnel: None,
            transform: None,
            cache_bytes: 0,
            base_cache: BTreeMap::new(),
            base_cache_bytes: 0,
            base_cache_enabled: tuning.text_base_cache,
            tuning,
            cache_clock: 0,
            frame_stats: ComposeFrameStats::default(),
            host_font_bytes: Vec::new(),
        }
    }

    #[must_use]
    pub fn with_source(source: FontSource) -> Self {
        Self::with_source_and_tuning(source, RenderTuning::default())
    }

    #[must_use]
    pub fn with_source_and_tuning(source: FontSource, tuning: RenderTuning) -> Self {
        let mut renderer = FontRenderer::new(source, CacheLimits::default());
        renderer.set_trace(tuning.font_trace);
        renderer.set_fallback(tuning.font_fallback);
        Self {
            renderer: Some(renderer),
            failure: None,
            faces: FxHashMap::default(),
            ascent_cache: FxHashMap::default(),
            decode_cache: FxHashMap::default(),
            load_ms: None,
            compose_cache: BTreeMap::new(),
            source_summary: None,
            force_font: None,
            default_font: None,
            catalog_cache: None,
            catalog_faces: None,
            tunnel: None,
            transform: None,
            cache_bytes: 0,
            base_cache: BTreeMap::new(),
            base_cache_bytes: 0,
            base_cache_enabled: tuning.text_base_cache,
            tuning,
            cache_clock: 0,
            frame_stats: ComposeFrameStats::default(),
            host_font_bytes: Vec::new(),
        }
    }

    pub fn available(&mut self) -> bool {
        self.ensure()
    }

    pub fn warm(&mut self) -> bool {
        let ok = self.ensure();

        let _ = self.load_ms.take();
        ok
    }

    #[must_use]
    pub fn failure(&self) -> Option<&str> {
        self.failure.as_deref()
    }

    #[must_use]
    pub fn source_summary(&self) -> Option<&str> {
        self.source_summary.as_deref()
    }

    #[must_use]
    pub fn glyph_cache_stats(&self) -> Option<yu_font::CacheStats> {
        self.renderer.as_ref().map(|renderer| renderer.cache_stats())
    }

    pub fn set_force_font(&mut self, family: Option<String>) {
        self.force_font = family;
        self.invalidate_font_caches(false);
    }

    pub fn set_default_font(&mut self, family: Option<String>) {
        if self.default_font == family {
            return;
        }
        self.default_font = family;
        self.invalidate_font_caches(true);
    }

    #[must_use]
    pub fn default_font(&self) -> Option<&str> {
        self.default_font.as_deref()
    }

    #[must_use]
    pub fn host_default_cp932(&self) -> Option<Vec<u8>> {
        let name = self.default_font.as_deref()?;

        self.renderer
            .as_ref()?
            .source()
            .find_family_prefer(name, yu_font::FaceOrigin::Embedded)?;
        yu_format::Codec::Cp932
            .encode(name, b"fontlist")
            .ok()
            .filter(|bytes| !bytes.is_empty())
    }

    pub fn clear_text_caches(&mut self) {
        self.compose_cache.clear();
        self.base_cache.clear();
        self.cache_bytes = 0;
        self.base_cache_bytes = 0;
    }

    fn invalidate_font_caches(&mut self, catalog: bool) {
        self.faces.clear();
        self.ascent_cache.clear();
        self.compose_cache.clear();
        self.base_cache.clear();
        self.cache_bytes = 0;
        self.base_cache_bytes = 0;
        if catalog {
            self.catalog_cache = None;
            self.catalog_faces = None;
        }
        if let Some(renderer) = self.renderer.as_mut() {
            renderer.clear_cache();
        }
    }

    pub fn set_tunnel(&mut self, tunnel: Option<TunnelTable>) {
        if self.tunnel == tunnel {
            return;
        }
        self.tunnel = tunnel;
        self.compose_cache.clear();
        self.base_cache.clear();
        self.decode_cache.clear();
        self.cache_bytes = 0;
        self.base_cache_bytes = 0;
    }

    pub fn set_transform(&mut self, transform: Option<Arc<TextTransform>>) {
        if self.transform == transform {
            return;
        }
        self.transform = transform;
        self.compose_cache.clear();
        self.base_cache.clear();
        self.decode_cache.clear();
        self.cache_bytes = 0;
        self.base_cache_bytes = 0;
    }

    fn decode_display(&self, codec: Codec, bytes: &[u8]) -> (Vec<char>, usize) {
        let (chars, invalid) = match &self.tunnel {
            Some(tunnel) => TextCodec::with_tunnel(codec, tunnel).decode_lossy(bytes),
            None => TextCodec::new(codec).decode_lossy(bytes),
        };
        match &self.transform {
            Some(transform) => (transform.apply_chars(chars), invalid),
            None => (chars, invalid),
        }
    }

    fn decode_display_char(&self, codec: Codec, bytes: &[u8]) -> Option<char> {
        let ch = match &self.tunnel {
            Some(tunnel) => TextCodec::with_tunnel(codec, tunnel).decode_char(bytes),
            None => TextCodec::new(codec).decode_char(bytes),
        }?;
        Some(match &self.transform {
            Some(transform) => transform.map_char(ch),
            None => ch,
        })
    }

    fn decode_display_cached(&mut self, codec: Codec, bytes: &[u8]) -> Rc<DecodedDisplay> {
        let key = (codec, decode_fingerprint(bytes));
        if let Some(hit) = self.decode_cache.get(&key) {
            if hit.source == bytes {
                return Rc::clone(hit);
            }
        }
        let (chars, invalid) = self.decode_display(codec, bytes);
        let decoded = Rc::new(DecodedDisplay {
            source: bytes.to_vec(),
            chars,
            invalid,
        });
        if self.decode_cache.len() >= DECODE_CACHE_MAX_ENTRIES {
            self.decode_cache.clear();
        }
        self.decode_cache.insert(key, Rc::clone(&decoded));
        decoded
    }

    fn ascent_px(&mut self, face: yu_font::FaceId, sy: u16) -> Option<i32> {
        if let Some(hit) = self.ascent_cache.get(&(face, sy)) {
            return *hit;
        }
        let value = {
            let renderer = self.renderer.as_ref().expect("ensured above");
            match renderer.source().ascent_px(face, sy) {
                Ok(a) => Some(a.round() as i32),
                Err(_) => None,
            }
        };
        self.ascent_cache.insert((face, sy), value);
        value
    }

    #[must_use]
    pub fn force_font(&self) -> Option<&str> {
        self.force_font.as_deref()
    }

    pub fn font_families(&mut self) -> Vec<Vec<u8>> {
        if !self.ensure() {
            return Vec::new();
        }
        let renderer = self.renderer.as_ref().expect("ensured above");
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        for entry in renderer.source().catalog() {
            let Ok(bytes) = yu_format::Codec::Cp932.encode(&entry.name, b"fontlist") else {
                continue;
            };
            if seen.insert(bytes.clone()) {
                out.push(bytes);
            }
        }
        out
    }

    pub fn catalog_cp932(&mut self) -> Vec<Vec<u8>> {
        if let Some(hit) = &self.catalog_cache {
            return hit.clone();
        }
        if !self.ensure() {
            return Vec::new();
        }
        let host_name = self.default_font.clone();
        let renderer = self.renderer.as_ref().expect("ensured above");
        let host_face = host_name.as_deref().and_then(|name| {
            renderer
                .source()
                .find_family_prefer(name, yu_font::FaceOrigin::Embedded)
        });
        let host_bytes = host_name.as_deref().and_then(|name| {


            if host_face.is_none()
            {
                log::warn!(
                    target: "yu-font",
                    "[font] host default family \"{name}\" is not installed; \
                     it will not appear in the in-game font list"
                );
                return None;
            }
            match yu_format::Codec::Cp932
                .encode(name, b"fontlist")
                .ok()
                .filter(|bytes| !bytes.is_empty())
            {
                Some(bytes) => Some(bytes),
                None => {
                    log::warn!(
                        target: "yu-font",
                        "[font] host default family \"{name}\" cannot be encoded as                          CP932; it will not appear in the in-game font list"
                    );
                    None
                }
            }
        });
        let mut seen = std::collections::BTreeSet::new();
        let mut out = Vec::new();
        let mut faces = Vec::new();
        if let (Some(bytes), Some(face)) = (&host_bytes, host_face) {
            if seen.insert(bytes.clone()) {
                out.push(bytes.clone());
                faces.push(face);
            }
        }
        for entry in renderer.source().catalog() {
            let renamed = host_bytes.is_some() && renderer.source().is_engine_default_family(&entry.name);
            let bytes = if renamed {
                host_bytes.clone().expect("checked above")
            } else {
                match yu_format::Codec::Cp932.encode(&entry.name, b"fontlist") {
                    Ok(bytes) => bytes,
                    Err(_) => continue,
                }
            };
            if !bytes.is_empty() && seen.insert(bytes.clone()) {
                out.push(bytes);
                faces.push(if renamed {
                    host_face.expect("host bytes imply face")
                } else {
                    entry.face
                });
            }
        }
        debug_assert_eq!(out.len(), faces.len());
        self.catalog_cache = Some(out.clone());
        self.catalog_faces = Some(faces);
        out
    }

    fn catalog_face_at(&mut self, no: usize) -> Option<yu_font::FaceId> {
        if self.catalog_faces.is_none() {
            let _ = self.catalog_cp932();
        }
        self.catalog_faces.as_ref()?.get(no).copied()
    }

    pub fn default_family_cp932(&mut self) -> Option<Vec<u8>> {
        if !self.ensure() {
            return None;
        }
        let renderer = self.renderer.as_ref().expect("ensured above");
        let name = renderer.source().default_family_hit()?;
        yu_format::Codec::Cp932
            .encode(name, b"fontlist")
            .ok()
            .filter(|b| !b.is_empty())
    }

    pub fn engine_default_names_cp932(&mut self) -> Vec<Vec<u8>> {
        if !self.ensure() {
            return Vec::new();
        }
        let renderer = self.renderer.as_ref().expect("ensured above");
        let source = renderer.source();
        let mut out = Vec::new();
        for entry in source.catalog() {
            if !source.is_engine_default_family(&entry.name) {
                continue;
            }
            let Ok(bytes) = yu_format::Codec::Cp932.encode(&entry.name, b"fontlist") else {
                continue;
            };
            if !bytes.is_empty() && !out.contains(&bytes) {
                out.push(bytes);
            }
        }
        out
    }

    pub fn add_font_bytes(&mut self, bytes: &[Vec<u8>]) {
        self.host_font_bytes.extend(bytes.iter().cloned());
        self.rebuild_source();
    }

    fn rebuild_source(&mut self) {
        if self.host_font_bytes.is_empty() {
            return;
        }
        match yu_font::FontSource::load_with_extra_bytes(&self.host_font_bytes) {
            Ok(source) => {
                let summary = font_source_summary(&source, 0);
                log::info!(target: "yu-font", "{}", summary);
                self.source_summary = Some(summary);
                let mut renderer = FontRenderer::new(source, CacheLimits::default());
                renderer.set_trace(self.tuning.font_trace);
                renderer.set_fallback(self.tuning.font_fallback);
                self.renderer = Some(renderer);
                self.failure = None;

                self.faces.clear();
                self.ascent_cache.clear();
                self.compose_cache.clear();
                self.base_cache.clear();
                self.cache_bytes = 0;
                self.base_cache_bytes = 0;
                self.catalog_cache = None;
                self.catalog_faces = None;
            }
            Err(diag) => {
                log::error!(
                    target: "yu-font",
                    "[font] host font bytes unusable: {} {}",
                    diag.code,
                    diag.detail
                );
                self.failure = Some(format!("{}: {}", diag.code, diag.detail));
            }
        }
    }

    fn ensure(&mut self) -> bool {
        if self.renderer.is_some() {
            return true;
        }
        if let Some(why) = &self.failure {
            let _ = why;
            return false;
        }
        let started = Instant::now();
        match FontSource::load_system_fonts() {
            Ok(source) => {
                let summary = font_source_summary(&source, started.elapsed().as_millis());
                log::info!(target: "yu-font", "{}", summary);
                self.source_summary = Some(summary);
                let mut renderer = FontRenderer::new(source, CacheLimits::default());
                renderer.set_trace(self.tuning.font_trace);
                renderer.set_fallback(self.tuning.font_fallback);
                self.renderer = Some(renderer);
                self.failure = None;
                self.load_ms = Some(started.elapsed().as_millis());
                true
            }
            Err(diag) => {
                log::error!(
                    target: "yu-font",
                    "[font] system font enumeration failed: {} {}",
                    diag.code,
                    diag.detail
                );
                self.failure = Some(format!("{}: {}", diag.code, diag.detail));
                false
            }
        }
    }

    fn default_face_for(&self, source: &FontSource, host_default: Option<&str>) -> Option<yu_font::FaceId> {
        if let Some(name) = host_default {
            if let Some(face) = source.find_family_prefer(name, yu_font::FaceOrigin::Embedded) {
                return Some(face);
            }
            log::warn!(
                target: "yu-font",
                "[font] host default family \"{name}\" is not installed; \
                 falling back to the engine default family"
            );
        }
        source.default_face().ok()
    }

    fn resolve_face(&mut self, key: &FaceKey) -> Option<(yu_font::FaceId, FaceFallback)> {
        if let Some(hit) = self.faces.get(key) {
            return hit.clone();
        }
        if !self.ensure() {
            return None;
        }
        let forced = self.force_font.clone();
        let no_face = if forced.is_none() {
            match key {
                FaceKey::No(no) if *no >= 0 => self.catalog_face_at(*no as usize),
                _ => None,
            }
        } else {
            None
        };
        let renderer = self.renderer.as_ref()?;
        let source = renderer.source();
        let host_default = self.default_font.clone();
        let face = match forced {
            Some(family) => {
                let hit = source.find_family(&family);
                if hit.is_none() {
                    log::warn!(
                        target: "yu-font",
                        "[font] forced family \"{family}\" not installed; \
                         every FONT request will fail (drop --font to restore script semantics)"
                    );
                } else if let Some(id) = hit {
                    if !source.fullwidth_is_monospace(id) {
                        log::warn!(
                            target: "yu-font",
                            "[font] forced family \"{family}\" has PROPORTIONAL metrics; \
                             script-computed centering (X = box/2 - len*SX/2) assumes every \
                             glyph is exactly SX wide, so forced-font text will look off-centre"
                        );
                    }
                }
                hit.map(|face| (face, FaceFallback::None))
            }
            None => match key {
                FaceKey::Name(bytes) => {
                    let text: String = cp932::decode(bytes).chars.into_iter().collect();
                    if text.is_empty() {
                        self.default_face_for(source, host_default.as_deref())
                            .map(|face| (face, FaceFallback::None))
                    } else if source.is_engine_default_family(&text) {
                        self.default_face_for(source, host_default.as_deref())
                            .map(|face| (face, FaceFallback::None))
                    } else {
                        match source.find_family_prefer(&text, yu_font::FaceOrigin::Embedded) {
                            Some(face) => Some((face, FaceFallback::None)),

                            None => self
                                .default_face_for(source, host_default.as_deref())
                                .map(|face| (face, FaceFallback::Name(bytes.clone()))),
                        }
                    }
                }
                FaceKey::No(no) => {
                    if *no < 0 {
                        None
                    } else {
                        no_face.map(|face| (face, FaceFallback::None))
                    }
                }
                FaceKey::Default => self
                    .default_face_for(source, host_default.as_deref())
                    .map(|face| (face, FaceFallback::None)),
            },
        };
        self.faces.insert(key.clone(), face.clone());

        let want = key.describe();
        match &face {
            Some((id, fallback)) => {
                let how = match fallback {
                    FaceFallback::None => "exact",
                    FaceFallback::Name(_) => "name-fallback",
                };
                let line = format!("[font] {want} -> {how} {}", source.describe_face(*id));
                if matches!(fallback, FaceFallback::None) {
                    log::info!(target: "yu-font", "{line}");
                } else {
                    log::warn!(target: "yu-font", "{line}");
                }
            }
            None => log::warn!(target: "yu-font", "[font] {want} -> unresolvable"),
        }
        face
    }

    fn font_style(&mut self, style: &yu_gfx::TextStyle) -> Option<(FontStyle, u16, FaceFallback)> {
        let key = FaceKey::of_style(style);
        let (face, fallback) = self.resolve_face(&key)?;

        let sx = style.size_x.clamp(0, 0x100) as u16;
        let sy = style.size_y.clamp(0, 0x100) as u16;
        let sx = if sx == 0 { 20 } else { sx };
        let sy = if sy == 0 { 20 } else { sy };
        let mut s = FontStyle::engine_default(face);
        s.sx = sx;
        s.sy = sy;
        s.bold = style.bold;
        s.aa = if style.antialias {
            AaMode::Grayscale
        } else {
            AaMode::None
        };
        s.color = Rgb::from_rgb_u32(style.color & 0x00FF_FFFF);

        s.color2 = Rgb::from_rgb_u32(style.color2.unwrap_or(style.color) & 0x00FF_FFFF);
        s.gradation = Gradation::from_script(style.gradation).unwrap_or(Gradation::Direction { octant: 1 });
        s.rotation = Rotation::from_script(style.rotation).unwrap_or(Rotation::None);
        s.draw_mode = if style.draw_mode != 0 {
            DrawMode::Blend
        } else {
            DrawMode::Replace
        };
        Some((s, sy, fallback))
    }

    fn paint_one(&mut self, dst: &mut [u8], w: u32, h: u32, draw: &TextDraw, stats: &mut TextPaintStats) {
        if text_trace() {
            log::warn!(
                target: "yu-render",
                "[texttrace] bytes={:?} color={:06X} color2={:?} grad={} set={} mode={} anti={} sx={} sy={} bold={} at=({},{})",
                String::from_utf8_lossy(&draw.bytes),
                draw.style.color & 0x00FF_FFFF,
                draw.style.color2.map(|c| c & 0x00FF_FFFF),
                draw.style.gradation,
                draw.set,
                draw.style.draw_mode,
                draw.style.antialias,
                draw.style.size_x,
                draw.style.size_y,
                draw.style.bold,
                draw.x,
                draw.y
            );
        }
        if !self.ensure() {
            if let Some(why) = self.failure.clone() {
                stats.note(&format!("text.font_unavailable: {why}"));
            }
            stats.draws += 1;
            return;
        }
        if let Some(ms) = self.load_ms.take() {
            stats.note(&format!("text.font_init: {ms}ms"));
        }
        let Some((font_style, sy, fallback)) = self.font_style(&draw.style) else {
            stats.draws += 1;
            stats.note("text.font_missing");
            return;
        };
        match &fallback {
            FaceFallback::None => {}
            FaceFallback::Name(bytes) => {
                stats.note(&format!("text.font.name_fallback: {}", String::from_utf8_lossy(bytes)))
            }
        }
        let Some(ascent) = self.ascent_px(font_style.face, sy) else {
            stats.draws += 1;
            stats.note("text.metrics_unavailable");
            return;
        };
        let blended = font_style.draw_mode == DrawMode::Blend;

        let (offsets, passes) = draw.composite_offsets();
        let decoded = self.decode_display_cached(draw.codec, &draw.bytes);
        let (chars, invalid) = (&decoded.chars, decoded.invalid);
        if invalid > 0 {
            stats.missing += invalid;
            stats.note("text.decode_invalid");
        }
        let mut pen_x = draw.x as i32;
        let baseline = draw.y as i32 + ascent;

        let timing = self.tuning.p8_timing;
        let renderer = self.renderer.as_mut().expect("ensured above");
        let mut drew_any = false;
        let mut dbg_glyph_ns: u128 = 0;
        let mut dbg_draw_ns: u128 = 0;
        for ch in chars {
            let tg = timing.then(Instant::now);
            let rendered = renderer.render_glyph(*ch, &font_style, StylePolicy::Reference);
            if let Some(tg) = tg {
                dbg_glyph_ns += tg.elapsed().as_nanos();
            }
            match rendered {
                Ok(image) => {
                    let gx = pen_x + image.left;
                    let gy = baseline + image.top;
                    let td = timing.then(Instant::now);
                    for &(dx, dy) in &offsets[..passes] {
                        image.draw_onto(dst, w, h, gx + dx, gy + dy, blended);
                        touch_rect(
                            &mut stats.dirty,
                            gx + dx,
                            gy + dy,
                            image.width as i32,
                            image.height as i32,
                            w,
                            h,
                        );
                    }
                    if let Some(td) = td {
                        dbg_draw_ns += td.elapsed().as_nanos();
                    }
                    let step = ((image.advance as f32) / 256.0).round() as i32;
                    pen_x += step.max(0);
                    stats.glyphs += 1;
                    drew_any = true;
                }
                Err(diag) => {
                    stats.missing += 1;
                    stats.note(&format!("text.glyph_missing: {}", diag.code));
                }
            }
        }
        let _ = drew_any;
        if timing && dbg_glyph_ns + dbg_draw_ns > 500_000 {
            log::trace!(
                target: "yu-render",
                "[p8] draw chars={} glyph={}us onto={}us passes={}",
                chars.len(),
                dbg_glyph_ns / 1000,
                dbg_draw_ns / 1000,
                passes
            );
        }
        stats.draws += 1;
    }

    pub fn collect_glyphs(&mut self, draw: &TextDraw) -> Result<Vec<GlyphPlacement>, String> {
        self.collect_glyphs_skipping_missing(draw).and_then(|(items, missing)| {
            if missing > 0 {
                Err(format!("text.glyph_missing: {missing}"))
            } else {
                Ok(items)
            }
        })
    }

    fn is_skippable_glyph_error(reason: &str) -> bool {
        reason.contains("has no glyph in face") || reason.ends_with("font.glyph_missing") || reason.contains("no glyph")
    }

    pub fn collect_glyphs_skipping_missing(&mut self, draw: &TextDraw) -> Result<(Vec<GlyphPlacement>, usize), String> {
        if draw.image.is_some() {
            return Err("text.image_glyph_not_gpu".to_string());
        }
        if !self.ensure() {
            return Err(self
                .failure
                .clone()
                .unwrap_or_else(|| "text.font_unavailable".to_string()));
        }
        let Some((font_style, sy, _fallback)) = self.font_style(&draw.style) else {
            return Err("text.font_missing".to_string());
        };
        let Some(ascent) = self.ascent_px(font_style.face, sy) else {
            return Err("text.metrics_unavailable".to_string());
        };
        let blended = font_style.draw_mode == DrawMode::Blend;
        let (offsets, passes) = draw.composite_offsets();
        let (chars, invalid) = self.decode_display(draw.codec, &draw.bytes);
        if invalid > 0 {
            return Err("text.decode_invalid".to_string());
        }
        let mut pen_x = draw.x as i32;
        let baseline = draw.y as i32 + ascent;
        let renderer = self.renderer.as_mut().expect("ensured above");
        let mut out = Vec::new();
        let mut missing = 0usize;
        for ch in &chars {
            let image = match renderer.render_glyph(*ch, &font_style, StylePolicy::Reference) {
                Ok(image) => image,

                Err(d) if Self::is_skippable_glyph_error(&d.detail) => {
                    missing += 1;
                    continue;
                }
                Err(d) => return Err(d.detail.clone()),
            };
            let gx = pen_x + image.left;
            let gy = baseline + image.top;
            for &(dx, dy) in &offsets[..passes] {
                out.push(GlyphPlacement {
                    x: gx + dx,
                    y: gy + dy,
                    image: std::sync::Arc::clone(&image),
                    blend: blended,
                });
            }
            let step = ((image.advance as f32) / 256.0).round() as i32;
            pen_x += step.max(0);
        }
        Ok((out, missing))
    }

    pub fn paint_draws(&mut self, dst: &mut [u8], w: u32, h: u32, draws: &[TextDraw]) -> TextPaintStats {
        let refs: Vec<&TextDraw> = draws.iter().collect();
        self.paint_draw_refs(dst, w, h, &refs)
    }

    pub fn paint_draws_assets(
        &mut self,
        dst: &mut [u8],
        w: u32,
        h: u32,
        draws: &[TextDraw],
        images: &BTreeMap<Vec<u8>, Rc<Texture>>,
    ) -> TextPaintStats {
        let refs: Vec<&TextDraw> = draws.iter().collect();
        self.paint_draw_refs_assets(dst, w, h, &refs, images)
    }

    pub fn paint_draw_refs(&mut self, dst: &mut [u8], w: u32, h: u32, draws: &[&TextDraw]) -> TextPaintStats {
        self.paint_draw_refs_assets(dst, w, h, draws, &BTreeMap::new())
    }

    pub fn paint_draw_refs_assets(
        &mut self,
        dst: &mut [u8],
        w: u32,
        h: u32,
        draws: &[&TextDraw],
        images: &BTreeMap<Vec<u8>, Rc<Texture>>,
    ) -> TextPaintStats {
        let mut stats = TextPaintStats::default();
        if w == 0 || h == 0 || dst.len() < (w as usize) * (h as usize) * 4 {
            return stats;
        }
        for draw in draws {
            if let Some(image) = &draw.image {
                self.paint_image(dst, w, h, draw, image, images, &mut stats);
            } else {
                self.paint_one(dst, w, h, draw, &mut stats);
            }
        }
        stats
    }

    #[allow(clippy::too_many_arguments)]
    fn paint_image(
        &mut self,
        dst: &mut [u8],
        w: u32,
        h: u32,
        draw: &TextDraw,
        image: &yu_gfx::TextImage,
        images: &BTreeMap<Vec<u8>, Rc<Texture>>,
        stats: &mut TextPaintStats,
    ) {
        stats.draws += 1;
        let Some(src) = images.get(&image.asset) else {
            stats.missing += 1;
            stats.note("text.image_missing");
            log::debug!(
                target: "yu-render",
                "[text-image] missing image glyph asset: {}",
                String::from_utf8_lossy(&image.asset)
            );
            return;
        };

        let (cell_x, cell_y, cell_w, cell_h) = match image.cell {
            Some((cx, cy, cw, ch)) => {
                let cw = cw.min(src.width.saturating_sub(cx));
                let ch = ch.min(src.height.saturating_sub(cy));
                (cx, cy, cw, ch)
            }
            None => (0, 0, src.width, src.height),
        };
        let tw = if image.width == 0 { cell_w } else { image.width };
        let th = if image.height == 0 { cell_h } else { image.height };
        if tw == 0 || th == 0 || cell_w == 0 || cell_h == 0 {
            stats.missing += 1;
            stats.note("text.image_size_unknown");
            return;
        }
        log::debug!(
            target: "yu-render",
            "[text-image] paint asset={} src={}x{} cell=({},{})+{}x{} dst={}x{} at ({},{}) tint={:?}",
            String::from_utf8_lossy(&image.asset),
            src.width,
            src.height,
            cell_x,
            cell_y,
            cell_w,
            cell_h,
            tw,
            th,
            draw.x,
            draw.y,
            image.tint
        );
        touch_rect(
            &mut stats.dirty,
            draw.x as i32,
            draw.y as i32,
            tw as i32,
            th as i32,
            w,
            h,
        );
        let tint = image.tint.map(|c| ((c >> 16) & 0xff, (c >> 8) & 0xff, c & 0xff));
        let mut painted = false;
        for dy in 0..th as i64 {
            let y = draw.y + dy;
            if y < 0 || y >= h as i64 {
                continue;
            }
            let sy = cell_y + (dy as u64 * cell_h as u64 / th as u64) as u32;
            for dx in 0..tw as i64 {
                let x = draw.x + dx;
                if x < 0 || x >= w as i64 {
                    continue;
                }
                let sx = cell_x + (dx as u64 * cell_w as u64 / tw as u64) as u32;
                let si = ((sy as usize) * (src.width as usize) + sx as usize) * 4;
                let a = src.rgba[si + 3] as u32;
                if a == 0 {
                    continue;
                }
                let (mut r, mut g, mut b) = (src.rgba[si] as u32, src.rgba[si + 1] as u32, src.rgba[si + 2] as u32);
                if let Some((tr, tg, tb)) = tint {
                    r = (r * tr / 128).min(255);
                    g = (g * tg / 128).min(255);
                    b = (b * tb / 128).min(255);
                }
                let di = ((y as usize) * (w as usize) + x as usize) * 4;
                let inv = 255 - a;
                dst[di] = ((r * a + dst[di] as u32 * inv + 127) / 255) as u8;
                dst[di + 1] = ((g * a + dst[di + 1] as u32 * inv + 127) / 255) as u8;
                dst[di + 2] = ((b * a + dst[di + 2] as u32 * inv + 127) / 255) as u8;
                dst[di + 3] = (a + dst[di + 3] as u32 * inv / 255).min(255) as u8;
                painted = true;
            }
        }
        if painted {
            stats.glyphs += 1;
        } else {
            stats.note("text.image_blank");
        }
    }

    pub fn paint_layout(&mut self, dst: &mut [u8], w: u32, h: u32, layout: &TextLayoutFrame) -> TextPaintStats {
        self.paint_layout_with(dst, w, h, layout, None)
    }

    pub fn paint_layout_with(
        &mut self,
        dst: &mut [u8],
        w: u32,
        h: u32,
        layout: &TextLayoutFrame,
        blend_override: Option<bool>,
    ) -> TextPaintStats {
        let visible = layout.glyphs.len();
        match self.paint_layout_range(dst, w, h, layout, blend_override, 0, visible) {
            Ok(stats) | Err(stats) => stats,
        }
    }

    fn paint_layout_range(
        &mut self,
        dst: &mut [u8],
        w: u32,
        h: u32,
        layout: &TextLayoutFrame,
        blend_override: Option<bool>,
        from: usize,
        to: usize,
    ) -> Result<TextPaintStats, TextPaintStats> {
        let mut stats = TextPaintStats::default();
        if w == 0 || h == 0 || dst.len() < (w as usize) * (h as usize) * 4 {
            return Err(stats);
        }
        if !self.ensure() {
            if let Some(why) = self.failure.clone() {
                stats.note(&format!("text.font_unavailable: {why}"));
            }
            return Err(stats);
        }
        if let Some(ms) = self.load_ms.take() {
            stats.note(&format!("text.font_init: {ms}ms"));
        }
        let base_style = &layout.style;

        let mut prepared: Vec<(FontStyle, i32)> = Vec::with_capacity(to.saturating_sub(from));
        let mut style_cache: Vec<((u16, u16, bool, bool), FontStyle, i32)> = Vec::new();
        let mut fallback_noted = false;
        for glyph in layout.glyphs.iter().take(to).skip(from) {
            let key = (
                glyph.width.max(0) as u16,
                glyph.height.max(0) as u16,
                glyph.style.antialias,
                glyph.style.bold,
            );
            if let Some((_, font_style, ascent)) = style_cache.iter().find(|(cached, _, _)| *cached == key) {
                prepared.push((font_style.clone(), *ascent));
                continue;
            }
            let mut style = base_style.clone();
            style.size_x = i64::from(key.0);
            style.size_y = i64::from(key.1);
            style.antialias = key.2;
            style.bold = key.3;
            style.gradation = i64::from(glyph.style.gradation);
            style.color = glyph.style.fg & 0x00FF_FFFF;
            style.color2 = Some(glyph.style.bg & 0x00FF_FFFF);
            style.draw_mode = i64::from(glyph.draw_mode);
            let Some((font_style, sy, fallback)) = self.font_style(&style) else {
                stats.note("text.font_missing");
                return Err(stats);
            };
            if !fallback_noted {
                match &fallback {
                    FaceFallback::None => {}
                    FaceFallback::Name(bytes) => {
                        stats.note(&format!("text.font.name_fallback: {}", String::from_utf8_lossy(bytes)))
                    }
                }
                fallback_noted = true;
            }
            let Some(ascent) = self.ascent_px(font_style.face, sy) else {
                stats.note("text.metrics_unavailable");
                return Err(stats);
            };
            style_cache.push((key, font_style.clone(), ascent));
            prepared.push((font_style, ascent));
        }

        let decoded: Vec<Option<char>> = layout
            .glyphs
            .iter()
            .take(to)
            .skip(from)
            .map(|glyph| self.decode_display_char(glyph.codec, &glyph.bytes))
            .collect();
        let renderer = self.renderer.as_mut().expect("ensured above");
        for ((glyph, ch), (mut font_style, ascent)) in
            layout.glyphs.iter().take(to).skip(from).zip(decoded).zip(prepared)
        {
            let Some(ch) = ch else {
                stats.missing += 1;
                stats.note("text.decode_invalid");
                continue;
            };

            font_style.color = Rgb::from_rgb_u32(glyph.style.fg & 0x00FF_FFFF);
            font_style.color2 = Rgb::from_rgb_u32(glyph.style.bg & 0x00FF_FFFF);
            font_style.gradation =
                Gradation::from_script(i64::from(glyph.style.gradation)).unwrap_or(Gradation::Direction { octant: 1 });
            let blended = blend_override.unwrap_or(font_style.draw_mode == DrawMode::Blend);
            match renderer.render_glyph(ch, &font_style, StylePolicy::Reference) {
                Ok(image) => {
                    let gx = glyph.x as i32 + image.left;
                    let gy = glyph.y as i32 + ascent + image.top;
                    image.draw_onto(dst, w, h, gx, gy, blended);
                    touch_rect(&mut stats.dirty, gx, gy, image.width as i32, image.height as i32, w, h);
                    stats.glyphs += 1;
                }
                Err(diag) => {
                    stats.missing += 1;
                    stats.note(&format!("text.glyph_missing: {}", diag.code));
                }
            }
        }
        stats.draws = layout.chars;

        if text_trace() {
            eprintln!(
                "[layouttrace] from={} to={} chars={} drawn={} missing={} origin=({},{})",
                from, to, layout.chars, stats.glyphs, stats.missing, layout.origin.0, layout.origin.1
            );
            for (i, g) in layout.glyphs.iter().enumerate().take(to).skip(from) {
                eprintln!(
                    "[glyphtrace] i={i} bytes={:?} x={} y={} fg={:06X} bg={:06X} grad={} sx={} sy={} aa={} bold={} mode={}",
                    String::from_utf8_lossy(&g.bytes),
                    g.x,
                    g.y,
                    g.style.fg & 0x00FF_FFFF,
                    g.style.bg & 0x00FF_FFFF,
                    g.style.gradation,
                    g.width,
                    g.height,
                    g.style.antialias,
                    g.style.bold,
                    g.draw_mode
                );
            }
        }
        Ok(stats)
    }

    pub fn compose_layer_layout_owned(&mut self, base: Texture, layout: &TextLayoutFrame) -> (Texture, TextPaintStats) {
        let mut out = base;
        let stats = self.paint_layout(&mut out.rgba, out.width, out.height, layout);
        (out, stats)
    }

    pub fn compose_layer(
        &mut self,
        base: &Texture,
        draws: &[TextDraw],
        layout: Option<&TextLayoutFrame>,
    ) -> (Option<Texture>, TextPaintStats) {
        self.compose_layer_assets(base, draws, layout, &BTreeMap::new())
    }

    pub fn compose_layer_assets(
        &mut self,
        base: &Texture,
        draws: &[TextDraw],
        layout: Option<&TextLayoutFrame>,
        images: &BTreeMap<Vec<u8>, Rc<Texture>>,
    ) -> (Option<Texture>, TextPaintStats) {
        let refs: Vec<&TextDraw> = draws.iter().collect();
        self.compose_layer_refs_assets(base, &refs, layout, images)
    }

    pub fn compose_layer_refs(
        &mut self,
        base: &Texture,
        draws: &[&TextDraw],
        layout: Option<&TextLayoutFrame>,
    ) -> (Option<Texture>, TextPaintStats) {
        self.compose_layer_refs_assets(base, draws, layout, &BTreeMap::new())
    }

    pub fn compose_layer_refs_assets(
        &mut self,
        base: &Texture,
        draws: &[&TextDraw],
        layout: Option<&TextLayoutFrame>,
        images: &BTreeMap<Vec<u8>, Rc<Texture>>,
    ) -> (Option<Texture>, TextPaintStats) {
        if draws.is_empty() && layout.is_none() {
            return (None, TextPaintStats::default());
        }
        let mut out = base.clone();
        let mut stats = self.paint_draw_refs_assets(&mut out.rgba, out.width, out.height, draws, images);
        if let Some(layout) = layout {
            stats.merge(self.paint_layout(&mut out.rgba, out.width, out.height, layout));
        }
        (Some(out), stats)
    }

    pub fn compose_layer_cached(
        &mut self,
        layer: &LayerId,
        revision: u64,
        base_key: u64,
        base_dims: (u32, u32),
        draws: &[&TextDraw],
        layout: Option<&TextLayoutFrame>,
        resolve_base: impl FnOnce() -> Result<Rc<Texture>, String>,
    ) -> Result<(Option<ComposedLayer>, TextPaintStats), String> {
        self.compose_layer_cached_assets(
            layer,
            revision,
            base_key,
            base_dims,
            draws,
            layout,
            &BTreeMap::new(),
            resolve_base,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compose_layer_cached_assets(
        &mut self,
        layer: &LayerId,
        revision: u64,
        base_key: u64,
        base_dims: (u32, u32),
        draws: &[&TextDraw],
        layout: Option<&TextLayoutFrame>,
        images: &BTreeMap<Vec<u8>, Rc<Texture>>,
        resolve_base: impl FnOnce() -> Result<Rc<Texture>, String>,
    ) -> Result<(Option<ComposedLayer>, TextPaintStats), String> {
        self.compose_layer_with_base(layer, revision, base_key, base_dims, draws, layout, images, |_| {
            resolve_base()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn compose_layer_with_base(
        &mut self,
        layer: &LayerId,
        revision: u64,
        base_key: u64,
        base_dims: (u32, u32),
        draws: &[&TextDraw],
        layout: Option<&TextLayoutFrame>,
        images: &BTreeMap<Vec<u8>, Rc<Texture>>,
        resolve_base: impl FnOnce(&mut Self) -> Result<Rc<Texture>, String>,
    ) -> Result<(Option<ComposedLayer>, TextPaintStats), String> {
        // Image glyphs can change while their draw keys remain identical.
        // Only cache a mixed layout when the underlay consists of plain text.
        if layout.is_some() && draws.iter().any(|d| d.image.is_some()) {
            let base = resolve_base(self);
            self.forget_compose_cache(layer);
            let base = base?;
            let (texture, stats) = self.compose_layer_refs_assets(&base, draws, layout, images);
            let composed = texture.map(|texture| ComposedLayer {
                hash: content_hash_rgba(texture.width, texture.height, &texture.rgba),
                texture: Rc::new(texture),
                dirty: None,
                prev_hash: None,
            });
            return Ok((composed, stats));
        }
        if let Some(layout) = layout {
            let visible = layout.glyphs.len();
            let header = layout_header(layout);

            if let Some(hit) = self.compose_cache.remove(layer) {
                let dims_ok =
                    hit.base_key == base_key && hit.texture.width == base_dims.0 && hit.texture.height == base_dims.1;
                let baked_visible = match (&hit.kind, dims_ok) {
                    (
                        CachedKind::Layout {
                            underlay,
                            header: cached_header,
                            prefix,
                            visible: baked,
                            ..
                        },
                        true,
                    ) if *cached_header == header
                        && visible >= *baked
                        && underlay.len() == draws.len()
                        && underlay.iter().zip(draws).all(|(key, draw)| key.matches_draw(draw))
                        && layout_prefix(layout, *baked) == *prefix =>
                    {
                        Some(*baked)
                    }
                    _ => None,
                };
                match baked_visible {
                    Some(baked) if visible == baked => {
                        let mut hit = hit;
                        self.cache_clock += 1;
                        hit.last_use = self.cache_clock;
                        let CachedKind::Layout { stats, .. } = &hit.kind else {
                            unreachable!("baked_visible must come from Layout entries only");
                        };
                        let stats = stats.paint_stats(layout.chars + draws.len());
                        self.frame_stats.hits += 1;
                        let composed = ComposedLayer {
                            texture: Rc::clone(&hit.texture),
                            hash: hit.hash,
                            dirty: None,
                            prev_hash: None,
                        };
                        self.compose_cache.insert(layer.clone(), hit);
                        return Ok((Some(composed), stats));
                    }
                    Some(baked) if visible > baked => {
                        self.frame_stats.incremental += 1;
                        let CachedKind::Layout {
                            stats: cached_stats,
                            underlay,
                            ..
                        } = hit.kind
                        else {
                            unreachable!("baked_visible must come from Layout entries only");
                        };
                        let mut stats = cached_stats.paint_stats(layout.chars + draws.len());
                        let bytes_before = hit.bytes;
                        let mut texture = match Rc::try_unwrap(hit.texture) {
                            Ok(texture) => texture,
                            Err(rc) => (*rc).clone(),
                        };
                        let t0 = Instant::now();
                        let painted = self.paint_layout_range(
                            &mut texture.rgba,
                            texture.width,
                            texture.height,
                            layout,
                            None,
                            baked,
                            visible,
                        );
                        match painted {
                            Ok(tail) => {
                                stats.glyphs += tail.glyphs;
                                stats.missing += tail.missing;

                                stats.dirty = tail.dirty;
                                for d in tail.diags {
                                    stats.note(&d);
                                }
                                let paint_t = t0.elapsed();
                                let h0 = Instant::now();

                                let prefix = layout_prefix(layout, visible);
                                let hash = incremental_identity(hit.hash, revision, prefix, base_key);
                                let hash_t = h0.elapsed();
                                self.frame_stats.paint_ms += paint_t.as_secs_f64() * 1e3;
                                self.frame_stats.hash_ms += hash_t.as_secs_f64() * 1e3;
                                let bytes = texture.rgba.len() as u64;
                                let texture = Rc::new(texture);
                                self.cache_bytes = self.cache_bytes + bytes - bytes_before;
                                self.cache_clock += 1;
                                self.compose_cache.insert(
                                    layer.clone(),
                                    ComposeCacheEntry {
                                        revision,
                                        base_key,
                                        texture: texture.clone(),
                                        kind: CachedKind::Layout {
                                            underlay,
                                            header,
                                            prefix,
                                            visible,
                                            stats: LayoutStats::of(&stats),
                                        },
                                        hash,
                                        last_use: self.cache_clock,
                                        bytes,
                                    },
                                );
                                return Ok((
                                    Some(ComposedLayer {
                                        texture,
                                        hash,
                                        dirty: stats.dirty,
                                        prev_hash: Some(hit.hash),
                                    }),
                                    stats,
                                ));
                            }
                            Err(_) => {
                                self.cache_bytes = self.cache_bytes.saturating_sub(bytes_before);
                            }
                        }
                    }
                    Some(_) => {
                        self.cache_bytes = self.cache_bytes.saturating_sub(hit.bytes);
                    }
                    None => {
                        self.cache_bytes = self.cache_bytes.saturating_sub(hit.bytes);
                    }
                }
            }

            self.frame_stats.full_bakes += 1;
            let b0 = Instant::now();
            let r0 = Instant::now();
            let base = resolve_base(self)?;
            self.frame_stats.base_ms += r0.elapsed().as_secs_f64() * 1e3;
            let base = match Rc::try_unwrap(base) {
                Ok(texture) => texture,
                Err(rc) => (*rc).clone(),
            };
            let (texture, stats) = if draws.is_empty() {
                self.compose_layer_layout_owned(base, layout)
            } else {
                let mut texture = base;
                let mut stats =
                    self.paint_draw_refs_assets(&mut texture.rgba, texture.width, texture.height, draws, images);
                stats.merge(self.paint_layout(&mut texture.rgba, texture.width, texture.height, layout));
                (texture, stats)
            };
            let h0 = Instant::now();
            let hash = content_hash_rgba(texture.width, texture.height, &texture.rgba);
            let hash_t = h0.elapsed();
            let bake_t = b0.elapsed();
            self.frame_stats.bake_ms += bake_t.as_secs_f64() * 1e3;
            self.frame_stats.hash_ms += hash_t.as_secs_f64() * 1e3;
            if (texture.width, texture.height) > self.frame_stats.max_dims {
                self.frame_stats.max_dims = (texture.width, texture.height);
            }
            let bytes = texture.rgba.len() as u64;
            let texture = Rc::new(texture);
            self.cache_bytes += bytes;
            self.cache_clock += 1;
            self.compose_cache.insert(
                layer.clone(),
                ComposeCacheEntry {
                    revision,
                    base_key,
                    texture: texture.clone(),
                    kind: CachedKind::Layout {
                        underlay: draws.iter().map(|draw| draw.dedup_key()).collect(),
                        header,
                        prefix: layout_prefix(layout, visible),
                        visible,
                        stats: LayoutStats::of(&stats),
                    },
                    hash,
                    last_use: self.cache_clock,
                    bytes,
                },
            );
            self.evict_compose_cache();
            return Ok((
                Some(ComposedLayer {
                    texture,
                    hash,
                    dirty: None,
                    prev_hash: None,
                }),
                stats,
            ));
        }
        if draws.is_empty() {
            return Ok((None, TextPaintStats::default()));
        }

        let image_missing = draws.iter().any(|draw| {
            draw.image
                .as_ref()
                .is_some_and(|image| !images.contains_key(&image.asset))
        });

        if let Some(hit) = self.compose_cache.get_mut(layer) {
            if hit.revision == revision
                && hit.base_key == base_key
                && hit.texture.width == base_dims.0
                && hit.texture.height == base_dims.1
                && !image_missing
                && matches!(&hit.kind, CachedKind::Draws { baked }
                    if baked.len() == draws.len() && baked.iter().zip(draws).all(|(key, draw)| key.matches_draw(draw)))
            {
                self.cache_clock += 1;
                hit.last_use = self.cache_clock;
                self.frame_stats.hits += 1;
                let composed = ComposedLayer {
                    texture: hit.texture.clone(),
                    hash: hit.hash,
                    dirty: None,
                    prev_hash: None,
                };
                return Ok((Some(composed), TextPaintStats::default()));
            }
        }

        let cached = self.compose_cache.remove(layer);
        if let Some(hit) = cached {
            let extends = match &hit.kind {
                CachedKind::Draws { baked } => {
                    hit.base_key == base_key
                        && hit.texture.width == base_dims.0
                        && hit.texture.height == base_dims.1
                        && !image_missing
                        && draws.len() > baked.len()
                        && draws[..baked.len()]
                            .iter()
                            .zip(baked)
                            .all(|(draw, key)| key.matches_draw(draw))
                }
                CachedKind::Layout { .. } => false,
            };
            if extends {
                self.frame_stats.incremental += 1;
                let t0 = Instant::now();
                let CachedKind::Draws { baked: old_baked } = hit.kind else {
                    unreachable!("extends only holds for Draws");
                };
                let baked_len = old_baked.len();
                let mut texture = match Rc::try_unwrap(hit.texture) {
                    Ok(texture) => texture,
                    Err(rc) => (*rc).clone(),
                };
                let stats = self.paint_draw_refs_assets(
                    &mut texture.rgba,
                    texture.width,
                    texture.height,
                    &draws[baked_len..],
                    images,
                );
                let paint_t = t0.elapsed();
                let h0 = Instant::now();

                // A replay can reuse the same revision and prefix with a different tail.
                let mut tail = rustc_hash::FxHasher::default();
                for draw in &draws[baked_len..] {
                    draw.fingerprint().hash(&mut tail);
                }
                let hash = incremental_identity(hit.hash, revision, tail.finish(), base_key);
                let hash_t = h0.elapsed();
                self.frame_stats.paint_ms += paint_t.as_secs_f64() * 1e3;
                self.frame_stats.hash_ms += hash_t.as_secs_f64() * 1e3;

                let mut baked = old_baked;
                baked.extend(draws[baked_len..].iter().map(|d| d.dedup_key()));
                let bytes = texture.rgba.len() as u64;
                let texture = Rc::new(texture);
                self.cache_bytes = self.cache_bytes + bytes - hit.bytes;
                self.cache_clock += 1;
                self.compose_cache.insert(
                    layer.clone(),
                    ComposeCacheEntry {
                        revision,
                        base_key,
                        texture: texture.clone(),
                        kind: CachedKind::Draws { baked },
                        hash,
                        last_use: self.cache_clock,
                        bytes,
                    },
                );
                return Ok((
                    Some(ComposedLayer {
                        texture,
                        hash,
                        dirty: stats.dirty,
                        prev_hash: Some(hit.hash),
                    }),
                    stats,
                ));
            }

            self.cache_bytes = self.cache_bytes.saturating_sub(hit.bytes);
        }
        self.frame_stats.full_bakes += 1;
        let b0 = Instant::now();
        let r0 = Instant::now();
        let base = resolve_base(self)?;
        self.frame_stats.base_ms += r0.elapsed().as_secs_f64() * 1e3;
        let (out, stats) = self.compose_layer_refs_assets(&base, draws, None, images);
        let Some(texture) = out else {
            return Ok((None, stats));
        };
        let h0 = Instant::now();
        let hash = content_hash_rgba(texture.width, texture.height, &texture.rgba);
        let hash_t = h0.elapsed();
        let bake_t = b0.elapsed();
        self.frame_stats.bake_ms += bake_t.as_secs_f64() * 1e3;
        self.frame_stats.hash_ms += hash_t.as_secs_f64() * 1e3;
        if (texture.width, texture.height) > self.frame_stats.max_dims {
            self.frame_stats.max_dims = (texture.width, texture.height);
        }
        let bytes = texture.rgba.len() as u64;
        let texture = Rc::new(texture);
        if image_missing {
            return Ok((
                Some(ComposedLayer {
                    texture,
                    hash,
                    dirty: None,
                    prev_hash: None,
                }),
                stats,
            ));
        }
        self.cache_bytes += bytes;
        self.cache_clock += 1;
        self.compose_cache.insert(
            layer.clone(),
            ComposeCacheEntry {
                revision,
                base_key,
                texture: texture.clone(),
                kind: CachedKind::Draws {
                    baked: draws.iter().map(|d| d.dedup_key()).collect(),
                },
                hash,
                last_use: self.cache_clock,
                bytes,
            },
        );
        self.evict_compose_cache();
        Ok((
            Some(ComposedLayer {
                texture,
                hash,
                dirty: None,
                prev_hash: None,
            }),
            stats,
        ))
    }

    fn evict_compose_cache(&mut self) {
        while self.compose_cache.len() > COMPOSE_CACHE_MAX_ENTRIES || self.cache_bytes > COMPOSE_CACHE_BUDGET_BYTES {
            let mut victims: Vec<(u64, LayerId)> = self
                .compose_cache
                .iter()
                .map(|(id, entry)| (entry.last_use, id.clone()))
                .collect();
            if victims.is_empty() {
                break;
            }
            victims.sort_unstable_by_key(|(last_use, _)| *last_use);
            let drop_n = (victims.len() / 8).max(1);
            for (_, id) in victims.into_iter().take(drop_n) {
                if let Some(entry) = self.compose_cache.remove(&id) {
                    self.cache_bytes = self.cache_bytes.saturating_sub(entry.bytes);
                }
            }
        }
    }

    pub fn begin_frame_stats(&mut self) {
        self.frame_stats = ComposeFrameStats::default();
    }

    #[must_use]
    pub fn take_frame_stats(&mut self) -> ComposeFrameStats {
        std::mem::replace(&mut self.frame_stats, ComposeFrameStats::default())
    }

    pub fn forget_compose_cache(&mut self, layer: &LayerId) {
        if let Some(entry) = self.compose_cache.remove(layer) {
            self.cache_bytes = self.cache_bytes.saturating_sub(entry.bytes);
        }
        self.base_cache.retain(|(id, _), _| id != layer);
        self.base_cache_bytes = self.base_cache.values().map(|e| e.bytes).sum();
    }

    pub fn set_base_cache_enabled(&mut self, on: bool) {
        self.base_cache_enabled = on;
    }

    pub fn cached_base(&mut self, layer: &LayerId, base_hash: u64) -> Option<Rc<Texture>> {
        if !self.base_cache_enabled {
            return None;
        }
        let key = (layer.clone(), base_hash);
        let entry = self.base_cache.get_mut(&key)?;
        self.cache_clock += 1;
        entry.last_use = self.cache_clock;
        self.frame_stats.base_cache_hits += 1;
        Some(Rc::clone(&entry.texture))
    }

    pub fn store_base(&mut self, layer: &LayerId, base_hash: u64, texture: Rc<Texture>) {
        if !self.base_cache_enabled {
            return;
        }
        let bytes = texture.rgba.len() as u64;
        let key = (layer.clone(), base_hash);
        if let Some(old) = self.base_cache.remove(&key) {
            self.base_cache_bytes = self.base_cache_bytes.saturating_sub(old.bytes);
        }
        if bytes > BASE_CACHE_BUDGET_BYTES {
            return;
        }
        while self.base_cache_bytes + bytes > BASE_CACHE_BUDGET_BYTES || self.base_cache.len() >= BASE_CACHE_MAX_ENTRIES
        {
            let victim = self
                .base_cache
                .iter()
                .min_by_key(|(_, entry)| entry.last_use)
                .map(|(key, _)| key.clone());
            let Some(victim) = victim else {
                break;
            };
            if let Some(old) = self.base_cache.remove(&victim) {
                self.base_cache_bytes = self.base_cache_bytes.saturating_sub(old.bytes);
            }
        }
        self.frame_stats.base_cache_stores += 1;
        self.cache_clock += 1;
        self.base_cache.insert(
            key,
            BaseCacheEntry {
                texture,
                last_use: self.cache_clock,
                bytes,
            },
        );
        self.base_cache_bytes += bytes;
    }
}

#[derive(Clone)]
pub struct GlyphPlacement {
    pub x: i32,
    pub y: i32,
    pub image: std::sync::Arc<yu_font::GlyphImage>,
    pub blend: bool,
}

#[derive(Clone)]
pub struct ComposedLayer {
    pub texture: Rc<Texture>,

    pub hash: u64,

    pub dirty: Option<TextRect>,

    pub prev_hash: Option<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::texture::Texture;

    #[test]
    fn display_transform_maps_carrier_chars_and_rules() {
        let mut text = TextComposer::new();
        let map = yu_format::text::CharMap::from_pairs("abc", "甲乙丙").unwrap();
        text.set_transform(Some(std::sync::Arc::new(yu_format::text::TextTransform {
            rules: vec![
                yu_format::text::TextRule::ReplaceChars(map),
                yu_format::text::TextRule::ReplaceFull(vec![("甲乙丙".to_string(), "映射成功".to_string())]),
            ],
        })));
        let bytes = yu_format::Codec::Cp932.encode("abc", b"t").unwrap();
        let (chars, invalid) = text.decode_display(yu_format::Codec::Cp932, &bytes);
        assert_eq!(invalid, 0);
        assert_eq!(chars.iter().collect::<String>(), "映射成功");
    }

    #[test]
    fn base_cache_hits_by_layer_and_hash_and_forgets() {
        let mut text = TextComposer::new();
        text.set_base_cache_enabled(true);
        let layer = LayerId::new(b"L".to_vec());
        let texture = Rc::new(Texture {
            width: 2,
            height: 1,
            rgba: vec![0; 8],
        });
        assert!(text.cached_base(&layer, 7).is_none());
        text.store_base(&layer, 7, Rc::clone(&texture));
        assert!(text.cached_base(&layer, 7).is_some());

        assert!(text.cached_base(&layer, 8).is_none());
        text.forget_compose_cache(&layer);
        assert!(text.cached_base(&layer, 7).is_none());
    }

    #[test]
    fn layout_cache_incremental_matches_full_rebake() {
        use yu_gfx::{TextFlagsSource, TextGlyph, TextStyle};

        fn layout_of(glyphs: &[(&[u8], i64)], visible: usize) -> TextLayoutFrame {
            let shown = glyphs.iter().take(visible).collect::<Vec<_>>();
            TextLayoutFrame {
                target: Some(LayerId::new(b"T".to_vec())),
                origin: (0, 0),
                style: TextStyle::default(),
                glyphs: shown
                    .iter()
                    .map(|(bytes, x)| TextGlyph {
                        bytes: (*bytes).to_vec().into(),
                        codec: Codec::Cp932,
                        full: true,
                        x: *x,
                        y: 0,
                        width: 20,
                        height: 20,
                        style: yu_gfx::TextGlyphStyle::default(),
                        draw_mode: 0,
                        bno: 1,
                    })
                    .collect(),
                line_height: 20,
                chars: shown.len(),
                flags_source: TextFlagsSource::TextFlag,
            }
        }

        let mut text = misans_composer();
        let layer = LayerId::new(b"T".to_vec());
        let base = Texture {
            width: 48,
            height: 24,
            rgba: vec![0; 48 * 24 * 4],
        };
        let base_rc = Rc::new(base.clone());
        let dims = (base.width, base.height);
        let full = layout_of(&[(b"\x82\xa0", 0), (b"\x82\xa2", 20)], 2);
        let compose = |text: &mut TextComposer, layout: &TextLayoutFrame| {
            text.compose_layer_cached_assets(&layer, 1, 42, dims, &[], Some(layout), &BTreeMap::new(), || {
                Ok(Rc::clone(&base_rc))
            })
            .expect("compose")
        };

        // A plain-text underlay must be painted once, then kept beneath new
        // glyphs. Editing it at the same script revision must invalidate it.
        let mut underlay = TextDraw {
            target: layer.clone(),
            bytes: b"A".to_vec(),
            codec: Codec::Cp932,
            x: 0,
            y: 0,
            style: TextStyle::default(),
            set: 0,
            bno: None,
            image: None,
        };
        let first = layout_of(&[(b"\x82\xa0", 0)], 1);
        let mut calls = 0;
        for (layout, x) in [(&first, 0), (&full, 0), (&full, 20)] {
            underlay.x = x;
            let (expected, _) = text.compose_layer_refs_assets(&base, &[&underlay], Some(layout), &BTreeMap::new());
            let (actual, _) = text
                .compose_layer_cached_assets(
                    &layer,
                    1,
                    42,
                    dims,
                    &[&underlay],
                    Some(layout),
                    &BTreeMap::new(),
                    || {
                        calls += 1;
                        Ok(Rc::clone(&base_rc))
                    },
                )
                .unwrap();
            assert_eq!(actual.unwrap().texture.rgba, expected.unwrap().rgba);
        }
        assert_eq!(calls, 2);
        let (out, _stats) = compose(&mut text, &full);
        let full_pixels = out.expect("baked").texture.rgba.clone();

        let one = layout_of(&[(b"\x82\xa0", 0), (b"\x82\xa2", 20)], 1);
        let (out, _) = compose(&mut text, &one);
        assert_ne!(
            out.expect("reveal 1").texture.rgba,
            full_pixels,
            "reveal=1 must not show the second glyph"
        );

        let (out, stats) = compose(&mut text, &full);
        assert_eq!(
            out.expect("incremental").texture.rgba,
            full_pixels,
            "incremental repaint must be byte-identical to a full rebake"
        );
        assert_eq!(stats.glyphs, 2);
        assert_eq!(stats.draws, full.chars);

        let (out, stats) = compose(&mut text, &full);
        assert_eq!(out.expect("hit").texture.rgba, full_pixels);
        assert_eq!((stats.draws, stats.glyphs), (full.chars, 2));

        let (out, _) = compose(&mut text, &one);
        let reveal1 = out.expect("reveal 1 again").texture.rgba.clone();
        let (out, _) = compose(&mut text, &full);
        let inc = out.expect("incremental again");
        let rel = &inc.texture.rgba;
        let dirty = inc.dirty.expect("the incremental path must report a dirty rect");
        let mut bx0 = u32::MAX;
        let mut by0 = u32::MAX;
        let mut bx1 = 0u32;
        let mut by1 = 0u32;
        for y in 0..dims.1 {
            for x in 0..dims.0 {
                let i = ((y * dims.0 + x) * 4) as usize;
                if &rel[i..i + 4] != &reveal1[i..i + 4] {
                    bx0 = bx0.min(x);
                    by0 = by0.min(y);
                    bx1 = bx1.max(x + 1);
                    by1 = by1.max(y + 1);
                }
            }
        }
        assert!(bx1 > bx0 && by1 > by0, "the two layouts must have differing pixels");
        assert!(
            dirty.x0 <= bx0 && dirty.y0 <= by0 && dirty.x1 >= bx1 && dirty.y1 >= by1,
            "dirty rect {dirty:?} does not cover the actual difference ({bx0},{by0})..({bx1},{by1})"
        );
        let mut patched = reveal1;
        for y in dirty.y0..dirty.y1 {
            let row = (y * dims.0) as usize * 4;
            let src = &rel[row + dirty.x0 as usize * 4..row + dirty.x1 as usize * 4];
            let dst = &mut patched[row + dirty.x0 as usize * 4..row + dirty.x1 as usize * 4];
            dst.copy_from_slice(src);
        }
        assert_eq!(
            &patched, rel,
            "applying only the dirty rect must be byte-identical to the full result (partial-upload equivalence)"
        );

        let moved = layout_of(&[(b"\x82\xa0", 0), (b"\x82\xa2", 25)], 2);
        let (out, _) = compose(&mut text, &moved);
        let (reference, _) = text.compose_layer_layout_owned(base, &moved);
        assert_eq!(
            out.expect("moved").texture.rgba,
            reference.rgba,
            "content changes must rebake, with pixels matching direct composition"
        );
    }

    #[test]
    fn draws_incremental_reports_dirty_rect_covering_changes() {
        use yu_gfx::TextStyle;

        let mut text = misans_composer();
        let layer = LayerId::new(b"T".to_vec());
        let base = Texture {
            width: 64,
            height: 24,
            rgba: vec![0; 64 * 24 * 4],
        };
        let base_rc = Rc::new(base.clone());
        let dims = (base.width, base.height);
        let draw = |x: i64| TextDraw {
            target: layer.clone(),
            bytes: b"\x82\xa0".to_vec(),
            codec: Codec::Cp932,
            x,
            y: 0,
            style: TextStyle::default(),

            set: 1,
            bno: None,
            image: None,
        };
        let d0 = draw(0);
        let d1 = draw(20);
        let compose = |text: &mut TextComposer, revision: u64, draws: &[&TextDraw]| {
            text.compose_layer_cached_assets(&layer, revision, 7, dims, draws, None, &BTreeMap::new(), || {
                Ok(Rc::clone(&base_rc))
            })
            .expect("compose")
        };

        let (out, _) = compose(&mut text, 1, &[&d0]);
        let first = out.expect("baked");
        assert!(first.dirty.is_none(), "a full rebake does not report a dirty rect");

        let (out, _) = compose(&mut text, 2, &[&d0, &d1]);
        let inc = out.expect("incremental");
        assert_eq!(
            inc.prev_hash,
            Some(first.hash),
            "the incremental path must carry the previous state identity"
        );
        let dirty = inc.dirty.expect("the incremental path must report a dirty rect");
        let mut bx0 = u32::MAX;
        let mut by0 = u32::MAX;
        let mut bx1 = 0u32;
        let mut by1 = 0u32;
        for y in 0..dims.1 {
            for x in 0..dims.0 {
                let i = ((y * dims.0 + x) * 4) as usize;
                if &inc.texture.rgba[i..i + 4] != &first.texture.rgba[i..i + 4] {
                    bx0 = bx0.min(x);
                    by0 = by0.min(y);
                    bx1 = bx1.max(x + 1);
                    by1 = by1.max(y + 1);
                }
            }
        }
        assert!(
            bx1 > bx0 && by1 > by0,
            "appending a character must produce differing pixels"
        );
        assert!(
            dirty.x0 <= bx0 && dirty.y0 <= by0 && dirty.x1 >= bx1 && dirty.y1 >= by1,
            "dirty rect {dirty:?} does not cover the actual difference ({bx0},{by0})..({bx1},{by1})"
        );
        let mut patched = first.texture.rgba.clone();
        for y in dirty.y0..dirty.y1 {
            let row = (y * dims.0) as usize * 4;
            let src = &inc.texture.rgba[row + dirty.x0 as usize * 4..row + dirty.x1 as usize * 4];
            let dst = &mut patched[row + dirty.x0 as usize * 4..row + dirty.x1 as usize * 4];
            dst.copy_from_slice(src);
        }
        assert_eq!(
            &patched, &inc.texture.rgba,
            "applying only the dirty rect must be byte-identical to the incremental result (partial-upload equivalence)"
        );
    }

    fn misans_source() -> FontSource {
        FontSource::from_bytes(
            include_bytes!("../../../../../switch/assets/fonts/MiSans.ttf").to_vec(),
            yu_font::FaceOrigin::Embedded,
        )
        .expect("bundled MiSans font")
    }

    fn misans_composer() -> TextComposer {
        let source = misans_source();
        let host = source.catalog()[0].name.clone();
        let mut text = TextComposer::with_source(source);
        text.set_default_font(Some(host));
        text
    }

    fn cp932(text: &str) -> Vec<u8> {
        yu_format::Codec::Cp932
            .encode(text, b"test font name")
            .expect("test font name encodes")
    }

    #[test]
    fn host_default_font_maps_defaults_and_invalidates_cache() {
        let mut text = TextComposer::with_source(misans_source());
        let (host, host_face) = {
            let source = text.renderer.as_ref().expect("source").source();
            let host = source.catalog()[0].name.clone();
            let face = source
                .find_family_prefer(&host, yu_font::FaceOrigin::Embedded)
                .expect("catalog face resolves");
            (host, face)
        };

        let engine_key = FaceKey::Name(cp932("ＭＳ ゴシック"));
        assert!(text.resolve_face(&engine_key).is_none());
        assert!(text.faces.contains_key(&engine_key));
        text.set_default_font(Some(host.clone()));
        assert_eq!(text.default_font(), Some(host.as_str()));
        assert!(!text.faces.contains_key(&engine_key));
        let after = text.resolve_face(&engine_key).expect("mapped default").0;
        assert_eq!(
            after, host_face,
            "the default font name must map to the host default font"
        );

        assert_eq!(
            text.resolve_face(&FaceKey::Name(Vec::new())).expect("empty name").0,
            host_face
        );
        assert_eq!(
            text.resolve_face(&FaceKey::Name(cp932(&host)))
                .expect("explicit family")
                .0,
            host_face
        );
        assert_eq!(
            text.resolve_face(&FaceKey::No(0)).expect("host-default NO").0,
            host_face
        );

        let host_bytes = cp932(&host);
        let catalog = text.catalog_cp932();
        assert_eq!(catalog.first(), Some(&host_bytes));
        assert_eq!(
            catalog.iter().filter(|name| **name == host_bytes).count(),
            1,
            "the host default name may appear only once"
        );
        assert_eq!(text.catalog_cp932(), catalog, "the listing must be cached and stable");
        let names = text.catalog_cp932();
        let faces = text.catalog_faces.clone().expect("catalog faces");
        assert_eq!(names.len(), faces.len());
        assert_eq!(faces[0], host_face);
        for (index, face) in faces.iter().enumerate() {
            assert_eq!(
                text.resolve_face(&FaceKey::No(index as i64)).expect("catalog NO").0,
                *face,
                "listing entry {index} misaligns with FONT[NO]"
            );
        }
    }

    #[test]
    fn bundled_fonts_prefers_misans_and_lists_backups() {
        let source = yu_font::FontSource::load_with_extra_bytes(&[
            include_bytes!("../../../../../switch/assets/fonts/MiSans.ttf").to_vec(),
            include_bytes!("../../../../../switch/assets/fonts/OPPOSans.ttf").to_vec(),
            include_bytes!("../../../../../switch/assets/fonts/OPPOSerif.ttf").to_vec(),
        ])
        .unwrap();
        let mut text = TextComposer::with_source(source);
        text.set_default_font(Some("MiSans VF".to_string()));
        let catalog = text.catalog_cp932();
        assert_eq!(catalog.first(), Some(&cp932("MiSans VF")));
        assert!(
            catalog.iter().any(|entry| entry == &cp932("OPPO Sans 4.0")),
            "OPPOSans backup is missing from the font list"
        );
        assert!(
            catalog.iter().any(|entry| entry == &cp932("OPPO Serif SC")),
            "OPPOSerif backup is missing from the font list"
        );
        let sans = text
            .resolve_face(&FaceKey::Name(cp932("MiSans VF")))
            .expect("MiSans face")
            .0;
        let serif = text
            .resolve_face(&FaceKey::Name(cp932("OPPO Serif SC")))
            .expect("OPPO Serif face")
            .0;
        assert_ne!(sans, serif, "MiSans and OPPOSerif must not collapse to one face");
    }

    #[test]
    fn uninstalled_host_default_is_not_advertised() {
        let mut text = misans_composer();
        let name = "Definitely-Not-Installed-Font-12345";
        text.set_default_font(Some(name.to_string()));
        assert_eq!(text.default_font(), Some(name));
        assert!(text.host_default_cp932().is_none());
        assert!(
            !text.catalog_cp932().iter().any(|entry| entry == &cp932(name)),
            "an uninstalled host default name must not appear in the listing"
        );
    }
}

#[cfg(test)]
mod image_glyph_tests {
    use super::*;
    use yu_gfx::{LayerId, TextDraw, TextImage, TextStyle};

    fn image_draw(x: i64, y: i64, tint: Option<u32>) -> TextDraw {
        image_draw_with(x, y, tint, None)
    }

    fn image_draw_with(x: i64, y: i64, tint: Option<u32>, cell: Option<(u32, u32, u32, u32)>) -> TextDraw {
        TextDraw {
            target: LayerId::new(b"T".to_vec()),
            bytes: Vec::new(),
            codec: yu_format::Codec::Cp932,
            x,
            y,
            style: TextStyle::default(),
            set: 0,
            bno: None,
            image: Some(TextImage {
                asset: b"g".to_vec(),
                cell,
                width: 2,
                height: 2,
                tint,
            }),
        }
    }

    #[test]
    fn text_group_lazy_base_and_same_revision_replay() {
        let mut composer = TextComposer::new();
        let layer = LayerId::new(b"T".to_vec());
        let a = image_draw(0, 0, None);
        let b = image_draw(2, 0, None);
        let c = image_draw(4, 0, None);
        let images = BTreeMap::from([(
            b"g".to_vec(),
            Rc::new(Texture {
                width: 2,
                height: 2,
                rgba: vec![255; 16],
            }),
        )]);
        let base = Rc::new(Texture {
            width: 8,
            height: 4,
            rgba: vec![0; 8 * 4 * 4],
        });
        let calls = std::cell::Cell::new(0);
        let mut render = |draws: &[&TextDraw], key| {
            let result = composer
                .compose_layer_with_base(&layer, 7, key, (8, 4), draws, None, &images, |text| {
                    calls.set(calls.get() + 1);
                    text.store_base(&layer, key, Rc::clone(&base));
                    Ok(Rc::clone(&base))
                })
                .unwrap()
                .0
                .unwrap();
            let (expected, _) = composer.compose_layer_refs_assets(&base, draws, None, &images);
            assert_eq!(result.texture.rgba, expected.unwrap().rgba);
            result
        };
        let first = render(&[&a], 1);
        assert_eq!(render(&[&a], 1).hash, first.hash);
        let ab = render(&[&a, &b], 1);
        assert_eq!(ab.prev_hash, Some(first.hash));
        assert_eq!(calls.get(), 1, "neither a cache hit nor an append needs a base");
        let ac = render(&[&a, &c], 1);
        assert_eq!(calls.get(), 2, "same revision and length, different contents");
        render(&[&a], 1);
        let replay = render(&[&a, &c], 1);
        assert_ne!(ab.hash, replay.hash, "two different suffixes must not alias on upload");
        assert_eq!(ac.texture.rgba, replay.texture.rgba);
        render(&[&a, &c], 2);
        assert_eq!(calls.get(), 4, "both truncation and a base change require a rebake");
    }

    #[test]
    fn image_glyph_cell_samples_subrect_only() {
        let mut composer = TextComposer::new();
        let base = Texture {
            width: 8,
            height: 8,
            rgba: vec![0; 8 * 8 * 4],
        };

        let mut rgba = vec![0u8; 4 * 4 * 4];
        for y in 2..4 {
            for x in 2..4 {
                let i = (y * 4 + x) * 4;
                rgba[i..i + 4].copy_from_slice(&[255, 255, 255, 255]);
            }
        }
        let sheet = Texture {
            width: 4,
            height: 4,
            rgba,
        };
        let mut assets = BTreeMap::new();
        assets.insert(b"g".to_vec(), Rc::new(sheet));
        let draw = image_draw_with(0, 0, None, Some((2, 2, 2, 2)));
        let (out, stats) = composer.compose_layer_assets(&base, &[draw], None, &assets);
        let out = out.expect("composed");

        for y in 0..2 {
            for x in 0..2 {
                let i = (y * 8 + x) * 4;
                assert_eq!(&out.rgba[i..i + 4], &[255, 255, 255, 255], "cell unit pixels");
            }
        }

        let i = (2 * 8) * 4;
        assert_eq!(&out.rgba[i..i + 4], &[0, 0, 0, 0], "outside the cell stays transparent");
        assert_eq!(stats.glyphs, 1);
    }

    #[test]
    fn image_glyph_paints_and_tints() {
        let mut composer = TextComposer::new();
        let base = Texture {
            width: 8,
            height: 8,
            rgba: vec![0; 8 * 8 * 4],
        };
        let glyph = Texture {
            width: 2,
            height: 2,
            rgba: vec![255; 2 * 2 * 4],
        };
        let mut assets = BTreeMap::new();
        assets.insert(b"g".to_vec(), Rc::new(glyph));
        let (out, stats) = composer.compose_layer_assets(&base, &[image_draw(2, 2, Some(0x40_4040))], None, &assets);
        let out = out.expect("composed");
        let px = &out.rgba[((2 * 8 + 2) * 4)..((2 * 8 + 2) * 4 + 4)];
        assert_eq!(px, [127, 127, 127, 255], "MEIDO 0x40 = 50% (integer division)");
        assert_eq!(&out.rgba[0..4], [0, 0, 0, 0], "outside the image stays transparent");
        assert_eq!(stats.glyphs, 1);
        assert!(!stats.diags.iter().any(|d| d.contains("missing")));
    }

    #[test]
    fn mixed_layout_cache_preserves_image_prefix_across_replay() {
        let mut composer = TextComposer::new();
        let layer = LayerId::new(b"T".to_vec());
        let base = Rc::new(Texture {
            width: 8,
            height: 4,
            rgba: vec![0; 8 * 4 * 4],
        });

        let layout = TextLayoutFrame {
            target: Some(layer.clone()),
            origin: (4, 0),
            style: TextStyle::default(),
            glyphs: Default::default(),
            line_height: 2,
            chars: 0,
            flags_source: yu_gfx::TextFlagsSource::TextFlag,
        };
        let images = BTreeMap::from([(
            b"g".to_vec(),
            Rc::new(Texture {
                width: 2,
                height: 2,
                rgba: [255, 255, 255, 128].repeat(4),
            }),
        )]);
        let head = image_draw(0, 0, None);
        let tail = image_draw(2, 0, Some(0x4080ff));
        let first = [&head][..].to_vec();
        let both = [&head, &tail];
        let (reference, _) = composer.compose_layer_refs_assets(&base, &both, Some(&layout), &images);
        let reference = reference.expect("uncached mixed surface");
        assert_eq!(reference.rgba[3], 128, "prefix fixture must have ink");
        for (rev, draws) in [(1, first.as_slice()), (2, both.as_slice()), (2, both.as_slice())] {
            let (actual, _) = composer
                .compose_layer_cached_assets(&layer, rev, 1, (8, 4), draws, Some(&layout), &images, || {
                    Ok(Rc::clone(&base))
                })
                .expect("mixed surface");
            let actual = actual.expect("baked");
            assert_eq!(actual.texture.rgba[3], 128, "prefix dropped or double-painted");
            if rev == 2 {
                assert_eq!(actual.texture.rgba, reference.rgba);
            }
        }
    }

    #[test]
    fn missing_image_is_not_cached_and_retries() {
        let mut composer = TextComposer::new();
        let base = Rc::new(Texture {
            width: 8,
            height: 8,
            rgba: vec![0; 8 * 8 * 4],
        });
        let layer = LayerId::new(b"T".to_vec());
        let draw = image_draw(2, 2, None);
        let draws = [&draw];

        let (out, stats) = composer
            .compose_layer_cached_assets(&layer, 1, 42, (8, 8), &draws, None, &BTreeMap::new(), || {
                Ok(Rc::clone(&base))
            })
            .expect("compose");
        assert!(out.is_some());
        assert_eq!(stats.missing, 1);
        assert!(
            composer.compose_cache.is_empty(),
            "missing-image results must not enter the cache"
        );

        let mut assets = BTreeMap::new();
        assets.insert(
            b"g".to_vec(),
            Rc::new(Texture {
                width: 2,
                height: 2,
                rgba: vec![255; 2 * 2 * 4],
            }),
        );
        let (out, stats) = composer
            .compose_layer_cached_assets(&layer, 1, 42, (8, 8), &draws, None, &assets, || Ok(Rc::clone(&base)))
            .expect("compose");
        assert_eq!(stats.glyphs, 1);
        let out = out.expect("composed");
        let px = &out.texture.rgba[((2 * 8 + 2) * 4)..((2 * 8 + 2) * 4 + 4)];
        assert_eq!(px, [255, 255, 255, 255]);
    }
}
