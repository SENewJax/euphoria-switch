use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use rustc_hash::FxHashMap;
use std::hash::{Hash, Hasher};

use yu_format::text::DisplayConfig;
use yu_format::Codec;
use yu_log::Diag;
use yu_rt::event::{ArgValue, Domain, VmEvent};
use yu_rt::tables::TableSet;
use yu_rt::value::Value;

use crate::error;
use crate::frame::{
    probe_order_from_codes, probe_order_from_codes_v500, Clear, ColorSpace, CompositorFrame, TextureFilter, Viewport,
    WindowState,
};
use crate::layer::{
    BlendConfidence, BlendMode, CopyId, EngineValue, ImageFormat, Layer, LayerId, LayerKind, LayerStatus, MovieInfo,
    MovieOverlay, MovieState, SizeU32, SubtitleOverlay, TextureRef, Transition,
};
use crate::op::{
    CopyKind, CopyOp, CopyRegion, CopySource, CopyTiming, ImageAction, ImageOp, ImageTargetBase, Op, OpStatus,
};
use crate::pass::{Pass, PassTarget};
use crate::path;
use crate::table::ParamTable;
use crate::text::{
    TextDraw, TextDrawKey, TextFlagsSource, TextGlyph, TextGlyphStyle, TextLayoutFrame, TextRun, TextStyle,
    MAX_TEXT_DRAWS_PER_LAYER,
};
use crate::transition::{MaskTransform, TransitionDraw};

struct OwnedArg {
    name: Option<std::rc::Rc<str>>,
    slot: u8,
    value: Value,
}

#[derive(Clone, Debug)]
pub struct GfxConfig {
    pub viewport: Viewport,
    pub clear: Clear,
    pub filter: TextureFilter,

    pub image_probe_order: Vec<ImageFormat>,

    pub dx_mode: u32,

    pub main_layer_set: LayerId,

    pub display: DisplayConfig,

    pub cg_timing: bool,

    pub button_number_info: bool,
}

impl GfxConfig {
    pub fn new(viewport: Viewport) -> Self {
        Self {
            viewport,
            clear: Clear::default_black(),
            filter: TextureFilter::unknown(),

            image_probe_order: Vec::new(),
            dx_mode: 0,
            main_layer_set: LayerId::new(b":/W0".to_vec()),
            display: DisplayConfig::default(),
            cg_timing: false,
            button_number_info: false,
        }
    }

    pub fn with_display(mut self, display: DisplayConfig) -> Self {
        self.display = display;
        self
    }

    pub fn with_image_probe_order(mut self, order: Vec<ImageFormat>) -> Self {
        self.image_probe_order = order;
        self
    }

    pub fn with_button_number_info(mut self, enabled: bool) -> Self {
        self.button_number_info = enabled;
        self
    }

    pub fn with_dx_mode(mut self, dx_mode: u32) -> Self {
        self.dx_mode = dx_mode;
        self
    }
}

const MAX_OP_LOG: usize = 16_384;

fn cg_file_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("YU_CG_FILE_TRACE").is_some())
}

fn glyph_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("YU_GLYPH_TRACE").is_some())
}

fn gfx_cmd_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("YU_GFX_CMD_TRACE").is_some())
}

fn trace_domain_call(domain: Domain, name: &str, args: &[ArgValue], frame: u64, call: Option<(u32, u32)>) {
    if !gfx_cmd_trace() || !matches!(domain, Domain::Graphics | Domain::Window | Domain::Movie) {
        return;
    }
    let (sid, pc) = call.map_or((-1, -1), |(sid, pc)| (i64::from(sid), i64::from(pc)));
    let mut line = String::with_capacity(64 + args.len() * 16);
    use std::fmt::Write as _;
    let _ = write!(line, "[gfxcmd] f={frame} s={sid} pc={pc} {name}");
    for a in args {
        let _ = match &a.value {
            Value::Int(v) => write!(line, " {}:{v}", a.slot),
            Value::Float(v) => write!(line, " {}:{v}", a.slot),

            Value::Str(bytes) => {
                write!(line, " {}:{}", a.slot, String::from_utf8_lossy(bytes))
            }
        };
    }
    eprintln!("{line}");
}
struct Node {
    layer: Arc<Layer>,
    motion_revision: u64,
    parent: Option<LayerId>,

    children: rustc_hash::FxHashSet<LayerId>,

    order: std::cell::RefCell<Option<std::rc::Rc<[LayerId]>>>,
}

#[derive(Clone, Debug, Default)]
struct LayerTexts {
    draws: std::collections::VecDeque<TextDraw>,

    seen: rustc_hash::FxHashMap<u64, Vec<TextDrawKey>>,
    dropped: u64,

    revision: u64,
}

impl LayerTexts {
    fn push(&mut self, draw: TextDraw) -> bool {
        let fp = draw.fingerprint();
        if self
            .seen
            .get(&fp)
            .is_some_and(|bucket| bucket.iter().any(|key| key.matches_draw(&draw)))
        {
            return false;
        }
        if self.draws.len() >= MAX_TEXT_DRAWS_PER_LAYER {
            let oldest = self.draws.pop_front().expect("len >= cap");
            let ofp = oldest.fingerprint();
            if let Some(bucket) = self.seen.get_mut(&ofp) {
                if let Some(pos) = bucket.iter().position(|key| key.matches_draw(&oldest)) {
                    bucket.remove(pos);
                }
                if bucket.is_empty() {
                    self.seen.remove(&ofp);
                }
            }
            self.dropped += 1;
        }
        self.seen.entry(fp).or_default().push(draw.dedup_key());
        self.draws.push_back(draw);
        true
    }
}

#[derive(Clone, Debug)]
struct GlyphChain {
    asset: Vec<u8>,

    cell: Option<(u32, u32, u32, u32)>,
    width: u32,
    height: u32,
    tint: Option<u32>,

    copy_id: Option<CopyId>,

    meido_seq: Option<u64>,

    merged: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct LayerTail {
    last_non_meido_seq: u64,

    last_meido: Option<(u64, Option<u32>)>,
}

fn decrement_layer_count(counts: &mut rustc_hash::FxHashMap<LayerId, u32>, id: &LayerId) {
    let Some(count) = counts.get_mut(id) else {
        return;
    };
    *count = count.saturating_sub(1);
    if *count == 0 {
        counts.remove(id);
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct MenuEntry {
    name: Option<Vec<u8>>,

    enabled: Option<i64>,

    alpha: Option<i64>,

    z: Option<i64>,

    check: Option<i64>,

    code: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameRefresh {
    Unchanged,
    Updated,
    Rebuild,
}

pub struct GfxState {
    params: ParamTable,
    config: GfxConfig,

    text_codec: Codec,

    nodes: FxHashMap<LayerId, Node>,
    seq: u64,
    copy_seq: u64,

    texture_seq: u64,

    frame_start_seq: u64,
    frame: u64,
    // Independent of the VM clock. Committing a texture prefix also changes the next frame.
    frame_revision: std::cell::Cell<u64>,
    structural_revision: std::cell::Cell<u64>,
    z_revision: u64,
    hit_order: std::cell::RefCell<Option<(u64, std::rc::Rc<[Arc<Layer>]>)>>,
    screen_hashes: std::cell::RefCell<ScreenHashes>,

    style: TextStyle,

    style_slots: [TextStyle; 8],

    style_slot: usize,

    text_pending: Option<TextPending>,

    current_text: LayerId,

    text_surface: TextSurface,

    text_layout_cache: std::cell::RefCell<Option<(u64, TextLayoutFrame)>>,

    text_revision_seq: u64,

    text_draws: BTreeMap<LayerId, LayerTexts>,

    text_draws_rev: u64,

    text_draws_cache: std::cell::RefCell<Option<(u64, std::sync::Arc<[crate::text::TextDraw]>)>>,

    glyph_chains: BTreeMap<LayerId, GlyphChain>,
    copy_log: Vec<CopyOp>,
    image_log: Vec<ImageOp>,

    pending_removed: rustc_hash::FxHashSet<LayerId>,

    snapshot_reads: rustc_hash::FxHashMap<CopyId, smallvec::SmallVec<[(u64, u32); 2]>>,
    image_target_counts: rustc_hash::FxHashMap<LayerId, u32>,
    copy_dest_counts: rustc_hash::FxHashMap<LayerId, u32>,

    layer_tail: rustc_hash::FxHashMap<LayerId, LayerTail>,

    chain_diag_budget: u8,

    copy_log_dropped: u64,
    image_log_dropped: u64,

    diags: BTreeMap<std::rc::Rc<(String, String, String)>, error::FrameDiag>,

    last_diag_key: Option<std::rc::Rc<(String, String, String)>>,

    script_labels: rustc_hash::FxHashMap<u32, std::rc::Rc<str>>,

    cur_call: Option<(u32, u32)>,

    cur_call_cmd: String,

    cg_names: Vec<Option<std::rc::Rc<str>>>,

    cgact_names: Vec<Option<std::rc::Rc<str>>>,
    cgend_names: Vec<Option<std::rc::Rc<str>>>,

    menu_names: Vec<Option<std::rc::Rc<str>>>,

    idno_alias: bool,

    menu: BTreeMap<Vec<u8>, MenuEntry>,

    windows: BTreeMap<u8, WindowState>,

    asset_sizes: FxHashMap<Vec<u8>, SizeU32>,

    movie_metas: FxHashMap<Vec<u8>, MovieInfo>,

    movie_overlay: Option<MovieOverlay>,

    subtitle_overlay: Option<SubtitleOverlay>,

    font_families: Vec<Vec<u8>>,

    font_default_name: Option<Vec<u8>>,

    font_engine_families: Vec<Vec<u8>>,

    screen_snapshots: BTreeMap<CopyId, std::sync::Arc<crate::frame::ScreenSnapshot>>,

    snapshot_layers_rev: u64,

    snapshot_layers_cache: std::cell::RefCell<Option<(u64, std::rc::Rc<std::collections::HashSet<LayerId>>)>>,

    last_screen_key: std::cell::Cell<Option<u64>>,

    last_screen_capture: Option<(u64, std::sync::Arc<crate::frame::ScreenSnapshot>)>,

    windows_rev: u64,
    windows_cache: std::cell::RefCell<Option<(u64, Vec<WindowState>)>>,

    diags_rev: u64,
    diags_cache: std::cell::RefCell<Option<(u64, Vec<error::FrameDiag>)>>,

    baked_images: std::cell::RefCell<BTreeMap<LayerId, (TextureRef, i16, u64)>>,

    pending_baked: std::cell::RefCell<BTreeMap<LayerId, (TextureRef, i16, u64)>>,

    baked_copies: std::cell::RefCell<BTreeSet<CopyId>>,

    pending_copies: std::cell::RefCell<BTreeMap<CopyId, LayerId>>,

    snapshot_sizes: BTreeMap<CopyId, SizeU32>,

    snapshot_origins: BTreeMap<CopyId, (i64, i64)>,

    snapshot_files: BTreeMap<CopyId, Vec<u8>>,

    snapshot_sources: BTreeMap<CopyId, CopyId>,

    snapshot_regions: BTreeMap<CopyId, CopyRegion>,

    pointer: (i64, i64),

    preload_pending: BTreeSet<Vec<u8>>,

    preloaded: BTreeSet<Vec<u8>>,

    missing_cg_reported: BTreeSet<LayerId>,
}

pub type TextView<'a> = (&'a [u8], Option<&'a [u8]>, &'a TextStyle, (i64, i64));

#[derive(Clone, Debug, Default)]
struct TextPending {
    bytes: Vec<u8>,

    flags: Option<Vec<u8>>,
    style: TextStyle,
    frame: u64,
}

#[derive(Clone, Debug, Default)]
struct TextSurface {
    layer: Option<LayerId>,
    page_seq: u64,

    applied: usize,
    glyphs: crate::text::TextGlyphs,

    rev: u64,
}

#[derive(Default)]
struct ProbeCache {
    sorted: rustc_hash::FxHashMap<Option<LayerId>, std::rc::Rc<[LayerId]>>,

    visible: rustc_hash::FxHashMap<LayerId, bool>,

    mask_base: rustc_hash::FxHashMap<LayerId, Option<TextureRef>>,

    mask_transform: rustc_hash::FxHashMap<LayerId, MaskTransform>,
}

pub trait TextureSampler {
    fn size(&mut self, texture: &TextureRef) -> Option<SizeU32>;

    fn sample(&mut self, texture: &TextureRef, x: i64, y: i64) -> Option<[u8; 4]>;
}

fn alias_legacy_layer_names(names: Vec<Option<std::rc::Rc<str>>>) -> Vec<Option<std::rc::Rc<str>>> {
    let has = |target: &str| names.iter().flatten().any(|n| &**n == target);
    let idno = has("IDNO");
    let tidno = has("TIDNO");
    names
        .into_iter()
        .map(|slot| {
            slot.map(|name| {
                let mapped = match &*name {
                    "NO" if !idno => Some("IDNO"),
                    "NO2" if !idno => Some("IDNO2"),
                    "NO3" if !idno => Some("IDNO3"),
                    "TNO" if !tidno => Some("TIDNO"),
                    _ => None,
                };
                mapped.map_or(name, std::rc::Rc::from)
            })
        })
        .collect()
}

fn compact_image_log_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| matches!(std::env::var("YU_GFX_COMPACT_IMAGE_LOG").as_deref(), Ok("1" | "true")))
}

impl GfxState {
    pub fn from_tables(tables: &TableSet, mut config: GfxConfig) -> Result<Self, Diag> {
        let params = ParamTable::from_tables(tables);
        params.validate()?;

        let order = if tables.boot.yscm.version == 500 {
            probe_order_from_codes_v500(&tables.boot.config.image_ext_order)
        } else {
            probe_order_from_codes(&tables.boot.config.image_ext_order)
        };

        if !order.is_empty() {
            config.image_probe_order = order;
        }
        if config.image_probe_order.is_empty() {
            return Err(error::fatal(
                error::code::CONFIG_PROBE_ORDER_MISSING,
                "the project's yscfg image_ext_order is empty and the host did not inject a probe order; refusing to start per A5 (no built-in fallback table)",
            )
            .at_table("yscfg"));
        }
        let cfg = &tables.boot.config;
        if cfg.width != 0 && cfg.height != 0 {
            config.viewport = Viewport::new(cfg.width, cfg.height);
        }
        Ok(Self::new(params, config))
    }

    pub fn new(params: ParamTable, config: GfxConfig) -> Self {
        let mut windows = BTreeMap::new();
        windows.insert(0, WindowState::new(0, Some(config.main_layer_set.clone())));

        let cg_names = alias_legacy_layer_names(match params.names_for("CG") {
            Some(names) => names.to_vec(),
            None => Vec::new(),
        });
        let cgact_names = alias_legacy_layer_names(match params.names_for("CGACT") {
            Some(names) => names.to_vec(),
            None => Vec::new(),
        });
        let cgend_names = alias_legacy_layer_names(match params.names_for("CGEND") {
            Some(names) => names.to_vec(),
            None => Vec::new(),
        });
        let menu_names = match params.names_for("MENU") {
            Some(names) => names.to_vec(),
            None => Vec::new(),
        };
        let idno_alias = params.names_for("CGINFO").is_some_and(|names| {
            names.iter().flatten().any(|n| &**n == "NO") && !names.iter().flatten().any(|n| &**n == "IDNO")
        });
        let text_codec = config.display.default;
        let mut s = Self {
            params,
            config,
            text_codec,
            nodes: FxHashMap::default(),
            seq: 0,
            copy_seq: 0,
            texture_seq: 0,
            frame_start_seq: 0,
            frame: 0,
            frame_revision: std::cell::Cell::new(0),
            structural_revision: std::cell::Cell::new(0),
            z_revision: 0,
            hit_order: Default::default(),
            screen_hashes: Default::default(),
            style: TextStyle::default(),
            style_slots: std::array::from_fn(|_| TextStyle::default()),
            style_slot: 0,
            text_pending: None,
            current_text: LayerId::new(Vec::new()),
            text_surface: TextSurface::default(),
            text_layout_cache: std::cell::RefCell::new(None),
            text_revision_seq: 0,
            text_draws: BTreeMap::new(),
            text_draws_rev: 0,
            text_draws_cache: std::cell::RefCell::new(None),
            pending_removed: rustc_hash::FxHashSet::default(),
            glyph_chains: BTreeMap::new(),
            copy_log: Vec::new(),
            image_log: Vec::new(),
            snapshot_reads: rustc_hash::FxHashMap::default(),
            image_target_counts: rustc_hash::FxHashMap::default(),
            copy_dest_counts: rustc_hash::FxHashMap::default(),
            layer_tail: rustc_hash::FxHashMap::default(),
            chain_diag_budget: 8,
            copy_log_dropped: 0,
            image_log_dropped: 0,
            diags: BTreeMap::new(),
            last_diag_key: None,
            script_labels: rustc_hash::FxHashMap::default(),
            cur_call: None,
            cur_call_cmd: String::new(),
            cg_names,
            cgact_names,
            cgend_names,
            menu_names,
            idno_alias,
            menu: BTreeMap::new(),
            windows,
            asset_sizes: FxHashMap::default(),
            movie_metas: FxHashMap::default(),
            movie_overlay: None,
            subtitle_overlay: None,
            font_families: Vec::new(),
            font_default_name: None,
            font_engine_families: Vec::new(),
            screen_snapshots: BTreeMap::new(),
            snapshot_layers_rev: 0,
            snapshot_layers_cache: std::cell::RefCell::new(None),
            last_screen_key: std::cell::Cell::new(None),
            last_screen_capture: None,
            windows_rev: 0,
            windows_cache: std::cell::RefCell::new(None),
            diags_rev: 0,
            diags_cache: std::cell::RefCell::new(None),
            baked_images: std::cell::RefCell::new(BTreeMap::new()),
            pending_baked: std::cell::RefCell::new(BTreeMap::new()),
            baked_copies: std::cell::RefCell::new(BTreeSet::new()),
            pending_copies: std::cell::RefCell::new(BTreeMap::new()),
            snapshot_sizes: BTreeMap::new(),
            snapshot_origins: BTreeMap::new(),
            snapshot_files: BTreeMap::new(),
            snapshot_sources: BTreeMap::new(),
            snapshot_regions: BTreeMap::new(),
            preload_pending: BTreeSet::new(),
            preloaded: BTreeSet::new(),
            missing_cg_reported: BTreeSet::new(),
            pointer: (0, 0),
        };
        s.ensure_w0();
        s
    }

    pub fn config(&self) -> &GfxConfig {
        &self.config
    }

    pub fn set_viewport(&mut self, viewport: Viewport) {
        self.invalidate_frame();
        self.config.viewport = viewport;
        if let Some(w0) = self.nodes.get_mut(&Self::w0()) {
            Arc::make_mut(&mut w0.layer).kind = LayerKind::Group {
                size: Some(viewport_to_size(viewport)),
            };
        }
    }

    pub fn set_filter(&mut self, filter: TextureFilter) {
        self.invalidate_frame();
        self.config.filter = filter;
    }

    pub fn set_dx_mode(&mut self, dx_mode: u32) {
        self.invalidate_frame();
        self.config.dx_mode = dx_mode;
    }

    pub fn set_asset_size(&mut self, key: &[u8], size: SizeU32) {
        self.invalidate_frame();
        self.asset_sizes.insert(key.to_vec(), size);
        if size.width == 0 || size.height == 0 {
            return;
        }

        let pending: Vec<(CopyId, CopyRegion)> = self
            .snapshot_files
            .iter()
            .filter(|(id, file)| file.as_slice() == key && !self.snapshot_sizes.contains_key(id))
            .map(|(id, _)| (*id, self.snapshot_regions.get(id).copied().unwrap_or(CopyRegion::Full)))
            .collect();
        for (id, region) in pending {
            if let Some((display, origin)) = snapshot_region_display(size, region) {
                self.snapshot_sizes.insert(id, display);
                if let Some(origin) = origin {
                    self.snapshot_origins.insert(id, origin);
                }
            }
        }
    }

    fn snapshot_display_size(&self, id: CopyId) -> Option<SizeU32> {
        let mut current = id;
        let mut regions: Vec<CopyRegion> = Vec::new();
        for _ in 0..64 {
            let mut base = None;
            if let Some(size) = self.snapshot_sizes.get(&current) {
                base = Some(*size);
            } else if let Some(file) = self.snapshot_files.get(&current) {
                if let Some(size) = self.asset_sizes.get(file) {
                    let region = self.snapshot_regions.get(&current).copied().unwrap_or(CopyRegion::Full);
                    base = snapshot_region_display(*size, region).map(|(display, _)| display);
                }
            }
            if let Some(mut size) = base {
                for region in regions.iter().rev() {
                    size = snapshot_region_display(size, *region)?.0;
                }
                return Some(size);
            }
            let source = self.snapshot_sources.get(&current)?;
            regions.push(self.snapshot_regions.get(&current).copied().unwrap_or(CopyRegion::Full));
            current = *source;
        }
        None
    }

    pub fn set_movie_meta(&mut self, key: &[u8], info: MovieInfo) {
        self.invalidate_frame();
        self.movie_metas.insert(key.to_vec(), info);
    }

    pub fn movie_meta(&self, key: &[u8]) -> Option<MovieInfo> {
        self.movie_metas.get(key).copied()
    }

    pub fn set_movie_overlay(&mut self, overlay: Option<MovieOverlay>) {
        if self.movie_overlay == overlay {
            return;
        }

        let leaving_movie = self.movie_overlay.is_some() && overlay.is_none();
        self.movie_overlay = overlay;
        if leaving_movie {
            self.baked_copies.borrow_mut().clear();
        }
        self.invalidate_frame();
    }

    pub fn movie_overlay(&self) -> Option<&MovieOverlay> {
        self.movie_overlay.as_ref()
    }

    pub fn set_subtitle_overlay(&mut self, overlay: Option<SubtitleOverlay>) {
        if self.subtitle_overlay == overlay {
            return;
        }
        self.subtitle_overlay = overlay;
        self.invalidate_frame();
    }

    pub fn subtitle_overlay(&self) -> Option<&SubtitleOverlay> {
        self.subtitle_overlay.as_ref()
    }

    pub fn set_layer_asset(&mut self, id: &LayerId, key: Vec<u8>, size: SizeU32) -> bool {
        self.invalidate_frame();
        self.asset_sizes.insert(key.clone(), size);

        let mut created = false;
        if !self.nodes.contains_key(id) {
            self.create_image(id, TextureRef::Asset(key.clone()), Some(size));
            created = true;
        }
        self.push_diag(
            "LOAD",
            error::verbose(
                error::code::TEXTURE_MISSING,
                format!(
                    "LOAD[ID] layer `{}` image {}x{} (created={created})",
                    id.display(),
                    size.width,
                    size.height
                ),
            ),
        );
        let Some(node) = self.nodes.get_mut(id) else {
            return false;
        };
        let layer = Arc::make_mut(&mut node.layer);
        layer.texture = TextureRef::Asset(key);

        layer.display_rect = None;
        layer.kind = LayerKind::Image { size: Some(size) };
        layer.fill = None;

        layer.alpha = 256;
        layer.visible = true;
        layer.reset_status();
        true
    }

    pub fn set_font_families(&mut self, families: Vec<Vec<u8>>) {
        self.invalidate_frame();
        self.font_families = families;
    }

    pub fn set_font_selection_meta(&mut self, default_name: Option<Vec<u8>>, engine_families: Vec<Vec<u8>>) {
        self.font_default_name = default_name;
        self.font_engine_families = engine_families;
    }

    pub fn pointer(&self) -> (i64, i64) {
        self.pointer
    }

    pub fn set_pointer(&mut self, x: i64, y: i64) {
        self.pointer = (x, y);
    }

    pub fn asset_size(&self, key: &[u8]) -> Option<SizeU32> {
        self.asset_sizes.get(key).copied()
    }

    pub fn layer(&self, id: &LayerId) -> Option<&Layer> {
        self.nodes.get(id).map(|n| n.layer.as_ref())
    }

    #[must_use]
    pub fn layer_snapshot(&self) -> Vec<(String, i64, i16, bool, f64, f64)> {
        let mut out: Vec<(String, i64, i16, bool, f64, f64)> = self
            .nodes
            .values()
            .map(|n| {
                (
                    n.layer.id.display(),
                    n.layer.z,
                    n.layer.alpha,
                    n.layer.visible,
                    n.layer.transform.x,
                    n.layer.transform.y,
                )
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out
    }

    pub fn diagnostics(&self) -> Vec<error::FrameDiag> {
        self.diags.values().cloned().collect()
    }

    pub fn dropped_ops(&self) -> (u64, u64) {
        (self.copy_log_dropped, self.image_log_dropped)
    }

    pub fn copies(&self) -> &[CopyOp] {
        &self.copy_log
    }

    #[must_use]
    pub fn snapshot_meta_len(&self) -> (usize, usize) {
        (self.snapshot_sizes.len(), self.snapshot_files.len())
    }

    pub fn images(&self) -> &[ImageOp] {
        &self.image_log
    }

    fn payload_codec(&self, _bytes: &[u8]) -> Codec {
        self.text_codec
    }

    fn current_text_codec(&self) -> yu_format::Codec {
        self.text_codec
    }

    pub fn set_text_codec(&mut self, codec: Codec) {
        if self.text_codec == codec {
            return;
        }
        self.text_codec = codec;
        self.text_layout_cache.replace(None);
        self.text_draws_cache.replace(None);
        self.invalidate_frame();
    }

    pub fn apply_text_frame(&mut self, frame: &yu_rt::text::TextFrame) {
        let id = text_layer_path(&frame.layer_id);
        let changed =
            self.text_surface.layer.as_ref() != Some(&id) || self.text_surface.page_seq != frame.page_clear_seq;
        let pending_changed = self.text_pending.as_ref().is_none_or(|p| {
            p.bytes != frame.bytes || p.flags.as_deref() != Some(frame.flags.as_slice()) || p.style != self.style
        });
        if !changed && !pending_changed && self.current_text == id && frame.steps.is_empty() {
            self.text_surface.applied = frame.first_step;
            return;
        }
        self.invalidate_frame();
        if changed {
            let rev = self.text_surface.rev.wrapping_add(1);
            self.text_surface = TextSurface {
                layer: Some(id.clone()),
                page_seq: frame.page_clear_seq,
                rev,
                ..TextSurface::default()
            };
        }
        self.current_text = id;

        if pending_changed {
            self.text_pending = Some(TextPending {
                bytes: frame.bytes.clone(),
                flags: Some(frame.flags.clone()),
                style: self.style.clone(),
                frame: self.frame,
            });
        }

        let mut skip = 0usize;
        if frame.first_step < self.text_surface.applied {
            skip = self.text_surface.applied - frame.first_step;
        }
        for step in frame.steps.iter().skip(skip) {
            match step {
                yu_rt::text::TextStep::Glyph(g) => {
                    self.text_surface.glyphs.push(text_glyph_from_draw(g));
                }
                yu_rt::text::TextStep::PageClear => {
                    self.text_surface.glyphs.clear();
                    let layer = self.text_surface.layer.clone();
                    if let Some(layer) = layer {
                        self.clear_layer_texts(&layer);
                    }
                }
            }
        }
        self.text_surface.applied = frame.first_step + frame.steps.len();

        if changed || !frame.steps.is_empty() {
            self.text_surface.rev = self.text_surface.rev.wrapping_add(1);
        }
    }

    pub fn text_layer_surface(&self, raw_id: &[u8]) -> Option<(i64, i64)> {
        if raw_id.is_empty() {
            return None;
        }
        let id = text_layer_path(raw_id);
        let node = self.nodes.get(&id)?;
        let size = node.layer.image_size()?;
        if size.width == 0 || size.height == 0 {
            return None;
        }
        Some((i64::from(size.width), i64::from(size.height)))
    }

    pub fn clear_text_pending(&mut self) {
        if self.text_pending.take().is_some() {
            self.invalidate_frame();
        }
    }

    pub fn clear_text(&mut self) {
        self.invalidate_frame();
        self.text_pending = None;
        let rev = self.text_surface.rev.wrapping_add(1);
        self.text_surface = TextSurface {
            rev,
            ..TextSurface::default()
        };
        self.current_text = LayerId::new(Vec::new());
    }

    pub fn text_state(&self) -> TextView<'_> {
        match &self.text_pending {
            Some(b) => (&b.bytes, b.flags.as_deref(), &b.style, (0, 0)),
            None => (&[], None, &self.style, (0, 0)),
        }
    }

    pub fn consume_events(&mut self, events: &[VmEvent]) {
        for ev in events {
            self.on_event(ev);
        }
    }

    fn invalidate_frame(&self) {
        self.frame_revision.set(self.frame_revision.get().wrapping_add(1));
        self.structural_revision.set(self.frame_revision.get());
        self.hit_order.borrow_mut().take();
        self.discard_baked();
    }

    /// Record this alongside the frame, before calling commit_baked.
    pub fn frame_revision(&self) -> u64 {
        self.frame_revision.get()
    }

    /// Reuse a frame produced by this state only if its complete projection is still valid.
    pub fn refresh_unchanged_frame(&self, previous: &mut CompositorFrame, revision: u64) -> bool {
        if self.frame_revision.get() != revision || self.snapshot_age_changed(previous.frame) {
            return false;
        }
        previous.frame = self.frame;
        true
    }

    fn snapshot_age_changed(&self, previous: u64) -> bool {
        // A screen copy can emit a synthetic pass on its birth frame and pin
        // resources one more frame. Account for skipped logical frames.
        previous != self.frame
            && self
                .screen_snapshots
                .values()
                .any(|s| s.frame.saturating_add(1) >= previous.min(self.frame))
    }

    /// Update the previous projection only when the same layers and passes are
    /// still required. Flat sprites can also change depth without re-walking the tree.
    pub fn refresh_frame(&self, previous: &mut CompositorFrame, revision: u64) -> FrameRefresh {
        if self.refresh_unchanged_frame(previous, revision) {
            return FrameRefresh::Unchanged;
        }
        if revision < self.structural_revision.get()
            || revision >= self.frame_revision.get()
            || self.movie_overlay.is_some()
            || self.snapshot_age_changed(previous.frame)
            || (self.subtitle_overlay.is_some() && self.nodes.contains_key(b":/SUBTITLE".as_slice()))
        {
            return FrameRefresh::Rebuild;
        }
        let reorder = self.z_revision > revision;
        if reorder {
            // The global sort is only equivalent to painter order for direct
            // siblings. Never reorder nested subtrees, generated ops or subtitles.
            let [pass] = previous.passes.as_slice() else {
                return FrameRefresh::Rebuild;
            };
            if self.subtitle_overlay.is_some()
                || pass.target != PassTarget::Screen
                || !pass.ops.iter().all(|op| {
                    matches!(op, Op::Layer(l)
                    if self.nodes.get(&l.id).and_then(|n| n.parent.as_ref()).is_some_and(|p| self.is_main_group(p)))
                })
            {
                return FrameRefresh::Rebuild;
            }
        }
        // Baked copies and image operations leave history in the logs. Only
        // live texture passes require replay and pending-bake bookkeeping.
        let moved = |id: &LayerId| self.nodes.get(id).is_some_and(|n| n.motion_revision > revision);
        for pass in &previous.passes {
            if matches!(pass.target, PassTarget::Texture(_)) {
                return FrameRefresh::Rebuild;
            }
            for op in &pass.ops {
                match op {
                    Op::Layer(layer) if layer.parts.is_empty() && layer.mask.is_none() => {}
                    Op::Group(group) if group.layer.mask.is_none() => {}
                    Op::Image(_) | Op::Copy(_) => return FrameRefresh::Rebuild,
                    _ => {
                        let mut affected = false;
                        Self::for_each_op_layer(op, |id| affected |= moved(id));
                        if affected {
                            return FrameRefresh::Rebuild;
                        }
                    }
                }
            }
        }
        // Failed copies may keep a different texture on the projected layer.
        if !self.copy_log.is_empty()
            && previous.layers.iter().any(|layer| {
                self.nodes
                    .get(&layer.id)
                    .is_some_and(|n| n.motion_revision > revision && layer.texture != n.layer.texture)
            })
        {
            return FrameRefresh::Rebuild;
        }
        let mut changed = false;
        let mut update = |layer: &mut Arc<Layer>| {
            // A fixed subtitle is synthetic. Changes to it invalidate the projection.
            let Some(node) = self.nodes.get(&layer.id) else { return };
            let current = &node.layer;
            if node.motion_revision > revision && !Arc::ptr_eq(layer, current) {
                changed |= **layer != **current;
                *layer = Arc::clone(current);
            }
        };
        previous.layers.iter_mut().for_each(&mut update);
        if let Some(active) = &mut previous.active_layers {
            active.iter_mut().for_each(&mut update);
        }
        for op in previous.passes.iter_mut().flat_map(|pass| &mut pass.ops) {
            match op {
                Op::Layer(layer) => update(layer),
                Op::Group(group) => update(&mut group.layer),
                _ => {} // No moving dependencies, checked above.
            }
        }
        previous.frame = self.frame;
        if !changed {
            return FrameRefresh::Unchanged;
        }
        if reorder {
            let cmp = |a: &Arc<Layer>, b: &Arc<Layer>| (a.z, a.seq, &a.id).cmp(&(b.z, b.seq, &b.id));
            previous.layers.sort_unstable_by(cmp);
            if let Some(active) = previous.active_layers.as_mut() {
                active.sort_unstable_by(cmp);
            }
            previous.passes[0].ops.sort_unstable_by(|a, b| match (a, b) {
                (Op::Layer(a), Op::Layer(b)) => cmp(a, b),
                _ => unreachable!("only direct image layers are sorted"),
            });
        }
        self.last_screen_key.set(Some(self.screen_contract_key(
            &previous.passes,
            &self.copy_log,
            &self.image_log,
            &previous.text_draws,
            &previous.text_revisions,
            previous.text_layout.as_ref(),
        )));
        FrameRefresh::Updated
    }

    pub fn on_domain(
        &mut self,
        domain: Domain,
        name: &str,
        args: &[ArgValue],
        frame: u64,
        script: Option<u32>,
        pc: Option<u32>,
    ) {
        self.invalidate_frame();
        self.frame = frame;

        self.cur_call = script.zip(pc);
        self.cur_call_cmd.clear();
        self.cur_call_cmd.push_str(name);
        trace_domain_call(domain, name, args, frame, self.cur_call);
        match domain {
            Domain::Graphics => self.dispatch(name, args),
            Domain::Window => self.dispatch_window(name, args),
            Domain::Movie => self.dispatch_movie(name, args),
            Domain::Menu => self.dispatch_menu(name, args),
            _ => {}
        }
        self.cur_call = None;
    }

    pub fn on_event(&mut self, ev: &VmEvent) {
        match ev {
            VmEvent::FrameStart { frame } => {
                self.discard_baked();
                self.frame = *frame;
                self.frame_start_seq = self.texture_seq;

                if !self.diags.is_empty() {
                    self.invalidate_frame();
                    self.diags.clear();
                    self.diags_rev = self.diags_rev.wrapping_add(1);
                }
                self.last_diag_key = None;

                self.last_screen_capture = None;

                if compact_image_log_enabled() {
                    self.compact_baked_image_log();
                }
            }
            VmEvent::FrameEnd { frame } => {
                self.frame = *frame;
                if !self.pending_removed.is_empty() {
                    self.invalidate_frame();
                } else {
                    self.discard_baked();
                }
                self.flush_pending_removals();
            }
            VmEvent::Text { frame, id, bytes } => {
                self.invalidate_frame();
                self.frame = *frame;
                self.current_text = text_layer_path(id);
                let pending = self.text_pending.get_or_insert_with(TextPending::default);
                pending.bytes.extend_from_slice(bytes);

                pending.flags = None;
                pending.style = self.style.clone();
                pending.frame = *frame;
            }
            VmEvent::DomainCall {
                frame,
                domain,
                name,
                args,
                script,
                pc,
            } => {
                self.invalidate_frame();
                self.frame = *frame;

                self.cur_call = script.zip(*pc);
                self.cur_call_cmd.clear();
                self.cur_call_cmd.push_str(name);
                trace_domain_call(*domain, name, args, *frame, self.cur_call);
                match domain {
                    Domain::Graphics => self.dispatch(name, args),
                    Domain::Window => self.dispatch_window(name, args),
                    Domain::Movie => self.dispatch_movie(name, args),

                    _ => {}
                }
                self.cur_call = None;
            }
            _ => {}
        }
    }

    fn subtitle_layer_arc(overlay: &SubtitleOverlay) -> Arc<Layer> {
        Arc::new(Layer {
            id: LayerId::new(b":/SUBTITLE".to_vec()),
            seq: 0,
            z: i64::MAX,
            alpha: 256,
            blend: BlendMode::Normal,
            visible: true,
            kind: LayerKind::Image {
                size: Some(SizeU32 {
                    width: overlay.rect.width.max(1) as u32,
                    height: overlay.rect.height.max(1) as u32,
                }),
            },
            texture: TextureRef::Asset(overlay.asset.clone()),
            display_rect: None,
            fill: None,
            parts: Vec::new(),
            transform: crate::layer::Transform {
                x: overlay.rect.x as f64,
                y: overlay.rect.y as f64,
                affine: Default::default(),
            },
            mask: None,
            transition: None,
            clip: None,
            tex: 0,
            alpha_aware: false,
            movie: None,
            status: LayerStatus::Executable,
            texture_status: LayerStatus::Executable,
            param_status: LayerStatus::Executable,
            extra: BTreeMap::new(),
        })
    }

    fn movie_only_frame(&self, overlay: &MovieOverlay) -> CompositorFrame {
        let mut f = CompositorFrame::new(self.frame, self.config.viewport);
        f.clear = Clear::default_black();
        f.dx_mode = self.config.dx_mode;
        f.filter = self.config.filter;
        f.image_probe_order.clone_from(&self.config.image_probe_order);
        f.color_space = ColorSpace::GammaEncodedSrgb8;
        let layer = Arc::new(Layer {
            id: LayerId::new(b":/MOVIE".to_vec()),
            seq: 0,
            z: 0,
            alpha: 256,
            blend: BlendMode::Normal,
            visible: true,
            kind: LayerKind::Image {
                size: Some(SizeU32 {
                    width: overlay.rect.width.max(1) as u32,
                    height: overlay.rect.height.max(1) as u32,
                }),
            },
            texture: TextureRef::Asset(overlay.asset.clone()),
            display_rect: None,
            fill: None,
            parts: Vec::new(),
            transform: crate::layer::Transform {
                x: overlay.rect.x as f64,
                y: overlay.rect.y as f64,
                affine: Default::default(),
            },
            mask: None,
            transition: None,
            clip: None,
            tex: 0,
            alpha_aware: false,
            movie: None,
            status: LayerStatus::Executable,
            texture_status: LayerStatus::Executable,
            param_status: LayerStatus::Executable,
            extra: BTreeMap::new(),
        });
        f.layers.push(Arc::clone(&layer));
        let mut pass = Pass::new(PassTarget::Screen);
        pass.ops.push(Op::Layer(layer));

        if let Some(sub) = &self.subtitle_overlay {
            let sub_layer = Self::subtitle_layer_arc(sub);
            f.layers.push(Arc::clone(&sub_layer));
            pass.ops.push(Op::Layer(sub_layer));
        }
        f.passes.push(pass);
        f
    }

    pub fn frame(&self) -> CompositorFrame {
        if let Some(overlay) = &self.movie_overlay {
            return self.movie_only_frame(overlay);
        }
        let mut f = CompositorFrame::new(self.frame, self.config.viewport);
        f.dx_mode = self.config.dx_mode;
        f.clear = self.config.clear;
        f.filter = self.config.filter;

        f.image_probe_order.clone_from(&self.config.image_probe_order);
        f.color_space = ColorSpace::GammaEncodedSrgb8;
        f.image_prefixes.extend(
            self.baked_images
                .borrow()
                .iter()
                .filter_map(|(id, (texture, alpha, seq))| {
                    let layer = &self.nodes.get(id)?.layer;
                    (&layer.texture == texture && layer.alpha == *alpha).then(|| (id.clone(), *seq))
                }),
        );

        let mut passes = Vec::new();

        let pin_snap_tex = self.snapshot_texture_ids();
        let mut needed_snapshots: rustc_hash::FxHashSet<CopyId> = self
            .nodes
            .values()
            .filter_map(|n| match &n.layer.texture {
                TextureRef::Snapshot(id) => Some(*id),
                _ => None,
            })
            .collect();

        let old_copy_base = |op: &ImageOp| {
            let target = op.target.as_ref().unwrap_or(&op.source);
            if target != &op.source {
                return None;
            }
            let Some(TextureRef::Snapshot(id)) = &op.source_texture else {
                return None;
            };
            let layer = &self.nodes.get(target)?.layer;
            (layer.texture != TextureRef::Snapshot(*id)).then_some(*id)
        };
        needed_snapshots.extend(self.image_log.iter().filter_map(|i| {
            if old_copy_base(i).is_some() {
                return None;
            }

            let target = i.target.as_ref().unwrap_or(&i.source);

            let node = self.nodes.get(target)?;

            let baked = self
                .baked_images
                .borrow()
                .get(target)
                .is_some_and(|(texture, alpha, seq)| {
                    *texture == node.layer.texture && *alpha == node.layer.alpha && i.seq <= *seq
                });
            if baked {
                return None;
            }
            match &i.source_texture {
                Some(TextureRef::Snapshot(id)) => Some(*id),
                _ => None,
            }
        }));
        needed_snapshots.extend(pin_snap_tex.iter().copied());

        let mut pending: Vec<CopyId> = needed_snapshots.iter().copied().collect();
        while let Some(id) = pending.pop() {
            let Ok(index) = self.copy_log.binary_search_by_key(&id, |c| c.id) else {
                continue;
            };
            let Some(TextureRef::Snapshot(parent)) = &self.copy_log[index].source_texture else {
                continue;
            };
            if needed_snapshots.insert(*parent) {
                pending.push(*parent);
            }
        }

        let baked_copies = self.baked_copies.borrow();
        let mut consumed_snapshots: rustc_hash::FxHashSet<CopyId> = self
            .nodes
            .values()
            .filter_map(|node| match &node.layer.texture {
                TextureRef::Snapshot(id) if self.screen_snapshots.contains_key(id) && !baked_copies.contains(id) => {
                    Some(*id)
                }
                _ => None,
            })
            .collect();
        for copy in &self.copy_log {
            if let Some(TextureRef::Snapshot(id)) = &copy.source_texture {
                if (self.nodes.contains_key(&copy.dest) || needed_snapshots.contains(&copy.id))
                    && self.screen_snapshots.contains_key(id)
                    && !baked_copies.contains(id)
                {
                    consumed_snapshots.insert(*id);
                }
            }
        }
        let snapshot_layers: rustc_hash::FxHashSet<LayerId> = if consumed_snapshots.is_empty() {
            rustc_hash::FxHashSet::default()
        } else {
            consumed_snapshots
                .iter()
                .filter_map(|id| self.screen_snapshots.get(id))
                .flat_map(|snap| snap.layer_ids.iter().cloned())
                .collect()
        };

        let mut skipped_copies: rustc_hash::FxHashSet<CopyId> = rustc_hash::FxHashSet::default();
        let mut copy_overrides: rustc_hash::FxHashMap<LayerId, (CopyId, TextureRef)> = rustc_hash::FxHashMap::default();
        for c in &self.copy_log {
            if c.status != OpStatus::Executable || !matches!(c.kind, CopyKind::Copy | CopyKind::Copy2) {
                continue;
            }
            let dest_holds = self
                .nodes
                .get(&c.dest)
                .is_some_and(|n| matches!(n.layer.texture, TextureRef::Snapshot(x) if x == c.id));
            if !dest_holds {
                continue;
            }
            if self.copy_source_unresolvable(c) {
                let prev_has_pixels = matches!(
                    &c.dest_texture_before,
                    Some(TextureRef::Asset(_) | TextureRef::Snapshot(_) | TextureRef::Movie { .. })
                );
                if prev_has_pixels {
                    skipped_copies.insert(c.id);
                    if let Some(prev) = &c.dest_texture_before {
                        copy_overrides.insert(c.dest.clone(), (c.id, prev.clone()));
                    }
                }
            }
        }

        let mut copy_reads: rustc_hash::FxHashSet<LayerId> = rustc_hash::FxHashSet::default();
        let mut texture_ops: Vec<(u64, Op)> = Vec::new();
        for c in &self.copy_log {
            if matches!(c.kind, CopyKind::TexCopy | CopyKind::TexSsCopy) {
                continue;
            }
            if skipped_copies.contains(&c.id) {
                let source = match &c.source {
                    CopySource::Layer(id) | CopySource::Group(id) | CopySource::Screen(id) => id.display().to_string(),
                };
                f.diagnostics.push(crate::error::FrameDiag::new(
                    error::code::COPY_SNAPSHOT_MISSING,
                    yu_log::Severity::Verbose,
                    "CGACT",
                    format!(
                        "skipped non-materializable copy #{}: `{}` ← `{}`; target keeps its pixels",
                        c.id.0,
                        c.dest.display(),
                        source
                    ),
                ));
                continue;
            }

            let dest_holds = self
                .nodes
                .get(&c.dest)
                .is_some_and(|n| matches!(n.layer.texture, TextureRef::Snapshot(id) if id == c.id));
            let dest_live = match self.nodes.get(&c.dest) {
                Some(_) => dest_holds || needed_snapshots.contains(&c.id),
                None => needed_snapshots.contains(&c.id) || snapshot_layers.contains(&c.dest),
            };
            if !dest_live {
                continue;
            }

            if dest_holds && self.baked_copies.borrow().contains(&c.id) {
                continue;
            }
            let source_live = match &c.source {
                CopySource::Layer(id) | CopySource::Group(id) => self.nodes.contains_key(id),

                CopySource::Screen(_) => true,
            };
            if c.status == OpStatus::Executable && !source_live && c.source_texture.is_none() {
                continue;
            }
            if c.status == OpStatus::Executable {
                self.pending_copies.borrow_mut().insert(c.id, c.dest.clone());
            }

            match &c.source {
                CopySource::Layer(id) | CopySource::Group(id) => {
                    copy_reads.insert(id.clone());
                }
                CopySource::Screen(_) => {}
            }
            texture_ops.push((c.seq, Op::Copy(c.clone())));
        }

        let mut needed_sources: rustc_hash::FxHashSet<LayerId> = copy_reads.clone();

        let text_layout_now = self.text_layout_now();
        let text_draws_now = self.text_draws_now();

        let mut read_groups: rustc_hash::FxHashSet<LayerId> = rustc_hash::FxHashSet::default();
        for copy in &self.copy_log {
            if copy.status != OpStatus::Executable {
                continue;
            }
            if let CopySource::Group(id) = &copy.source {
                if self.nodes.get(id).is_some_and(|n| n.layer.is_group()) {
                    read_groups.insert(id.clone());
                }
            }
        }
        for op in &self.image_log {
            if op.status != OpStatus::Executable {
                continue;
            }
            for source in std::iter::once(&op.source)
                .chain(op.source2.iter())
                .chain(op.source3.iter())
            {
                if self.nodes.get(source).is_some_and(|n| n.layer.is_group()) {
                    read_groups.insert(source.clone());
                }
            }
        }
        for id in &snapshot_layers {
            if self.nodes.get(id).is_some_and(|n| n.layer.is_group()) {
                read_groups.insert(id.clone());
            }
        }

        let mut window_roots: Vec<LayerId> = Vec::new();
        if self.windows.get(&0).is_none_or(|w| w.visible) {
            let main = self
                .windows
                .get(&0)
                .and_then(|w| w.layer_set.clone())
                .unwrap_or_else(|| self.config.main_layer_set.clone());
            window_roots.push(main);
        }
        for (no, window) in &self.windows {
            if *no == 0 || !window.visible {
                continue;
            }
            if let Some(set) = &window.layer_set {
                window_roots.push(set.clone());
            }
        }
        let mut probe = ProbeCache::default();
        let mut readers = self.collect_composited(&window_roots);
        readers.extend(&copy_reads);
        readers.extend(&snapshot_layers);
        readers.extend(self.text_draws.keys());
        if let Some(target) = text_layout_now.as_ref().and_then(|l| l.target.as_ref()) {
            readers.insert(target);
        }
        readers.extend(self.collect_composited(&read_groups));

        let mut queue: Vec<&LayerId> = readers.iter().copied().collect();
        while let Some(id) = queue.pop() {
            let Some(node) = self.nodes.get(id) else {
                continue;
            };
            let tid = node.layer.transition.as_ref().and_then(|t| t.tid.as_ref());
            for other in tid.into_iter().chain(&node.layer.mask) {
                let is_group = self.nodes.get(other).is_some_and(|n| n.layer.is_group());
                if readers.insert(other) {
                    queue.push(other);
                }
                if is_group && read_groups.insert(other.clone()) {
                    for id in self.collect_composited(std::iter::once(other)) {
                        if readers.insert(id) {
                            queue.push(id);
                        }
                    }
                }
            }
        }
        let baked_flags: Vec<bool> = {
            let baked = self.baked_images.borrow();
            self.image_log
                .iter()
                .map(|i| {
                    let target = i.target.as_ref().unwrap_or(&i.source);

                    match self.nodes.get(target) {
                        Some(node) => baked.get(target).is_some_and(|(texture, alpha, seq)| {
                            *texture == node.layer.texture && *alpha == node.layer.alpha && i.seq <= *seq
                        }),
                        None => {
                            !snapshot_layers.contains(target)
                                && !needed_sources.contains(target)
                                && baked.get(target).is_some_and(|(_, _, seq)| i.seq <= *seq)
                        }
                    }
                })
                .collect()
        };
        let mut emit_flags: Vec<bool> = vec![false; self.image_log.len()];
        for (idx, i) in self.image_log.iter().enumerate().rev() {
            if baked_flags[idx] {
                continue;
            }
            let target = i.target.as_ref().unwrap_or(&i.source);
            if old_copy_base(i).is_some_and(|id| !needed_snapshots.contains(&id)) && !snapshot_layers.contains(target) {
                continue;
            }

            let target_live =
                snapshot_layers.contains(target) || readers.contains(target) || needed_sources.contains(target);
            let replayable = self.nodes.contains_key(&i.source) || i.source_texture.is_some();

            let base_ok = target_live || i.target_base.is_some() || (target == &i.source && i.source_texture.is_some());
            if replayable && base_ok && (target_live || needed_sources.contains(target)) {
                emit_flags[idx] = true;
                needed_sources.insert(i.source.clone());
                if let Some(source2) = &i.source2 {
                    needed_sources.insert(source2.clone());
                }
            }
        }
        for (idx, i) in self.image_log.iter().enumerate() {
            let target = i.target.as_ref().unwrap_or(&i.source);

            if baked_flags[idx] {
                continue;
            }
            if emit_flags[idx] {
                let mut op = i.clone();
                if op.region_from_fixed {
                    let target = match &op.target {
                        Some(t) => t,
                        None => &op.source,
                    };
                    if let Some(node) = self.nodes.get(target) {
                        let (fx, fy) = (node.layer.transform.x.fract(), node.layer.transform.y.fract());
                        op.x = op.x.map(|v| v + fx);
                        op.x2 = op.x2.map(|v| v + fx);
                        op.y = op.y.map(|v| v + fy);
                        op.y2 = op.y2.map(|v| v + fy);
                    }
                }
                if let Some(node) = self.nodes.get(target) {
                    self.pending_baked
                        .borrow_mut()
                        .insert(target.clone(), (node.layer.texture.clone(), node.layer.alpha, op.seq));
                }
                texture_ops.push((op.seq, Op::Image(op)));
            }
        }

        if !self.screen_snapshots.is_empty() {
            let emitted: rustc_hash::FxHashSet<CopyId> = texture_ops
                .iter()
                .filter_map(|(_, op)| match op {
                    Op::Copy(copy) => Some(copy.id),
                    _ => None,
                })
                .collect();

            let by_id: std::collections::HashMap<CopyId, &CopyOp> =
                self.copy_log.iter().map(|copy| (copy.id, copy)).collect();
            for (id, snapshot) in &self.screen_snapshots {
                if snapshot.frame != self.frame || emitted.contains(id) {
                    continue;
                }
                let Some(original) = by_id.get(id) else {
                    continue;
                };
                let mut synthetic = (*original).clone();

                let mut name = format!("__copy_screen_snapshot_{}", id.0);
                while self.nodes.contains_key(&LayerId::new(name.clone().into_bytes()))
                    || snapshot.layer_ids.iter().any(|layer| layer.display() == name)
                {
                    name.push('_');
                }
                synthetic.dest = LayerId::new(name.into_bytes());
                texture_ops.push((synthetic.seq, Op::Copy(synthetic)));
            }
        }

        texture_ops.sort_unstable_by_key(|(seq, _)| *seq);
        for (_, op) in texture_ops {
            let target = match &op {
                Op::Copy(c) => c.dest.clone(),
                Op::Image(i) => i.target.clone().unwrap_or_else(|| i.source.clone()),
                _ => unreachable!("texture ops are copy/image"),
            };
            passes.push(Pass {
                target: PassTarget::Texture(target),
                ops: vec![op],
                clear: None,
            });
        }

        let mut emitted_groups = rustc_hash::FxHashSet::default();

        let produced = self.surface_producers();

        self.build_group_passes(&mut passes, &mut emitted_groups, &produced, &mut probe);

        let mut screen_ops = Vec::new();
        if self.windows.get(&0).is_none_or(|w| w.visible) {
            let main = self
                .windows
                .get(&0)
                .and_then(|w| w.layer_set.clone())
                .unwrap_or_else(|| self.config.main_layer_set.clone());

            if self.nodes.get(&main).is_some_and(|n| n.layer.is_group()) {
                self.emit_children_ops(&main, &mut screen_ops, &emitted_groups, &produced, &mut probe);
            } else {
                self.emit_node_ops(&main, &mut screen_ops, &emitted_groups, &produced, &mut probe);
            }
        }

        let subtitle_layer = self.subtitle_overlay.as_ref().map(Self::subtitle_layer_arc);
        if let Some(sub_layer) = &subtitle_layer {
            screen_ops.push(Op::Layer(Arc::clone(sub_layer)));
        }
        passes.push(Pass {
            target: PassTarget::Screen,
            ops: screen_ops,
            clear: Some(self.config.clear),
        });

        f.passes = passes;

        let mut active_ids = readers;
        for pass in &f.passes {
            if let PassTarget::Offscreen(id) = &pass.target {
                active_ids.insert(id);
            }
            for op in &pass.ops {
                Self::for_each_op_layer(op, |id| {
                    active_ids.insert(id);
                });
            }
        }
        for draw in text_draws_now.iter() {
            active_ids.insert(&draw.target);
        }
        if let Some(target) = text_layout_now.as_ref().and_then(|l| l.target.as_ref()) {
            active_ids.insert(target);
        }
        active_ids.insert(&self.current_text);

        queue.extend(active_ids.iter().copied());
        while let Some(id) = queue.pop() {
            let Some(parent) = self.nodes.get(id).and_then(|n| n.parent.as_ref()) else {
                continue;
            };
            if active_ids.insert(parent) {
                queue.push(parent);
            }
        }

        {
            let mut cache = self.windows_cache.borrow_mut();
            if cache.as_ref().is_none_or(|(rev, _)| *rev != self.windows_rev) {
                let view: Vec<WindowState> = self.windows.values().cloned().collect();
                *cache = Some((self.windows_rev, view));
            }
            f.windows.clone_from(
                &cache
                    .as_ref()
                    .expect("the window projection cache was already filled per generation above")
                    .1,
            );
        }

        let baked = self.baked_images.borrow();
        let baked_copy_dests: rustc_hash::FxHashSet<LayerId> = {
            let copies = self.baked_copies.borrow();
            self.copy_log
                .iter()
                .filter(|c| copies.contains(&c.id))
                .map(|c| c.dest.clone())
                .collect()
        };
        f.layers = self
            .nodes
            .values()
            .filter(|n| {
                !(n.layer.alpha <= 0
                    && n.children.is_empty()
                    && !n.layer.is_group()
                    && !active_ids.contains(&n.layer.id)
                    && !baked.contains_key(&n.layer.id)
                    && !baked_copy_dests.contains(&n.layer.id))
            })
            .map(|n| {
                let mut layer = Arc::clone(&n.layer);

                if let Some((skip_id, prev)) = copy_overrides.get(&n.layer.id) {
                    if matches!(&n.layer.texture, TextureRef::Snapshot(x) if x == skip_id) {
                        Arc::make_mut(&mut layer).texture = prev.clone();
                    }
                }
                layer
            })
            .collect::<Vec<_>>();

        if let Some(sub_layer) = subtitle_layer {
            f.layers.push(sub_layer);
        }
        f.layers
            .sort_unstable_by(|a, b| (a.z, a.seq, &a.id).cmp(&(b.z, b.seq, &b.id)));
        f.active_layers = Some(
            f.layers
                .iter()
                .filter(|layer| active_ids.contains(&layer.id))
                .cloned()
                .collect(),
        );
        f.text = self
            .text_pending
            .as_ref()
            .filter(|b| !b.bytes.is_empty())
            .map(|b| {
                vec![TextRun {
                    id: self.current_text.clone(),
                    bytes: b.bytes.clone(),
                    flags: b.flags.clone(),
                    style: b.style.clone(),
                    origin: Some((0, 0)),
                    atlas: None,
                    frame: b.frame,
                }]
            })
            .unwrap_or_default();

        f.text_layout = text_layout_now;
        f.text_draws = text_draws_now;
        f.text_revisions = self.text_revisions_now();

        {
            let mut cache = self.diags_cache.borrow_mut();
            if cache.as_ref().is_none_or(|(rev, _)| *rev != self.diags_rev) {
                let view: Vec<error::FrameDiag> = self.diags.values().cloned().collect();
                *cache = Some((self.diags_rev, view));
            }
            f.diagnostics.clone_from(
                &cache
                    .as_ref()
                    .expect("the diagnostic projection cache was already filled per generation above")
                    .1,
            );
        }

        for (id, texts) in &self.text_draws {
            let images = texts.draws.iter().filter(|draw| draw.image.is_some()).count();
            if images > 0 {
                f.diagnostics.push(crate::error::FrameDiag::new(
                    "gfx.text.image_draws",
                    yu_log::Severity::Verbose,
                    "CGACT",
                    format!(
                        "text layer {} carries {} image glyphs (of {} total)",
                        id.display(),
                        images,
                        texts.draws.len()
                    ),
                ));
            }
        }

        f.diagnostics
            .sort_by(|a, b| (&a.code, &a.command, &a.detail).cmp(&(&b.code, &b.command, &b.detail)));
        f.screen_snapshots = self.screen_snapshots.clone();

        self.last_screen_key.set(Some(self.screen_contract_key(
            &f.passes,
            &self.copy_log,
            &self.image_log,
            &f.text_draws,
            &f.text_revisions,
            f.text_layout.as_ref(),
        )));
        f
    }

    fn compact_baked_image_log(&mut self) {
        const COMPACT_MIN: usize = 4_096;
        if self.image_log.len() < COMPACT_MIN || self.frame % 60 != 0 {
            return;
        }
        let protected: rustc_hash::FxHashSet<LayerId> = self
            .nodes
            .values()
            .filter_map(|n| n.layer.transition.as_ref().and_then(|t| t.tid.clone()))
            .collect();
        let baked: rustc_hash::FxHashMap<LayerId, (TextureRef, i16, u64)> = self
            .baked_images
            .borrow()
            .iter()
            .map(|(id, (tex, alpha, seq))| (id.clone(), (tex.clone(), *alpha, *seq)))
            .collect();
        let mut log = std::mem::take(&mut self.image_log);
        let before = log.len();
        log.retain(|op| {
            let target = op.target.as_ref().unwrap_or(&op.source);

            let Some(node) = self.nodes.get(target) else {
                return true;
            };
            if protected.contains(target) {
                return true;
            }
            !baked.get(target).is_some_and(|(tex, alpha, seq)| {
                *tex == node.layer.texture && *alpha == node.layer.alpha && op.seq <= *seq
            })
        });
        self.image_log = log;
        if self.image_log.len() != before {
            self.invalidate_frame();
            self.rebuild_log_indices();
        }
    }

    pub fn commit_baked(&self, failed_targets: &[Vec<u8>]) {
        let pending = std::mem::take(&mut *self.pending_baked.borrow_mut());
        let pending_copies = std::mem::take(&mut *self.pending_copies.borrow_mut());
        if pending.is_empty() && pending_copies.is_empty() {
            return;
        }
        self.invalidate_frame();
        let failed: BTreeSet<&[u8]> = failed_targets.iter().map(Vec::as_slice).collect();
        {
            let mut baked = self.baked_images.borrow_mut();
            for (target, entry) in pending {
                if failed.contains(target.as_bytes()) {
                    continue;
                }
                baked.insert(target, entry);
            }
        }
        {
            let mut baked = self.baked_copies.borrow_mut();
            for (id, dest) in pending_copies {
                if failed.contains(dest.as_bytes()) {
                    continue;
                }
                baked.insert(id);
            }
        }
    }

    pub fn discard_baked(&self) {
        self.pending_baked.borrow_mut().clear();
        self.pending_copies.borrow_mut().clear();
    }

    fn text_layout_now(&self) -> Option<TextLayoutFrame> {
        let layer = self.text_surface.layer.as_ref()?;
        if self.text_surface.glyphs.is_empty() {
            return None;
        }

        if !self.nodes.contains_key(layer) {
            return None;
        }
        let rev = self.text_surface.rev;
        if let Some((cached_rev, cached)) = self.text_layout_cache.borrow().as_ref() {
            if *cached_rev == rev {
                return Some(cached.clone());
            }
        }
        let frame = TextLayoutFrame {
            target: Some(layer.clone()),
            origin: (0, 0),
            style: self.style.clone(),
            glyphs: self.text_surface.glyphs.clone(),
            line_height: self.style.line_height(),
            chars: self.text_surface.glyphs.len(),
            flags_source: TextFlagsSource::TextFlag,
        };
        *self.text_layout_cache.borrow_mut() = Some((rev, frame.clone()));
        Some(frame)
    }

    fn text_draws_now(&self) -> std::sync::Arc<[crate::text::TextDraw]> {
        if let Some((rev, cached)) = self.text_draws_cache.borrow().as_ref() {
            if *rev == self.text_draws_rev {
                return std::sync::Arc::clone(cached);
            }
        }
        let draws: std::sync::Arc<[crate::text::TextDraw]> = self
            .text_draws
            .values()
            .flat_map(|t| t.draws.iter().cloned())
            .collect::<Vec<_>>()
            .into();
        *self.text_draws_cache.borrow_mut() = Some((self.text_draws_rev, std::sync::Arc::clone(&draws)));
        draws
    }

    fn bump_text_draws(&mut self) {
        self.text_draws_rev = self.text_draws_rev.wrapping_add(1);
    }

    fn text_revisions_now(&self) -> BTreeMap<LayerId, u64> {
        self.text_draws.iter().map(|(id, t)| (id.clone(), t.revision)).collect()
    }

    fn capture_screen_snapshot(&self) -> Option<std::sync::Arc<crate::frame::ScreenSnapshot>> {
        let mut passes = Vec::new();
        let mut emitted_groups = rustc_hash::FxHashSet::default();
        let produced = self.surface_producers();
        let mut probe = ProbeCache::default();
        self.build_group_passes(&mut passes, &mut emitted_groups, &produced, &mut probe);
        let mut screen_ops = Vec::new();
        if self.windows.get(&0).is_none_or(|w| w.visible) {
            let main = self
                .windows
                .get(&0)
                .and_then(|w| w.layer_set.clone())
                .unwrap_or_else(|| self.config.main_layer_set.clone());
            if self.nodes.get(&main).is_some_and(|n| n.layer.is_group()) {
                self.emit_children_ops(&main, &mut screen_ops, &emitted_groups, &produced, &mut probe);
            } else {
                self.emit_node_ops(&main, &mut screen_ops, &emitted_groups, &produced, &mut probe);
            }
        }
        passes.push(Pass {
            target: PassTarget::Screen,
            ops: screen_ops,
            clear: Some(self.config.clear),
        });

        let text_draws = self.text_draws_now();
        let text_revisions = self.text_revisions_now();
        let text_layout = self.text_layout_now();
        let contract_key = self.screen_contract_key(
            &passes,
            &self.copy_log,
            &self.image_log,
            &text_draws,
            &text_revisions,
            text_layout.as_ref(),
        );
        if self.last_screen_key.get() == Some(contract_key) {
            return None;
        }
        if let Some((cached_key, cached)) = &self.last_screen_capture {
            if *cached_key == contract_key {
                return Some(std::sync::Arc::clone(cached));
            }
        }
        let mut layers: Vec<Arc<Layer>> = self.nodes.values().map(|n| Arc::clone(&n.layer)).collect();

        layers.sort_unstable_by(|a, b| (a.z, a.seq, &a.id).cmp(&(b.z, b.seq, &b.id)));

        let mut snapshot_textures = BTreeSet::new();
        let mut add = |texture: &TextureRef| {
            if let TextureRef::Snapshot(id) = texture {
                snapshot_textures.insert(*id);
            }
        };
        for pass in &passes {
            for op in &pass.ops {
                match op {
                    Op::Layer(layer) => add(&layer.texture),
                    Op::Group(group) => add(&group.layer.texture),
                    Op::Transition(t) => {
                        add(&t.from);
                        if let Some(to) = &t.to {
                            add(to);
                        }
                    }
                    Op::Mask(mask) => add(&mask.layer.texture),
                    Op::Copy(_) | Op::Image(_) => {}
                }
            }
        }

        let mut layer_ids: BTreeSet<LayerId> = BTreeSet::new();
        for pass in &passes {
            if let PassTarget::Offscreen(id) = &pass.target {
                layer_ids.insert(id.clone());
            }
            for op in &pass.ops {
                Self::for_each_op_layer(op, |id| {
                    layer_ids.insert(id.clone());
                });
            }
        }
        for draw in text_draws.iter() {
            layer_ids.insert(draw.target.clone());
        }
        if let Some(target) = text_layout.as_ref().and_then(|l| l.target.clone()) {
            layer_ids.insert(target);
        }
        Some(std::sync::Arc::new(crate::frame::ScreenSnapshot {
            layers,
            passes,
            text_draws,
            text_revisions,
            text_layout,
            snapshot_textures,
            layer_ids,
            contract_key,
            frame: self.frame,
        }))
    }

    fn screen_contract_key(
        &self,
        passes: &[Pass],
        copies: &[CopyOp],
        images: &[ImageOp],
        text_draws: &[crate::text::TextDraw],
        text_revisions: &BTreeMap<LayerId, u64>,
        text_layout: Option<&crate::text::TextLayoutFrame>,
    ) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();

        let pass_count = passes
            .iter()
            .filter(|pass| !matches!(pass.target, PassTarget::Texture(_)))
            .count();
        h.write_usize(pass_count);
        let mut hashes = self.screen_hashes.borrow_mut();
        hashes.cursor = 0;
        for pass in passes {
            if matches!(pass.target, PassTarget::Texture(_)) {
                continue;
            }
            hash_pass(&mut h, pass, &mut hashes);
        }
        let used = hashes.cursor;
        hashes.layers.truncate(used);

        h.write_usize(copies.len());
        for copy in copies {
            hash_copy_op(&mut h, copy);
        }
        h.write_usize(images.len());
        for image in images {
            hash_image_op(&mut h, image);
        }
        h.write_usize(text_draws.len());
        for draw in text_draws {
            hash_text_draw(&mut h, draw);
        }
        h.write_usize(text_revisions.len());
        for (id, revision) in text_revisions {
            id.hash(&mut h);
            revision.hash(&mut h);
        }
        match text_layout {
            Some(layout) => {
                1u8.hash(&mut h);
                hash_text_layout(&mut h, layout);
            }
            None => 0u8.hash(&mut h),
        }
        h.finish()
    }

    fn snapshot_texture_ids(&self) -> BTreeSet<CopyId> {
        self.screen_snapshots
            .values()
            .filter(|snap| snap.frame.saturating_add(1) >= self.frame)
            .flat_map(|snap| snap.snapshot_textures.iter().copied())
            .collect()
    }

    pub fn query_info(&self, command: &str, args: &[ArgValue]) -> Result<Value, Diag> {
        self.query_info_with(command, args, None)
    }

    pub fn query_info_with(
        &self,
        command: &str,
        args: &[ArgValue],
        sampler: Option<&mut dyn TextureSampler>,
    ) -> Result<Value, Diag> {
        match command {
            "CGINFO" => self.query_cginfo(args, sampler),
            "FONTINFO" => self.query_fontinfo(args),
            "WINDOWINFO" => self.query_windowinfo(args),
            "YMVINFO" => self.query_ymvinfo(args),
            other => Err(error::unimplemented(
                error::code::INFO_UNSUPPORTED,
                format!("unknown INFO command `{other}`"),
            )),
        }
    }

    fn query_ymvinfo(&self, args: &[ArgValue]) -> Result<Value, Diag> {
        let resolved = self.params.resolve("YMVINFO", args);
        let mut id: Option<Vec<u8>> = None;
        let mut idno: Option<i64> = None;
        let mut flags: BTreeMap<&str, i64> = BTreeMap::new();
        for r in resolved {
            match r.name {
                Some("ID") => match r.value {
                    Value::Str(b) => id = Some(b.clone()),
                    _ => return Err(arg_type_diag("YMVINFO", "ID", "string")),
                },
                Some("IDNO") => match int_arg(r.value) {
                    Some(n) => idno = Some(n),
                    None => return Err(arg_type_diag("YMVINFO", "IDNO", "integer")),
                },

                Some("LET") => {}
                Some(name) => {
                    let Some(v) = int_arg(r.value) else {
                        return Err(arg_type_diag("YMVINFO", name, "integer"));
                    };
                    if v != 0 {
                        flags.insert(name, v);
                    }
                }
                None => {
                    return Err(error::unimplemented(
                        error::code::ARG_MISSING,
                        format!("YMVINFO slot {} is not in the ysc argument table", r.slot),
                    ));
                }
            }
        }

        let flag = ["NUM", "SX", "SY", "FPS"]
            .into_iter()
            .find(|name| flags.contains_key(name));
        let Some(flag) = flag else {
            return Err(error::unimplemented(
                error::code::INFO_MULTI,
                "YMVINFO given no query field",
            ));
        };
        let Some(id) = id else {
            return Err(error::recoverable(error::code::ARG_MISSING, "YMVINFO missing ID"));
        };

        let value = self
            .nodes
            .get(&path::normalize(&id, idno, false).path)
            .and_then(|n| n.layer.movie.as_ref())
            .map_or(0i64, |m| match flag {
                "NUM" => i64::from(m.info.frames),
                "SX" => i64::from(m.info.width),
                "SY" => i64::from(m.info.height),
                _ => i64::from(m.info.fps),
            });
        Ok(Value::Int(value))
    }

    fn query_cginfo(&self, args: &[ArgValue], sampler: Option<&mut dyn TextureSampler>) -> Result<Value, Diag> {
        let resolved = self.params.resolve("CGINFO", args);

        let mut id: Option<&[u8]> = None;
        let mut idno: Option<i64> = None;

        let mut flags: u64 = 0;

        let mut set: Option<i64> = None;
        let mut set2: Option<i64> = None;
        for r in resolved {
            match r.name {
                Some("ID") => match r.value {
                    Value::Str(b) => id = Some(b.as_slice()),
                    _ => return Err(arg_type_diag("CGINFO", "ID", "string")),
                },
                Some("IDNO") => match int_arg(r.value) {
                    Some(n) => idno = Some(n),
                    None => return Err(arg_type_diag("CGINFO", "IDNO", "integer")),
                },

                Some("NO") if self.idno_alias => match int_arg(r.value) {
                    Some(n) => idno = Some(n),
                    None => return Err(arg_type_diag("CGINFO", "NO", "integer")),
                },
                Some("LET") => {}
                Some("SET") => {
                    set = Some(int_arg(r.value).ok_or_else(|| arg_type_diag("CGINFO", "SET", "integer"))?);
                }
                Some("SET2") => {
                    set2 = Some(int_arg(r.value).ok_or_else(|| arg_type_diag("CGINFO", "SET2", "integer"))?);
                }
                Some(name) => {
                    let Some(v) = int_arg(r.value) else {
                        return Err(arg_type_diag("CGINFO", name, "integer"));
                    };
                    if v != 0 {
                        if let Some(pos) = CGINFO_FLAG_ORDER.iter().position(|f| *f == name) {
                            flags |= 1u64 << pos;
                        }
                    }
                }
                None => {
                    return Err(error::unimplemented(
                        error::code::ARG_MISSING,
                        format!("CGINFO slot {} is not in the ysc argument table", r.slot),
                    ));
                }
            }
        }

        let Some(flag) = CGINFO_FLAG_ORDER
            .iter()
            .enumerate()
            .find(|(i, _)| flags & (1u64 << i) != 0)
            .map(|(_, f)| *f)
        else {
            return Err(error::unimplemented(
                error::code::INFO_MULTI,
                "CGINFO given no query field",
            ));
        };
        let Some(id) = id else {
            return Err(error::recoverable(error::code::ARG_MISSING, "CGINFO missing ID"));
        };
        let mut path_buf = smallvec::SmallVec::<[u8; 64]>::new();
        path::normalize_into(id, idno, id.ends_with(b"/"), &mut path_buf);
        if flag == "EXIST" {
            return Ok(Value::Int(i64::from(self.nodes.contains_key(path_buf.as_slice()))));
        }
        let Some(node) = self.nodes.get(path_buf.as_slice()) else {
            match flag {
                "TEX" => return Ok(Value::Int(0)),

                "SX" | "SY" => return Ok(Value::Int(0)),

                "COLOR" | "ONMOUSE" | "ONMOUSE2" | "ONMOUSE3" => return Ok(Value::Int(-1)),

                "LINT" | "LINT2" if self.config.button_number_info => return Ok(Value::Int(0)),
                _ => {}
            }
            return Err(error::unimplemented(
                error::code::INFO_MISSING,
                format!(
                    "CGINFO[{}] target `{}` does not exist",
                    flag,
                    LayerId::display_bytes(&path_buf)
                ),
            ));
        };
        let layer = &node.layer;
        Ok(match flag {
            "E" => Value::Int(i64::from(layer.visible)),
            "A" => Value::Int(i64::from(layer.alpha)),

            "X" => Value::Int(layer.transform.x.round() as i64),
            "Y" => Value::Int(layer.transform.y.round() as i64),

            "FX" => Value::Int((layer.transform.x * 100.0).round() as i64),
            "FY" => Value::Int((layer.transform.y * 100.0).round() as i64),

            "FBX" => Value::Int(layer.transform.affine.bx.round() as i64),
            "FBY" => Value::Int(layer.transform.affine.by.round() as i64),
            "FEX" => Value::Int(layer.transform.affine.ex.round() as i64),
            "FEY" => Value::Int(layer.transform.affine.ey.round() as i64),
            "FEZ" => Value::Int(layer.transform.affine.ez.round() as i64),
            "Z" => Value::Int(layer.z),
            "MODE" => Value::Int(i64::from(layer.blend.code())),

            "LINT" | "LINT2" if self.config.button_number_info => {
                Value::Int(layer.extra.get(flag).and_then(EngineValue::as_int).unwrap_or(0))
            }
            "T" => Value::Int(i64::from(layer.transition.as_ref().map_or(256, |t| t.t))),
            "TA" => Value::Int(i64::from(layer.transition.as_ref().map_or(0, |t| t.ta))),
            "TID" => Value::Str(
                layer
                    .transition
                    .as_ref()
                    .and_then(|t| t.tid_raw.clone())
                    .unwrap_or_default(),
            ),
            "MFILE" => Value::Str(match &layer.texture {
                TextureRef::Asset(key) => key.clone(),
                TextureRef::Snapshot(id) => self.snapshot_files.get(id).cloned().unwrap_or_default(),
                _ => Vec::new(),
            }),
            "SX" | "SY" => Value::Int(self.query_layer_size(layer, flag == "SX")?),

            "TEX" => Value::Int(match layer.kind {
                LayerKind::Image { .. } => 1,
                LayerKind::Group { .. } => 2,
            }),

            "ONMOUSE" | "ONMOUSE2" | "ONMOUSE3" | "COLOR" => {
                let sampler = sampler.ok_or_else(|| {
                    error::unimplemented(
                        error::code::INFO_UNSUPPORTED,
                        format!("CGINFO[{flag}] needs a texture sampler (not injected by the host)"),
                    )
                })?;

                let (sx, sy) = if flag == "COLOR" {
                    let sx = set.unwrap_or(0);

                    let sy = set2.unwrap_or(0);

                    (Some(sx), Some(sy))
                } else {
                    (set, set2)
                };
                let out = self.query_onmouse(layer, flag, sx, sy, sampler);
                out?
            }
            other => {
                return Err(error::unimplemented(
                    error::code::INFO_UNSUPPORTED,
                    format!("CGINFO[{other}] needs pixel/unclassified semantics; not evidenced"),
                ));
            }
        })
    }

    fn query_onmouse(
        &self,
        layer: &Layer,
        flag: &str,
        set: Option<i64>,
        set2: Option<i64>,
        sampler: &mut dyn TextureSampler,
    ) -> Result<Value, Diag> {
        if matches!(layer.kind, LayerKind::Group { .. }) {
            return Err(error::unimplemented(
                error::code::INFO_UNSUPPORTED,
                "CGINFO[ONMOUSE*] queries a layer group; groups have no single surface; not evidenced",
            ));
        }

        let snapshot = match &layer.texture {
            TextureRef::Snapshot(id) => Some(*id),
            _ => None,
        };
        let snapshot_file = snapshot.and_then(|id| self.snapshot_files.get(&id));
        let asset_snapshot = snapshot_file.is_some();
        let texture = match snapshot_file {
            Some(key) => TextureRef::Asset(key.clone()),
            None => layer.texture.clone(),
        };
        // A size query can synchronously decode an entire asset. Reject misses
        // against the declared display rectangle before accessing pixel data.
        let sampled_size = std::cell::OnceCell::new();
        let mut texture_size = || *sampled_size.get_or_init(|| sampler.size(&texture));

        let display = if let Some(id) = layer.display_rect {
            match self.snapshot_display_size(id) {
                Some(size) => Some(size),
                None => {
                    if self.snapshot_files.contains_key(&id) {
                        return Err(error::unimplemented(
                            error::code::INFO_ASSET_SIZE,
                            "CGINFO[ONMOUSE*/COLOR] source asset size of the COPY target snapshot was not injected",
                        ));
                    }
                    None
                }
            }
        } else {
            layer
                .image_size()
                .or_else(|| snapshot.and_then(|id| self.snapshot_sizes.get(&id).copied()))
                .or_else(&mut texture_size)
                .or_else(|| match &texture {
                    TextureRef::Asset(key) => self.asset_sizes.get(key).copied(),
                    _ => None,
                })
        };
        let Some(display) = display else {
            if matches!(texture, TextureRef::Asset(_)) {
                return Err(error::unimplemented(
                    error::code::INFO_ASSET_SIZE,
                    "CGINFO[ONMOUSE*/COLOR] layer size unknown (asset header not injected)",
                ));
            }
            return Ok(Value::Int(-1));
        };
        if display.width == 0 || display.height == 0 {
            return Ok(Value::Int(-1));
        }
        let (mut mx, mut my) = self.pointer;
        if let Some(v) = set {
            mx = v;
        }
        if let Some(v) = set2 {
            my = v;
        }

        let x0 = layer.transform.x.floor() as i64;
        let y0 = layer.transform.y.floor() as i64;
        let lx = mx - x0;
        let ly = my - y0;
        if lx < 0 || ly < 0 || lx >= i64::from(display.width) || ly >= i64::from(display.height) {
            return Ok(Value::Int(-1));
        }

        let (tx, ty) = match (snapshot, asset_snapshot) {
            (Some(id), true) => {
                let region = self.snapshot_sizes.get(&id).copied().unwrap_or(display);
                let (ox, oy) = self.snapshot_origins.get(&id).copied().unwrap_or((0, 0));
                let tx = ox + lx * i64::from(region.width) / i64::from(display.width);
                let ty = oy + ly * i64::from(region.height) / i64::from(display.height);
                (tx, ty)
            }
            _ => match texture_size() {
                Some(size) if size.width > 0 && size.height > 0 => {
                    let tx = lx * i64::from(size.width) / i64::from(display.width);
                    let ty = ly * i64::from(size.height) / i64::from(display.height);
                    (tx, ty)
                }
                _ => (lx, ly),
            },
        };
        let Some(mut px) = sampler.sample(&texture, tx, ty) else {
            return Ok(Value::Int(-1));
        };

        if px == [0, 0, 0, 0] && !layer.visible && flag != "COLOR" {
            if let Some(below) = self.sample_beneath(layer, mx, my, sampler) {
                px = below;
            }
        }
        let rgb = i64::from(px[0]) | (i64::from(px[1]) << 8) | (i64::from(px[2]) << 16);
        let result = match flag {
            "ONMOUSE2" => i64::from(px[3]),
            "ONMOUSE3" => i64::from((rgb as i32) | (i64::from(px[3]) as i32) << 24),

            _ => rgb,
        };
        Ok(Value::Int(result))
    }

    fn sample_beneath(&self, top: &Layer, mx: i64, my: i64, sampler: &mut dyn TextureSampler) -> Option<[u8; 4]> {
        // Keep a sorted read-only view for repeated pixel queries. Structural
        // changes drop the view, motion only refreshes its layer references.
        let order = {
            let mut slot = self.hit_order.borrow_mut();
            let revision = self.frame_revision.get();
            let (cached_rev, images) = slot.get_or_insert_with(|| {
                let mut images: Vec<_> = self
                    .nodes
                    .values()
                    .filter(|n| n.layer.visible && matches!(n.layer.kind, LayerKind::Image { .. }))
                    .map(|n| Arc::clone(&n.layer))
                    .collect();
                images.sort_by_key(|l| std::cmp::Reverse((l.z, l.seq)));
                (revision, std::rc::Rc::from(images))
            });
            if *cached_rev != revision {
                for image in std::rc::Rc::make_mut(images) {
                    let node = &self.nodes[&image.id];
                    if node.motion_revision > *cached_rev {
                        *image = Arc::clone(&node.layer);
                    }
                }
                *cached_rev = revision;
            }
            std::rc::Rc::clone(images)
        };
        let first = order.partition_point(|l| (l.z, l.seq) >= (top.z, top.seq));
        for l in &order[first..] {
            if l.id == top.id {
                continue;
            }
            let x0 = l.transform.x.floor() as i64;
            let y0 = l.transform.y.floor() as i64;

            if let Some(fill) = l.fill {
                if fill != [0, 0, 0, 0] && mx >= x0 && my >= y0 {
                    if let Some(size) = l.image_size() {
                        if mx < x0 + i64::from(size.width) && my < y0 + i64::from(size.height) {
                            return Some(fill);
                        }
                    }
                }
                continue;
            }

            let snapshot_file = match &l.texture {
                TextureRef::Snapshot(id) => self.snapshot_files.get(id).cloned(),
                _ => None,
            };
            let asset_snapshot = snapshot_file.is_some();
            let snapshot = snapshot_file.map(TextureRef::Asset);
            let texture = snapshot.as_ref().unwrap_or(&l.texture);
            let sampled_size = std::cell::OnceCell::new();
            let mut texture_size = || *sampled_size.get_or_init(|| sampler.size(texture));
            let display = l
                .display_rect
                .and_then(|id| self.snapshot_display_size(id))
                .or_else(|| l.image_size())
                .or_else(&mut texture_size)
                .or_else(|| match texture {
                    TextureRef::Asset(key) => self.asset_sizes.get(key).copied(),
                    _ => None,
                });
            let Some(display) = display else { continue };
            if display.width == 0 || display.height == 0 {
                continue;
            }
            let lx = mx - x0;
            let ly = my - y0;
            if lx < 0 || ly < 0 || lx >= i64::from(display.width) || ly >= i64::from(display.height) {
                continue;
            }
            let (tx, ty) = match (&l.texture, asset_snapshot) {
                (TextureRef::Snapshot(id), true) => {
                    let region = self.snapshot_sizes.get(id).copied().unwrap_or(display);
                    let (ox, oy) = self.snapshot_origins.get(id).copied().unwrap_or((0, 0));
                    (
                        ox + lx * i64::from(region.width) / i64::from(display.width),
                        oy + ly * i64::from(region.height) / i64::from(display.height),
                    )
                }
                _ => match texture_size() {
                    Some(size) if size.width > 0 && size.height > 0 => (
                        lx * i64::from(size.width) / i64::from(display.width),
                        ly * i64::from(size.height) / i64::from(display.height),
                    ),
                    _ => (lx, ly),
                },
            };
            if let Some(px) = sampler.sample(texture, tx, ty) {
                if px != [0, 0, 0, 0] {
                    return Some(px);
                }
            }
        }
        None
    }

    fn query_layer_size(&self, layer: &Layer, width: bool) -> Result<i64, Diag> {
        if let Some(s) = layer.group_size() {
            return Ok(i64::from(if width { s.width } else { s.height }));
        }

        if let Some(id) = layer.display_rect {
            return match self.snapshot_display_size(id) {
                Some(size) => Ok(i64::from(if width { size.width } else { size.height })),
                None => {
                    if let Some(file) = self.snapshot_files.get(&id) {
                        Err(error::unimplemented(
                            error::code::INFO_ASSET_SIZE,
                            format!(
                                "source asset size of the COPY target snapshot not yet injected: {}",
                                String::from_utf8_lossy(file)
                            ),
                        ))
                    } else {
                        Ok(0)
                    }
                }
            };
        }
        if let Some(s) = layer.image_size() {
            return Ok(i64::from(if width { s.width } else { s.height }));
        }
        match &layer.texture {
            TextureRef::SolidBlack1x1 => Ok(1),

            TextureRef::None => Ok(0),

            TextureRef::Asset(key) => match self.asset_sizes.get(key) {
                Some(size) => Ok(i64::from(if width { size.width } else { size.height })),
                None => Err(error::unimplemented(
                    error::code::INFO_ASSET_SIZE,
                    format!(
                        "resource-map size not yet injected by the asset metadata provider (TODO DIV-GFX-024): {}",
                        String::from_utf8_lossy(key)
                    ),
                )),
            },
            TextureRef::Snapshot(id) => match self.snapshot_display_size(*id) {
                Some(size) => Ok(i64::from(if width { size.width } else { size.height })),

                None => Ok(0),
            },

            TextureRef::Movie { asset, .. } => match self.movie_metas.get(asset) {
                Some(info) => Ok(i64::from(if width { info.width } else { info.height })),
                None => Err(error::unimplemented(
                    error::code::INFO_ASSET_SIZE,
                    format!(
                        "movie metadata not yet injected (asset missing or not YSMV): {}",
                        display_key(asset)
                    ),
                )),
            },
            TextureRef::Offscreen(id) => {
                let Some(n) = self.nodes.get(id) else {
                    return Err(error::unimplemented(
                        error::code::INFO_MISSING,
                        format!("offscreen group `{}` does not exist", id.display()),
                    ));
                };
                let Some(s) = n.layer.group_size() else {
                    return Err(error::unimplemented(
                        error::code::INFO_UNSUPPORTED,
                        "offscreen group size unspecified",
                    ));
                };
                Ok(i64::from(if width { s.width } else { s.height }))
            }
        }
    }

    fn query_fontinfo(&self, args: &[ArgValue]) -> Result<Value, Diag> {
        let resolved = self.params.resolve("FONTINFO", args);
        let mut flags: BTreeMap<&str, i64> = BTreeMap::new();
        let mut no: Option<i64> = None;
        for r in resolved {
            match r.name {
                Some("LET") => {}
                Some("NO") => no = int_arg(r.value),
                Some(name) => {
                    let Some(v) = int_arg(r.value) else {
                        return Err(arg_type_diag("FONTINFO", name, "integer"));
                    };
                    if v != 0 {
                        flags.insert(name, v);
                    }
                }
                None => {
                    return Err(error::unimplemented(
                        error::code::ARG_MISSING,
                        format!("FONTINFO slot {} is not in the ysc argument table", r.slot),
                    ));
                }
            }
        }
        let Some((flag, _)) = single_flag(&flags, "FONTINFO")? else {
            return Err(error::unimplemented(
                error::code::INFO_MULTI,
                "FONTINFO given no query field",
            ));
        };
        Ok(match flag {
            "COLOR" => Value::Int(i64::from(self.style.color)),

            "COLOR2" => Value::Int(self.style.color2.map(i64::from).unwrap_or(-1)),
            "SX" => Value::Int(self.style.size_x),
            "SY" => Value::Int(self.style.size_y),

            "SIZE" => Value::Int(self.style.size_y),
            "BOLD" => Value::Int(i64::from(self.style.bold)),
            "ANTIALIASING" => Value::Int(i64::from(self.style.antialias)),
            "DRAWMODE" => Value::Int(self.style.draw_mode),

            "GRADATION" => Value::Int(self.style.gradation),
            "ROTATION" => Value::Int(self.style.rotation),
            "NAME" => {
                if let Some(n) = no {
                    let idx = if n >= 1 { (n - 1) as usize } else { usize::MAX };

                    return Ok(Value::Str(self.font_families.get(idx).cloned().unwrap_or_default()));
                }
                match &self.style.name {
                    Some(n) if !n.is_empty() && !self.font_engine_families.iter().any(|f| f == n) => {
                        Value::Str(n.clone())
                    }

                    other => match &self.font_default_name {
                        Some(name) => Value::Str(name.clone()),
                        None => match other {
                            Some(n) => Value::Str(n.clone()),
                            None => {
                                return Err(error::unimplemented(
                                    error::code::INFO_UNSUPPORTED,
                                    "FONTINFO[NAME] no font name set; the system default name is not evidenced",
                                ));
                            }
                        },
                    },
                }
            }

            "NUM" => Value::Int(self.font_families.len() as i64),
            "LANG" => {
                let _ = no;
                Value::Int(0)
            }

            "PITCH" => Value::Int(0),
            other => {
                return Err(error::unimplemented(
                    error::code::INFO_UNSUPPORTED,
                    format!("FONTINFO[{other}] semantics not evidenced"),
                ));
            }
        })
    }

    fn query_windowinfo(&self, args: &[ArgValue]) -> Result<Value, Diag> {
        let resolved = self.params.resolve("WINDOWINFO", args);
        let mut flags: BTreeMap<&str, i64> = BTreeMap::new();
        let mut no: Option<i64> = None;
        for r in resolved {
            match r.name {
                Some("LET") => {}
                Some("NO") => no = int_arg(r.value),
                Some(name) => {
                    let Some(v) = int_arg(r.value) else {
                        return Err(arg_type_diag("WINDOWINFO", name, "integer"));
                    };
                    if v != 0 {
                        flags.insert(name, v);
                    }
                }
                None => {
                    return Err(error::unimplemented(
                        error::code::ARG_MISSING,
                        format!("WINDOWINFO slot {} is not in the ysc argument table", r.slot),
                    ));
                }
            }
        }
        let Some((flag, _)) = single_flag(&flags, "WINDOWINFO")? else {
            return Err(error::unimplemented(
                error::code::INFO_MULTI,
                "WINDOWINFO given no query field",
            ));
        };

        let no = no.unwrap_or(0);

        if !(0..=3).contains(&no) {
            return Err(error::unimplemented(
                error::code::INFO_UNSUPPORTED,
                format!("WINDOWINFO[NO={no}] outside the manual's 0..3"),
            ));
        }
        let window = self.windows.get(&(no as u8));
        if flag == "EXIST" {
            return Ok(Value::Int(i64::from(window.is_some())));
        }
        let Some(window) = window else {
            return Err(error::unimplemented(
                error::code::INFO_MISSING,
                format!("WINDOWINFO[NO={no}] window does not exist"),
            ));
        };
        Ok(match flag {
            "E" => Value::Int(i64::from(window.visible)),
            "X" => Value::Int(window.x),
            "Y" => Value::Int(window.y),
            "SX" => Value::Int(i64::from(window.size.map_or(self.config.viewport.width, |s| s.width))),
            "SY" => Value::Int(i64::from(window.size.map_or(self.config.viewport.height, |s| s.height))),

            "WSX" => Value::Int(i64::from(
                window
                    .outer_size
                    .map_or(window.size.map_or(self.config.viewport.width, |s| s.width), |s| s.width),
            )),
            "WSY" => Value::Int(i64::from(
                window
                    .outer_size
                    .map_or(window.size.map_or(self.config.viewport.height, |s| s.height), |s| {
                        s.height
                    }),
            )),

            "DISPLAYNO" => Value::Int(window.display_no),

            "FULLSCREEN" => Value::Int(window.fullscreen),
            "FULLSCREEN2" | "FULLSCREENBUTTON" => Value::Int(window.fullscreen_button),

            "MINIMIZE" => Value::Int(i64::from(window.minimized)),

            "CLOSEMODE" => Value::Int(window.close_mode),

            "MAXMODE" => Value::Int(window.max_mode),
            "MINMODE" => Value::Int(window.min_mode),

            "CAPTION" => Value::Int(window.caption),

            "ACTIVE" => Value::Int(1),
            other => {
                return Err(error::unimplemented(
                    error::code::INFO_UNSUPPORTED,
                    format!("WINDOWINFO[{other}] semantics not evidenced (beyond host window state)"),
                ));
            }
        })
    }

    fn dispatch_menu(&mut self, name: &str, args: &[ArgValue]) {
        match name {
            "MENU" => {
                let mut id: Option<Vec<u8>> = None;
                let mut entry = MenuEntry::default();
                for a in args {
                    let Some(pname) = self.menu_names.get(usize::from(a.slot)).cloned().flatten() else {
                        self.arg_slot_missing("MENU", a.slot);
                        continue;
                    };
                    match &*pname {
                        "ID" => match &a.value {
                            Value::Str(bytes) => id = Some(bytes.clone()),
                            other => self.arg_type("MENU", &pname, "string", other),
                        },
                        "NAME" => match &a.value {
                            Value::Str(bytes) => entry.name = Some(bytes.clone()),
                            other => self.arg_type("MENU", &pname, "string", other),
                        },
                        "E" => entry.enabled = int_arg(&a.value),
                        "A" => entry.alpha = int_arg(&a.value),
                        "Z" => entry.z = int_arg(&a.value),
                        "CHECK" => entry.check = int_arg(&a.value),
                        "CODE" => entry.code = int_arg(&a.value),
                        other => self.push_diag(
                            "MENU",
                            error::unimplemented(
                                error::code::PARAM_NONVISUAL,
                                format!("MENU argument `{other}` is unclassified"),
                            ),
                        ),
                    }
                }
                let Some(id) = id else {
                    self.push_diag("MENU", error::recoverable(error::code::ARG_MISSING, "MENU missing ID"));
                    return;
                };

                let slot = self.menu.entry(id).or_default();
                if entry.name.is_some() {
                    slot.name = entry.name;
                }
                if entry.enabled.is_some() {
                    slot.enabled = entry.enabled;
                }
                if entry.alpha.is_some() {
                    slot.alpha = entry.alpha;
                }
                if entry.z.is_some() {
                    slot.z = entry.z;
                }
                if entry.check.is_some() {
                    slot.check = entry.check;
                }
                if entry.code.is_some() {
                    slot.code = entry.code;
                }
            }
            "MENUEND" => {
                for a in args {
                    let Some(pname) = self.menu_names.get(usize::from(a.slot)).cloned().flatten() else {
                        continue;
                    };
                    if &*pname == "ID" {
                        if let Value::Str(bytes) = &a.value {
                            self.menu.remove(bytes);
                        }
                    }
                }
            }
            other => self.push_diag(
                other,
                error::unimplemented(
                    error::code::COMMAND_UNIMPLEMENTED,
                    "menu domain commands are not wired (MENU* beyond MENU/MENUEND has no host state machine yet)",
                ),
            ),
        }
    }

    fn dispatch(&mut self, name: &str, args: &[ArgValue]) {
        match name {
            "CG" => self.apply_cg(args),
            "CGACT" => self.apply_cgact(args),
            "CGEND" => self.apply_cgend(args),
            "FONT" => self.apply_font(args),

            "CGINFO" | "FONTINFO" => {}
            other => {
                if !self.params.known(other) {
                    self.push_diag(
                        other,
                        error::unimplemented(
                            error::code::COMMAND_UNKNOWN,
                            format!("command `{other}` is not in the project's ysc table; argument names cannot be resolved"),
                        ),
                    );
                    return;
                }
                self.push_diag(
                    other,
                    error::unimplemented(
                        error::code::COMMAND_UNIMPLEMENTED,
                        "graphics domain command not wired (unused by the first screen)",
                    ),
                );
            }
        }
    }

    fn dispatch_window(&mut self, name: &str, args: &[ArgValue]) {
        match name {
            "WINDOW" => self.apply_window(args),
            "WINDOWEND" => self.apply_windowend(args),

            "WINDOWINFO" => {}
            other => {
                if !self.params.known(other) {
                    self.push_diag(
                        other,
                        error::unimplemented(
                            error::code::COMMAND_UNKNOWN,
                            format!("window domain command `{other}` is not in the project's ysc table"),
                        ),
                    );
                    return;
                }
                self.push_diag(
                    other,
                    error::unimplemented(error::code::COMMAND_UNIMPLEMENTED, "window domain command not wired"),
                );
            }
        }
    }

    fn dispatch_movie(&mut self, name: &str, args: &[ArgValue]) {
        match name {
            "YMV" => self.apply_ymv(args),
            "YMVEND" => self.apply_ymvend(args),
            "YMVINFO" => {}

            "MOVIE" | "MOVIEEND" | "MOVIEINFO" => {}
            other => {
                if !self.params.known(other) {
                    self.push_diag(
                        other,
                        error::unimplemented(
                            error::code::COMMAND_UNKNOWN,
                            format!("movie domain command `{other}` is not in the project's ysc table"),
                        ),
                    );
                    return;
                }
                self.push_diag(
                    other,
                    error::unimplemented(error::code::COMMAND_UNIMPLEMENTED, "movie domain command not wired"),
                );
            }
        }
    }

    fn movie_layer(&mut self, command: &str, args: &[ArgValue]) -> Option<(LayerId, Vec<(String, Value)>)> {
        let mut id: Option<Vec<u8>> = None;
        let mut idno: Option<i64> = None;
        let mut rest: Vec<(String, Value)> = Vec::new();
        for r in self.resolved_owned(command, args) {
            match r.name.as_deref() {
                Some("ID") => match &r.value {
                    Value::Str(b) => id = Some(b.clone()),
                    _ => self.arg_type(command, "ID", "string", &r.value),
                },
                Some("IDNO") => match int_arg(&r.value) {
                    Some(n) => idno = Some(n),
                    None => self.arg_type(command, "IDNO", "integer", &r.value),
                },
                Some(name) => rest.push((name.to_string(), r.value.clone())),
                None => self.arg_slot_missing(command, r.slot),
            }
        }
        let Some(id) = id else {
            self.push_diag(
                command,
                error::recoverable(
                    error::code::ARG_MISSING,
                    format!("{command} missing ID (cannot locate the layer)"),
                ),
            );
            return None;
        };
        Some((path::normalize(&id, idno, false).path, rest))
    }

    fn movie_value(&mut self, command: &str, rest: &[(String, Value)], name: &str, want_str: bool) -> Option<Value> {
        let Some((_, value)) = rest.iter().find(|(n, _)| n == name) else {
            return None;
        };
        if want_str && !matches!(value, Value::Str(_)) {
            self.arg_type(command, name, "string", value);
            return None;
        }
        if !want_str && int_arg(value).is_none() {
            self.arg_type(command, name, "integer", value);
            return None;
        }
        Some(value.clone())
    }

    fn reset_movie_surface(&mut self, path: &LayerId) {
        self.prune_copy_log(|c| c.dest == *path);
        self.image_log
            .retain(|i| i.source != *path && i.target.as_ref() != Some(path));
        self.baked_images.borrow_mut().remove(path);
        self.clear_layer_texts(path);
        self.invalidate_frame();
    }

    fn apply_ymv(&mut self, args: &[ArgValue]) {
        let Some((path, rest)) = self.movie_layer("YMV", args) else {
            return;
        };

        let file = match self.movie_value("YMV", &rest, "FILE", true) {
            Some(Value::Str(b)) if !b.is_empty() => Some(b),
            _ => None,
        };
        let frame = self
            .movie_value("YMV", &rest, "FRAME", false)
            .as_ref()
            .and_then(int_arg);
        if !self.nodes.contains_key(&path) {
            self.push_diag(
                "YMV",
                error::recoverable(
                    error::code::LAYER_MISSING,
                    format!("YMV target layer `{}` does not exist", path.display()),
                ),
            );
            return;
        }

        if let Some(asset) = file {
            let Some(info) = self.movie_metas.get(&asset).copied() else {
                self.push_diag(
                    "YMV",
                    error::recoverable(
                        error::code::TEXTURE_MISSING,
                        format!(
                            "YMV movie `{}` metadata not injected (asset missing or not YSMV)",
                            LayerId::new(asset.clone()).display()
                        ),
                    ),
                );
                return;
            };

            let frame_idx = clamp_frame(frame.unwrap_or(0), info.frames);

            let node = self.nodes.get_mut(&path).expect("layer checked above");
            let layer = Arc::make_mut(&mut node.layer);
            layer.movie = Some(MovieState {
                asset: asset.clone(),
                info,
                frame: frame_idx,
            });
            layer.texture = TextureRef::Movie {
                asset,
                frame: frame_idx,
            };
            layer.fill = None;

            layer.display_rect = None;
            layer.alpha_aware = info.has_alpha;
            layer.reset_status();
            self.reset_movie_surface(&path);
            return;
        }

        let Some(frame) = frame else {
            return;
        };
        let Some(node) = self.nodes.get_mut(&path) else {
            return;
        };

        if node.layer.movie.is_none() {
            return;
        }
        let (idx, asset, has_alpha) = {
            let layer = Arc::make_mut(&mut node.layer);
            let Some(movie) = layer.movie.as_mut() else {
                return;
            };
            let idx = clamp_frame(frame, movie.info.frames);
            movie.frame = idx;
            (idx, movie.asset.clone(), movie.info.has_alpha)
        };
        let layer = Arc::make_mut(&mut node.layer);
        layer.texture = TextureRef::Movie { asset, frame: idx };
        layer.fill = None;
        layer.display_rect = None;
        layer.alpha_aware = has_alpha;
        self.reset_movie_surface(&path);
    }

    fn apply_ymvend(&mut self, args: &[ArgValue]) {
        let Some((path, _rest)) = self.movie_layer("YMVEND", args) else {
            return;
        };
        let Some(node) = self.nodes.get_mut(&path) else {
            self.push_diag(
                "YMVEND",
                error::recoverable(
                    error::code::LAYER_MISSING,
                    format!("YMVEND target layer `{}` does not exist", path.display()),
                ),
            );
            return;
        };
        if node.layer.movie.is_none() {
            return;
        }

        let layer = Arc::make_mut(&mut node.layer);
        layer.movie.take();
        layer.texture = TextureRef::None;
        layer.fill = None;
        layer.display_rect = None;
        layer.reset_status();
        self.reset_movie_surface(&path);
    }

    fn apply_window(&mut self, args: &[ArgValue]) {
        let resolved = self.resolved_owned("WINDOW", args);
        let mut no: Option<i64> = None;
        let mut cgid: Option<Vec<u8>> = None;
        let mut e: Option<i64> = None;
        let mut a: Option<i64> = None;
        let mut x: Option<i64> = None;
        let mut y: Option<i64> = None;
        let mut sx: Option<i64> = None;
        let mut sy: Option<i64> = None;
        let mut z: Option<i64> = None;
        let mut max_mode: Option<i64> = None;
        let mut min_mode: Option<i64> = None;
        let mut wsx: Option<i64> = None;
        let mut wsy: Option<i64> = None;
        let mut minimized: Option<i64> = None;
        let mut close_mode: Option<i64> = None;
        let mut unknown: Vec<String> = Vec::new();
        for r in resolved {
            let Some(name) = r.name.as_deref() else {
                self.arg_slot_missing("WINDOW", r.slot);
                continue;
            };
            match name {
                "NO" => match int_arg(&r.value) {
                    Some(n) => no = Some(n),
                    None => self.arg_type("WINDOW", name, "integer", &r.value),
                },
                "CGID" => match &r.value {
                    Value::Str(b) => cgid = Some(b.clone()),
                    _ => self.arg_type("WINDOW", name, "string", &r.value),
                },
                "E" => match int_arg(&r.value) {
                    Some(n) => e = Some(n),
                    None => self.arg_type("WINDOW", name, "integer", &r.value),
                },
                "A" => match int_arg(&r.value) {
                    Some(n) => a = Some(n),
                    None => self.arg_type("WINDOW", name, "integer", &r.value),
                },
                "X" => x = int_arg(&r.value),
                "Y" => y = int_arg(&r.value),
                "SX" => sx = int_arg(&r.value),
                "SY" => sy = int_arg(&r.value),
                "Z" => z = int_arg(&r.value),

                "CAPTION" => {
                    if let Some(v) = int_arg(&r.value) {
                        if let Some(w) = self.windows.get_mut(&(no.unwrap_or(0) as u8)) {
                            w.caption = v;
                        }
                    }
                }
                "FULLSCREEN" => {
                    if let Some(v) = int_arg(&r.value) {
                        if let Some(w) = self.windows.get_mut(&(no.unwrap_or(0) as u8)) {
                            w.fullscreen = v;
                        }
                    }
                }
                "FULLSCREENBUTTON" => {
                    if let Some(v) = int_arg(&r.value) {
                        if let Some(w) = self.windows.get_mut(&(no.unwrap_or(0) as u8)) {
                            w.fullscreen_button = v;
                        }
                    }
                }

                "MINIMIZE" => minimized = int_arg(&r.value),

                "CLOSEMODE" => close_mode = int_arg(&r.value),

                "ACTIVE" => {}

                "MAXMODE" => max_mode = int_arg(&r.value),
                "MINMODE" => min_mode = int_arg(&r.value),

                "WSX" => wsx = int_arg(&r.value),
                "WSY" => wsy = int_arg(&r.value),
                "MENUID" | "REGIONID" | "DRAGID" | "RESIZE" | "MAXIMIZE" => {}
                other => unknown.push(other.to_string()),
            }
        }
        let no = no.unwrap_or(0);
        if !(0..=3).contains(&no) {
            self.push_diag(
                "WINDOW",
                error::recoverable(
                    error::code::WINDOW_UNSUPPORTED,
                    format!("WINDOW[NO={no}] outside the manual's 0..3"),
                ),
            );
            return;
        }
        if !unknown.is_empty() {
            let detail = format!("unclassified window argument: {}", unknown.join(","));
            self.push_diag("WINDOW", error::unimplemented(error::code::WINDOW_UNSUPPORTED, detail));
        }
        let mut pending: Option<Diag> = None;
        let alpha = match a {
            Some(v) => match i16::try_from(v) {
                Ok(v) => Some(v),
                Err(_) => {
                    pending = Some(error::recoverable(
                        error::code::ARG_TYPE,
                        format!("WINDOW[A={v}] exceeds the s16 storage range"),
                    ));
                    None
                }
            },
            None => None,
        };
        let size = match (sx, sy) {
            (Some(w), Some(h)) => match (u32::try_from(w), u32::try_from(h)) {
                (Ok(w), Ok(h)) => Some(SizeU32 { width: w, height: h }),
                _ => {
                    pending = Some(error::recoverable(
                        error::code::ARG_TYPE,
                        format!("WINDOW[SX={w} SY={h}] exceeds u32"),
                    ));
                    None
                }
            },
            (Some(_), None) | (None, Some(_)) => {
                pending = Some(error::unimplemented(
                    error::code::WINDOW_UNSUPPORTED,
                    "WINDOW given only one of SX/SY: partial window size updates are not evidenced",
                ));
                None
            }
            (None, None) => None,
        };

        let outer = match (wsx, wsy) {
            (Some(w), Some(h)) => match (u32::try_from(w), u32::try_from(h)) {
                (Ok(w), Ok(h)) => Some(SizeU32 { width: w, height: h }),
                _ => {
                    pending = Some(error::recoverable(
                        error::code::ARG_TYPE,
                        format!("WINDOW[WSX={w} WSY={h}] exceeds u32"),
                    ));
                    None
                }
            },
            (Some(_), None) | (None, Some(_)) => {
                pending = Some(error::unimplemented(
                    error::code::WINDOW_UNSUPPORTED,
                    "WINDOW given only one of WSX/WSY: partial whole-window size updates are not evidenced",
                ));
                None
            }
            (None, None) => None,
        };
        let entry = self
            .windows
            .entry(no as u8)
            .or_insert_with(|| WindowState::new(no as u8, None));
        if let Some(b) = cgid {
            entry.layer_set = if b.is_empty() {
                None
            } else {
                Some(path::normalize(&b, None, b.ends_with(b"/")).path)
            };
        }
        if let Some(v) = alpha {
            entry.alpha = v;

            entry.visible = v != 0;
        }
        if let Some(v) = e {
            entry.visible = v != 0;
        }
        if let Some(v) = x {
            entry.x = v;
        }
        if let Some(v) = y {
            entry.y = v;
        }
        if let Some(v) = z {
            entry.z = v;
        }
        if let Some(s) = size {
            entry.size = Some(s);
        }
        if let Some(v) = max_mode {
            entry.max_mode = v;
        }
        if let Some(v) = min_mode {
            entry.min_mode = v;
        }
        if let Some(s) = outer {
            entry.outer_size = Some(s);
        }
        if let Some(v) = minimized {
            entry.minimized = v != 0;
        }
        if let Some(v) = close_mode {
            entry.close_mode = v;
        }

        self.windows_rev = self.windows_rev.wrapping_add(1);
        if let Some(d) = pending {
            self.push_diag("WINDOW", d);
        }
    }

    fn apply_windowend(&mut self, args: &[ArgValue]) {
        let resolved = self.resolved_owned("WINDOWEND", args);
        let mut no: Option<i64> = None;
        for r in resolved {
            let Some(name) = r.name.as_deref() else {
                self.arg_slot_missing("WINDOWEND", r.slot);
                continue;
            };
            if name == "NO" {
                no = int_arg(&r.value);
            }
        }
        let no = no.unwrap_or(0);
        if no == 0 {
            self.push_diag(
                "WINDOWEND",
                error::recoverable(
                    error::code::WINDOW_UNSUPPORTED,
                    "WINDOWEND cannot delete the main window (manual window/windowend.html)",
                ),
            );
            return;
        }
        if !(1..=3).contains(&no) {
            self.push_diag(
                "WINDOWEND",
                error::recoverable(
                    error::code::WINDOW_UNSUPPORTED,
                    format!("WINDOWEND[NO={no}] outside the manual's 1..3"),
                ),
            );
            return;
        }
        self.windows.remove(&(no as u8));
        self.windows_rev = self.windows_rev.wrapping_add(1);
    }

    fn apply_cg(&mut self, args: &[ArgValue]) {
        let probe = self.config.cg_timing;
        if !probe {
            return self.apply_cg_inner(args);
        }
        let t0 = std::time::Instant::now();
        self.apply_cg_inner(args);
        let after = (self.copy_log.len(), self.image_log.len(), self.nodes.len());
        let us = t0.elapsed().as_micros();

        if us >= 200 {
            self.push_diag(
                "CG",
                error::verbose(
                    error::code::PERF,
                    format!(
                        "[cg] slow cmd copy_log={} image_log={} nodes={}",
                        after.0, after.1, after.2
                    ),
                ),
            );
        }
    }

    pub fn apply_cg_parts(
        &mut self,
        id: &[u8],
        idno: Option<i64>,
        args: &[ArgValue],
        frame: u64,
        script: Option<u32>,
        pc: Option<u32>,
    ) {
        self.frame = frame;
        if self.try_apply_cg_fast(id, idno, args) {
            return;
        }
        self.invalidate_frame();
        self.cur_call = script.zip(pc);
        self.cur_call_cmd.clear();
        self.cur_call_cmd.push_str("CG");
        let mut params: smallvec::SmallVec<[(std::rc::Rc<str>, EngineValue, bool); 8]> = smallvec::SmallVec::new();
        for a in args {
            let Some(name) = self.cg_names.get(usize::from(a.slot)).cloned().flatten() else {
                self.arg_slot_missing("CG", a.slot);
                continue;
            };
            params.push((name, EngineValue::from_value(&a.value), a.offset));
        }
        self.apply_cg_resolved(id, idno, &params);
        self.cur_call = None;
    }

    fn try_apply_cg_fast(&mut self, id: &[u8], idno: Option<i64>, args: &[ArgValue]) -> bool {
        if cg_file_trace() {
            return false;
        }
        let mut path_buf = smallvec::SmallVec::<[u8; 64]>::new();
        let is_dir = path::normalize_into(id, idno, id.ends_with(b"/"), &mut path_buf);
        let Some(node) = self.nodes.get_mut(path_buf.as_slice()) else {
            return false;
        };
        if node.layer.is_group() != is_dir
            || node.layer.param_status != LayerStatus::Executable
            || node.layer.transition.is_some()
            || node.layer.extra.contains_key("MODE")
            || matches!(
                node.layer.blend.confidence(),
                BlendConfidence::Unverified | BlendConfidence::Unimplemented
            )
        {
            return false;
        }
        let prev_visible = node.layer.visible;
        let prev_alpha = node.layer.alpha;
        let prev_x = node.layer.transform.x;
        let prev_y = node.layer.transform.y;
        let prev_z = node.layer.z;

        let mut visible = prev_visible;
        let mut alpha = prev_alpha;
        let mut x = prev_x;
        let mut y = prev_y;
        let mut z = prev_z;

        for a in args {
            let Some(name) = self.cg_names.get(usize::from(a.slot)).and_then(Option::as_deref) else {
                return false;
            };
            match name {
                "ID" | "IDNO" => {}
                "E" => {
                    let Some(n) = int_arg(&a.value) else {
                        return false;
                    };
                    visible = n != 0;
                }
                "A" => {
                    let Some(n) = int_arg(&a.value) else {
                        return false;
                    };
                    let next = if a.offset {
                        i64::from(alpha).saturating_add(n)
                    } else {
                        n
                    };
                    let Ok(v) = i16::try_from(next) else {
                        return false;
                    };
                    alpha = v;
                }
                "X" => {
                    let v = match &a.value {
                        Value::Int(i) => *i as f64,
                        Value::Float(f) => *f,
                        Value::Str(_) => return false,
                    };
                    x = if a.offset { x + v } else { v };
                }
                "Y" => {
                    let v = match &a.value {
                        Value::Int(i) => *i as f64,
                        Value::Float(f) => *f,
                        Value::Str(_) => return false,
                    };
                    y = if a.offset { y + v } else { v };
                }
                "Z" => {
                    let n = match &a.value {
                        Value::Int(i) => *i,
                        Value::Float(f) if f.is_finite() => f.round() as i64,
                        _ => return false,
                    };
                    z = if a.offset { z + n } else { n };
                }
                _ => return false,
            }
        }

        if visible == prev_visible
            && alpha == prev_alpha
            && x.to_bits() == prev_x.to_bits()
            && y.to_bits() == prev_y.to_bits()
            && z == prev_z
        {
            return true;
        }
        let layer = Arc::make_mut(&mut node.layer);
        layer.visible = visible;
        layer.alpha = alpha;
        layer.transform.x = x;
        layer.transform.y = y;
        layer.z = z;
        // A compacted image log may still have a baked prefix keyed by opacity.
        let changes_prefix = alpha != prev_alpha && self.baked_images.borrow().contains_key(&layer.id);
        if visible == prev_visible
            && prev_alpha > 0
            && alpha > 0
            && !changes_prefix
            && (z == prev_z || (node.children.is_empty() && !layer.is_group()))
        {
            self.frame_revision.set(self.frame_revision.get().wrapping_add(1));
            node.motion_revision = self.frame_revision.get();
            if z != prev_z {
                let id = node.layer.id.clone();
                self.z_revision = self.frame_revision.get();
                self.hit_order.get_mut().take();
                self.invalidate_order(&id);
            }
            self.discard_baked();
        } else {
            if (alpha > 0) != (prev_alpha > 0) || z != prev_z {
                let layer_id = node.layer.id.clone();
                self.invalidate_order(&layer_id);
            }
            self.invalidate_frame();
        }
        true
    }

    fn apply_cg_inner(&mut self, args: &[ArgValue]) {
        let mut id: Option<&[u8]> = None;
        let mut idno: Option<i64> = None;

        let mut params: smallvec::SmallVec<[(std::rc::Rc<str>, EngineValue, bool); 8]> = smallvec::SmallVec::new();
        for a in args {
            let Some(name) = self.cg_names.get(usize::from(a.slot)).cloned().flatten() else {
                self.arg_slot_missing("CG", a.slot);
                continue;
            };
            match &*name {
                "ID" => match &a.value {
                    Value::Str(b) => id = Some(b.as_slice()),
                    _ => self.arg_type("CG", "ID", "string", &a.value),
                },
                "IDNO" => match int_arg(&a.value) {
                    Some(n) => idno = Some(n),
                    None => self.arg_type("CG", "IDNO", "integer", &a.value),
                },
                _ => params.push((name, EngineValue::from_value(&a.value), a.offset)),
            }
        }
        let Some(id) = id else {
            self.push_diag(
                "CG",
                error::recoverable(error::code::ARG_MISSING, "CG missing ID (cannot locate the layer)"),
            );
            return;
        };
        self.apply_cg_resolved(id, idno, &params);
    }

    fn apply_cg_resolved(&mut self, id: &[u8], idno: Option<i64>, params: &[(std::rc::Rc<str>, EngineValue, bool)]) {
        let mut file_diags = Vec::new();
        let mut file = take_file(params, &mut file_diags);

        if cg_file_trace() {
            let at = self
                .cur_call
                .map(|(script, pc)| format!("s{script}@{pc}"))
                .unwrap_or_else(|| "?-@?".into());
            let key = match &file {
                Some(TextureRef::Asset(k)) => String::from_utf8_lossy(k).into_owned(),
                Some(TextureRef::SolidBlack1x1) => "<solid1x1>".into(),
                None => "<none>".into(),
                _ => "<other>".into(),
            };
            self.push_diag(
                "CG",
                error::info(
                    error::code::TEXTURE_MISSING,
                    format!("[cg-file] at={at} ID=`{}` key=`{key}`", String::from_utf8_lossy(&id)),
                ),
            );
        }

        let empty_file = matches!(&file, Some(TextureRef::SolidBlack1x1));
        let dir_shaped_file = matches!(&file, Some(TextureRef::Asset(k))
            if k.last().is_some_and(|b| *b == b'/' || *b == 0x5c));
        if dir_shaped_file {
            if cg_file_trace() {
                let at = self
                    .cur_call
                    .map(|(script, pc)| format!("s{script}@{pc}"))
                    .unwrap_or_else(|| "?-@?".into());
                let key = match &file {
                    Some(TextureRef::Asset(k)) => String::from_utf8_lossy(k).into_owned(),
                    _ => String::new(),
                };
                self.push_diag(
                    "CG",
                    error::info(
                        error::code::TEXTURE_MISSING,
                        format!(
                            "[cg-file-dir] at={at} ID=`{}` key=`{key}` ⇒ solid 1x1 blank surface",
                            String::from_utf8_lossy(&id)
                        ),
                    ),
                );
            }
            file = Some(TextureRef::SolidBlack1x1);
        }
        let trailing = id.ends_with(b"/");
        let mut path_buf = smallvec::SmallVec::<[u8; 64]>::new();
        let is_dir = path::normalize_into(id, idno, trailing, &mut path_buf);
        for d in file_diags {
            self.push_diag("CG", d);
        }

        let (existing, parsed_path) = match self.nodes.get(path_buf.as_slice()) {
            Some(node) => (Some(node.layer.is_group()), node.layer.id.clone()),
            None => (None, LayerId::from_slice(&path_buf)),
        };
        let parsed = path::ParsedPath {
            path: parsed_path,
            is_dir,
        };
        if is_dir {
            if existing == Some(false) {
                self.push_diag(
                    "CG",
                    error::recoverable(
                        error::code::LAYER_KIND,
                        format!(
                            "`{}` is already an image layer; cannot be used as a layer group",
                            parsed.path.display()
                        ),
                    ),
                );
                return;
            }
            if existing.is_none() {
                self.create_group(&parsed.path);
            }
            if file.is_some() {
                self.push_diag(
                    "CG",
                    error::unimplemented(
                        error::code::LAYER_KIND,
                        "FILE applies to image layers only; layer groups ignore FILE",
                    ),
                );
            }
            let (diags, order_changed) = {
                let node = self.nodes.get_mut(&parsed.path).expect("group just ensured");
                let prev = (node.layer.alpha, node.layer.z);
                let diags = apply_layer_params(Arc::make_mut(&mut node.layer), params, true, None);
                (diags, (node.layer.alpha, node.layer.z) != prev)
            };
            if order_changed {
                self.invalidate_order(&parsed.path);
            }
            for d in diags {
                self.push_diag("CG", d);
            }
            self.record_mask_op(&parsed.path, params);
            return;
        }

        if existing == Some(true) {
            self.push_diag(
                "CG",
                error::recoverable(
                    error::code::LAYER_KIND,
                    format!(
                        "`{}` is already a layer group; cannot be used as an image layer",
                        parsed.path.display()
                    ),
                ),
            );
            return;
        }

        if let Some(TextureRef::Asset(key)) = &file {
            if !key.is_empty() && !self.preloaded.contains(key) {
                self.preloaded.insert(key.clone());
                self.preload_pending.insert(key.clone());
            }
        }

        if existing.is_none() {
            let has_rid = params.iter().any(|(name, _, _)| &**name == "RID");
            if file.is_none() {
                if has_rid {
                    self.push_diag(
                        "CG",
                        error::unimplemented(
                            error::code::IMAGE_RID_UNSUPPORTED,
                            "CG has only RID and the layer does not exist: the resource-map image provider is not implemented,\
                             official builds the layer via the resource tree; this kernel creates no ghost layers",
                        ),
                    );
                    return;
                }

                let has_alpha = params.iter().any(|(name, _, _)| &**name == "A");
                if !has_alpha {
                    if !self.missing_cg_reported.contains(&parsed.path) {
                        self.missing_cg_reported.insert(parsed.path.clone());
                        self.push_diag(
                            "CG",
                            error::verbose(
                                error::code::LAYER_MISSING,
                                "CG with neither FILE nor RID and no target layer: official returns -1 and creates no node",
                            ),
                        );
                    }
                    return;
                }
                self.create_image(&parsed.path, TextureRef::SolidBlack1x1, None);
            } else {
                let texture = file.clone().expect("file checked above");
                self.create_image(&parsed.path, texture, None);
            }
        } else if let Some(texture) = file {
            let replacement_size = match &texture {
                _ if empty_file => Some(SizeU32 { width: 1, height: 1 }),
                TextureRef::Asset(key) => self.asset_sizes.get(key).copied(),
                _ => None,
            };
            let resets_size = empty_file || matches!(&texture, TextureRef::Asset(_));
            let probe = self.config.cg_timing;
            let t0 = std::time::Instant::now();
            if let Some(node) = self.nodes.get_mut(&parsed.path) {
                let layer = Arc::make_mut(&mut node.layer);
                layer.texture = texture;

                layer.display_rect = None;
                if resets_size {
                    layer.kind = LayerKind::Image { size: replacement_size };
                }

                layer.fill = dir_shaped_file.then_some([0, 0, 0, 0]);

                layer.reset_status();
            }
            let t_swap = t0.elapsed();

            let released = self.prune_rebound_image_ops(&parsed.path, true);
            let t_img = t0.elapsed();
            self.prune_copy_log(|c| c.dest == parsed.path || released.contains(&c.id));
            let t_prune = t0.elapsed();
            self.baked_images.borrow_mut().remove(&parsed.path);

            self.glyph_chains.remove(&parsed.path);

            self.layer_tail.remove(&parsed.path);

            self.clear_layer_texts(&parsed.path);
            if probe {
                self.push_diag(
                    "CG",
                    error::verbose(
                        error::code::PERF,
                        format!(
                            "[cgdiff] id={} swap={}us prune={}us image={}us total={}us copy_log={} image_log={} nodes={}",
                            parsed.path.display(),
                            t_swap.as_micros(),
                            (t_prune - t_img).as_micros(),
                            (t_img - t_swap).as_micros(),
                            t0.elapsed().as_micros(),
                            self.copy_log.len(),
                            self.image_log.len(),
                            self.nodes.len()
                        ),
                    ),
                );
            }
        }

        let copy_rect = if params.iter().any(|(name, _, _)| &**name == "SX" || &**name == "SY") {
            self.nodes
                .get(&parsed.path)
                .and_then(|n| n.layer.display_rect.map(|id| self.snapshot_display_size(id)))
        } else {
            None
        };
        let (diags, order_changed) = {
            let node = self.nodes.get_mut(&parsed.path).expect("layer just ensured");
            let prev = (node.layer.alpha, node.layer.z);
            let diags = apply_layer_params(Arc::make_mut(&mut node.layer), params, false, copy_rect);
            (diags, (node.layer.alpha, node.layer.z) != prev)
        };
        if order_changed {
            self.invalidate_order(&parsed.path);
        }
        for d in diags {
            self.push_diag("CG", d);
        }

        if dir_shaped_file {
            if let Some(node) = self.nodes.get_mut(&parsed.path) {
                let layer = Arc::make_mut(&mut node.layer);
                if layer.fill.is_none() {
                    layer.fill = Some([0, 0, 0, 0]);
                }
            }
        }
        self.record_mask_op(&parsed.path, params);

        if cg_file_trace() {
            if let Some(node) = self.nodes.get(&parsed.path) {
                let l = &node.layer;
                let size = l.image_size();
                self.push_diag(
                    "CG",
                    error::verbose(
                        error::code::PERF,
                        format!(
                            "[cg-state] `{}` a={} vis={} z={} pos=({},{}) size={:?}",
                            parsed.path.display(),
                            l.alpha,
                            l.visible,
                            l.z,
                            l.transform.x,
                            l.transform.y,
                            size
                        ),
                    ),
                );
            }
        }
    }

    fn record_mask_op(&mut self, target: &LayerId, params: &[(std::rc::Rc<str>, EngineValue, bool)]) {
        let Some(mask_raw) = find_str(params, "MID") else {
            return;
        };
        if mask_raw.is_empty() {
            return;
        }
        let mask_path = path::normalize(&mask_raw, None, false).path;
        let Some(target_node) = self.nodes.get(target) else {
            return;
        };
        let target_is_group = target_node.layer.is_group();
        let target_size = target_node.layer.image_size();
        let target_alpha = target_node.layer.alpha;
        if target_is_group {
            self.push_diag(
                "CG",
                error::recoverable(
                    error::code::MASK_UNSUPPORTED,
                    "layer-group MID: the composite surface alpha write path is not implemented; the base image keeps drawing",
                ),
            );
            return;
        }
        let mask_texture = self.nodes.get(&mask_path).map(|n| n.layer.texture.clone()).filter(|t| {
            matches!(
                t,
                TextureRef::Asset(_) | TextureRef::Snapshot(_) | TextureRef::SolidBlack1x1 | TextureRef::Movie { .. }
            )
        });
        let status = match (mask_texture.clone(), target_size) {
            (Some(_), _) => {
                let mask_size = self.nodes.get(&mask_path).and_then(|n| n.layer.image_size());
                match (target_size, mask_size) {
                    (Some(t), Some(m)) if t != m => OpStatus::Unimplemented("gfx.mask.size.mismatch"),
                    _ => OpStatus::Executable,
                }
            }
            (None, _) => OpStatus::Unimplemented("gfx.mask.source.unsupported"),
        };
        let seq = self.next_texture_seq();
        let source_alpha = self.nodes.get(&mask_path).map(|n| n.layer.alpha).unwrap_or(256);

        let target_base = self.image_target_base(&target);
        self.push_image_log(ImageOp {
            seq,
            source: mask_path.clone(),
            source2: None,
            source3: None,
            source_texture: mask_texture,
            target_base,
            target: Some(target.clone()),
            action: ImageAction::Other("mask_alpha"),
            set: None,
            set2: None,
            set_str: None,
            sx: None,
            sy: None,
            x: None,
            y: None,
            x2: None,
            y2: None,
            region_from_fixed: false,
            alpha_aware: false,
            source_alpha,
            target_alpha,
            resize_base: None,
            status,
        });
        if status == OpStatus::Executable {
            if let Some(node) = self.nodes.get_mut(target) {
                Arc::make_mut(&mut node.layer).alpha_aware = true;
            }
        } else if let OpStatus::Unimplemented(reason) = status {
            self.push_diag(
                "CG",
                error::recoverable(
                    error::code::MASK_UNSUPPORTED,
                    format!("MID not composited ({reason}); the base image keeps drawing"),
                ),
            );
        }
    }

    fn apply_cgend(&mut self, args: &[ArgValue]) {
        let mut id: Option<&[u8]> = None;
        let mut idno: Option<i64> = None;
        for a in args {
            let Some(name) = self.cgend_names.get(usize::from(a.slot)).cloned().flatten() else {
                self.arg_slot_missing("CGEND", a.slot);
                continue;
            };
            match &*name {
                "ID" => match &a.value {
                    Value::Str(b) => id = Some(b.as_slice()),
                    _ => self.arg_type("CGEND", "ID", "string", &a.value),
                },
                "IDNO" => match int_arg(&a.value) {
                    Some(n) => idno = Some(n),
                    None => self.arg_type("CGEND", "IDNO", "integer", &a.value),
                },
                _ => {}
            }
        }
        let Some(id) = id else {
            self.push_diag(
                "CGEND",
                error::recoverable(error::code::ARG_MISSING, "CGEND missing ID"),
            );
            return;
        };
        let mut path_buf = smallvec::SmallVec::<[u8; 64]>::new();
        path::normalize_into(id, idno, id.ends_with(b"/"), &mut path_buf);
        if path_buf.as_slice() == b":/" {
            self.push_diag(
                "CGEND",
                error::recoverable(error::code::LAYER_INVALID_ID, "cannot delete the root `:/`"),
            );
            return;
        }
        let Some(existing_id) = self.nodes.get(path_buf.as_slice()).map(|n| n.layer.id.clone()) else {
            self.push_diag(
                "CGEND",
                error::verbose(
                    error::code::LAYER_ALREADY_ABSENT,
                    format!(
                        "deleting layer `{}` that never existed (idempotent no-op)",
                        LayerId::display_bytes(&path_buf)
                    ),
                ),
            );
            return;
        };
        let removed = self.remove_subtree(&existing_id);

        self.pending_removed.extend(removed.iter().cloned());

        if self.text_draws.keys().any(|id| removed.contains(id)) {
            self.text_draws.retain(|id, _| !removed.contains(id));
            self.bump_text_draws();
        }
        if self
            .text_surface
            .layer
            .as_ref()
            .is_some_and(|layer| removed.contains(layer))
        {
            let rev = self.text_surface.rev.wrapping_add(1);
            self.text_surface = TextSurface {
                rev,
                ..TextSurface::default()
            };
            self.text_pending = None;
        }
        if existing_id.as_bytes() == b":/W0" && !self.nodes.contains_key(b":/W0".as_slice()) {
            self.ensure_w0();
        }
    }

    fn apply_cgact(&mut self, args: &[ArgValue]) {
        let mut ids: [Option<&[u8]>; 4] = [None, None, None, None];
        let mut idnos: [Option<i64>; 4] = [None, None, None, None];
        let mut params: smallvec::SmallVec<[(std::rc::Rc<str>, EngineValue, bool); 8]> = smallvec::SmallVec::new();
        for a in args {
            let Some(name) = self.cgact_names.get(usize::from(a.slot)).cloned().flatten() else {
                self.arg_slot_missing("CGACT", a.slot);
                continue;
            };
            let idx = match &*name {
                "ID" => Some(0),
                "ID2" => Some(1),
                "ID3" => Some(2),
                "ID4" => Some(3),
                _ => None,
            };
            if let Some(i) = idx {
                match &a.value {
                    Value::Str(b) => ids[i] = Some(b.as_slice()),
                    _ => self.arg_type("CGACT", &name, "string", &a.value),
                }
                continue;
            }
            let idx = match &*name {
                "IDNO" => Some(0),
                "IDNO2" => Some(1),
                "IDNO3" => Some(2),
                "IDNO4" => Some(3),
                _ => None,
            };
            if let Some(i) = idx {
                match int_arg(&a.value) {
                    Some(n) => idnos[i] = Some(n),
                    None => self.arg_type("CGACT", &name, "integer", &a.value),
                }
                continue;
            }
            params.push((name, EngineValue::from_value(&a.value), a.offset));
        }

        let paths: Vec<Option<LayerId>> = (0..4)
            .map(|i| ids[i].map(|b| path::normalize(b, idnos[i], b.ends_with(b"/")).path))
            .collect();
        let Some(source) = paths[0].clone() else {
            self.push_diag(
                "CGACT",
                error::recoverable(error::code::ARG_MISSING, "CGACT missing ID"),
            );
            return;
        };
        let dest = paths[1].clone().unwrap_or_else(|| source.clone());

        let is_transition = flag(&params, "TRANSITION") || flag(&params, "TRANSITION2");
        if !is_transition && (paths[2].is_some() || paths[3].is_some()) {
            self.push_diag(
                "CGACT",
                error::verbose(
                    error::code::PARAM_NONVISUAL,
                    "ID3/ID4 are consumed by TRANSITION/TRANSITION2 only; official does not read them outside those actions",
                ),
            );
        }
        let action_count = count_image_actions(&params);
        if action_count > 1 {
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::IMAGEOP_UNSUPPORTED,
                    format!("CGACT gives {action_count} image actions at once; only the first is recorded"),
                ),
            );
        }

        let set = find_value(&params, "SET");
        let set2 = find_value(&params, "SET2");
        let set_str = find_str(&params, "SETSTR");
        let bno = find_int(&params, "BNO");

        if let Some(n) = bno {
            self.select_style_slot(n);
        }

        let fixed_px = |name: &str| find_f64(&params, name).map(|v| v / 100.0);

        let uses_fixed_region = ["FX", "FY", "FX2", "FY2"]
            .iter()
            .any(|n| find_f64(&params, n).is_some());
        let px = |name_int: &str, name_fixed: &str| -> Option<f64> {
            find_f64(&params, name_int).or_else(|| fixed_px(name_fixed))
        };

        let edge_px = |name: &str| -> Option<f64> {
            if first_image_action(&params).is_some_and(|(_, action)| action.is_resize()) {
                find_f64(&params, name)
            } else {
                None
            }
        };
        let x = px("X", "FX").or_else(|| edge_px("LEFT"));
        let y = px("Y", "FY").or_else(|| edge_px("TOP"));
        let x2 = px("X2", "FX2").or_else(|| edge_px("RIGHT"));
        let y2 = px("Y2", "FY2").or_else(|| edge_px("BOTTOM"));

        let sx = find_f64(&params, "SX").or_else(|| find_f64(&params, "FSX").map(|v| v / 100.0));
        let sy = find_f64(&params, "SY").or_else(|| find_f64(&params, "FSY").map(|v| v / 100.0));

        let copy_action = ["COPY", "COPY2", "TEXCOPY", "TEXSSCOPY"]
            .iter()
            .any(|n| flag(&params, n));
        let swap_action = flag(&params, "SWAP") || flag(&params, "SWAP2");
        if (copy_action || swap_action) && action_count > 0 {
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::IMAGEOP_UNSUPPORTED,
                    "COPY/SWAP alongside image actions: engine execution order is not evidenced",
                ),
            );
        }

        for (name, kind) in [
            ("COPY", CopyKind::Copy),
            ("COPY2", CopyKind::Copy2),
            ("TEXCOPY", CopyKind::TexCopy),
            ("TEXSSCOPY", CopyKind::TexSsCopy),
        ] {
            if flag(&params, name) {
                self.cgact_copy(kind, &source, &dest, x, y, x2, y2);
                return;
            }
        }

        if flag(&params, "TRANSITION") {
            let blend = set.as_ref().and_then(EngineValue::as_int).unwrap_or(0);
            self.cgact_transition(
                &source,
                paths[1].clone(),
                paths[2].clone(),
                None,
                blend,
                None,
                x,
                y,
                false,
            );
            return;
        }

        if flag(&params, "TRANSITION2") {
            let blend = set.as_ref().and_then(EngineValue::as_int).unwrap_or(0);
            let blend2 = set2.as_ref().and_then(EngineValue::as_int).unwrap_or(0);
            self.cgact_transition(
                &source,
                paths[1].clone(),
                paths[3].clone(),
                paths[2].clone(),
                blend,
                Some(blend2),
                x,
                y,
                true,
            );
            return;
        }

        if flag(&params, "SWAP") {
            self.cgact_swap(&source, &dest, true);
            return;
        }
        if flag(&params, "SWAP2") {
            self.cgact_swap(&source, &dest, false);
            return;
        }

        if flag(&params, "TEXT") {
            self.cgact_text(&source, set, set_str.map(|b| b.to_vec()), x, y, bno);
            return;
        }

        if let Some((name, action)) = first_image_action(&params) {
            self.cgact_image(
                name,
                action,
                &source,
                paths[1].clone(),
                set,
                set2,
                set_str.map(|b| b.to_vec()),
                sx,
                sy,
                x,
                y,
                x2,
                y2,
                uses_fixed_region,
            );
            return;
        }

        if !params.is_empty() {
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::IMAGEOP_UNSUPPORTED,
                    "CGACT without action arguments (attributes/coords only) is not evidenced",
                ),
            );
        }
    }

    fn copy_source_unresolvable(&self, c: &CopyOp) -> bool {
        if c.has_frozen_empty_source() {
            return false;
        }
        let Some(layer) = (match &c.source {
            CopySource::Layer(id) => self.nodes.get(id),
            _ => None,
        }) else {
            return false;
        };
        if layer.layer.is_group() {
            return false;
        }
        let texture = match &c.source_texture {
            Some(t) if layer.layer.texture != *t => t,
            _ => &layer.layer.texture,
        };
        match texture {
            TextureRef::Snapshot(id) => !self.snapshot_materializable(*id, 8),
            TextureRef::None => true,
            _ => false,
        }
    }

    fn snapshot_materializable(&self, id: CopyId, depth: u8) -> bool {
        if self.baked_copies.borrow().contains(&id) {
            return true;
        }
        if self.screen_snapshots.contains_key(&id) {
            return true;
        }
        let Some(copy) = self.copy_log.iter().rev().find(|c| c.id == id) else {
            return false;
        };
        if copy.status != OpStatus::Executable || depth == 0 {
            return false;
        }
        match &copy.source_texture {
            Some(TextureRef::Snapshot(pid)) => self.snapshot_materializable(*pid, depth - 1),
            Some(TextureRef::None) => copy.has_frozen_empty_source(),
            Some(_) => true,
            None => match &copy.source {
                CopySource::Layer(l) | CopySource::Group(l) => self.nodes.contains_key(l),
                CopySource::Screen(_) => true,
            },
        }
    }

    fn copy_target_is_clear(&self, dest: &LayerId) -> bool {
        let Some(node) = self.nodes.get(dest) else {
            return false;
        };
        if self.text_draws.get(dest).is_some_and(|texts| !texts.draws.is_empty())
            || (self.text_surface.layer.as_ref() == Some(dest) && !self.text_surface.glyphs.is_empty())
        {
            return false;
        }
        let Some(clear) = self
            .image_log
            .iter()
            .rev()
            .find(|op| op.target.as_ref().unwrap_or(&op.source) == dest)
        else {
            return false;
        };
        clear.status == OpStatus::Executable
            && clear.action == ImageAction::RectPaint3
            && clear
                .target_base
                .as_ref()
                .is_some_and(|base| base.texture == node.layer.texture)
            && !clear.region_from_fixed
            && clear.x.is_none()
            && clear.y.is_none()
            && clear.x2.is_none()
            && clear.y2.is_none()
            && clear.set.as_ref().and_then(EngineValue::as_int) == Some(0)
            && !self
                .copy_log
                .iter()
                .rev()
                .take_while(|copy| copy.seq > clear.seq)
                .any(|copy| &copy.dest == dest && copy.status == OpStatus::Executable)
    }

    fn snapshot_readers(&self) -> rustc_hash::FxHashMap<CopyId, u64> {
        let mut reads = rustc_hash::FxHashMap::<CopyId, u64>::default();

        for (id, seqs) in &self.snapshot_reads {
            if let Some(&(seq, _)) = seqs.last() {
                reads.insert(*id, seq);
            }
        }
        #[cfg(debug_assertions)]
        {
            let oracle = self.scan_snapshot_readers();
            debug_assert_eq!(
                reads, oracle,
                "the snapshot_reads index disagrees with a full scan (index maintenance missed a log path)"
            );
        }
        for node in self.nodes.values() {
            if let TextureRef::Snapshot(id) = node.layer.texture {
                reads.insert(id, u64::MAX);
            }
        }
        if !self.screen_snapshots.is_empty() {
            for (id, snapshot) in &self.screen_snapshots {
                if snapshot.frame == self.frame {
                    reads.insert(*id, u64::MAX);
                }
            }
        }
        reads
    }

    #[cfg(any(test, debug_assertions))]
    fn scan_snapshot_readers(&self) -> rustc_hash::FxHashMap<CopyId, u64> {
        let mut reads = rustc_hash::FxHashMap::<CopyId, u64>::default();
        {
            let mut note = |id: CopyId, seq: u64| {
                let slot = reads.entry(id).or_default();
                *slot = (*slot).max(seq);
            };
            for op in &self.image_log {
                if op.status != OpStatus::Executable {
                    continue;
                }
                if let Some(TextureRef::Snapshot(id)) = op.source_texture {
                    note(id, op.seq);
                }
            }
            for copy in &self.copy_log {
                if copy.status != OpStatus::Executable {
                    continue;
                }
                if let Some(TextureRef::Snapshot(id)) = copy.source_texture {
                    note(id, copy.seq);
                }
            }
        }
        reads
    }

    fn prune_rebound_image_ops(&mut self, dest: &LayerId, file_reset: bool) -> rustc_hash::FxHashSet<CopyId> {
        let mut released = rustc_hash::FxHashSet::default();

        if !file_reset && !self.image_target_counts.contains_key(dest) {
            return released;
        }
        if file_reset {
            let mut dropped: Vec<ImageOp> = Vec::new();
            self.image_log.retain(|op| {
                let target = op.target.as_ref().unwrap_or(&op.source);
                let snapshot = match op.source_texture {
                    Some(TextureRef::Snapshot(id)) => Some(id),
                    _ => None,
                };
                if &op.source != target && target == dest {
                    released.extend(snapshot);
                    dropped.push(op.clone());
                    return false;
                }

                &op.source != dest || target == dest || snapshot.is_some()
            });
            for op in &dropped {
                self.index_forget_image(op);
            }
        }

        let reads = self.snapshot_readers();
        let mut dropped: Vec<ImageOp> = Vec::new();
        self.image_log.retain(|op| {
            let target = op.target.as_ref().unwrap_or(&op.source);
            let base = op.target_base.as_ref().map(|base| &base.texture);
            if target != dest {
                let Some(TextureRef::Snapshot(id)) = base else {
                    return true;
                };
                if target != &op.source || reads.contains_key(id) {
                    return true;
                }
                let keep = self
                    .nodes
                    .get(target)
                    .is_some_and(|node| node.layer.texture == TextureRef::Snapshot(*id));
                if !keep {
                    dropped.push(op.clone());
                }
                return keep;
            }
            let keep = matches!(base, Some(TextureRef::Snapshot(id))
                if reads.get(id).is_some_and(|&read| op.seq < read));
            if !keep {
                dropped.push(op.clone());
            }
            keep
        });
        for op in &dropped {
            self.index_forget_image(op);
        }

        released.retain(|id| !reads.contains_key(id));
        released
    }

    #[allow(clippy::too_many_arguments)]
    fn cgact_copy(
        &mut self,
        kind: CopyKind,
        source: &LayerId,
        dest: &LayerId,
        x: Option<f64>,
        y: Option<f64>,
        x2: Option<f64>,
        y2: Option<f64>,
    ) {
        let source_missing = !self.nodes.contains_key(source);
        let source_is_group = self.nodes.get(source).is_some_and(|n| n.layer.is_group());
        let blank_if_source_missing = kind == CopyKind::Copy2
            && !source_is_group
            && source != dest
            && x.is_none()
            && y.is_none()
            && x2.is_none()
            && y2.is_none()
            && self.copy_target_is_clear(dest);
        if source_missing {
            if !blank_if_source_missing {
                self.push_diag(
                    "CGACT",
                    error::recoverable(
                        error::code::LAYER_MISSING,
                        format!("copy source `{}` does not exist", source.display()),
                    ),
                );
                return;
            }

            self.push_diag(
                "CGACT",
                error::verbose(
                    error::code::LAYER_MISSING,
                    format!(
                        "copy source `{}` does not exist: keeping the cleared target's transparent result",
                        source.display()
                    ),
                ),
            );
        }

        let source_is_screen = source_is_group && self.is_main_group(source);
        if !self.nodes.contains_key(dest) {
            self.create_image(dest, TextureRef::None, None);
        }
        if self.nodes.get(dest).is_some_and(|n| n.layer.is_group()) {
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::COPY_UNSUPPORTED,
                    "copy target is a layer group: copy-to-composite-texture semantics are not evidenced",
                ),
            );
            return;
        }

        if matches!(kind, CopyKind::Copy | CopyKind::Copy2) {
            self.reclaim_glyph_chain(dest);

            match self.glyph_cell_candidate(source, dest, x, y, x2, y2) {
                Some(chain) => {
                    self.glyph_chains.insert(dest.clone(), chain);
                }
                None if self.glyph_chains.contains_key(dest) => {
                    self.glyph_chains.remove(dest);
                }
                None => {}
            }
        }
        let copy_id = CopyId(self.next_copy());
        if matches!(kind, CopyKind::Copy | CopyKind::Copy2) {
            if let Some(chain) = self.glyph_chains.get_mut(dest) {
                chain.copy_id = Some(copy_id);
            }
        }

        let texture_copy = matches!(kind, CopyKind::TexCopy | CopyKind::TexSsCopy);

        let screen_snapshot = if !texture_copy && source_is_group && self.is_main_group(source) {
            self.capture_screen_snapshot()
        } else {
            None
        };
        let seq = self.next_texture_seq();

        let (ci_x, ci_y, ci_x2, ci_y2) = (
            x.map(|v| v.round() as i64),
            y.map(|v| v.round() as i64),
            x2.map(|v| v.round() as i64),
            y2.map(|v| v.round() as i64),
        );
        let region = if ci_x.is_some() || ci_y.is_some() || ci_x2.is_some() || ci_y2.is_some() {
            CopyRegion::Partial {
                x: ci_x,
                y: ci_y,
                x2: ci_x2,
                y2: ci_y2,
            }
        } else {
            CopyRegion::Full
        };

        let source_texture = if source_is_group {
            None
        } else if source_missing {
            Some(TextureRef::None)
        } else {
            self.nodes
                .get(source)
                .map(|n| n.layer.texture.clone())
                .filter(|t| !matches!(t, TextureRef::None))
        };

        let texts = if source_is_group {
            Vec::new()
        } else {
            self.text_draws
                .get(source)
                .map(|t| t.draws.iter().cloned().collect())
                .unwrap_or_default()
        };
        if !texture_copy {
            self.prune_rebound_image_ops(dest, false);
        }

        let status = match kind {
            CopyKind::Copy | CopyKind::Copy2 => OpStatus::Executable,
            CopyKind::TexCopy => OpStatus::Unimplemented("gfx.copy.texcopy.unsupported"),
            CopyKind::TexSsCopy => OpStatus::Unimplemented("gfx.copy.texsscopy.unsupported"),
        };

        let dest_texture_before = self.nodes.get(dest).map(|n| n.layer.texture.clone());

        let blank_size = if source_missing && blank_if_source_missing {
            self.nodes.get(dest).and_then(|node| {
                let width = u32::try_from(self.query_layer_size(&node.layer, true).ok()?).ok()?;
                let height = u32::try_from(self.query_layer_size(&node.layer, false).ok()?).ok()?;
                (width > 0 && height > 0).then_some(SizeU32 { width, height })
            })
        } else {
            None
        };
        self.push_copy_log(CopyOp {
            seq,
            id: copy_id,
            kind,
            source: if source_is_screen {
                CopySource::Screen(source.clone())
            } else if source_is_group {
                CopySource::Group(source.clone())
            } else {
                CopySource::Layer(source.clone())
            },
            source_texture,
            dest_texture_before,
            blank_if_source_missing,
            texts,
            dest: dest.clone(),
            region,
            timing: CopyTiming::CommandCurrent,
            status,
        });
        if texture_copy {
            self.push_diag(
                "CGACT",
                error::recoverable(
                    error::code::COPY_UNSUPPORTED,
                    match kind {
                        CopyKind::TexCopy => {
                            "TEXCOPY = official PASTESPRITE (FUN_0043ccd8→FUN_0040af1c,\
                             multi-part/tile paste); pixels not evidenced ⇒ the target layer keeps its texture and keeps drawing"
                        }
                        _ => {
                            "TEXSSCOPY = official GETSS (FUN_0043cd6c, capturing the current surface);\
                             pixels not evidenced ⇒ the target layer keeps its texture and keeps drawing"
                        }
                    },
                ),
            );
            return;
        }
        if let Some(snapshot) = screen_snapshot {
            self.last_screen_capture = Some((snapshot.contract_key, std::sync::Arc::clone(&snapshot)));
            self.screen_snapshots.insert(copy_id, snapshot);
            self.snapshot_layers_rev = self.snapshot_layers_rev.wrapping_add(1);
        }
        if kind == CopyKind::Copy {
            let attrs = Arc::clone(&self.nodes[source].layer);
            let mut order_changed = false;
            if let Some(node) = self.nodes.get_mut(dest) {
                let prev = (node.layer.alpha, node.layer.z);
                copy_attributes(&attrs, Arc::make_mut(&mut node.layer));
                order_changed = (node.layer.alpha, node.layer.z) != prev;
            }
            if order_changed {
                self.invalidate_order(dest);
            }
        }

        if status == OpStatus::Executable && dest != source {
            self.clear_layer_texts(dest);
        }

        let mut snap_size = None;
        let mut snap_file = None;
        let mut snap_source = None;
        if source_is_group {
            snap_size = self
                .nodes
                .get(source)
                .and_then(|n| n.layer.group_size())
                .or_else(|| Some(viewport_to_size(self.config.viewport)));
        } else if let Some(src_node) = self.nodes.get(source) {
            snap_size = match &src_node.layer.texture {
                TextureRef::Asset(key) => {
                    snap_file = Some(key.clone());
                    self.asset_sizes.get(key).copied()
                }
                TextureRef::Snapshot(id) => {
                    snap_source = Some(*id);
                    self.snapshot_display_size(*id)
                }
                TextureRef::Offscreen(id) => self.nodes.get(id).and_then(|n| n.layer.group_size()),
                TextureRef::Movie { asset, .. } => self.movie_metas.get(asset).map(|m| SizeU32 {
                    width: m.width,
                    height: m.height,
                }),
                TextureRef::None | TextureRef::SolidBlack1x1 => src_node.layer.image_size().or_else(|| {
                    matches!(src_node.layer.texture, TextureRef::SolidBlack1x1)
                        .then_some(SizeU32 { width: 1, height: 1 })
                }),
            };
        }

        if source_missing && blank_if_source_missing {
            snap_size = blank_size;
        }

        let mut snap_origin = None;
        if let Some(size) = snap_size {
            match snapshot_region_display(size, region) {
                Some((display, origin)) => {
                    snap_size = Some(display);
                    snap_origin = origin;
                }

                None => snap_size = None,
            }
        }
        if let Some(size) = snap_size {
            self.snapshot_sizes.insert(copy_id, size);
        }
        if let Some(origin) = snap_origin {
            self.snapshot_origins.insert(copy_id, origin);
        }

        self.snapshot_regions.insert(copy_id, region);
        if let Some(source) = snap_source {
            self.snapshot_sources.insert(copy_id, source);
        }
        if let Some(file) = snap_file {
            self.snapshot_files.insert(copy_id, file);
        }
        if let Some(node) = self.nodes.get_mut(dest) {
            let layer = Arc::make_mut(&mut node.layer);
            layer.texture = TextureRef::Snapshot(copy_id);

            layer.kind = LayerKind::Image { size: None };
            layer.display_rect = Some(copy_id);
            layer.fill = None;
            layer.set_texture_status(match status {
                OpStatus::Executable => LayerStatus::Executable,
                OpStatus::Unimplemented(why) => LayerStatus::Unimplemented(why),
            });
        }
        if !texture_copy {
            self.prune_copy_log(|c| c.dest == *dest && c.id != copy_id);
        }
        if status != OpStatus::Executable {
            let why = match status {
                OpStatus::Unimplemented(why) => why,
                OpStatus::Executable => unreachable!(),
            };
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::COPY_UNSUPPORTED,
                    format!("{} not executed: {why}", kind.name()),
                ),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cgact_transition(
        &mut self,
        from: &LayerId,
        to: Option<LayerId>,
        dst: Option<LayerId>,

        mask: Option<LayerId>,
        blend: i64,

        blend2: Option<i64>,
        x: Option<f64>,
        y: Option<f64>,

        is_t2: bool,
    ) {
        let action = if is_t2 {
            ImageAction::Other("transition2")
        } else {
            ImageAction::Other("transition")
        };
        let label = if is_t2 { "TRANSITION2" } else { "TRANSITION" };
        let dst_slot = if is_t2 { "ID4" } else { "ID3" };
        let Some(to) = to else {
            self.push_diag(
                "CGACT",
                error::recoverable(
                    error::code::ARG_MISSING,
                    format!("{label} missing ID2 (the second source)"),
                ),
            );
            return;
        };
        let Some(dst) = dst else {
            self.push_diag(
                "CGACT",
                error::recoverable(
                    error::code::ARG_MISSING,
                    format!("{label} missing {dst_slot} (the output layer)"),
                ),
            );
            return;
        };
        if is_t2 && mask.is_none() {
            self.push_diag(
                "CGACT",
                error::recoverable(
                    error::code::ARG_MISSING,
                    "TRANSITION2 missing ID3 (the mask); no downgrade to TRANSITION",
                ),
            );
            return;
        }

        let sources = {
            let mut sources = vec![from, &to];
            if let Some(mask) = &mask {
                sources.push(mask);
            }
            sources
        };
        for id in &sources {
            if !self.nodes.contains_key(*id) {
                self.push_diag(
                    "CGACT",
                    error::recoverable(
                        error::code::LAYER_MISSING,
                        format!("{label} source `{}` does not exist", id.display()),
                    ),
                );
                return;
            }
        }
        if !self.nodes.contains_key(&dst) {
            self.create_image(&dst, TextureRef::None, None);
        }
        if self.nodes.get(&dst).is_some_and(|n| n.layer.is_group()) {
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::IMAGEOP_UNSUPPORTED,
                    format!("{label} output is a layer group: write-to-composite-texture semantics are not evidenced"),
                ),
            );
            return;
        }

        for id in &sources {
            let ok = self.nodes.get(*id).is_some_and(|n| {
                !n.layer.is_group()
                    && matches!(
                        n.layer.texture,
                        TextureRef::Asset(_)
                            | TextureRef::Snapshot(_)
                            | TextureRef::SolidBlack1x1
                            | TextureRef::Movie { .. }
                    )
                    && n.layer.texture_status == LayerStatus::Executable
                    && match &n.layer.texture {
                        TextureRef::Snapshot(sid) => self.snapshot_materializable(*sid, 8),
                        _ => true,
                    }
            });
            if !ok {
                let why = "gfx.imageop.copy_source.unsupported";
                if let Some(node) = self.nodes.get_mut(*id) {
                    Arc::make_mut(&mut node.layer).set_texture_status(LayerStatus::Unimplemented(why));
                }
                self.push_diag(
                    "CGACT",
                    error::unimplemented(
                        error::code::IMAGEOP_UNSUPPORTED,
                        format!("{label} source `{}` pixels cannot be resolved: {why}", id.display()),
                    ),
                );
                return;
            }
        }
        let seq = self.next_texture_seq();
        let target_base = self.image_target_base(&dst);
        self.push_image_log(ImageOp {
            seq,
            source: from.clone(),
            source2: Some(to.clone()),
            source3: mask.clone(),
            source_texture: None,
            target_base,
            target: Some(dst.clone()),
            action,
            set: Some(EngineValue::Int(blend.clamp(0, 256))),
            set2: blend2.map(|v| EngineValue::Int(v.clamp(0, 256))),
            set_str: None,
            sx: None,
            sy: None,
            x,
            y,
            x2: None,
            y2: None,
            region_from_fixed: false,
            alpha_aware: false,

            source_alpha: 256,
            target_alpha: 256,
            resize_base: None,
            status: OpStatus::Executable,
        });
    }

    fn cgact_swap(&mut self, source: &LayerId, dest: &LayerId, image_only: bool) {
        if !self.nodes.contains_key(source) || !self.nodes.contains_key(dest) {
            self.push_diag(
                "CGACT",
                error::recoverable(
                    error::code::LAYER_MISSING,
                    format!(
                        "SWAP source/target does not exist: `{}` / `{}`",
                        source.display(),
                        dest.display()
                    ),
                ),
            );
            return;
        }
        if self.nodes[source].layer.is_group() || self.nodes[dest].layer.is_group() {
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::COPY_UNSUPPORTED,
                    "layer-group SWAP is not evidenced (image layers only)",
                ),
            );
            return;
        }

        let src = Arc::clone(&self.nodes[source].layer);
        let dst = Arc::clone(&self.nodes[dest].layer);
        {
            let Some(s) = self.nodes.get_mut(source) else {
                self.push_diag(
                    "CGACT",
                    error::recoverable(
                        error::code::LAYER_MISSING,
                        format!("the SWAP source vanished during the swap: `{}`", source.display()),
                    ),
                );
                return;
            };
            let layer = Arc::make_mut(&mut s.layer);
            layer.texture = dst.texture.clone();
            layer.fill = dst.fill;
            layer.texture_status = dst.texture_status;
            layer.alpha_aware = dst.alpha_aware;
            layer.transform.x = dst.transform.x;
            layer.transform.y = dst.transform.y;
            layer.refresh_status();
        }
        {
            let Some(d) = self.nodes.get_mut(dest) else {
                self.push_diag(
                    "CGACT",
                    error::recoverable(
                        error::code::LAYER_MISSING,
                        format!("the SWAP target vanished during the swap: `{}`", dest.display()),
                    ),
                );
                return;
            };
            let layer = Arc::make_mut(&mut d.layer);
            layer.texture = src.texture.clone();
            layer.fill = src.fill;
            layer.texture_status = src.texture_status;
            layer.alpha_aware = src.alpha_aware;
            layer.transform.x = src.transform.x;
            layer.transform.y = src.transform.y;
            layer.refresh_status();
        }
        if !image_only {
            let swap_attrs = |a: &mut Layer, b: &Layer| {
                a.visible = b.visible;
                a.alpha = b.alpha;
                a.blend = b.blend;
                a.transition = b.transition.clone();
            };
            let Some(s) = self.nodes.get_mut(source) else {
                self.push_diag(
                    "CGACT",
                    error::recoverable(
                        error::code::LAYER_MISSING,
                        format!(
                            "the SWAP source vanished during the attribute swap: `{}`",
                            source.display()
                        ),
                    ),
                );
                return;
            };
            swap_attrs(Arc::make_mut(&mut s.layer), &dst);
            let Some(d) = self.nodes.get_mut(dest) else {
                self.push_diag(
                    "CGACT",
                    error::recoverable(
                        error::code::LAYER_MISSING,
                        format!(
                            "the SWAP target vanished during the attribute swap: `{}`",
                            dest.display()
                        ),
                    ),
                );
                return;
            };
            swap_attrs(Arc::make_mut(&mut d.layer), &src);

            self.invalidate_order(source);
            self.invalidate_order(dest);
        }

        let src_texts = self.text_draws.remove(source);
        let dst_texts = self.text_draws.remove(dest);
        let texts_changed = src_texts.is_some() || dst_texts.is_some();
        if let Some(mut t) = src_texts {
            for d in &mut t.draws {
                d.target = dest.clone();
            }
            self.text_revision_seq = self.text_revision_seq.wrapping_add(1);
            t.revision = self.text_revision_seq;
            self.text_draws.insert(dest.clone(), t);
        }
        if let Some(mut t) = dst_texts {
            for d in &mut t.draws {
                d.target = source.clone();
            }
            self.text_revision_seq = self.text_revision_seq.wrapping_add(1);
            t.revision = self.text_revision_seq;
            self.text_draws.insert(source.clone(), t);
        }
        if texts_changed {
            self.bump_text_draws();
        }
    }

    fn cgact_text(
        &mut self,
        target: &LayerId,
        set: Option<EngineValue>,
        set_str: Option<Vec<u8>>,
        x: Option<f64>,
        y: Option<f64>,
        bno: Option<i64>,
    ) {
        if !self.nodes.contains_key(target) {
            self.push_diag(
                "CGACT",
                error::recoverable(
                    error::code::LAYER_MISSING,
                    format!("CGACT[TEXT] target layer `{}` does not exist", target.display()),
                ),
            );
            return;
        }
        if self.nodes.get(target).is_some_and(|n| n.layer.is_group()) {
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::IMAGEOP_UNSUPPORTED,
                    "CGACT[TEXT] target is a layer group: write-to-composite-texture semantics are not evidenced",
                ),
            );
            return;
        }

        let bytes = match set_str {
            Some(b) if !b.is_empty() => b,
            other => {
                let detail = if other.is_some() {
                    "CGACT[TEXT] SETSTR is an empty string: official draws nothing (the normal path when es_Text advances to a NUL or missing name)"
                } else {
                    "CGACT[TEXT] without SETSTR: official treats it as the argument table's empty-string default (draws nothing)"
                };
                self.push_diag("CGACT", error::verbose(error::code::TEXT_EMPTY, detail));
                return;
            }
        };

        let set = set.as_ref().and_then(EngineValue::as_int).unwrap_or(0);

        let codec = self.payload_codec(&bytes);
        let draw = TextDraw {
            target: target.clone(),
            bytes,
            codec,

            x: x.map(|v| v.round() as i64).unwrap_or(0),
            y: y.map(|v| v.round() as i64).unwrap_or(0),

            style: self.style.clone(),
            set,
            bno,
            image: None,
        };
        self.push_text_draw(target, draw);
    }

    fn push_text_draw(&mut self, target: &LayerId, draw: TextDraw) {
        let (dropped, changed) = {
            let texts = self.text_draws.entry(target.clone()).or_default();
            let before = texts.dropped;
            let changed = texts.push(draw);
            (texts.dropped - before, changed)
        };
        if changed {
            self.text_revision_seq = self.text_revision_seq.wrapping_add(1);
            let seq = self.text_revision_seq;
            if let Some(texts) = self.text_draws.get_mut(target) {
                texts.revision = seq;
            }
            self.bump_text_draws();
        }
        if dropped > 0 {
            self.push_diag(
                "CGACT",
                error::recoverable(
                    error::code::TEXT_UNSUPPORTED,
                    format!(
                        "text draws for one layer hit the {MAX_TEXT_DRAWS_PER_LAYER} cap; dropped the oldest {dropped}",
                    ),
                ),
            );
        }
    }

    fn reclaim_glyph_chain(&mut self, dest: &LayerId) {
        let Some(chain) = self.glyph_chains.get(dest) else {
            return;
        };
        if !chain.merged {
            return;
        }
        let Some(copy_id) = chain.copy_id else {
            return;
        };
        let meido_seq = chain.meido_seq;
        let snap = TextureRef::Snapshot(copy_id);

        if let Some(seqs) = self.snapshot_reads.get(&copy_id) {
            if seqs.iter().any(|(seq, _)| Some(*seq) != meido_seq) {
                return;
            }
        }
        for (id, node) in &self.nodes {
            if id != dest && node.layer.texture == snap {
                return;
            }
        }
        for snapshot in self.screen_snapshots.values() {
            if snapshot.snapshot_textures.contains(&copy_id) {
                return;
            }
        }

        if let Ok(pos) = self.copy_log.binary_search_by_key(&copy_id, |c| c.id) {
            let removed = self.copy_log.remove(pos);
            self.index_forget_copy(&removed);
        }
        if let Some(seq) = meido_seq {
            if let Ok(pos) = self.image_log.binary_search_by_key(&seq, |op| op.seq) {
                let removed = self.image_log.remove(pos);
                self.index_forget_image(&removed);
            }
        }

        self.baked_copies.borrow_mut().remove(&copy_id);
        self.snapshot_sizes.remove(&copy_id);
        self.snapshot_origins.remove(&copy_id);
        self.snapshot_regions.remove(&copy_id);
        self.snapshot_files.remove(&copy_id);
        self.snapshot_sources.remove(&copy_id);
    }

    fn glyph_cell_candidate(
        &self,
        source: &LayerId,
        dest: &LayerId,
        x: Option<f64>,
        y: Option<f64>,
        x2: Option<f64>,
        y2: Option<f64>,
    ) -> Option<GlyphChain> {
        if source == dest {
            return None;
        }

        if self.text_draws.get(source).is_some_and(|texts| !texts.draws.is_empty()) {
            return None;
        }
        let region = match (x, y, x2, y2) {
            (None, None, None, None) => None,
            (Some(x), Some(y), Some(x2), Some(y2)) => {
                let (cx, cy) = (x.round() as i64, y.round() as i64);
                let (cw, ch) = (x2.round() as i64 - cx + 1, y2.round() as i64 - cy + 1);
                if cx < 0 || cy < 0 || !(1..=512).contains(&cw) || !(1..=512).contains(&ch) {
                    return None;
                }
                Some((cx as u32, cy as u32, cw as u32, ch as u32))
            }
            _ => return None,
        };

        let (asset, snapshot_cell, snapshot_size) = match self.nodes.get(source).map(|n| &n.layer.texture) {
            Some(TextureRef::Asset(key)) => (key.clone(), None, None),
            Some(TextureRef::Snapshot(parent)) if region.is_none() => {
                let key = self.snapshot_files.get(parent)?.clone();
                let size = self.snapshot_display_size(*parent)?;
                let (ox, oy) = self.snapshot_origins.get(parent).copied().unwrap_or((0, 0));
                if ox < 0 || oy < 0 || size.width == 0 || size.height == 0 {
                    return None;
                }
                (key, Some((ox as u32, oy as u32, size.width, size.height)), Some(size))
            }
            _ => return None,
        };
        let dest_node = self.nodes.get(dest)?;
        if dest_node.layer.is_group() {
            return None;
        }

        let known = self.glyph_chains.contains_key(dest);
        let empty = known || matches!(dest_node.layer.texture, TextureRef::SolidBlack1x1 | TextureRef::None);
        if !empty {
            return None;
        }

        if let Some(cell) = region {
            return Some(GlyphChain {
                asset,
                cell: Some(cell),
                width: cell.2,
                height: cell.3,
                tint: None,
                copy_id: None,
                meido_seq: None,
                merged: false,
            });
        }

        if dest_node.layer.visible {
            return None;
        }
        if let (Some(cell), Some(size)) = (snapshot_cell, snapshot_size) {
            return Some(GlyphChain {
                asset,
                cell: Some(cell),
                width: size.width,
                height: size.height,
                tint: None,
                copy_id: None,
                meido_seq: None,
                merged: false,
            });
        }
        let size = self.asset_sizes.get(&asset).copied()?;
        if size.width == 0 || size.height == 0 || size.width > 512 || size.height > 512 {
            return None;
        }
        Some(GlyphChain {
            asset,
            cell: None,
            width: size.width,
            height: size.height,
            tint: None,
            copy_id: None,
            meido_seq: None,
            merged: false,
        })
    }

    fn derive_chain_from_layer_asset(&self, source: &LayerId) -> Option<GlyphChain> {
        let node = self.nodes.get(source)?;
        if node.layer.is_group() || node.layer.visible {
            return None;
        }
        let TextureRef::Asset(key) = &node.layer.texture else {
            return None;
        };
        let tail = self.layer_tail.get(source);
        if tail.is_some_and(|tail| tail.last_non_meido_seq > 0) {
            return None;
        }
        let (meido_seq, tint) = match tail.and_then(|tail| tail.last_meido) {
            Some((seq, tint)) => (Some(seq), tint),

            None => return None,
        };
        Some(GlyphChain {
            asset: key.clone(),
            cell: None,

            width: 0,
            height: 0,
            tint,
            copy_id: None,
            meido_seq,
            merged: false,
        })
    }

    fn lookup_copy(&self, id: CopyId) -> Option<&CopyOp> {
        let index = self.copy_log.binary_search_by_key(&id, |c| c.id).ok()?;
        self.copy_log.get(index)
    }

    fn derive_chain_from_copy(&self, dest: &LayerId) -> Result<GlyphChain, &'static str> {
        let node = self.nodes.get(dest).ok_or("dest missing")?;
        if node.layer.is_group() {
            return Err("dest is group");
        }
        if node.layer.visible {
            return Err("dest visible");
        }
        let TextureRef::Snapshot(copy_id) = node.layer.texture else {
            return Err("dest texture not snapshot");
        };
        let copy = self.lookup_copy(copy_id).ok_or("producer missing")?;
        if copy.status != OpStatus::Executable {
            return Err("copy not executable");
        }
        if &copy.dest != dest {
            return Err("copy dest mismatch");
        }
        if !matches!(copy.kind, CopyKind::Copy | CopyKind::Copy2) {
            return Err("copy kind");
        }
        if !copy.texts.is_empty() {
            return Err("copy froze texts");
        }
        if !matches!(copy.source, CopySource::Layer(_)) {
            return Err("copy source not layer");
        }
        if self
            .layer_tail
            .get(dest)
            .is_some_and(|tail| tail.last_non_meido_seq > copy.seq)
        {
            return Err("later non-meido write");
        }

        let (asset, cell, width, height) = match (copy.source_texture.as_ref(), &copy.region) {
            (Some(TextureRef::Asset(key)), CopyRegion::Full) => {
                let size = self
                    .snapshot_sizes
                    .get(&copy_id)
                    .copied()
                    .or_else(|| self.asset_sizes.get(key).copied());
                match size {
                    Some(size) => (key.clone(), None, size.width, size.height),
                    None => (key.clone(), None, 0, 0),
                }
            }
            (Some(TextureRef::Asset(key)), CopyRegion::Partial { x, y, x2, y2 }) => {
                let (cx, cy) = (x.unwrap_or(0), y.unwrap_or(0));
                let (cx2, cy2) = (x2.unwrap_or(cx), y2.unwrap_or(cy));
                if cx < 0 || cy < 0 || cx2 < cx || cy2 < cy {
                    return Err("region invalid");
                }
                let (cw, ch) = ((cx2 - cx + 1) as u32, (cy2 - cy + 1) as u32);
                if cw == 0 || ch == 0 || cw > 4096 || ch > 4096 {
                    return Err("region out of range");
                }
                (key.clone(), Some((cx as u32, cy as u32, cw, ch)), cw, ch)
            }
            (Some(TextureRef::Snapshot(parent)), CopyRegion::Full) => {
                let key = self
                    .snapshot_files
                    .get(parent)
                    .ok_or("snapshot source not a single asset")?
                    .clone();
                let size = self.snapshot_display_size(*parent).ok_or("snapshot size unknown")?;
                let (ox, oy) = self.snapshot_origins.get(parent).copied().unwrap_or((0, 0));
                if ox < 0 || oy < 0 || size.width == 0 || size.height == 0 {
                    return Err("snapshot region invalid");
                }
                (
                    key,
                    Some((ox as u32, oy as u32, size.width, size.height)),
                    size.width,
                    size.height,
                )
            }
            (Some(TextureRef::Snapshot(_)), _) => return Err("snapshot source with region"),
            _ => return Err("source texture not asset"),
        };

        if cell.is_some() && (width == 0 || height == 0) {
            return Err("zero size");
        }
        let (meido_seq, tint) = match self.layer_tail.get(dest).and_then(|tail| tail.last_meido) {
            Some((seq, tint)) if seq > copy.seq => (Some(seq), tint),
            _ => (None, None),
        };
        Ok(GlyphChain {
            asset,
            cell,
            width,
            height,
            tint,
            copy_id: Some(copy_id),
            meido_seq,
            merged: false,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_glyph_chain(
        &mut self,
        action: &ImageAction,
        source: &LayerId,
        target: Option<&LayerId>,
        explicit_target: bool,
        set: Option<&EngineValue>,
        sx: Option<f64>,
        sy: Option<f64>,
        x: Option<f64>,
        y: Option<f64>,
    ) -> bool {
        if action.is_scale() {
            if let (false, Some((w, h))) = (explicit_target, sx.zip(sy)) {
                if let Some(chain) = self.glyph_chains.get_mut(source) {
                    if w > 0.0 && h > 0.0 && w <= 4096.0 && h <= 4096.0 {
                        chain.width = w.round() as u32;
                        chain.height = h.round() as u32;
                        return true;
                    }
                }
            }
            let Some(t) = target else { return false };

            let Some((w, h)) = sx.zip(sy) else {
                return false;
            };

            if !(w > 0.0 && h > 0.0 && w <= 4096.0 && h <= 4096.0) {
                return false;
            }
            let Some(src) = self.nodes.get(source) else {
                return false;
            };
            let TextureRef::Asset(asset) = &src.layer.texture else {
                return false;
            };
            let empty = self
                .nodes
                .get(t)
                .is_some_and(|n| matches!(n.layer.texture, TextureRef::SolidBlack1x1 | TextureRef::None));
            if !empty {
                return false;
            }
            self.glyph_chains.insert(
                t.clone(),
                GlyphChain {
                    asset: asset.clone(),
                    cell: None,
                    width: w.round() as u32,
                    height: h.round() as u32,
                    tint: None,
                    copy_id: None,
                    meido_seq: None,
                    merged: false,
                },
            );

            return false;
        }
        if action.is_meido() {
            let t = target.unwrap_or(source);
            if let Some(chain) = self.glyph_chains.get_mut(t) {
                chain.tint = set.and_then(EngineValue::as_int).map(|v| (v as u32) & 0x00FF_FFFF);
            }
            return false;
        }
        if matches!(action, ImageAction::Merge | ImageAction::Merge2) {
            let Some(t) = target else { return false };

            if t == source || !self.nodes.contains_key(t) {
                return false;
            }

            if !self.glyph_chains.contains_key(source) {
                if let Some(chain) = self.derive_chain_from_layer_asset(source) {
                    self.glyph_chains.insert(source.clone(), chain);
                } else if matches!(
                    self.nodes.get(source).map(|n| &n.layer.texture),
                    Some(TextureRef::Snapshot(_))
                ) {
                    match self.derive_chain_from_copy(source) {
                        Ok(chain) => {
                            self.glyph_chains.insert(source.clone(), chain);
                        }
                        Err(reason) => {
                            if self.chain_diag_budget > 0 {
                                self.chain_diag_budget -= 1;
                                self.push_diag(
                                    "CGACT",
                                    error::recoverable(
                                        error::code::PERF,
                                        format!("glyph chain derivation missed `{}`: {reason}", source.display()),
                                    ),
                                );
                            }
                        }
                    }
                }
            }
            let Some(chain) = self.glyph_chains.get(source).cloned() else {
                return false;
            };

            let src_alpha = self.nodes.get(source).map(|n| n.layer.alpha).unwrap_or(256);
            let dst_alpha = self.nodes.get(t).map(|n| n.layer.alpha).unwrap_or(256);
            if src_alpha < 256 || dst_alpha < 256 {
                return false;
            }
            let draw = TextDraw {
                target: t.clone(),
                bytes: Vec::new(),
                codec: self.current_text_codec(),
                x: x.map(|v| v.round() as i64).unwrap_or(0),
                y: y.map(|v| v.round() as i64).unwrap_or(0),
                style: self.style.clone(),
                set: 0,
                bno: None,
                image: Some(crate::text::TextImage {
                    asset: chain.asset,
                    cell: chain.cell,
                    width: chain.width,
                    height: chain.height,
                    tint: chain.tint,
                }),
            };
            if glyph_trace() {
                if let Some(image) = &draw.image {
                    self.push_diag(
                        "CGACT",
                        error::verbose(
                            error::code::TEXT_IMAGE_GLYPH,
                            format!(
                                "external glyph chain fallback: {} -> {} asset={} cell={:?} {}x{} tint={:?} at ({},{})",
                                source.display(),
                                t.display(),
                                String::from_utf8_lossy(&image.asset),
                                image.cell,
                                image.width,
                                image.height,
                                image.tint,
                                draw.x,
                                draw.y
                            ),
                        ),
                    );
                }
            }
            self.push_text_draw(t, draw);

            if let Some(chain) = self.glyph_chains.get_mut(source) {
                chain.merged = true;
            }
            return true;
        }

        if let Some(t) = target {
            self.glyph_chains.remove(t);
        } else {
            self.glyph_chains.remove(source);
        }
        false
    }

    fn image_target_base(&self, target: &LayerId) -> Option<ImageTargetBase> {
        self.nodes.get(target).map(|n| ImageTargetBase {
            texture: n.layer.texture.clone(),
            fill: n.layer.fill,
            size: n.layer.image_size(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn cgact_image(
        &mut self,
        name: &str,
        action: ImageAction,
        source: &LayerId,
        target: Option<LayerId>,
        set: Option<EngineValue>,
        set2: Option<EngineValue>,
        set_str: Option<Vec<u8>>,
        sx: Option<f64>,
        sy: Option<f64>,
        x: Option<f64>,
        y: Option<f64>,
        x2: Option<f64>,
        y2: Option<f64>,
        region_from_fixed: bool,
    ) {
        if !self.nodes.contains_key(source) {
            let explicit_size = match (sx, sy) {
                (Some(w), Some(h)) if w > 0.0 && h > 0.0 => Some(SizeU32 {
                    width: w.round().max(1.0) as u32,
                    height: h.round().max(1.0) as u32,
                }),
                _ => None,
            };
            let self_only = matches!(
                action,
                ImageAction::Reverse | ImageAction::Horizontal | ImageAction::Vertical
            );
            let size_from_params = action.is_scale() && explicit_size.is_some();
            if size_from_params || self_only {
                self.create_image(source, TextureRef::SolidBlack1x1, explicit_size);
            }
            if !self.nodes.contains_key(source) {
                self.push_diag(
                    "CGACT",
                    error::recoverable(
                        error::code::LAYER_MISSING,
                        format!("image-op source `{}` does not exist", source.display()),
                    ),
                );
                return;
            }
        }

        let explicit_target = target.is_some();
        let target = target.or_else(|| Some(source.clone()));
        if let Some(t) = &target {
            if !self.nodes.contains_key(t) {
                self.create_image(t, TextureRef::SolidBlack1x1, None);
            }
            if self.nodes.get(t).is_some_and(|n| n.layer.is_group()) {
                self.push_diag(
                    "CGACT",
                    error::unimplemented(
                        error::code::IMAGEOP_UNSUPPORTED,
                        "image-op target is a layer group: write-to-composite-texture semantics are not evidenced",
                    ),
                );
                return;
            }
        }

        if self.lower_glyph_chain(
            &action,
            source,
            target.as_ref(),
            explicit_target,
            set.as_ref(),
            sx,
            sy,
            x,
            y,
        ) {
            return;
        }

        let explicit_target = target.is_some();
        let target = target.or_else(|| Some(source.clone()));
        let target_base = target.as_ref().and_then(|target| self.image_target_base(target));
        let status = if matches!(
            action,
            ImageAction::RectPaint | ImageAction::RectPaint2 | ImageAction::RectPaint3
        ) {
            if explicit_target && target.as_ref() != Some(source) {
                OpStatus::Unimplemented("gfx.imageop.id2.unsupported")
            } else {
                match rect_paint_precheck(self.nodes.get(source), &set, &set2, &set_str, sx, sy, x, y, x2, y2) {
                    Ok(()) => OpStatus::Executable,
                    Err(reason) => OpStatus::Unimplemented(reason),
                }
            }
        } else if matches!(
            action,
            ImageAction::Reverse | ImageAction::Horizontal | ImageAction::Vertical
        ) {
            if explicit_target && target.as_ref() != Some(source) {
                OpStatus::Unimplemented("gfx.imageop.id2.unsupported")
            } else if x.is_some() || y.is_some() || x2.is_some() || y2.is_some() {
                OpStatus::Unimplemented("gfx.imageop.region.unsupported")
            } else {
                match self.nodes.get(source) {
                    Some(n)
                        if matches!(
                            n.layer.texture,
                            TextureRef::Asset(_) | TextureRef::SolidBlack1x1 | TextureRef::Movie { .. }
                        ) && n.layer.texture_status == LayerStatus::Executable =>
                    {
                        OpStatus::Executable
                    }
                    _ => OpStatus::Unimplemented("gfx.imageop.copy_source.unsupported"),
                }
            }
        } else if action.is_scale() {
            match (sx, sy) {
                (Some(w), Some(h)) if w > 0.0 && h > 0.0 => match self.nodes.get(source) {
                    Some(n)
                        if matches!(
                            n.layer.texture,
                            TextureRef::Asset(_)
                                | TextureRef::Snapshot(_)
                                | TextureRef::SolidBlack1x1
                                | TextureRef::Movie { .. }
                        ) && n.layer.texture_status == LayerStatus::Executable =>
                    {
                        OpStatus::Executable
                    }
                    _ => OpStatus::Unimplemented("gfx.imageop.copy_source.unsupported"),
                },
                _ => OpStatus::Unimplemented("gfx.imageop.size.missing"),
            }
        } else if action.is_layer_composite() {
            let upper = self.nodes.get(source);
            match (upper, target.as_ref().and_then(|t| self.nodes.get(t))) {
                (Some(upper), Some(lower))
                    if lower.layer.texture_status == LayerStatus::Executable
                        && upper.layer.texture_status == LayerStatus::Executable
                        && matches!(
                            lower.layer.texture,
                            TextureRef::Asset(_)
                                | TextureRef::Snapshot(_)
                                | TextureRef::SolidBlack1x1
                                | TextureRef::Movie { .. }
                        )
                        && matches!(
                            upper.layer.texture,
                            TextureRef::Asset(_)
                                | TextureRef::Snapshot(_)
                                | TextureRef::SolidBlack1x1
                                | TextureRef::Movie { .. }
                        ) =>
                {
                    OpStatus::Executable
                }
                _ => OpStatus::Unimplemented("gfx.imageop.copy_source.unsupported"),
            }
        } else if action.is_in_place_filter() {
            let trim_mask = if action.is_trim() {
                set.as_ref().and_then(EngineValue::as_int)
            } else {
                None
            };
            if explicit_target && target.as_ref() != Some(source) && !action.is_in_place_filter() {
                OpStatus::Unimplemented("gfx.imageop.id2.unsupported")
            } else if action.is_trim() && set.is_some() && trim_mask.is_none() {
                OpStatus::Unimplemented("gfx.imageop.set.type")
            } else if action.is_trim() && trim_mask.is_some_and(|v| !(0..=15).contains(&v)) {
                OpStatus::Unimplemented("gfx.imageop.set.range")
            } else if (x.is_some() || y.is_some() || x2.is_some() || y2.is_some()) && !action.is_resize() {
                OpStatus::Unimplemented("gfx.imageop.region.unsupported")
            } else {
                match self.nodes.get(source) {
                    Some(n)
                        if matches!(
                            n.layer.texture,
                            TextureRef::Asset(_)
                                | TextureRef::Snapshot(_)
                                | TextureRef::SolidBlack1x1
                                | TextureRef::Movie { .. }
                        ) && n.layer.texture_status == LayerStatus::Executable =>
                    {
                        OpStatus::Executable
                    }
                    _ => OpStatus::Unimplemented("gfx.imageop.copy_source.unsupported"),
                }
            }
        } else {
            OpStatus::Unimplemented("gfx.imageop.unsupported")
        };
        let executable = status == OpStatus::Executable;

        let color_only = action.is_color_filter();

        let keeps_text_on_composite = matches!(
            &action,
            ImageAction::Merge
                | ImageAction::Merge2
                | ImageAction::Other("xor")
                | ImageAction::Other("and")
                | ImageAction::Other("mask_alpha")
        );
        let seq = self.next_texture_seq();
        let image_action = action.clone();

        let source_texture = self
            .nodes
            .get(source)
            .map(|n| n.layer.texture.clone())
            .filter(|t| !matches!(t, TextureRef::None));

        let alpha_aware = self.nodes.get(source).is_some_and(|n| n.layer.alpha_aware);

        let source_layer_alpha = self.nodes.get(source).map(|n| n.layer.alpha).unwrap_or(256);

        let target_layer_alpha = target
            .as_ref()
            .or(Some(source))
            .and_then(|id| self.nodes.get(id))
            .map(|n| n.layer.alpha)
            .unwrap_or(256);

        let marks_alpha = (matches!(
            image_action,
            ImageAction::RectPaint | ImageAction::RectPaint2 | ImageAction::RectPaint3
        ) && set.as_ref().and_then(EngineValue::as_int).is_some_and(|v| v >= 2))
            || image_action.is_resize();

        if executable
            && target.as_ref() == Some(source)
            && x.is_none()
            && y.is_none()
            && x2.is_none()
            && y2.is_none()
            && !region_from_fixed
        {
            if let Some(node) = self.nodes.get_mut(source) {
                if matches!(node.layer.texture, TextureRef::SolidBlack1x1) {
                    if let Some(px) = rect_paint_fill(
                        &image_action,
                        set.as_ref().and_then(EngineValue::as_int),
                        node.layer.fill,
                    ) {
                        Arc::make_mut(&mut node.layer).fill = Some(px);
                    }
                }
            }
        }

        let resize_base = if executable && image_action.is_resize() {
            let id = target.as_ref().unwrap_or(&source);
            self.nodes.get(id).and_then(|n| {
                let w = self.query_layer_size(&n.layer, true).ok()?;
                let h = self.query_layer_size(&n.layer, false).ok()?;
                (w > 0 && h > 0).then_some((w as u32, h as u32))
            })
        } else {
            None
        };
        if executable && image_action.is_resize() {
            if let Some((base_w, base_h)) = resize_base {
                let new_w = i64::from(base_w) + x.unwrap_or(0.0).round() as i64 + x2.unwrap_or(0.0).round() as i64;
                let new_h = i64::from(base_h) + y.unwrap_or(0.0).round() as i64 + y2.unwrap_or(0.0).round() as i64;

                if new_w >= 1 && new_h >= 1 && new_w <= 0x2000 {
                    if let Some(node) = self.nodes.get_mut(target.as_ref().unwrap_or(&source)) {
                        let layer = Arc::make_mut(&mut node.layer);
                        layer.kind = LayerKind::Image {
                            size: Some(SizeU32 {
                                width: new_w as u32,
                                height: new_h as u32,
                            }),
                        };

                        layer.display_rect = None;
                    }
                }
            }
        }
        self.push_image_log(ImageOp {
            seq,
            source: source.clone(),
            source2: None,
            source3: None,
            source_texture,
            target_base,
            target: target.clone(),
            action,
            set,
            set2,
            set_str,
            sx,
            sy,
            x,
            y,
            x2,
            y2,
            region_from_fixed,
            alpha_aware,
            source_alpha: source_layer_alpha,
            target_alpha: target_layer_alpha,
            resize_base,
            status,
        });

        if image_action.is_meido() {
            let t = target.as_ref().unwrap_or(&source);
            if let Some(chain) = self.glyph_chains.get_mut(t) {
                chain.meido_seq = Some(seq);
            }
        }
        if marks_alpha {
            if let Some(node) = self.nodes.get_mut(source) {
                Arc::make_mut(&mut node.layer).alpha_aware = true;
            }
        }

        if executable && image_action.is_scale() {
            if let (Some(w), Some(h)) = (sx, sy) {
                if w > 0.0 && h > 0.0 {
                    if let Some(t) = target.as_ref() {
                        if let Some(node) = self.nodes.get_mut(t) {
                            let layer = Arc::make_mut(&mut node.layer);
                            layer.kind = LayerKind::Image {
                                size: Some(SizeU32 {
                                    width: w.round() as u32,
                                    height: h.round() as u32,
                                }),
                            };

                            layer.display_rect = None;
                        }
                    }
                }
            }
        }
        if !executable {
            let reason = match status {
                OpStatus::Unimplemented(reason) => reason,
                OpStatus::Executable => unreachable!(),
            };

            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::IMAGEOP_UNSUPPORTED,
                    format!(
                        "image op `{name}` not executed: {reason}; only the raw arguments are recorded,\
                         保留层现有基图/加工结果继续绘制"
                    ),
                ),
            );
        } else {
            if color_only {
                return;
            }

            if keeps_text_on_composite {
                return;
            }
            if let Some(t) = target {
                self.clear_layer_texts(&t);
            }
        }
    }

    fn apply_font(&mut self, args: &[ArgValue]) {
        let resolved = self.resolved_owned("FONT", args);
        for r in resolved {
            let Some(name) = r.name.as_deref() else {
                self.arg_slot_missing("FONT", r.slot);
                continue;
            };
            match name {
                "NAME" => match &r.value {
                    Value::Str(b) if b.is_empty() => {
                        self.style.name = None;
                        self.style.font_no = None;
                    }
                    Value::Str(b) => self.style.name = Some(b.clone()),
                    _ => self.arg_type("FONT", name, "string", &r.value),
                },
                "COLOR" => match int_arg(&r.value) {
                    Some(n) => self.style.color = clamp_color(n),
                    None => self.arg_type("FONT", name, "integer", &r.value),
                },
                "COLOR2" => match int_arg(&r.value) {
                    Some(n) if n < 0 => self.style.color2 = None,
                    Some(n) => self.style.color2 = Some(clamp_color(n)),
                    None => self.arg_type("FONT", name, "integer", &r.value),
                },
                "SX" => match int_arg(&r.value) {
                    Some(n) => self.style.size_x = n,
                    None => self.arg_type("FONT", name, "integer", &r.value),
                },
                "SY" => match int_arg(&r.value) {
                    Some(n) => self.style.size_y = n,
                    None => self.arg_type("FONT", name, "integer", &r.value),
                },

                "SIZE" => match int_arg(&r.value) {
                    Some(n) => {
                        self.style.size_x = n;
                        self.style.size_y = n;
                    }
                    None => self.arg_type("FONT", name, "integer", &r.value),
                },
                "BOLD" => self.style.bold = flag_value(&r.value),
                "ANTIALIASING" => self.style.antialias = flag_value(&r.value),
                "DRAWMODE" => match int_arg(&r.value) {
                    Some(n) => self.style.draw_mode = n,
                    None => self.arg_type("FONT", name, "integer", &r.value),
                },

                "GRADATION" => match int_arg(&r.value) {
                    Some(n) => self.style.gradation = n,
                    None => self.arg_type("FONT", name, "integer", &r.value),
                },
                "ROTATION" => match int_arg(&r.value) {
                    Some(n) => self.style.rotation = n,
                    None => self.arg_type("FONT", name, "integer", &r.value),
                },

                "NO" => match int_arg(&r.value) {
                    Some(n) => {
                        self.style.font_no = Some(n);
                    }
                    None => self.arg_type("FONT", name, "integer", &r.value),
                },

                "BNO" => {
                    if let Some(n) = int_arg(&r.value) {
                        self.select_style_slot(n);
                    }
                }
                _ => self.push_diag(
                    "FONT",
                    error::unimplemented(
                        error::code::PARAM_NONVISUAL,
                        format!("FONT argument `{name}` is unclassified"),
                    ),
                ),
            }
        }

        self.style.clamp();

        self.text_layout_cache.borrow_mut().take();
    }

    fn select_style_slot(&mut self, slot: i64) {
        let n = slot.clamp(0, (self.style_slots.len() - 1) as i64) as usize;
        if n == self.style_slot {
            return;
        }

        self.style_slots[self.style_slot] = self.style.clone();
        self.style = self.style_slots[n].clone();
        self.style_slot = n;
        self.text_layout_cache.borrow_mut().take();
    }

    fn clear_layer_texts(&mut self, id: &LayerId) {
        if self.text_surface.layer.as_ref() == Some(id) {
            self.text_surface.glyphs.clear();
            self.text_surface.rev = self.text_surface.rev.wrapping_add(1);
        }
        let Some((draws, images)) = self.text_draws.get(id).map(|texts| {
            (
                texts.draws.len(),
                texts.draws.iter().filter(|draw| draw.image.is_some()).count(),
            )
        }) else {
            return;
        };
        if draws == 0 {
            return;
        }
        if images > 0 {
            self.push_diag(
                "CGACT",
                error::verbose(
                    error::code::TEXT_IMAGE_GLYPH,
                    format!(
                        "clearing text layer {}: dropped {} image glyphs (of {} total)",
                        id.display(),
                        images,
                        draws
                    ),
                ),
            );
        }
        self.text_revision_seq = self.text_revision_seq.wrapping_add(1);
        let seq = self.text_revision_seq;
        if let Some(texts) = self.text_draws.get_mut(id) {
            texts.draws.clear();
            texts.seen.clear();
            texts.dropped = 0;
            texts.revision = seq;
        }
        self.bump_text_draws();
    }

    fn w0() -> LayerId {
        LayerId::new(b":/W0".to_vec())
    }

    fn is_main_group(&self, id: &LayerId) -> bool {
        self.windows
            .get(&0)
            .and_then(|w| w.layer_set.as_ref())
            .unwrap_or(&self.config.main_layer_set)
            == id
    }

    fn resolved_owned(&self, command: &str, args: &[ArgValue]) -> Vec<OwnedArg> {
        let names = self.params.names_for(command).unwrap_or(&[]);

        let mut out = Vec::with_capacity(args.len());
        for a in args {
            out.push(OwnedArg {
                name: names.get(usize::from(a.slot)).cloned().flatten(),
                slot: a.slot,
                value: a.value.clone(),
            });
        }
        out
    }

    pub fn take_preloads(&mut self) -> Vec<Vec<u8>> {
        std::mem::take(&mut self.preload_pending).into_iter().collect()
    }

    fn next_seq(&mut self) -> u64 {
        let s = self.seq;
        self.seq += 1;
        s
    }

    fn next_copy(&mut self) -> u64 {
        let c = self.copy_seq;
        self.copy_seq += 1;
        c
    }

    fn next_texture_seq(&mut self) -> u64 {
        let s = self.texture_seq;
        self.texture_seq += 1;
        s
    }

    fn ensure_w0(&mut self) {
        let w0 = Self::w0();
        if self.nodes.contains_key(&w0) {
            return;
        }
        let layer = Layer {
            id: w0.clone(),
            seq: self.next_seq(),
            z: 0,
            alpha: 256,
            blend: BlendMode::Normal,
            visible: true,
            kind: LayerKind::Group {
                size: Some(viewport_to_size(self.config.viewport)),
            },
            texture: TextureRef::None,
            display_rect: None,
            fill: None,
            parts: Vec::new(),
            transform: Default::default(),
            mask: None,
            transition: None,
            clip: None,
            tex: 0,
            alpha_aware: false,
            movie: None,
            status: LayerStatus::Executable,
            texture_status: LayerStatus::Executable,
            param_status: LayerStatus::Executable,
            extra: BTreeMap::new(),
        };
        self.nodes.insert(
            w0,
            Node {
                layer: Arc::new(layer),
                motion_revision: 0,
                parent: None,
                children: rustc_hash::FxHashSet::default(),
                order: std::cell::RefCell::new(None),
            },
        );
    }

    fn create_group(&mut self, path: &LayerId) {
        if self.nodes.contains_key(path) {
            return;
        }
        self.missing_cg_reported.remove(path);
        self.baked_images.borrow_mut().remove(path);
        self.ensure_parents(path);
        let layer = Layer {
            id: path.clone(),
            seq: self.next_seq(),
            z: 0,
            alpha: 256,
            blend: BlendMode::Normal,
            visible: true,
            kind: LayerKind::Group { size: None },
            texture: TextureRef::None,
            display_rect: None,
            fill: None,
            parts: Vec::new(),
            transform: Default::default(),
            mask: None,
            transition: None,
            clip: None,
            tex: 0,
            alpha_aware: false,
            movie: None,
            status: LayerStatus::Executable,
            texture_status: LayerStatus::Executable,
            param_status: LayerStatus::Executable,
            extra: BTreeMap::new(),
        };
        self.insert_node(path, layer);
    }

    fn create_image(&mut self, path: &LayerId, texture: TextureRef, size: Option<SizeU32>) {
        if self.nodes.contains_key(path) {
            return;
        }
        self.missing_cg_reported.remove(path);

        self.glyph_chains.remove(path);
        self.layer_tail.remove(path);

        self.baked_images.borrow_mut().remove(path);

        let frame_start = self.frame_start_seq;
        let previous_len = self.image_log.len();
        self.image_log.retain(|i| {
            let touches = i.target.as_ref().is_none_or(|t| t != path) && i.source != *path;
            touches || i.seq >= frame_start
        });
        if self.image_log.len() != previous_len {
            self.rebuild_log_indices();
        }
        self.ensure_parents(path);
        let layer = Layer {
            id: path.clone(),
            seq: self.next_seq(),
            z: 0,
            alpha: 256,
            blend: BlendMode::Normal,
            visible: true,
            kind: LayerKind::Image { size },
            texture,
            display_rect: None,
            fill: None,
            parts: Vec::new(),
            transform: Default::default(),
            mask: None,
            transition: None,
            clip: None,
            tex: 0,
            alpha_aware: false,
            movie: None,
            status: LayerStatus::Executable,
            texture_status: LayerStatus::Executable,
            param_status: LayerStatus::Executable,
            extra: BTreeMap::new(),
        };
        self.insert_node(path, layer);
    }

    fn ensure_parents(&mut self, path: &LayerId) {
        let mut missing = Vec::new();
        let mut cur = path::parent(path);
        while let Some(p) = cur {
            if path::is_root(&p) || self.nodes.contains_key(&p) {
                break;
            }
            missing.push(p.clone());
            cur = path::parent(&p);
        }
        for p in missing.into_iter().rev() {
            self.create_group(&p);
        }
    }

    fn insert_node(&mut self, path: &LayerId, layer: Layer) {
        self.pending_removed.remove(path);
        let parent = path::parent(path).filter(|p| !path::is_root(p));
        self.nodes.insert(
            path.clone(),
            Node {
                layer: Arc::new(layer),
                motion_revision: 0,
                parent: parent.clone(),
                children: rustc_hash::FxHashSet::default(),
                order: std::cell::RefCell::new(None),
            },
        );
        if let Some(parent) = parent {
            if let Some(p) = self.nodes.get_mut(&parent) {
                p.children.insert(path.clone());

                *p.order.borrow_mut() = None;
            }

            self.invalidate_order(&parent);
        }
    }

    fn remove_subtree(&mut self, path: &LayerId) -> BTreeSet<LayerId> {
        let mut removed = BTreeSet::new();
        let mut stack = vec![path.clone()];
        while let Some(p) = stack.pop() {
            if let Some(node) = self.nodes.remove(&p) {
                removed.insert(p.clone());

                stack.extend(node.children);
            }
        }
        if let Some(parent) = path::parent(path).filter(|p| !path::is_root(p)) {
            if let Some(p) = self.nodes.get_mut(&parent) {
                p.children.remove(path);
                *p.order.borrow_mut() = None;
            }

            self.invalidate_order(&parent);
        }

        removed
    }

    fn flush_pending_removals(&mut self) {
        if self.pending_removed.is_empty() {
            return;
        }
        let removed = std::mem::take(&mut self.pending_removed);
        self.drop_ops_for(&removed);
        self.glyph_chains.retain(|id, _| !removed.contains(id));

        self.layer_tail.retain(|id, _| !removed.contains(id));
    }

    fn drop_ops_for(&mut self, removed: &rustc_hash::FxHashSet<LayerId>) {
        if removed.iter().any(|id| self.copy_dest_counts.contains_key(id)) {
            self.prune_copy_log(|c| removed.contains(&c.dest));
        }
        if removed.is_empty() {
            return;
        }

        let no_image_ops = !removed.iter().any(|id| self.image_target_counts.contains_key(id));
        let mut needed: rustc_hash::FxHashSet<LayerId> = rustc_hash::FxHashSet::default();

        if !no_image_ops {
            for copy in &self.copy_log {
                if let CopySource::Layer(id) = &copy.source {
                    if removed.contains(id) {
                        needed.insert(id.clone());
                    }
                }
            }
        }
        let mut keep = vec![true; self.image_log.len()];
        if !no_image_ops {
            let snapshot_layers: Option<std::rc::Rc<std::collections::HashSet<LayerId>>> =
                if self.screen_snapshots.is_empty() {
                    None
                } else {
                    let rev = self.snapshot_layers_rev;
                    let mut cache = self.snapshot_layers_cache.borrow_mut();
                    if cache.as_ref().is_none_or(|(cached_rev, _)| *cached_rev != rev) {
                        let set: std::collections::HashSet<LayerId> = self
                            .screen_snapshots
                            .values()
                            .flat_map(|snap| snap.layer_ids.iter().cloned())
                            .collect();
                        *cache = Some((rev, std::rc::Rc::new(set)));
                    }
                    cache.as_ref().map(|(_, set)| std::rc::Rc::clone(set))
                };
            for i in (0..self.image_log.len()).rev() {
                let op = &self.image_log[i];

                let target = op.target.as_ref().unwrap_or(&op.source);
                if removed.contains(target) && !needed.contains(target) {
                    let in_snapshot = snapshot_layers.as_ref().is_some_and(|set| set.contains(target));
                    if in_snapshot {
                        needed.insert(target.clone());
                    } else {
                        keep[i] = false;
                        continue;
                    }
                }
                if removed.contains(&op.source) {
                    needed.insert(op.source.clone());
                }
            }
        }
        if keep.iter().any(|keep| !*keep) {
            let mut dropped: Vec<ImageOp> = Vec::new();
            let mut index = 0usize;
            self.image_log.retain(|op| {
                let result = keep.get(index).copied().unwrap_or(true);
                index += 1;
                if !result {
                    dropped.push(op.clone());
                }
                result
            });
            for op in &dropped {
                self.index_forget_image(op);
            }
        }

        if removed.iter().any(|id| self.copy_dest_counts.contains_key(id)) {
            self.prune_copy_log(|c| removed.contains(&c.dest));
        }
    }

    fn prune_copy_log(&mut self, remove: impl Fn(&CopyOp) -> bool) {
        let count = self.copy_log.len();

        if !self.copy_log.iter().any(&remove) {
            return;
        }

        let mut keep: Vec<bool> = (0..count)
            .map(|i| {
                let copy = &self.copy_log[i];

                let dest_holds = self
                    .nodes
                    .get(&copy.dest)
                    .is_some_and(|n| matches!(n.layer.texture, TextureRef::Snapshot(id) if id == copy.id));
                !remove(copy)
                    || dest_holds
                    || self
                        .screen_snapshots
                        .get(&copy.id)
                        .is_some_and(|snapshot| snapshot.frame == self.frame)
            })
            .collect();

        // Seed the roots once, then visit each retained copy at most once. A
        // screen snapshot contributes edges only while its owning copy is live.
        let indices: FxHashMap<_, _> = self.copy_log.iter().enumerate().map(|(i, op)| (op.id, i)).collect();
        let mut work: Vec<usize> = keep
            .iter()
            .enumerate()
            .filter_map(|(i, &root)| root.then_some(i))
            .collect();
        let mut follow = |id: &CopyId, work: &mut Vec<usize>| {
            if let Some(&i) = indices.get(id) {
                if !keep[i] {
                    keep[i] = true;
                    work.push(i);
                }
            }
        };
        for image in &self.image_log {
            if let Some(TextureRef::Snapshot(id)) = &image.source_texture {
                follow(id, &mut work);
            }
        }
        while let Some(i) = work.pop() {
            let op = &self.copy_log[i];
            if let Some(TextureRef::Snapshot(id)) = &op.source_texture {
                follow(id, &mut work);
            }
            if let Some(snapshot) = self.screen_snapshots.get(&op.id) {
                for id in &snapshot.snapshot_textures {
                    follow(id, &mut work);
                }
            }
        }
        let mut index = 0usize;
        self.copy_log.retain(|_| {
            let result = match keep.get(index) {
                Some(keep_it) => *keep_it,
                None => true,
            };
            index += 1;
            result
        });

        self.rebuild_log_indices();

        let live: rustc_hash::FxHashSet<CopyId> = self.copy_log.iter().map(|c| c.id).collect();
        self.baked_copies.borrow_mut().retain(|id| live.contains(id));
        self.screen_snapshots
            .retain(|id, snapshot| live.contains(id) || snapshot.frame == self.frame);
        self.snapshot_layers_rev = self.snapshot_layers_rev.wrapping_add(1);

        self.snapshot_sizes.retain(|id, _| live.contains(id));
        self.snapshot_origins.retain(|id, _| live.contains(id));
        self.snapshot_files.retain(|id, _| live.contains(id));
        self.snapshot_sources.retain(|id, _| live.contains(id));
        self.snapshot_regions.retain(|id, _| live.contains(id));
    }

    fn child_order(&self, node: &Node) -> std::rc::Rc<[LayerId]> {
        if let Some(hit) = node.order.borrow().as_ref() {
            return std::rc::Rc::clone(hit);
        }
        let sorted = self.build_order(&node.children);
        *node.order.borrow_mut() = Some(std::rc::Rc::clone(&sorted));
        sorted
    }

    fn sorted_children(&self, parent: Option<&LayerId>, cache: &mut ProbeCache) -> std::rc::Rc<[LayerId]> {
        let key = parent.cloned();
        if let Some(hit) = cache.sorted.get(&key) {
            return std::rc::Rc::clone(hit);
        }

        if let Some(parent) = parent {
            let Some(node) = self.nodes.get(parent) else {
                let empty: std::rc::Rc<[LayerId]> = std::rc::Rc::from(Vec::new());
                cache.sorted.insert(key, std::rc::Rc::clone(&empty));
                return empty;
            };
            if let Some(hit) = node.order.borrow().as_ref() {
                let hit = std::rc::Rc::clone(hit);
                cache.sorted.insert(key, std::rc::Rc::clone(&hit));
                return hit;
            }
            let sorted = self.build_order(&node.children);
            *node.order.borrow_mut() = Some(std::rc::Rc::clone(&sorted));
            cache.sorted.insert(key, std::rc::Rc::clone(&sorted));
            return sorted;
        }

        let ids: Vec<LayerId> = self
            .nodes
            .values()
            .filter(|n| n.parent.is_none())
            .map(|n| n.layer.id.clone())
            .collect();
        let sorted = self.build_order(&ids.into_iter().collect());
        cache.sorted.insert(key, std::rc::Rc::clone(&sorted));
        sorted
    }

    fn build_order(&self, children: &rustc_hash::FxHashSet<LayerId>) -> std::rc::Rc<[LayerId]> {
        let mut keyed: Vec<(i64, u64, LayerId)> = children
            .iter()
            .filter_map(|id| {
                let node = self.nodes.get(id)?;
                if !node.layer.is_group() && node.layer.alpha <= 0 && node.children.is_empty() {
                    return None;
                }
                Some((node.layer.z, node.layer.seq, id.clone()))
            })
            .collect();

        keyed.sort_unstable();
        keyed.into_iter().map(|(_, _, id)| id).collect::<Vec<_>>().into()
    }

    fn invalidate_order(&self, id: &LayerId) {
        let Some(parent) = self.nodes.get(id).and_then(|n| n.parent.as_ref()) else {
            return;
        };
        if let Some(p) = self.nodes.get(parent) {
            *p.order.borrow_mut() = None;
        }
    }

    fn group_has_visible_content(&self, id: &LayerId, cache: &mut ProbeCache) -> bool {
        if let Some(hit) = cache.visible.get(id) {
            return *hit;
        }
        let result = self.group_has_visible_content_uncached(id);
        cache.visible.insert(id.clone(), result);
        result
    }

    fn group_has_visible_content_uncached(&self, id: &LayerId) -> bool {
        let Some(node) = self.nodes.get(id) else {
            return false;
        };
        let mut stack: Vec<LayerId> = node.children.iter().cloned().collect();
        let mut seen = BTreeSet::new();
        while let Some(c) = stack.pop() {
            if !seen.insert(c.clone()) {
                continue;
            }
            let Some(n) = self.nodes.get(&c) else {
                continue;
            };
            if n.layer.is_group() {
                if n.layer.visible {
                    stack.extend(n.children.iter().cloned());
                }
            } else {
                if n.layer.visible && !matches!(n.layer.texture, TextureRef::None) {
                    return true;
                }

                stack.extend(n.children.iter().cloned());
            }
        }
        false
    }

    fn build_group_passes(
        &self,
        out: &mut Vec<Pass>,
        emitted: &mut rustc_hash::FxHashSet<LayerId>,
        produced: &rustc_hash::FxHashSet<LayerId>,
        cache: &mut ProbeCache,
    ) {
        let mut order: Vec<LayerId> = Vec::new();
        let mut stack: Vec<(LayerId, bool)> = self
            .sorted_children(None, cache)
            .iter()
            .rev()
            .map(|id| (id.clone(), false))
            .collect();
        while let Some((id, expanded)) = stack.pop() {
            let Some(node) = self.nodes.get(&id) else {
                continue;
            };
            if expanded {
                if node.layer.is_group() {
                    order.push(id);
                }
                continue;
            }
            if node.layer.is_group() {
                stack.push((id.clone(), true));
            }

            if node.children.is_empty() {
                continue;
            }
            for child in self.child_order(node).iter().rev() {
                stack.push((child.clone(), false));
            }
        }

        let main = self
            .windows
            .get(&0)
            .and_then(|w| w.layer_set.clone())
            .unwrap_or_else(|| self.config.main_layer_set.clone());
        for id in order {
            if id == main {
                continue;
            }
            let mut ops = Vec::new();
            self.emit_children_ops(&id, &mut ops, emitted, produced, cache);
            if ops.is_empty() {
                continue;
            }
            out.push(Pass {
                target: PassTarget::Offscreen(id.clone()),
                ops,

                clear: Some(Clear::explicit([0, 0, 0, 0])),
            });
            emitted.insert(id);
        }
    }

    fn emit_node_ops(
        &self,
        id: &LayerId,
        out: &mut Vec<Op>,
        emitted: &rustc_hash::FxHashSet<LayerId>,
        produced: &rustc_hash::FxHashSet<LayerId>,
        cache: &mut ProbeCache,
    ) {
        let Some(node) = self.nodes.get(id) else {
            return;
        };
        if node.layer.is_group() {
            if node.layer.visible && emitted.contains(id) && self.group_has_visible_content(id, cache) {
                if let Some(op) = self.group_transition_op(id, &node.layer, cache) {
                    out.push(op);
                } else {
                    out.push(Op::Group(crate::group::GroupDraw {
                        layer: Arc::clone(&node.layer),
                        offscreen: id.clone(),
                    }));
                }
            }
            return;
        }
        self.emit_image_subtree(id, out, emitted, produced, cache);
    }

    fn group_transition_op(&self, id: &LayerId, layer: &Arc<Layer>, cache: &mut ProbeCache) -> Option<Op> {
        let t = layer.transition.as_ref()?;
        let fade = t.fade_value()?;
        let tid = t.tid.as_ref()?;
        let to = self.transition_pair(tid, cache)?;
        let mut l = Arc::clone(layer);
        Arc::make_mut(&mut l).set_texture_status(LayerStatus::Executable);
        Some(Op::Transition(TransitionDraw {
            from: TextureRef::Offscreen(id.clone()),
            to: Some(to),
            to_base: None,
            fade,
            t: t.t,
            ta: t.ta,
            tid: t.tid.clone(),
            from_layer: Some(id.clone()),

            to_layer: Some(tid.clone()),

            mask_transform: MaskTransform::default(),
            layer: l,
        }))
    }

    fn emit_children_ops(
        &self,
        parent: &LayerId,
        out: &mut Vec<Op>,
        emitted: &rustc_hash::FxHashSet<LayerId>,
        produced: &rustc_hash::FxHashSet<LayerId>,
        cache: &mut ProbeCache,
    ) {
        let Some(node) = self.nodes.get(parent) else {
            return;
        };
        for child in self.child_order(node).iter() {
            self.emit_node_ops(child, out, emitted, produced, cache);
        }
    }

    // This traversal only builds a membership set. Draw order is resolved separately
    // when emitting passes, so children and IDs can be borrowed directly.
    fn collect_composited<'r>(&self, roots: impl IntoIterator<Item = &'r LayerId>) -> rustc_hash::FxHashSet<&LayerId> {
        let mut out = rustc_hash::FxHashSet::default();
        let mut stack: Vec<_> = roots
            .into_iter()
            .filter_map(|id| self.nodes.get_key_value(id))
            .map(|pair| (pair, true))
            .collect();
        while let Some(((id, node), is_root)) = stack.pop() {
            let keep = if node.layer.is_group() {
                is_root || node.layer.visible
            } else {
                node.layer.visible && node.layer.alpha > 0
            };
            stack.extend(
                node.children
                    .iter()
                    .filter_map(|child| self.nodes.get_key_value(child))
                    .map(|pair| (pair, false)),
            );
            if keep {
                out.insert(id);
            }
        }
        out
    }

    fn for_each_op_layer<'a>(op: &'a Op, mut f: impl FnMut(&'a LayerId)) {
        match op {
            Op::Layer(layer) => {
                f(&layer.id);
                if let Some(mask) = &layer.mask {
                    f(mask);
                }
            }
            Op::Group(group) => {
                f(&group.layer.id);
                f(&group.offscreen);
                if let Some(mask) = &group.layer.mask {
                    f(mask);
                }
            }
            Op::Transition(t) => {
                f(&t.layer.id);
                if let Some(id) = &t.from_layer {
                    f(id);
                }
                if let Some(id) = t.tid.as_ref() {
                    f(id);
                }
                if let Some(id) = &t.to_layer {
                    f(id);
                }
                if let Some(mask) = &t.layer.mask {
                    f(mask);
                }
            }
            Op::Mask(m) => {
                f(&m.layer.id);
                f(&m.mask);
            }
            Op::Copy(c) => {
                f(&c.dest);
                match &c.source {
                    CopySource::Layer(id) | CopySource::Group(id) | CopySource::Screen(id) => f(id),
                }
            }
            Op::Image(i) => {
                f(&i.source);
                if let Some(id) = &i.source2 {
                    f(id);
                }
                if let Some(id) = &i.source3 {
                    f(id);
                }
                if let Some(target) = &i.target {
                    f(target);
                }
            }
        }
    }

    fn surface_producers(&self) -> rustc_hash::FxHashSet<LayerId> {
        let mut produced = rustc_hash::FxHashSet::default();
        for image in &self.image_log {
            if image.status == OpStatus::Executable {
                produced.insert(image.target.clone().unwrap_or_else(|| image.source.clone()));
            }
        }
        for copy in &self.copy_log {
            if copy.status == OpStatus::Executable {
                produced.insert(copy.dest.clone());
            }
        }
        produced
    }

    fn emit_image_subtree(
        &self,
        id: &LayerId,
        out: &mut Vec<Op>,
        emitted: &rustc_hash::FxHashSet<LayerId>,
        produced: &rustc_hash::FxHashSet<LayerId>,
        cache: &mut ProbeCache,
    ) {
        enum Frame {
            Enter(LayerId),
            Group(LayerId),
            Emit(LayerId),
        }
        let mut stack = vec![Frame::Enter(id.clone())];
        while let Some(frame) = stack.pop() {
            match frame {
                Frame::Enter(id) => {
                    let Some(node) = self.nodes.get(&id) else {
                        continue;
                    };
                    stack.push(Frame::Emit(id.clone()));
                    for child in self.child_order(node).iter().rev() {
                        if self.nodes.get(child).is_some_and(|n| n.layer.is_group()) {
                            stack.push(Frame::Group(child.clone()));
                        } else {
                            stack.push(Frame::Enter(child.clone()));
                        }
                    }
                    let _ = node;
                }
                Frame::Group(id) => {
                    let Some(node) = self.nodes.get(&id) else {
                        continue;
                    };
                    if node.layer.visible && emitted.contains(&id) && self.group_has_visible_content(&id, cache) {
                        if let Some(op) = self.group_transition_op(&id, &node.layer, cache) {
                            out.push(op);
                        } else {
                            out.push(Op::Group(crate::group::GroupDraw {
                                layer: Arc::clone(&node.layer),
                                offscreen: id,
                            }));
                        }
                    }
                }
                Frame::Emit(id) => {
                    let Some(node) = self.nodes.get(&id) else {
                        continue;
                    };

                    let has_surface = !matches!(node.layer.texture, TextureRef::None) || produced.contains(&id);
                    if node.layer.visible && has_surface && node.layer.alpha > 0 {
                        out.push(self.op_for_layer(&node.layer, cache));
                    }
                }
            }
        }
    }

    fn op_for_layer(&self, layer: &Arc<Layer>, cache: &mut ProbeCache) -> Op {
        if !layer.parts.is_empty() {
            let mut l = Arc::clone(layer);
            Arc::make_mut(&mut l).set_texture_status(LayerStatus::Unimplemented("gfx.parts.unsupported"));
            return Op::Layer(l);
        }

        if let Some(t) = &layer.transition {
            if let (Some(fade), Some(tid)) = (t.fade_value(), t.tid.as_ref()) {
                let from = layer.texture.clone();
                let to = self.transition_pair(tid, cache);
                if let Some(to) = to {
                    let mut l = Arc::clone(layer);
                    Arc::make_mut(&mut l).set_texture_status(LayerStatus::Executable);

                    let to_base = self.transition_mask_base(tid, cache);

                    let mask_transform = if to_base.is_some() {
                        self.transition_mask_transform(tid, cache)
                    } else {
                        MaskTransform::default()
                    };
                    return Op::Transition(TransitionDraw {
                        from,
                        to: Some(to),
                        to_base,
                        fade,
                        t: t.t,
                        ta: t.ta,
                        tid: t.tid.clone(),
                        from_layer: Some(layer.id.clone()),
                        to_layer: Some(tid.clone()),
                        mask_transform,
                        layer: l,
                    });
                }
            }
        }

        Op::Layer(Arc::clone(layer))
    }

    fn transition_pair(&self, tid: &LayerId, cache: &mut ProbeCache) -> Option<TextureRef> {
        self.nodes.get(tid).and_then(|n| {
            if n.layer.is_group() {
                if self.group_has_visible_content(tid, cache) {
                    Some(TextureRef::Offscreen(tid.clone()))
                } else {
                    None
                }
            } else {
                Some(n.layer.texture.clone())
            }
        })
    }

    fn transition_mask_base(&self, tid: &LayerId, cache: &mut ProbeCache) -> Option<TextureRef> {
        if let Some(hit) = cache.mask_base.get(tid) {
            return hit.clone();
        }
        let result = self.transition_mask_base_uncached(tid);
        cache.mask_base.insert(tid.clone(), result.clone());
        result
    }

    fn transition_mask_base_uncached(&self, tid: &LayerId) -> Option<TextureRef> {
        let node = self.nodes.get(tid)?;
        if !matches!(node.layer.texture, TextureRef::None | TextureRef::SolidBlack1x1) {
            return Some(node.layer.texture.clone());
        }
        self.image_log.iter().rev().find_map(|op| {
            if op.target.as_ref() != Some(tid) || op.status != OpStatus::Executable {
                return None;
            }
            if !matches!(op.action, ImageAction::SizeNearest | ImageAction::SizeBilinear) {
                return None;
            }
            match &op.source_texture {
                Some(texture) if !matches!(texture, TextureRef::None | TextureRef::SolidBlack1x1) => {
                    Some(texture.clone())
                }
                _ => None,
            }
        })
    }

    fn transition_mask_transform(&self, tid: &LayerId, cache: &mut ProbeCache) -> MaskTransform {
        if let Some(hit) = cache.mask_transform.get(tid) {
            return *hit;
        }
        let mut transform = MaskTransform::default();
        for op in &self.image_log {
            if op.target.as_ref() != Some(tid) || op.status != OpStatus::Executable {
                continue;
            }
            match op.action {
                ImageAction::Reverse => transform.reverse = !transform.reverse,
                ImageAction::Horizontal => transform.flip_h = !transform.flip_h,
                ImageAction::Vertical => transform.flip_v = !transform.flip_v,
                _ => {}
            }
        }
        cache.mask_transform.insert(tid.clone(), transform);
        transform
    }

    fn diag_at(&self) -> Option<error::DiagAt> {
        let (script, pc) = self.cur_call?;
        Some(error::DiagAt {
            script: format!("s{script}"),
            pc,
            cmd: Some(self.cur_call_cmd.clone()),
        })
    }

    fn push_diag(&mut self, command: &str, d: Diag) {
        self.diags_rev = self.diags_rev.wrapping_add(1);

        let same_as_last = self
            .last_diag_key
            .as_ref()
            .is_some_and(|k| k.0 == d.code.as_ref() && k.1 == command && k.2 == d.detail);
        if same_as_last {
            let cur = self.cur_call;
            let label = cur.map(|(script, _)| self.script_label(script));
            if let Some(key) = self.last_diag_key.as_ref() {
                if let Some(existing) = self.diags.get_mut(&**key) {
                    existing.count = existing.count.saturating_add(1);

                    if let (Some(label), Some((_, pc))) = (label, cur) {
                        note_at(existing, &label, pc, &self.cur_call_cmd);
                    }
                    return;
                }
            }
        }
        let at = self.diag_at();
        let key: std::rc::Rc<(String, String, String)> =
            std::rc::Rc::new((d.code.to_string(), command.to_string(), d.detail.clone()));
        match self.diags.get_mut(&*key) {
            Some(existing) => {
                existing.count = existing.count.saturating_add(1);
                if let Some(at) = at {
                    existing.push_at(&at);
                }
            }
            None => {
                let mut frame_diag = error::FrameDiag::new(d.code.to_string(), d.severity, command, d.detail.clone());
                if let Some(at) = at {
                    frame_diag.push_at(&at);
                }
                self.diags.insert(std::rc::Rc::clone(&key), frame_diag);
            }
        }
        self.last_diag_key = Some(key);
    }

    fn script_label(&mut self, script: u32) -> std::rc::Rc<str> {
        if let Some(hit) = self.script_labels.get(&script) {
            return std::rc::Rc::clone(hit);
        }
        let label: std::rc::Rc<str> = std::rc::Rc::from(format!("s{script}").as_str());
        self.script_labels.insert(script, std::rc::Rc::clone(&label));
        label
    }

    fn push_copy_log(&mut self, op: CopyOp) {
        if self.copy_log.len() >= MAX_OP_LOG {
            let drop = self.copy_log.len() / 2;
            self.copy_log.drain(..drop);
            self.copy_log_dropped += drop as u64;
            self.rebuild_log_indices();
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::LOG_TRUNCATED,
                    format!("the copy log hit the {MAX_OP_LOG} cap; the oldest entry was dropped"),
                ),
            );
        }
        self.index_note_copy(&op);
        self.copy_log.push(op);
    }

    fn push_image_log(&mut self, op: ImageOp) {
        self.supersede_image_op(&op);
        self.supersede_full_paint(&op);
        if self.image_log.len() >= MAX_OP_LOG {
            let drop = self.image_log.len() / 2;
            self.image_log.drain(..drop);
            self.baked_images.borrow_mut().clear();
            self.image_log_dropped += drop as u64;
            self.rebuild_log_indices();
            self.push_diag(
                "CGACT",
                error::unimplemented(
                    error::code::LOG_TRUNCATED,
                    format!("the image log hit the {MAX_OP_LOG} cap; the oldest entry was dropped"),
                ),
            );
        }
        self.index_note_image(&op);
        self.image_log.push(op);
    }

    fn index_note_copy(&mut self, op: &CopyOp) {
        if op.status == OpStatus::Executable {
            self.note_snapshot_read(op.source_texture.as_ref(), op.seq);
        }
        *self.copy_dest_counts.entry(op.dest.clone()).or_insert(0) += 1;
    }

    fn index_note_image(&mut self, op: &ImageOp) {
        if op.status == OpStatus::Executable {
            self.note_snapshot_read(op.source_texture.as_ref(), op.seq);
        }
        let target = op.target.as_ref().unwrap_or(&op.source);
        *self.image_target_counts.entry(target.clone()).or_insert(0) += 1;
        let tail = self.layer_tail.entry(target.clone()).or_default();
        if op.status != OpStatus::Executable || !op.action.is_meido() || target != &op.source {
            tail.last_non_meido_seq = op.seq;
        } else {
            tail.last_meido = Some((
                op.seq,
                op.set
                    .as_ref()
                    .and_then(EngineValue::as_int)
                    .map(|v| (v as u32) & 0x00FF_FFFF),
            ));
        }
    }

    fn index_forget_copy(&mut self, op: &CopyOp) {
        if op.status == OpStatus::Executable {
            self.forget_snapshot_read(op.source_texture.as_ref(), op.seq);
        }
        decrement_layer_count(&mut self.copy_dest_counts, &op.dest);
    }

    fn index_forget_image(&mut self, op: &ImageOp) {
        if op.status == OpStatus::Executable {
            self.forget_snapshot_read(op.source_texture.as_ref(), op.seq);
        }
        let target = op.target.as_ref().unwrap_or(&op.source);
        decrement_layer_count(&mut self.image_target_counts, target);

        if let Some(tail) = self.layer_tail.get_mut(target) {
            if tail.last_meido.is_some_and(|(seq, _)| seq == op.seq) {
                tail.last_meido = None;
                tail.last_non_meido_seq = tail.last_non_meido_seq.max(op.seq);
            } else if op.action.is_meido() && target == &op.source {
                tail.last_non_meido_seq = tail.last_non_meido_seq.max(op.seq);
            }
        }
    }

    fn note_snapshot_read(&mut self, source_texture: Option<&TextureRef>, seq: u64) {
        let Some(TextureRef::Snapshot(id)) = source_texture else {
            return;
        };
        let seqs = self.snapshot_reads.entry(*id).or_default();

        match seqs.last_mut() {
            Some((last, count)) if *last == seq => *count += 1,
            Some((last, _)) if *last < seq => seqs.push((seq, 1)),
            Some(_) => {
                let index = seqs.partition_point(|(value, _)| *value < seq);
                match seqs.get_mut(index) {
                    Some((value, count)) if *value == seq => *count += 1,
                    _ => seqs.insert(index, (seq, 1)),
                }
            }
            None => seqs.push((seq, 1)),
        }
    }

    fn forget_snapshot_read(&mut self, source_texture: Option<&TextureRef>, seq: u64) {
        let Some(TextureRef::Snapshot(id)) = source_texture else {
            return;
        };
        let Some(seqs) = self.snapshot_reads.get_mut(id) else {
            return;
        };
        let index = seqs.partition_point(|(value, _)| *value < seq);
        let Some((value, count)) = seqs.get_mut(index) else {
            return;
        };
        if *value != seq {
            return;
        }
        *count -= 1;
        if *count == 0 {
            seqs.remove(index);
        }
        if seqs.is_empty() {
            self.snapshot_reads.remove(id);
        }
    }

    fn rebuild_log_indices(&mut self) {
        let image_log = std::mem::take(&mut self.image_log);
        let copy_log = std::mem::take(&mut self.copy_log);
        self.snapshot_reads.clear();
        self.image_target_counts.clear();
        self.copy_dest_counts.clear();
        self.layer_tail.clear();
        for op in &image_log {
            if op.status == OpStatus::Executable {
                self.note_snapshot_read(op.source_texture.as_ref(), op.seq);
            }
            let target = op.target.as_ref().unwrap_or(&op.source);
            *self.image_target_counts.entry(target.clone()).or_insert(0) += 1;
            let tail = self.layer_tail.entry(target.clone()).or_default();
            if op.status != OpStatus::Executable || !op.action.is_meido() || target != &op.source {
                tail.last_non_meido_seq = op.seq;
            } else {
                tail.last_meido = Some((
                    op.seq,
                    op.set
                        .as_ref()
                        .and_then(EngineValue::as_int)
                        .map(|v| (v as u32) & 0x00FF_FFFF),
                ));
            }
        }
        for op in &copy_log {
            if op.status == OpStatus::Executable {
                self.note_snapshot_read(op.source_texture.as_ref(), op.seq);
            }
            *self.copy_dest_counts.entry(op.dest.clone()).or_insert(0) += 1;
        }
        self.image_log = image_log;
        self.copy_log = copy_log;
    }

    fn layer_surface_size(&self, id: &LayerId) -> Option<SizeU32> {
        let layer = &self.nodes.get(id)?.layer;
        match &layer.texture {
            TextureRef::Asset(key) => self.asset_sizes.get(key).copied(),
            TextureRef::Snapshot(copy_id) => self.snapshot_display_size(*copy_id),
            TextureRef::Movie { asset, .. } => self.movie_metas.get(asset).map(|meta| SizeU32 {
                width: meta.width,
                height: meta.height,
            }),
            TextureRef::Offscreen(group) => self
                .nodes
                .get(group)
                .and_then(|node| node.layer.group_size())
                .or_else(|| Some(viewport_to_size(self.config.viewport))),
            TextureRef::SolidBlack1x1 => layer.image_size().or(Some(SizeU32 { width: 1, height: 1 })),
            TextureRef::None => None,
        }
    }

    fn transition_covers_target(&self, op: &ImageOp) -> bool {
        let is_t2 = op.action == ImageAction::Other("transition2");
        let anchored_t1 = op.action == ImageAction::Other("transition") && (op.x.is_some() || op.y.is_some());
        if !is_t2 && !anchored_t1 {
            return false;
        }
        let target = op.target.as_ref().unwrap_or(&op.source);
        if target == &op.source || op.source2.as_ref() == Some(target) || op.source3.as_ref() == Some(target) {
            return false;
        }
        let Some(target_size) = self.layer_surface_size(target) else {
            return false;
        };
        if target_size.width == 0 || target_size.height == 0 {
            return false;
        }

        for old in &self.image_log {
            if old.action.is_scale() {
                let old_target = old.target.as_ref().unwrap_or(&old.source);
                if old_target == target || old_target == &op.source {
                    return false;
                }
            }
        }
        let Some(from_size) = self.layer_surface_size(&op.source) else {
            return false;
        };
        if from_size.width == 0 || from_size.height == 0 {
            return false;
        }
        let dx = op.x.map_or(0, |v| v.round() as i64);
        let dy = op.y.map_or(0, |v| v.round() as i64);
        let x_start = dx.max(0);
        let y_start = dy.max(0);
        let x_end = dx.saturating_add(i64::from(from_size.width));
        let y_end = dy.saturating_add(i64::from(from_size.height));
        x_start == 0 && y_start == 0 && x_end >= i64::from(target_size.width) && y_end >= i64::from(target_size.height)
    }

    fn supersede_image_op(&mut self, op: &ImageOp) {
        let anchored_transition = op.action == ImageAction::Other("transition") && (op.x.is_some() || op.y.is_some());
        let full_cover = self.transition_covers_target(op);
        let pure_write = op.action.is_scale()
            || matches!(
                op.action,
                ImageAction::Horizontal | ImageAction::Vertical | ImageAction::Other("mask_alpha")
            )
            || (op.action == ImageAction::Other("transition") && (!anchored_transition || full_cover))
            || (op.action == ImageAction::Other("transition2") && full_cover);
        if !pure_write {
            return;
        }

        let target = op.target.as_ref().unwrap_or(&op.source);

        let is_transition_family = matches!(op.action, ImageAction::Other("transition" | "transition2"));
        if target == &op.source && !is_transition_family {
            return;
        }

        let is_scale = op.action.is_scale();
        let Some(pos) = self.image_log.iter().rposition(|old| {
            old.action == op.action
                && old.target.as_ref().unwrap_or(&old.source) == target
                && (is_scale || old.source == op.source)
        }) else {
            return;
        };
        let later_seq = self.image_log[pos].seq;

        let read_later = self.image_log.iter().skip(pos + 1).any(|later| {
            let reads_target = &later.source == target
                || later.source2.as_ref() == Some(target)
                || later.source3.as_ref() == Some(target);
            if !reads_target {
                return false;
            }

            if is_transition_family && later.target.as_ref() == Some(target) {
                return false;
            }

            if is_transition_family && later.action.is_scale() {
                return false;
            }
            true
        }) || self
            .copy_log
            .iter()
            .any(|copy| copy.seq > later_seq && matches!(&copy.source, CopySource::Layer(id) if id == target));
        if read_later {
            return;
        }
        let removed = self.image_log.remove(pos);
        self.index_forget_image(&removed);
        self.baked_images.borrow_mut().remove(target);
    }

    fn supersede_full_paint(&mut self, op: &ImageOp) {
        if !matches!(
            op.action,
            ImageAction::RectPaint | ImageAction::RectPaint2 | ImageAction::RectPaint3
        ) {
            return;
        }
        if op.x.is_some() || op.y.is_some() || op.x2.is_some() || op.y2.is_some() {
            return;
        }

        let target = op.target.as_ref().unwrap_or(&op.source);

        let repeated_full_paint = matches!(op.action, ImageAction::RectPaint3)
            && self.image_log.iter().any(|old| {
                old.action == op.action
                    && old.source == op.source
                    && old.target == op.target
                    && old.set == op.set
                    && old.set2 == op.set2
                    && old.set_str == op.set_str
                    && old.sx == op.sx
                    && old.sy == op.sy
            });
        if repeated_full_paint {
            let paint_seq = op.seq;
            let mut read_seqs: Vec<u64> = self
                .image_log
                .iter()
                .filter(|old| &old.source == target)
                .map(|old| old.seq)
                .chain(
                    self.copy_log
                        .iter()
                        .filter(|copy| matches!(&copy.source, CopySource::Layer(id) if id == target))
                        .map(|copy| copy.seq),
                )
                .collect();
            read_seqs.sort_unstable();
            let mut dropped = 0usize;
            self.image_log.retain(|old| {
                let old_target = old.target.as_ref().unwrap_or(&old.source);
                if old_target != target || old.seq >= paint_seq {
                    return true;
                }

                let after = read_seqs.partition_point(|seq| *seq <= old.seq);
                if read_seqs.get(after).is_some_and(|seq| *seq < paint_seq) {
                    true
                } else {
                    dropped += 1;
                    false
                }
            });
            if dropped > 0 {
                self.image_log_dropped += dropped as u64;
                self.rebuild_log_indices();
            }
        }
        let same = |old: &ImageOp| {
            old.action == op.action
                && old.source == op.source
                && old.target == op.target
                && old.set == op.set
                && old.set2 == op.set2
                && old.set_str == op.set_str
                && old.sx == op.sx
                && old.sy == op.sy
        };

        let last_read = self
            .image_log
            .iter()
            .filter(|old| &old.source == target)
            .map(|old| old.seq)
            .chain(
                self.copy_log
                    .iter()
                    .filter(|copy| matches!(&copy.source, CopySource::Layer(id) if id == target))
                    .map(|copy| copy.seq),
            )
            .max();
        let before = self.image_log.len();
        match last_read {
            Some(cutoff) => {
                let keep = self
                    .image_log
                    .iter()
                    .filter(|old| same(old) && old.seq <= cutoff)
                    .map(|old| old.seq)
                    .max();
                let keep_seq = keep;
                self.image_log.retain(|old| {
                    if !same(old) {
                        return true;
                    }
                    match keep_seq {
                        Some(seq) => old.seq == seq,
                        None => false,
                    }
                });
            }
            None => self.image_log.retain(|old| !same(old)),
        }
        if self.image_log.len() != before {
            self.rebuild_log_indices();
        }
        self.baked_images.borrow_mut().remove(target);
    }

    fn arg_slot_missing(&mut self, command: &str, slot: u8) {
        self.push_diag(
            command,
            error::unimplemented(
                error::code::ARG_MISSING,
                format!("slot {slot} is not in `{command}`'s ysc argument table"),
            ),
        );
    }

    fn arg_type(&mut self, command: &str, name: &str, expected: &str, value: &Value) {
        self.push_diag(
            command,
            error::recoverable(
                error::code::ARG_TYPE,
                format!("argument `{name}` expects {expected}, got {}", value.type_name()),
            ),
        );
    }
}

fn viewport_to_size(v: Viewport) -> SizeU32 {
    SizeU32 {
        width: v.width,
        height: v.height,
    }
}

fn clamp_color(n: i64) -> u32 {
    n.clamp(0, 0x00FF_FFFF) as u32
}

fn int_arg(v: &Value) -> Option<i64> {
    match v {
        Value::Int(i) => Some(*i),
        Value::Float(f) if f.fract() == 0.0 && f.is_finite() => Some(*f as i64),
        _ => None,
    }
}

fn note_at(existing: &mut error::FrameDiag, script: &str, pc: u32, cmd: &str) {
    if existing
        .at
        .iter()
        .any(|a| a.pc == pc && a.script == script && a.cmd.as_deref() == Some(cmd))
    {
        return;
    }
    existing.push_at(&error::DiagAt {
        script: script.to_string(),
        pc,
        cmd: Some(cmd.to_string()),
    });
}

const CGINFO_FLAG_ORDER: &[&str] = &[
    "EXIST", "E", "A", "T", "TID", "TA", "X", "Y", "Z", "MODE", "SX", "SY", "FX", "FY", "FBX", "FBY", "FEX", "FEY",
    "FEZ", "TEX", "ONMOUSE", "ONMOUSE2", "ONMOUSE3", "COLOR", "TRIM", "LINT", "LINT2", "MFILE",
];

fn single_flag<'a>(flags: &BTreeMap<&'a str, i64>, command: &str) -> Result<Option<(&'a str, i64)>, Diag> {
    if flags.len() > 1 {
        return Err(error::unimplemented(
            error::code::INFO_MULTI,
            format!(
                "{command} sets {} query fields at once; multi-field LET write-back order is not evidenced",
                flags.len()
            ),
        ));
    }
    Ok(flags.iter().next().map(|(k, v)| (*k, *v)))
}

fn arg_type_diag(command: &str, name: &str, expected: &str) -> Diag {
    error::recoverable(error::code::ARG_TYPE, format!("{command}[{name}] expects {expected}"))
}

fn flag_value(v: &Value) -> bool {
    match v {
        Value::Int(i) => *i != 0,
        Value::Float(f) => *f != 0.0,
        Value::Str(b) => !b.is_empty(),
    }
}

fn find_value(params: &[(std::rc::Rc<str>, EngineValue, bool)], name: &str) -> Option<EngineValue> {
    params.iter().find(|(n, _, _)| &**n == name).map(|(_, v, _)| v.clone())
}

fn find_int(params: &[(std::rc::Rc<str>, EngineValue, bool)], name: &str) -> Option<i64> {
    find_value(params, name).and_then(|v| v.as_int())
}

fn find_f64(params: &[(std::rc::Rc<str>, EngineValue, bool)], name: &str) -> Option<f64> {
    find_value(params, name).and_then(|v| v.as_f64())
}

fn clamp_frame(frame: i64, frames: u32) -> u32 {
    if frames == 0 {
        return 0;
    }
    let max = i64::from(frames - 1);
    frame.clamp(0, max) as u32
}

fn display_key(key: &[u8]) -> String {
    LayerId::new(key.to_vec()).display()
}

fn find_str<'a>(params: &'a [(std::rc::Rc<str>, EngineValue, bool)], name: &str) -> Option<&'a [u8]> {
    params
        .iter()
        .find(|(n, _, _)| &**n == name)
        .and_then(|(_, v, _)| match v {
            EngineValue::Str(b) => Some(b.as_slice()),
            _ => None,
        })
}

fn flag(params: &[(std::rc::Rc<str>, EngineValue, bool)], name: &str) -> bool {
    find_value(params, name).is_some_and(|v| match v {
        EngineValue::Int(i) => i != 0,
        EngineValue::Float(f) => f != 0.0,
        EngineValue::Str(b) => !b.is_empty(),
    })
}

fn take_file(params: &[(std::rc::Rc<str>, EngineValue, bool)], diags: &mut Vec<Diag>) -> Option<TextureRef> {
    for (name, value, _offset) in params {
        if &**name != "FILE" {
            continue;
        }
        return match value {
            EngineValue::Str(b) if b.is_empty() => Some(TextureRef::SolidBlack1x1),
            EngineValue::Str(b) => Some(TextureRef::Asset(b.clone())),
            _ => {
                diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `FILE` expects a string",
                ));
                None
            }
        };
    }
    None
}

fn mark_param_unimplemented(layer: &mut Layer, reason: &'static str) {
    if matches!(layer.param_status, LayerStatus::Executable) {
        layer.param_status = LayerStatus::Unimplemented(reason);
        layer.refresh_status();
    }
}

fn copy_attributes(src: &Layer, dst: &mut Layer) {
    dst.alpha = src.alpha;
    dst.blend = src.blend;
    dst.visible = src.visible;
    dst.z = src.z;

    dst.alpha_aware = src.alpha_aware;
    dst.transform = src.transform.clone();
    dst.parts = src.parts.clone();
    dst.mask = src.mask.clone();
    dst.transition = src.transition.clone();
    dst.clip = src.clip;
    dst.extra = src.extra.clone();
    dst.texture_status = src.texture_status;
    dst.param_status = src.param_status;
    dst.refresh_status();
}

fn snapshot_region_display(size: SizeU32, region: CopyRegion) -> Option<(SizeU32, Option<(i64, i64)>)> {
    if matches!(region, CopyRegion::Full) {
        return Some((size, None));
    }
    if size.width == 0 || size.height == 0 {
        return Some((SizeU32 { width: 0, height: 0 }, None));
    }
    let max_x = i64::from(size.width - 1);
    let max_y = i64::from(size.height - 1);
    let (x0, y0, x1, y1) = region.resolve(size.width, size.height);
    let x0 = x0.clamp(0, max_x);
    let y0 = y0.clamp(0, max_y);
    let x1 = x1.clamp(x0, max_x);
    let y1 = y1.clamp(y0, max_y);
    let width = u32::try_from(x1 - x0 + 1).ok()?;
    let height = u32::try_from(y1 - y0 + 1).ok()?;
    (width > 0 && height > 0).then_some((SizeU32 { width, height }, Some((x0, y0))))
}

fn rect_paint_fill(action: &ImageAction, set: Option<i64>, current: Option<[u8; 4]>) -> Option<[u8; 4]> {
    let set = set? as u32;
    Some(match action {
        ImageAction::RectPaint => [
            ((set >> 16) & 0xFF) as u8,
            ((set >> 8) & 0xFF) as u8,
            (set & 0xFF) as u8,
            255,
        ],
        ImageAction::RectPaint2 => {
            let rgb = current.unwrap_or([0, 0, 0, 255]);
            [rgb[0], rgb[1], rgb[2], (set & 0xFF) as u8]
        }
        ImageAction::RectPaint3 => [
            ((set >> 16) & 0xFF) as u8,
            ((set >> 8) & 0xFF) as u8,
            (set & 0xFF) as u8,
            ((set >> 24) & 0xFF) as u8,
        ],
        _ => return None,
    })
}

#[allow(clippy::too_many_arguments)]
fn rect_paint_precheck(
    node: Option<&Node>,
    set: &Option<EngineValue>,
    set2: &Option<EngineValue>,
    set_str: &Option<Vec<u8>>,
    sx: Option<f64>,
    sy: Option<f64>,
    x: Option<f64>,
    y: Option<f64>,
    x2: Option<f64>,
    y2: Option<f64>,
) -> Result<(), &'static str> {
    if set.as_ref().and_then(EngineValue::as_int).is_none() {
        return Err("gfx.imageop.set.missing");
    }
    if set2.is_some() {
        return Err("gfx.imageop.set2.unsupported");
    }
    if set_str.is_some() {
        return Err("gfx.imageop.setstr.unsupported");
    }
    if sx.is_some() || sy.is_some() {
        return Err("gfx.imageop.sx.unsupported");
    }
    let region_fields = [x.is_some(), y.is_some(), x2.is_some(), y2.is_some()]
        .into_iter()
        .filter(|present| *present)
        .count();
    if region_fields != 0 && region_fields != 4 {
        return Err("gfx.imageop.region.partial");
    }
    if let (Some(x), Some(y), Some(x2), Some(y2)) = (x, y, x2, y2) {
        if x2 < x || y2 < y {
            return Err("gfx.imageop.region.invalid");
        }
    }
    let node = node.ok_or("gfx.imageop.target.unsupported")?;
    match &node.layer.texture {
        TextureRef::Asset(_) | TextureRef::SolidBlack1x1 | TextureRef::Snapshot(_) | TextureRef::Movie { .. } => {}
        TextureRef::Offscreen(_) => return Err("gfx.imageop.target.group"),
        TextureRef::None => return Err("gfx.imageop.texture.none"),
    }

    if node.layer.texture_status != LayerStatus::Executable {
        return Err("gfx.imageop.target.unsupported");
    }
    Ok(())
}

static IMAGE_ACTIONS: &[(&str, ImageAction)] = &[
    ("RECTPAINT", ImageAction::RectPaint),
    ("RECTPAINT2", ImageAction::RectPaint2),
    ("RECTPAINT3", ImageAction::RectPaint3),
    ("TEXT", ImageAction::Text),
    ("SIZE", ImageAction::SizeNearest),
    ("SIZE2", ImageAction::SizeBilinear),
    ("SIZE3", ImageAction::Other("size3")),
    ("SIZE4", ImageAction::Other("size4")),
    ("SIZE5", ImageAction::Other("size5")),
    ("ROTATION", ImageAction::Rotation),
    ("ROTATION2", ImageAction::Other("rotation2")),
    ("RESIZE", ImageAction::Resize),
    ("TRIM", ImageAction::Trim),
    ("MERGE", ImageAction::Merge),
    ("MERGE2", ImageAction::Merge2),
    ("TRANSITION", ImageAction::Other("transition")),
    ("TRANSITION2", ImageAction::Other("transition2")),
    ("XOR", ImageAction::Other("xor")),
    ("AND", ImageAction::Other("and")),
    ("SAIDO", ImageAction::Other("saido")),
    ("MEIDO", ImageAction::Other("meido")),
    ("SEPIA", ImageAction::Other("sepia")),
    ("AKARUSA", ImageAction::Other("akarusa")),
    ("MONO", ImageAction::Other("mono")),
    ("VERTICAL", ImageAction::Vertical),
    ("HORIZONTAL", ImageAction::Horizontal),
    ("MOSAIC", ImageAction::Other("mosaic")),
    ("BLUR", ImageAction::Other("blur")),
    ("BLUR2", ImageAction::Other("blur2")),
    ("BLUR3", ImageAction::Other("blur3")),
    ("BLUR4", ImageAction::Other("blur4")),
    ("BLUR5", ImageAction::Other("blur5")),
    ("BLUR6", ImageAction::Other("blur6")),
    ("DIFFUSION", ImageAction::Other("diffusion")),
    ("REVERSE", ImageAction::Reverse),
    ("WHIRLPOOL", ImageAction::Other("whirlpool")),
    ("RASTER", ImageAction::Other("raster")),
    ("RASTER2", ImageAction::Other("raster2")),
    ("RASTER3", ImageAction::Other("raster3")),
];

fn value_truthy(v: &EngineValue) -> bool {
    match v {
        EngineValue::Int(i) => *i != 0,
        EngineValue::Float(f) => *f != 0.0,
        EngineValue::Str(b) => !b.is_empty(),
    }
}

fn active_params(params: &[(std::rc::Rc<str>, EngineValue, bool)]) -> BTreeSet<&str> {
    params
        .iter()
        .filter(|(_, v, _)| value_truthy(v))
        .map(|(n, _, _)| &**n)
        .collect()
}

fn count_image_actions(params: &[(std::rc::Rc<str>, EngineValue, bool)]) -> usize {
    let active = active_params(params);
    IMAGE_ACTIONS
        .iter()
        .filter(|(candidate, _)| active.contains(candidate))
        .count()
}

fn first_image_action(params: &[(std::rc::Rc<str>, EngineValue, bool)]) -> Option<(&'static str, ImageAction)> {
    let active = active_params(params);

    for (name, _, _) in params {
        if !active.contains(&**name) {
            continue;
        }
        for (candidate, action) in IMAGE_ACTIONS {
            if name.as_ref() == *candidate {
                return Some((candidate, action.clone()));
            }
        }
    }
    None
}

fn affine_slot<'a>(a: &'a mut crate::layer::Affine, name: &str) -> Option<&'a mut f64> {
    Some(match name {
        "FBX" => &mut a.bx,
        "FBY" => &mut a.by,
        "FCX" => &mut a.cx,
        "FCY" => &mut a.cy,
        "FEX" => &mut a.ex,
        "FEY" => &mut a.ey,
        "FEZ" => &mut a.ez,
        "FRX" => &mut a.rx,
        "FRY" => &mut a.ry,
        "FRZ" => &mut a.rz,
        _ => return None,
    })
}

fn hash_texture(h: &mut impl Hasher, texture: &TextureRef) {
    match texture {
        TextureRef::Asset(key) => {
            0u8.hash(h);
            key.hash(h);
        }
        TextureRef::SolidBlack1x1 => 1u8.hash(h),
        TextureRef::Offscreen(id) => {
            2u8.hash(h);
            id.hash(h);
        }
        TextureRef::Snapshot(id) => {
            3u8.hash(h);
            id.hash(h);
        }

        TextureRef::Movie { asset, frame } => {
            5u8.hash(h);
            asset.hash(h);
            frame.hash(h);
        }
        TextureRef::None => 4u8.hash(h),
    }
}

fn hash_size(h: &mut impl Hasher, size: Option<SizeU32>) {
    match size {
        Some(size) => {
            1u8.hash(h);
            size.width.hash(h);
            size.height.hash(h);
        }
        None => 0u8.hash(h),
    }
}

fn hash_layer_status(h: &mut impl Hasher, status: LayerStatus) {
    match status {
        LayerStatus::Executable => 0u8.hash(h),
        LayerStatus::Unimplemented(reason) => {
            1u8.hash(h);
            reason.hash(h);
        }
    }
}

fn hash_op_status(h: &mut impl Hasher, status: OpStatus) {
    match status {
        OpStatus::Executable => 0u8.hash(h),
        OpStatus::Unimplemented(reason) => {
            1u8.hash(h);
            reason.hash(h);
        }
    }
}

fn hash_engine_value(h: &mut impl Hasher, value: &EngineValue) {
    match value {
        EngineValue::Int(v) => {
            0u8.hash(h);
            v.hash(h);
        }
        EngineValue::Float(v) => {
            1u8.hash(h);
            v.to_bits().hash(h);
        }
        EngineValue::Str(bytes) => {
            2u8.hash(h);
            bytes.hash(h);
        }
    }
}

fn hash_rect(h: &mut impl Hasher, rect: Option<crate::layer::RectI>) {
    match rect {
        Some(rect) => {
            1u8.hash(h);
            rect.x.hash(h);
            rect.y.hash(h);
            rect.width.hash(h);
            rect.height.hash(h);
        }
        None => 0u8.hash(h),
    }
}

fn hash_layer(h: &mut impl Hasher, layer: &Layer) {
    layer.id.hash(h);
    layer.seq.hash(h);
    layer.z.hash(h);
    layer.alpha.hash(h);
    layer.blend.hash(h);
    layer.visible.hash(h);
    match &layer.kind {
        LayerKind::Image { size } => {
            0u8.hash(h);
            hash_size(h, *size);
        }
        LayerKind::Group { size } => {
            1u8.hash(h);
            hash_size(h, *size);
        }
    }
    hash_texture(h, &layer.texture);
    match layer.fill {
        Some(px) => {
            1u8.hash(h);
            px.hash(h);
        }
        None => 0u8.hash(h),
    }
    layer.parts.len().hash(h);
    for part in &layer.parts {
        hash_texture(h, &part.texture);
        part.raw.hash(h);
    }
    layer.transform.x.to_bits().hash(h);
    layer.transform.y.to_bits().hash(h);
    let affine = &layer.transform.affine;
    affine.bx.to_bits().hash(h);
    affine.by.to_bits().hash(h);
    affine.cx.to_bits().hash(h);
    affine.cy.to_bits().hash(h);
    affine.rx.to_bits().hash(h);
    affine.ry.to_bits().hash(h);
    affine.rz.to_bits().hash(h);
    affine.ex.to_bits().hash(h);
    affine.ey.to_bits().hash(h);
    affine.ez.to_bits().hash(h);
    affine.sd.hash(h);
    affine.md.hash(h);
    affine.qu.hash(h);
    affine.flags.hash(h);
    match &layer.mask {
        Some(id) => {
            1u8.hash(h);
            id.hash(h);
        }
        None => 0u8.hash(h),
    }
    match &layer.transition {
        Some(transition) => {
            1u8.hash(h);
            transition.t.hash(h);
            transition.ta.hash(h);
            transition.tid.hash(h);
            transition.tid_raw.hash(h);
        }
        None => 0u8.hash(h),
    }
    hash_rect(h, layer.clip);
    layer.tex.hash(h);
    layer.alpha_aware.hash(h);
    hash_layer_status(h, layer.status);
}

fn hash_text_draw(h: &mut impl Hasher, draw: &crate::text::TextDraw) {
    draw.target.hash(h);
    draw.bytes.hash(h);
    draw.x.hash(h);
    draw.y.hash(h);
    draw.style.hash(h);
    draw.set.hash(h);
    draw.bno.hash(h);
    draw.image.hash(h);
}

fn hash_text_layout(h: &mut impl Hasher, layout: &crate::text::TextLayoutFrame) {
    layout.target.hash(h);
    layout.origin.hash(h);
    layout.style.hash(h);
    layout.glyphs.len().hash(h);
    layout.glyphs.prefix_hash(layout.glyphs.len()).hash(h);
    layout.line_height.hash(h);
    layout.chars.hash(h);
}

fn text_glyph_from_draw(draw: &yu_rt::text::TextGlyphDraw) -> TextGlyph {
    let mut bytes = smallvec::SmallVec::new();
    bytes.extend_from_slice(&draw.bytes);
    TextGlyph {
        bytes,
        codec: draw.codec,
        full: draw.full,
        x: draw.x,
        y: draw.y,
        width: draw.width,
        height: draw.height,
        style: TextGlyphStyle {
            fg: draw.style.fg,
            bg: draw.style.bg,
            antialias: draw.style.antialias,
            gradation: draw.style.gradation,
            bold: draw.style.bold,
        },
        draw_mode: draw.draw_mode,
        bno: draw.bno,
    }
}

fn hash_op(h: &mut impl Hasher, op: &Op) {
    match op {
        Op::Layer(layer) => {
            0u8.hash(h);
            hash_layer(h, layer);
        }
        Op::Group(group) => {
            1u8.hash(h);
            hash_layer(h, &group.layer);
            group.offscreen.hash(h);
        }
        Op::Transition(transition) => {
            2u8.hash(h);
            hash_layer(h, &transition.layer);
            hash_texture(h, &transition.from);
            match &transition.to {
                Some(texture) => {
                    1u8.hash(h);
                    hash_texture(h, texture);
                }
                None => 0u8.hash(h),
            }
            transition.fade.to_bits().hash(h);
            transition.t.hash(h);
            transition.ta.hash(h);
            transition.tid.hash(h);
            transition.from_layer.hash(h);
            transition.to_layer.hash(h);
        }
        Op::Mask(mask) => {
            3u8.hash(h);
            hash_layer(h, &mask.layer);
            mask.mask.hash(h);
        }
        Op::Copy(copy) => {
            4u8.hash(h);
            hash_copy_op(h, copy);
        }
        Op::Image(image) => {
            5u8.hash(h);
            hash_image_op(h, image);
        }
    }
}

fn hash_copy_op(h: &mut impl Hasher, copy: &CopyOp) {
    copy.seq.hash(h);
    copy.id.hash(h);
    copy.kind.name().hash(h);
    copy.blank_if_source_missing.hash(h);
    match &copy.source {
        CopySource::Layer(id) => {
            0u8.hash(h);
            id.hash(h);
        }
        CopySource::Group(id) => {
            1u8.hash(h);
            id.hash(h);
        }
        CopySource::Screen(id) => {
            2u8.hash(h);
            id.hash(h);
        }
    }
    match &copy.source_texture {
        Some(texture) => {
            1u8.hash(h);
            hash_texture(h, texture);
        }
        None => 0u8.hash(h),
    }
    copy.texts.len().hash(h);
    for draw in &copy.texts {
        hash_text_draw(h, draw);
    }
    copy.dest.hash(h);
    match copy.region {
        CopyRegion::Full => 0u8.hash(h),
        CopyRegion::Partial { x, y, x2, y2 } => {
            1u8.hash(h);
            x.hash(h);
            y.hash(h);
            x2.hash(h);
            y2.hash(h);
        }
    }
    hash_op_status(h, copy.status);
}

fn hash_image_op(h: &mut impl Hasher, image: &ImageOp) {
    image.seq.hash(h);
    image.source.hash(h);
    image.source2.hash(h);
    image.target.hash(h);
    match &image.source_texture {
        Some(texture) => {
            1u8.hash(h);
            hash_texture(h, texture);
        }
        None => 0u8.hash(h),
    }
    image.action.name().hash(h);
    match &image.set {
        Some(value) => {
            1u8.hash(h);
            hash_engine_value(h, value);
        }
        None => 0u8.hash(h),
    }
    match &image.set2 {
        Some(value) => {
            1u8.hash(h);
            hash_engine_value(h, value);
        }
        None => 0u8.hash(h),
    }
    image.set_str.hash(h);
    image.sx.map(f64::to_bits).hash(h);
    image.sy.map(f64::to_bits).hash(h);
    image.x.map(f64::to_bits).hash(h);
    image.y.map(f64::to_bits).hash(h);
    image.x2.map(f64::to_bits).hash(h);
    image.y2.map(f64::to_bits).hash(h);
    image.region_from_fixed.hash(h);
    image.alpha_aware.hash(h);
    image.source_alpha.hash(h);
    image.target_alpha.hash(h);
    hash_op_status(h, image.status);
}

// Keep at most one frame of hashes. A retained Weak protects against address
// reuse, and Arc::make_mut detaches a changed layer from its previous identity.
#[derive(Default)]
struct ScreenHashes {
    layers: Vec<(std::sync::Weak<Layer>, u64)>,
    cursor: usize,
}

impl ScreenHashes {
    fn layer(&mut self, layer: &Arc<Layer>) -> u64 {
        let index = self.cursor;
        self.cursor += 1;
        if let Some((prior, hash)) = self.layers.get(index) {
            if prior.as_ptr() == Arc::as_ptr(layer) {
                return *hash;
            }
        }
        let mut h = std::collections::hash_map::DefaultHasher::new();
        hash_layer(&mut h, layer);
        let value = h.finish();
        let entry = (Arc::downgrade(layer), value);
        if index < self.layers.len() {
            self.layers[index] = entry;
        } else {
            self.layers.push(entry);
        }
        value
    }
}

fn hash_pass(h: &mut impl Hasher, pass: &Pass, hashes: &mut ScreenHashes) {
    match &pass.target {
        PassTarget::Screen => 0u8.hash(h),
        PassTarget::Offscreen(id) => {
            1u8.hash(h);
            id.hash(h);
        }
        PassTarget::Texture(id) => {
            2u8.hash(h);
            id.hash(h);
        }
    }
    match &pass.clear {
        Some(clear) => {
            1u8.hash(h);
            clear.rgba.hash(h);
        }
        None => 0u8.hash(h),
    }
    pass.ops.len().hash(h);
    for op in &pass.ops {
        if let Op::Layer(layer) = op {
            0u8.hash(h);
            hashes.layer(layer).hash(h);
        } else {
            hash_op(h, op);
        }
    }
}

fn apply_layer_params(
    layer: &mut Layer,
    params: &[(std::rc::Rc<str>, EngineValue, bool)],
    is_group: bool,
    copy_rect: Option<Option<SizeU32>>,
) -> Vec<Diag> {
    let mut diags = Vec::new();

    layer.param_status = LayerStatus::Executable;
    let mut sx: Option<i64> = None;
    let mut sy: Option<i64> = None;

    let mut affine_touched = false;

    let effect_fields_before = layer.transform.affine.has_unimplemented_effect_fields();
    for (name, value, offset) in params {
        match &**name {
            "FILE" | "ID" | "IDNO" => {}
            "E" => match value.as_int() {
                Some(n) => layer.visible = n != 0,
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `E` expects an integer",
                )),
            },
            "A" => match value.as_int() {
                Some(n) => {
                    let next = if *offset {
                        i64::from(layer.alpha).saturating_add(n)
                    } else {
                        n
                    };
                    match i16::try_from(next) {
                        Ok(v) => layer.alpha = v,
                        Err(_) => diags.push(error::recoverable(
                            error::code::ARG_TYPE,
                            format!("argument `A={next}` exceeds the s16 storage range"),
                        )),
                    }
                }
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `A` expects an integer",
                )),
            },

            "X" => match value.as_f64() {
                Some(v) => layer.transform.x = if *offset { layer.transform.x + v } else { v },
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `X` expects a number",
                )),
            },
            "Y" => match value.as_f64() {
                Some(v) => layer.transform.y = if *offset { layer.transform.y + v } else { v },
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `Y` expects a number",
                )),
            },
            "Z" => match value.as_px() {
                Some(n) => {
                    layer.z = if *offset { layer.z + n } else { n };
                }
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `Z` expects a number",
                )),
            },
            "SX" => sx = value.as_px(),
            "SY" => sy = value.as_px(),

            "TEX" => match value.as_int() {
                Some(n) => {
                    layer.extra.insert(std::rc::Rc::from("TEX"), EngineValue::Int(n));
                    layer.tex = n;
                }
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `TEX` expects an integer",
                )),
            },
            "MODE" => {
                match value.as_int() {
                    Some(n) => match BlendMode::from_code(n) {
                        Some(m) => {
                            layer.blend = m;
                            match m.confidence() {
                                BlendConfidence::Confirmed | BlendConfidence::Likely => {}

                                BlendConfidence::Unsupported => {}
                                BlendConfidence::Unverified => {
                                    mark_param_unimplemented(layer, "gfx.blend.unverified");
                                    diags.push(error::unimplemented(
                                    error::code::BLEND_UNVERIFIED,
                                    format!("MODE={n} ({}) fixed-pipeline state is evidenced; semantics not cross-checked", m.name()),
                                ));
                                }
                                BlendConfidence::Unimplemented => {
                                    mark_param_unimplemented(layer, "gfx.blend.unsupported");
                                    diags.push(error::unimplemented(
                                        error::code::BLEND_UNSUPPORTED,
                                        format!("MODE={n} ({}) shader path is not evidenced", m.name()),
                                    ));
                                }
                            }
                        }
                        None => {
                            layer.extra.insert(std::rc::Rc::from("MODE"), EngineValue::Int(n));
                            mark_param_unimplemented(layer, "gfx.blend.unsupported");
                            diags.push(error::unimplemented(
                                error::code::BLEND_UNSUPPORTED,
                                format!("MODE={n} outside the manual's 0..18"),
                            ));
                        }
                    },
                    None => diags.push(error::recoverable(
                        error::code::ARG_TYPE,
                        "argument `MODE` expects an integer",
                    )),
                }
            }
            "T" | "TA" => {
                let Some(n) = value.as_int() else {
                    diags.push(error::recoverable(
                        error::code::ARG_TYPE,
                        format!("argument `{name}` expects an integer"),
                    ));
                    continue;
                };
                let Ok(v) = i16::try_from(n) else {
                    diags.push(error::recoverable(
                        error::code::ARG_TYPE,
                        format!("argument `{name}={n}` exceeds the s16 storage range"),
                    ));
                    continue;
                };
                let t = layer.transition.get_or_insert_with(Transition::default);
                if &**name == "T" {
                    t.t = v;
                } else {
                    t.ta = v;
                }
            }

            "TIDNO" => match value.as_int() {
                Some(n) => {
                    let t = layer.transition.get_or_insert_with(Transition::default);
                    t.tid_no = Some(n);
                }
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `TIDNO` expects an integer",
                )),
            },
            "TID" => match value.as_bytes() {
                Some([]) => {
                    let t = layer.transition.get_or_insert_with(Transition::default);
                    t.tid = None;
                    t.tid_raw = Some(Vec::new());
                    t.tid_no = None;
                }
                Some(b) => {
                    let t = layer.transition.get_or_insert_with(Transition::default);
                    t.tid_raw = Some(b.to_vec());
                }
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `TID` expects a string",
                )),
            },
            "MID" => match value.as_bytes() {
                Some([]) => layer.mask = None,
                Some(b) => {
                    layer.mask = Some(path::normalize(b, None, false).path);
                }
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `MID` expects a string",
                )),
            },

            "RID" => {
                layer.extra.insert(std::rc::Rc::clone(name), value.clone());
                mark_param_unimplemented(layer, "gfx.image.rid.unsupported");
                diags.push(error::unimplemented(
                    error::code::IMAGE_RID_UNSUPPORTED,
                    "the `RID` resource-map image path is not implemented (no resource provider)",
                ));
            }

            "LINT" | "LINT2" | "REMALLOC" => {
                layer.extra.insert(std::rc::Rc::clone(name), value.clone());
            }

            "TSX" | "TSY" | "MFILE" | "CASH" => {
                layer.extra.insert(std::rc::Rc::clone(name), value.clone());
            }

            "DXDRAW" => {
                layer.extra.insert(std::rc::Rc::clone(name), value.clone());
            }

            "MIPMAP" | "DXBUF" => {
                layer.extra.insert(std::rc::Rc::clone(name), value.clone());
            }

            "FX" => match value.as_f64() {
                Some(v) => {
                    affine_touched = true;
                    let v = v / 100.0;
                    layer.transform.x = if *offset { layer.transform.x + v } else { v }
                }
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `FX` expects a number",
                )),
            },
            "FY" => match value.as_f64() {
                Some(v) => {
                    affine_touched = true;
                    let v = v / 100.0;
                    layer.transform.y = if *offset { layer.transform.y + v } else { v }
                }
                None => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    "argument `FY` expects a number",
                )),
            },

            "FBX" | "FBY" | "FCX" | "FCY" | "FEX" | "FEY" | "FEZ" | "FRX" | "FRY" | "FRZ" => {
                let Some(v) = value.as_f64() else {
                    diags.push(error::recoverable(
                        error::code::ARG_TYPE,
                        format!("argument `{name}` expects a number"),
                    ));
                    continue;
                };
                let Some(slot) = affine_slot(&mut layer.transform.affine, name) else {
                    diags.push(error::recoverable(
                        error::code::PARAM_NONVISUAL,
                        format!("argument `{name}` has no matching affine field"),
                    ));
                    continue;
                };
                affine_touched = true;
                *slot = if *offset { *slot + v } else { v };
            }
            "FSD" | "FMD" | "FQU" | "F" => {
                let Some(n) = value.as_int() else {
                    diags.push(error::recoverable(
                        error::code::ARG_TYPE,
                        format!("argument `{name}` expects an integer"),
                    ));
                    continue;
                };

                affine_touched = true;
                let a = &mut layer.transform.affine;
                match &**name {
                    "FSD" => {
                        let v = n as i32;
                        a.sd = if *offset { a.sd.wrapping_add(v) } else { v };
                    }
                    "FMD" => {
                        let v = n as i32;
                        a.md = if *offset { a.md.wrapping_add(v) } else { v };
                    }

                    "FQU" => a.qu = n as i8,
                    _ => {
                        let v = n as i16;
                        a.flags = if *offset { a.flags.wrapping_add(v) } else { v };
                    }
                }
            }

            "FID" => {
                layer.extra.insert(std::rc::Rc::clone(name), value.clone());
            }
            other => {
                layer.extra.insert(std::rc::Rc::from(other), value.clone());
                diags.push(error::unimplemented(
                    error::code::PARAM_NONVISUAL,
                    format!("argument `{other}` kept as-is; visual semantics unclassified"),
                ));
            }
        }
    }

    if let Some(t) = &mut layer.transition {
        if let Some(raw) = &t.tid_raw {
            t.tid = if raw.is_empty() {
                None
            } else {
                Some(path::normalize(raw, t.tid_no, false).path)
            };
        }
    }

    if layer.extra.contains_key("MODE") {
        mark_param_unimplemented(layer, "gfx.blend.unsupported");
    } else {
        match layer.blend.confidence() {
            BlendConfidence::Unverified => mark_param_unimplemented(layer, "gfx.blend.unverified"),
            BlendConfidence::Unimplemented => mark_param_unimplemented(layer, "gfx.blend.unsupported"),
            _ => {}
        }
    }

    if affine_touched && !effect_fields_before && layer.transform.affine.has_unimplemented_effect_fields() {
        diags.push(error::recoverable(
            error::code::AFFINE_EFFECT_UNVERIFIED,
            "affine geometry is implemented; this layer carries main-window/filter fields (rz/ex/ey/sd/md/F), so ordinary draws are no-ops",
        ));
    }
    if layer.mask.is_some() {}

    if is_group {
        let current = layer.group_size();
        let sx = sx.or(current.map(|s| i64::from(s.width)));
        let sy = sy.or(current.map(|s| i64::from(s.height)));
        if let (Some(sx), Some(sy)) = (sx, sy) {
            match (u32::try_from(sx), u32::try_from(sy)) {
                (Ok(w), Ok(h)) => {
                    layer.kind = LayerKind::Group {
                        size: Some(SizeU32 { width: w, height: h }),
                    };
                }
                _ => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    format!("layer group SX={sx} SY={sy} exceeds u32"),
                )),
            }
        }
    } else {
        if let Some(v) = sx {
            layer.extra.insert(std::rc::Rc::from("SX"), EngineValue::Int(v));
        }
        if let Some(v) = sy {
            layer.extra.insert(std::rc::Rc::from("SY"), EngineValue::Int(v));
        }

        let current = if sx.is_some() || sy.is_some() {
            copy_rect.unwrap_or_else(|| layer.image_size())
        } else {
            None
        };
        let w = sx.or_else(|| current.map(|s| i64::from(s.width)));
        let h = sy.or_else(|| current.map(|s| i64::from(s.height)));
        match (w, h) {
            (Some(w), Some(h)) => match (u32::try_from(w), u32::try_from(h)) {
                (Ok(w), Ok(h)) => {
                    layer.kind = LayerKind::Image {
                        size: Some(SizeU32 { width: w, height: h }),
                    };

                    layer.display_rect = None;
                }
                _ => diags.push(error::recoverable(
                    error::code::ARG_TYPE,
                    format!("image layer SX={w} SY={h} exceeds u32"),
                )),
            },
            (Some(w), None) | (None, Some(w)) => {
                let other = 1i64;
                let (w, h) = if h.is_none() { (w, other) } else { (other, w) };
                match (u32::try_from(w), u32::try_from(h)) {
                    (Ok(w), Ok(h)) => {
                        layer.kind = LayerKind::Image {
                            size: Some(SizeU32 { width: w, height: h }),
                        };

                        layer.display_rect = None;
                        diags.push(error::recoverable(
                            error::code::IMAGE_SIZE_UNSUPPORTED,
                            "image layer given only one of SX/SY: the missing axis defaults to 1 per the engine layer constructor",
                        ));
                    }
                    _ => diags.push(error::recoverable(
                        error::code::ARG_TYPE,
                        format!("image layer SX={w} SY={h} exceeds u32"),
                    )),
                }
            }
            (None, None) => {}
        }
    }
    layer.refresh_status();
    diags
}

fn text_layer_path(raw: &[u8]) -> LayerId {
    if raw.is_empty() {
        return LayerId::new(Vec::new());
    }
    crate::path::normalize(raw, None, raw.ends_with(b"/")).path
}

#[cfg(test)]
mod snapshot_index_tests {
    use super::*;
    use yu_rt::tables::YscmTable;

    fn state() -> GfxState {
        let table = yu_format::yscm::CommandTable {
            version: 495,
            commands: Vec::new(),
            messages: Vec::new(),
            key_table: Box::new([0; yu_format::yscm::KEY_TABLE_BYTES]),
        };
        let params = ParamTable::new(YscmTable::from_format(table).unwrap());
        GfxState::new(params, GfxConfig::new(Viewport::new(1024, 768)))
    }

    fn snapshot_image_op(seq: u64, source: &LayerId, snapshot: CopyId) -> ImageOp {
        ImageOp {
            seq,
            source: source.clone(),
            source2: None,
            source3: None,
            target: None,
            source_texture: Some(TextureRef::Snapshot(snapshot)),
            target_base: None,
            action: ImageAction::Merge,
            set: None,
            set2: None,
            set_str: None,
            sx: None,
            sy: None,
            x: None,
            y: None,
            x2: None,
            y2: None,
            region_from_fixed: false,
            alpha_aware: false,
            source_alpha: 256,
            target_alpha: 256,
            resize_base: None,
            status: OpStatus::Executable,
        }
    }

    #[test]
    fn prune_copy_log_follows_live_chains_and_drops_orphans() {
        let mut state = state();
        let dest = LayerId::new(b":/W0/removed");
        for seq in 1..=128 {
            state.push_copy_log(CopyOp {
                seq,
                id: CopyId(seq),
                kind: CopyKind::Copy,
                source: CopySource::Layer(dest.clone()),
                source_texture: Some(TextureRef::Snapshot(CopyId(seq - 1))),
                dest_texture_before: None,
                blank_if_source_missing: false,
                texts: Vec::new(),
                dest: dest.clone(),
                region: CopyRegion::Full,
                timing: CopyTiming::CommandCurrent,
                status: OpStatus::Executable,
            });
        }
        state.push_image_log(snapshot_image_op(129, &dest, CopyId(120)));
        state.prune_copy_log(|_| true);
        assert_eq!(state.copy_log.len(), 120);
        assert!(state.copy_log.iter().enumerate().all(|(i, c)| c.id.0 == i as u64 + 1));
        state.image_log.clear();
        state.prune_copy_log(|op| op.id != CopyId(17));
        assert_eq!(state.copy_log.len(), 17);
        state.prune_copy_log(|_| true);
        assert!(state.copy_log.is_empty());
    }

    #[test]
    fn cgend_prunes_logs_once_at_frame_end() {
        let mut state = state();
        let path = LayerId::new(b"tmp".to_vec());
        state.create_image(&path, TextureRef::SolidBlack1x1, None);
        state.push_image_log(snapshot_image_op(10, &path, CopyId(9)));
        assert_eq!(state.image_log.len(), 1);

        let removed = state.remove_subtree(&path);
        state.pending_removed.extend(removed.iter().cloned());
        assert_eq!(state.image_log.len(), 1, "no log trimming at command time");
        state.on_event(&yu_rt::event::VmEvent::FrameEnd { frame: 11 });
        assert!(
            state.image_log.is_empty(),
            "FrameEnd trims all of the frame's deletions at once"
        );
    }

    #[test]
    fn recreated_layer_is_not_pruned_by_pending_removal() {
        let mut state = state();
        let path = LayerId::new(b"tmp".to_vec());
        state.create_image(&path, TextureRef::SolidBlack1x1, None);
        let removed = state.remove_subtree(&path);
        state.pending_removed.extend(removed.iter().cloned());

        state.create_image(&path, TextureRef::SolidBlack1x1, None);
        state.push_image_log(snapshot_image_op(20, &path, CopyId(19)));
        state.on_event(&yu_rt::event::VmEvent::FrameEnd { frame: 21 });
        assert_eq!(
            state.image_log.len(),
            1,
            "image-op entries of rebuilt layers must be kept"
        );
    }

    #[test]
    fn create_image_rebuilds_snapshot_readers_after_pruning_old_layers() {
        let mut state = state();
        let path = LayerId::new(b"tmp".to_vec());
        state.push_image_log(snapshot_image_op(571, &path, CopyId(551)));
        state.push_image_log(snapshot_image_op(574, &path, CopyId(553)));
        state.frame_start_seq = 1_000;

        state.create_image(&path, TextureRef::SolidBlack1x1, None);

        assert_eq!(state.snapshot_readers(), state.scan_snapshot_readers());
        assert!(!state.snapshot_reads.contains_key(&CopyId(551)));
        assert!(!state.snapshot_reads.contains_key(&CopyId(553)));
    }
}

#[cfg(test)]
mod subtitle_overlay_tests {
    use super::*;
    use crate::RectI;
    use yu_rt::tables::YscmTable;

    fn state() -> GfxState {
        let table = yu_format::yscm::CommandTable {
            version: 495,
            commands: Vec::new(),
            messages: Vec::new(),
            key_table: Box::new([0; yu_format::yscm::KEY_TABLE_BYTES]),
        };
        let params = ParamTable::new(YscmTable::from_format(table).unwrap());
        GfxState::new(params, GfxConfig::new(Viewport::new(1024, 768)))
    }

    fn subtitle() -> SubtitleOverlay {
        SubtitleOverlay {
            asset: b":subtitle/current".to_vec(),
            rect: RectI {
                x: 312,
                y: 700,
                width: 400,
                height: 40,
            },
        }
    }

    #[test]
    fn reuse_only_stable_frames_and_keep_the_vm_clock() {
        let mut state = state();
        let mut text = yu_rt::text::TextState::default().text_frame(0);
        text.bytes = b"hello".to_vec();
        state.apply_text_frame(&text);
        let revision = state.frame_revision();
        let mut previous = state.frame();
        for frame in 1..=3 {
            state.on_event(&VmEvent::FrameStart { frame });
            state.set_pointer(10, 20);
            state.on_event(&VmEvent::FrameEnd { frame });
            state.apply_text_frame(&text);
            assert!(state.refresh_unchanged_frame(&mut previous, revision));
            assert_eq!(previous, state.frame());
        }
        text.bytes.push(b'!');
        state.apply_text_frame(&text);
        assert!(!state.refresh_unchanged_frame(&mut previous, revision));
        let revision = state.frame_revision();
        state.clear_text_pending();
        assert_ne!(state.frame_revision(), revision);
        let revision = state.frame_revision();
        state.set_subtitle_overlay(Some(subtitle()));
        assert_ne!(state.frame_revision(), revision);
        let revision = state.frame_revision();
        state.set_subtitle_overlay(Some(subtitle()));
        assert_eq!(state.frame_revision(), revision);
        state.set_viewport(Viewport::new(800, 600));
        assert_ne!(state.frame_revision(), revision);
    }

    #[test]
    fn snapshot_age_and_bake_invalidate_cached_projection() {
        let mut state = state();
        state.set_layer_asset(&LayerId::new(b":/W0/A"), b"a".to_vec(), SizeU32 { width: 4, height: 4 });
        state.on_event(&VmEvent::FrameStart { frame: 1 });
        let snap = state.capture_screen_snapshot().unwrap();
        state.screen_snapshots.insert(CopyId(1), snap);
        let mut previous = state.frame();
        let revision = state.frame_revision();
        for frame in 2..=3 {
            state.on_event(&VmEvent::FrameStart { frame });
            assert!(!state.refresh_unchanged_frame(&mut previous, revision));
            previous = state.frame();
        }
        state.on_event(&VmEvent::FrameStart { frame: 4 });
        assert!(state.refresh_unchanged_frame(&mut previous, revision));
        assert_eq!(previous, state.frame());
        state
            .pending_copies
            .borrow_mut()
            .insert(CopyId(2), LayerId::new(b":/W0/A"));
        state.commit_baked(&[]);
        assert!(!state.refresh_unchanged_frame(&mut previous, revision));
    }

    #[test]
    fn normal_frame_draws_subtitle_topmost() {
        let mut state = state();
        state.set_subtitle_overlay(Some(subtitle()));
        let frame = state.frame();
        let screen = frame
            .passes
            .iter()
            .find(|p| p.target == PassTarget::Screen)
            .expect("the screen pass");
        let Some(Op::Layer(last)) = screen.ops.last() else {
            panic!("subtitles should be the screen pass's last op");
        };
        assert_eq!(last.id.display(), ":/SUBTITLE");

        assert_eq!(
            frame.layers.last().unwrap().id.display(),
            ":/SUBTITLE",
            "the subtitle layer should be last in f.layers (max z)"
        );
    }

    #[test]
    fn movie_frame_draws_subtitle_above_movie() {
        let mut state = state();
        state.set_movie_overlay(Some(MovieOverlay {
            asset: b":movie/current".to_vec(),
            rect: RectI {
                x: 0,
                y: 0,
                width: 1024,
                height: 768,
            },
        }));
        state.set_subtitle_overlay(Some(subtitle()));
        let frame = state.frame();
        assert!(frame.layers.iter().any(|l| l.id.display() == ":/MOVIE"));
        let last = frame.layers.last().unwrap();
        assert_eq!(last.id.display(), ":/SUBTITLE");
        assert_eq!(frame.passes.len(), 1, "movie mode is still a single screen pass");
        assert_eq!(frame.passes[0].ops.len(), 2, "movie layer + subtitle layer");
    }

    #[test]
    fn clearing_subtitle_removes_layer() {
        let mut state = state();
        state.set_subtitle_overlay(Some(subtitle()));
        state.set_subtitle_overlay(None);
        let frame = state.frame();
        assert!(!frame.layers.iter().any(|l| l.id.display() == ":/SUBTITLE"));
    }

    #[test]
    fn snapshot_capture_excludes_subtitle() {
        let mut state = state();
        state.set_subtitle_overlay(Some(subtitle()));
        if let Some(snapshot) = state.capture_screen_snapshot() {
            assert!(
                snapshot.layer_ids.iter().all(|id| id.display() != ":/SUBTITLE"),
                "screen snapshots must not include the subtitle layer"
            );
        }
    }
}

#[cfg(test)]
mod alpha_zero_leaf_tests {
    use super::*;
    use yu_rt::tables::YscmTable;

    fn state() -> GfxState {
        let table = yu_format::yscm::CommandTable {
            version: 495,
            commands: Vec::new(),
            messages: Vec::new(),
            key_table: Box::new([0; yu_format::yscm::KEY_TABLE_BYTES]),
        };
        let params = ParamTable::new(YscmTable::from_format(table).unwrap());
        GfxState::new(params, GfxConfig::new(Viewport::new(1024, 768)))
    }

    fn add(state: &mut GfxState, name: &str, alpha: i16, z: i64) -> LayerId {
        let id = LayerId::new(format!(":/W0/{name}").into_bytes());
        state.create_image(&id, TextureRef::SolidBlack1x1, Some(SizeU32 { width: 8, height: 8 }));
        let layer = Arc::make_mut(&mut state.nodes.get_mut(&id).expect("layer").layer);
        layer.alpha = alpha;
        layer.z = z;
        state.invalidate_order(&id);
        id
    }

    #[test]
    fn penetrating_hit_cache_tracks_motion_reordering_and_removal() {
        struct Sample;
        impl TextureSampler for Sample {
            fn size(&mut self, _: &TextureRef) -> Option<SizeU32> {
                None
            }
            fn sample(&mut self, _: &TextureRef, _: i64, _: i64) -> Option<[u8; 4]> {
                None
            }
        }
        let mut state = state();
        state.cg_names = ["ID", "X", "Z"]
            .into_iter()
            .map(|v| Some(std::rc::Rc::from(v)))
            .collect();
        let top = add(&mut state, "TOP", 256, 10);
        let a = add(&mut state, "A", 256, 2);
        let b = add(&mut state, "B", 256, 3);
        Arc::make_mut(&mut state.nodes.get_mut(&a).unwrap().layer).fill = Some([1, 0, 0, 255]);
        Arc::make_mut(&mut state.nodes.get_mut(&b).unwrap().layer).fill = Some([2, 0, 0, 255]);
        let hit = |state: &GfxState| {
            state
                .sample_beneath(state.layer(&top).unwrap(), 2, 2, &mut Sample)
                .map(|px| px[0])
        };
        assert_eq!(hit(&state), Some(2));
        state.apply_cg_parts(b"B", None, &[ArgValue::new(1, Value::Int(10))], 1, None, None);
        assert_eq!(hit(&state), Some(1));
        state.apply_cg_parts(
            b"B",
            None,
            &[ArgValue::new(1, Value::Int(0)), ArgValue::new(2, Value::Int(1))],
            2,
            None,
            None,
        );
        assert_eq!(hit(&state), Some(1));
        state.remove_subtree(&a);
        state.invalidate_frame();
        assert_eq!(hit(&state), Some(2));
    }

    #[test]
    fn onmouse_rejects_outside_display_before_sampling_and_scales_hits() {
        #[derive(Default)]
        struct Probe {
            sizes: usize,
            pixels: Vec<(i64, i64)>,
        }
        impl TextureSampler for Probe {
            fn size(&mut self, _: &TextureRef) -> Option<SizeU32> {
                self.sizes += 1;
                Some(SizeU32 { width: 16, height: 4 })
            }

            fn sample(&mut self, _: &TextureRef, x: i64, y: i64) -> Option<[u8; 4]> {
                self.pixels.push((x, y));
                Some([0, 0, 0, 123])
            }
        }
        let mut state = state();
        let id = add(&mut state, "BUTTON", 256, 0);
        let layer = state.layer(&id).unwrap();
        let mut probe = Probe::default();
        let mut query = |x| {
            state
                .query_onmouse(layer, "ONMOUSE2", Some(x), Some(6), &mut probe)
                .unwrap()
        };
        assert_eq!(query(8), Value::Int(-1));
        assert_eq!(query(3), Value::Int(123));
        assert_eq!(probe.sizes, 1);
        assert_eq!(probe.pixels, [(6, 3)]);
    }

    fn screen_layer_ids(frame: &CompositorFrame) -> Vec<String> {
        let screen = frame
            .passes
            .iter()
            .find(|p| p.target == PassTarget::Screen)
            .expect("the screen pass");
        screen
            .ops
            .iter()
            .filter_map(|op| match op {
                Op::Layer(layer) => Some(layer.id.display()),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn alpha_zero_leaf_is_not_drawn_until_revealed() {
        let mut state = state();
        let shown = add(&mut state, "SHOWN", 256, 0);
        let hidden = add(&mut state, "HIDDEN", 0, 1);

        let frame = state.frame();
        let ops = screen_layer_ids(&frame);
        assert!(
            ops.contains(&shown.display()),
            "visible layers should be on screen: {ops:?}"
        );
        assert!(
            !ops.contains(&hidden.display()),
            "an A=0 empty leaf must not emit draw ops: {ops:?}"
        );
        assert!(
            !frame.layers.iter().any(|l| l.id == hidden),
            "an A=0 unreferenced empty leaf does not enter the frame state table"
        );
        assert!(frame.layers.iter().any(|l| l.id == shown));

        Arc::make_mut(&mut state.nodes.get_mut(&hidden).expect("layer").layer).alpha = 256;
        state.invalidate_order(&hidden);
        let frame = state.frame();
        let ops = screen_layer_ids(&frame);
        assert_eq!(
            ops,
            vec![shown.display(), hidden.display()],
            "after display it sorts after visible layers by (z, seq)"
        );
    }

    #[test]
    fn depth_refresh_preserves_ties_and_rejects_nested_groups() {
        let mut state = state();
        state.cg_names = ["ID", "Z"].into_iter().map(|n| Some(std::rc::Rc::from(n))).collect();
        for i in 0..12 {
            add(&mut state, &format!("L{i}"), 256, i % 4);
        }
        let mut frame = state.frame();
        for (i, z) in [10, -30, 3, 1, 0, 9, 0].into_iter().enumerate() {
            let revision = state.frame_revision();
            state.apply_cg_parts(b"L0", None, &[ArgValue::new(1, Value::Int(z))], i as u64, None, None);
            assert_eq!(state.refresh_frame(&mut frame, revision), FrameRefresh::Updated);
            let key = state.last_screen_key.get();
            assert_eq!(frame, state.frame());
            assert_eq!(key, state.last_screen_key.get());
        }
        add(&mut state, "Nested/L", 256, 10);
        let mut frame = state.frame();
        let revision = state.frame_revision();
        state.apply_cg_parts(b"L0", None, &[ArgValue::new(1, Value::Int(100))], 8, None, None);
        assert_eq!(state.refresh_frame(&mut frame, revision), FrameRefresh::Rebuild);
    }

    #[test]
    fn z_change_reorders_cached_children() {
        let mut state = state();
        let a = add(&mut state, "A", 256, 0);
        let b = add(&mut state, "B", 256, 1);
        let c = add(&mut state, "C", 256, 2);
        assert_eq!(
            screen_layer_ids(&state.frame()),
            vec![a.display(), b.display(), c.display()]
        );

        Arc::make_mut(&mut state.nodes.get_mut(&b).expect("layer").layer).z = 10;
        state.invalidate_order(&b);
        assert_eq!(
            screen_layer_ids(&state.frame()),
            vec![a.display(), c.display(), b.display()],
            "after a Z change it reorders by the new order"
        );
    }

    #[test]
    fn fading_a_compacted_layer_rebuilds_its_prefix() {
        let mut state = state();
        state.cg_names = vec![Some(std::rc::Rc::from("ID")), Some(std::rc::Rc::from("A"))];
        let id = add(&mut state, "A", 256, 0);
        state
            .baked_images
            .borrow_mut()
            .insert(id.clone(), (TextureRef::SolidBlack1x1, 256, 9));
        let revision = state.frame_revision();
        let mut previous = state.frame();
        assert_eq!(previous.image_prefixes.get(&id), Some(&9));
        state.apply_cg_parts(b"A", None, &[ArgValue::new(1, Value::Int(128))], 1, None, None);
        assert_eq!(state.refresh_frame(&mut previous, revision), FrameRefresh::Rebuild);
        assert!(state.frame().image_prefixes.is_empty());
    }

    #[test]
    fn motion_ignores_baked_copy_history_and_stable_subtitles() {
        let mut state = state();
        state.cg_names = ["ID", "X"].into_iter().map(|s| Some(std::rc::Rc::from(s))).collect();
        let moving = add(&mut state, "A", 256, 1);
        let source = add(&mut state, "B", 256, 2);
        let dest = add(&mut state, "C", 256, 3);
        Arc::make_mut(&mut state.nodes.get_mut(&dest).unwrap().layer).texture = TextureRef::Snapshot(CopyId(1));
        state.push_copy_log(CopyOp {
            seq: 1,
            id: CopyId(1),
            kind: CopyKind::Copy2,
            source: CopySource::Layer(source),
            source_texture: Some(TextureRef::SolidBlack1x1),
            dest_texture_before: None,
            blank_if_source_missing: false,
            texts: Vec::new(),
            dest,
            region: CopyRegion::Full,
            timing: CopyTiming::CommandCurrent,
            status: OpStatus::Executable,
        });
        state.set_subtitle_overlay(Some(SubtitleOverlay {
            asset: b":subtitle/current".to_vec(),
            rect: crate::RectI {
                x: 0,
                y: 20,
                width: 100,
                height: 30,
            },
        }));
        let mut previous = state.frame();
        let revision = state.frame_revision();
        state.apply_cg_parts(b"A", None, &[ArgValue::new(1, Value::Int(9))], 1, None, None);
        assert_eq!(state.refresh_frame(&mut previous, revision), FrameRefresh::Rebuild);
        let _ = state.frame();
        state.commit_baked(&[]);
        let mut previous = state.frame();
        let revision = state.frame_revision();
        state.apply_cg_parts(b"A", None, &[ArgValue::new(1, Value::Int(12))], 2, None, None);
        assert_eq!(state.refresh_frame(&mut previous, revision), FrameRefresh::Updated);
        assert_eq!(state.layer(&moving).unwrap().transform.x, 12.0);
        assert_eq!(previous, state.frame());
        let revision = state.frame_revision();
        state.set_subtitle_overlay(None);
        assert_eq!(state.refresh_frame(&mut previous, revision), FrameRefresh::Rebuild);
    }

    #[test]
    fn moving_and_fading_sprites_match_full_projection_and_capture() {
        let mut state = state();
        state.cg_names = ["ID", "X", "A", "Z"]
            .into_iter()
            .map(|s| Some(std::rc::Rc::from(s)))
            .collect();
        add(&mut state, "A", 256, 1);
        add(&mut state, "B", 255, 2);
        let mut cached = state.frame();
        let mut revision = state.frame_revision();
        for frame in 1..40 {
            state.on_event(&VmEvent::FrameStart { frame });
            state.apply_cg_parts(
                b"A",
                None,
                &[ArgValue::new(1, Value::Int(frame as i64))],
                frame,
                None,
                None,
            );
            state.apply_cg_parts(
                b"B",
                None,
                &[ArgValue::new(2, Value::Int(255 - frame as i64))],
                frame,
                None,
                None,
            );
            state.on_event(&VmEvent::FrameEnd { frame });
            assert_eq!(state.refresh_frame(&mut cached, revision), FrameRefresh::Updated);
            let key = state.last_screen_key.get();
            assert!(state.capture_screen_snapshot().is_none());
            state.screen_hashes.replace(Default::default());
            assert_eq!(cached, state.frame());
            assert_eq!(key, state.last_screen_key.get());
            revision = state.frame_revision();
        }
        // Reordering two flat siblings must also account for a subsequent move.
        state.apply_cg_parts(b"B", None, &[ArgValue::new(3, Value::Int(-1))], 40, None, None);
        state.apply_cg_parts(b"A", None, &[ArgValue::new(1, Value::Int(3))], 40, None, None);
        assert_eq!(state.refresh_frame(&mut cached, revision), FrameRefresh::Updated);
        assert_eq!(cached, state.frame());
        revision = state.frame_revision();
        cached = state.frame();
        state.apply_cg_parts(b"A", None, &[ArgValue::new(2, Value::Int(0))], 41, None, None);
        assert_eq!(state.refresh_frame(&mut cached, revision), FrameRefresh::Rebuild);
    }

    #[test]
    fn cg_fast_path_skips_layer_clone_on_noop_and_applies_mutations() {
        let mut state = state();
        state.cg_names = vec![
            Some(std::rc::Rc::from("ID")),
            Some(std::rc::Rc::from("A")),
            Some(std::rc::Rc::from("Z")),
            Some(std::rc::Rc::from("X")),
        ];
        let a = add(&mut state, "A", 0, 0);
        let b = add(&mut state, "B", 256, 1);
        let held = Arc::clone(&state.nodes.get(&a).expect("A").layer);
        let revision = state.frame_revision();
        let mut previous = state.frame();
        state.apply_cg_parts(b"A", None, &[ArgValue::new(1, Value::Int(0))], 1, None, None);
        assert!(Arc::ptr_eq(&held, &state.nodes.get(&a).expect("A").layer));
        assert!(state.refresh_unchanged_frame(&mut previous, revision));
        assert_eq!(previous, state.frame());

        state.apply_cg_parts(
            b"A",
            None,
            &[
                ArgValue::new(1, Value::Int(256)),
                ArgValue::new(2, Value::Int(10)),
                ArgValue::new(3, Value::Int(12)),
            ],
            2,
            None,
            None,
        );
        let updated = &state.nodes.get(&a).expect("A").layer;
        assert!(!state.refresh_unchanged_frame(&mut previous, revision));
        assert_eq!(updated.alpha, 256);
        assert_eq!(updated.z, 10);
        assert_eq!(updated.transform.x, 12.0);
        assert_eq!(screen_layer_ids(&state.frame()), vec![b.display(), a.display()]);
    }
}
