use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::host_paths::{HostPathOverrides, PlatformHome as HostPlatformHome};
use yu_gfx::{
    json, probe_order_from_codes, probe_order_from_codes_v500, CompositorFrame, GfxConfig, GfxHost, GfxState, Op,
    PassTarget, SizeU32, TextureRef, TextureSampler, Viewport,
};
use yu_render::core::texture::TextureSamples;
use yu_render::core::{png, RenderPhases, RenderReport, Surface, Texture, TextureStore};
use yu_render::soft::{frame_has_drawable_output, SoftRenderer};
use yu_render::wgpu::{DeviceOptions, GpuBackend, WgpuRenderer};
use yu_rt::input::{InputFrame, InputTimeline};
use yu_rt::{BootConfig, HostClock, Vm};
use yu_save::NativeSaveFs;
use yu_save::{SaveHost, SaveState};
use yu_sound::{SoundHost, SoundLoader, SoundState};

use crate::project::{Project, CODEC};
use crate::{CliResult, Failure};
use yu_vfs::ChecksumPolicy;

pub use yu_rt::event::{MovieBackend, MovieHostFactory};

pub trait AudioOut {
    fn attach(&mut self, state: Arc<Mutex<SoundState>>);

    fn detach(&mut self);

    fn latency_ms(&self) -> u32 {
        0
    }
}

struct RealtimeClock {
    last_tick: Instant,

    elapsed_us: u64,

    last_ms: u32,

    cap_ms: Option<u32>,

    dropped_total_ms: u64,

    dropped_frames: u64,
}

impl RealtimeClock {
    fn new(now: Instant) -> Self {
        Self {
            last_tick: now,
            elapsed_us: 0,
            last_ms: 0,
            cap_ms: None,
            dropped_total_ms: 0,
            dropped_frames: 0,
        }
    }

    fn advance(&mut self, now: Instant) -> (u32, u32, u32) {
        let mut delta_us = now.saturating_duration_since(self.last_tick).as_micros() as u64;
        self.last_tick = now;
        let mut dropped_us = 0u64;
        if let Some(cap) = self.cap_ms {
            let max_us = u64::from(cap.max(1)) * 1000;
            if delta_us > max_us {
                dropped_us = delta_us - max_us;
                delta_us = max_us;
            }
        }
        self.elapsed_us = self.elapsed_us.saturating_add(delta_us);
        let now_ms = (self.elapsed_us / 1000) as u32;
        let delta_ms = now_ms.saturating_sub(self.last_ms);
        self.last_ms = now_ms;
        let dropped_ms = (dropped_us / 1000) as u32;
        if dropped_ms > 0 {
            self.dropped_total_ms = self.dropped_total_ms.saturating_add(u64::from(dropped_ms));
            self.dropped_frames = self.dropped_frames.saturating_add(1);
        }
        (now_ms, delta_ms, dropped_ms)
    }

    fn reset(&mut self, now: Instant) {
        self.last_tick = now;
    }
}

const SOUND_DIAG_CAP: usize = 8192;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Soft,
    Wgpu,
}

impl Backend {
    pub fn parse(value: &str) -> Result<Self, Failure> {
        match value.trim().to_ascii_lowercase().as_str() {
            "soft" => Ok(Self::Soft),
            "wgpu" => Ok(Self::Wgpu),
            other => Err(Failure::usage(format!(
                "--backend accepts only soft|wgpu, got `{other}`"
            ))),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Backend::Soft => "soft",
            Backend::Wgpu => "wgpu",
        }
    }

    pub const fn code(self) -> u8 {
        match self {
            Backend::Soft => 0,
            Backend::Wgpu => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifecycle {
    Running,

    Finished,

    Exited { restart: bool },
}

impl Lifecycle {
    #[must_use]
    pub const fn is_terminal(self) -> bool {
        !matches!(self, Lifecycle::Running)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Lifecycle::Running => "running",
            Lifecycle::Finished => "finished",
            Lifecycle::Exited { .. } => "exited",
        }
    }

    #[must_use]
    pub const fn restart(self) -> bool {
        matches!(self, Lifecycle::Exited { restart: true })
    }

    #[must_use]
    pub const fn host_code(self) -> i32 {
        if self.is_terminal() {
            1
        } else {
            0
        }
    }
}

pub use yu_format::yssd::BlockCodec;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum FontChoice {
    #[default]
    Script,

    Family(String),

    HostFont(usize),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CompatMode {
    #[default]
    Auto,

    Strict,

    Loose,
}

impl CompatMode {
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "strict" => Ok(Self::Strict),
            "loose" => Ok(Self::Loose),
            other => Err(format!(
                "unknown compat mode `{other}` (accepts auto|strict|loose only)"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Strict => "strict",
            Self::Loose => "loose",
        }
    }

    fn checksum_policy(self) -> ChecksumPolicy {
        match self {
            Self::Auto | Self::Strict => ChecksumPolicy::Strict,
            Self::Loose => ChecksumPolicy::Loose,
        }
    }
}

#[derive(Clone, Debug)]
pub struct EngineOptions {
    pub backend: Backend,
    pub entry: String,
    pub record_events: bool,
    pub fps: u32,

    pub local_time: Option<yu_rt::HostLocalTime>,
    pub debug_mode: bool,
    pub screen_color: u32,
    pub dx_mode: u32,
    pub os_sound: bool,
    pub media_readonly: bool,

    pub reconcile: bool,

    pub save_root: Option<std::path::PathBuf>,

    pub math3d_position_scale: Option<f64>,

    pub gpu_context: Option<yu_render::wgpu::GpuContext>,

    pub font_bytes: Vec<Vec<u8>>,

    pub warm_text: bool,

    pub render: bool,

    pub tuning: yu_render::core::RenderTuning,

    pub gpu_backend: GpuBackend,

    pub gpu_adapter: Option<String>,

    pub path_overrides: HostPathOverrides,

    pub font: FontChoice,

    pub font_lock: bool,

    pub script_key: Option<[u8; 4]>,

    pub save_codec: Option<yu_format::yssd::BlockCodec>,

    pub with_icon: bool,

    pub patch: crate::patch::PatchSelection,

    pub translate: Option<std::path::PathBuf>,

    pub true_names: bool,

    pub movie_backend: yu_rt::event::MovieBackend,

    pub movie_external_factory: Option<yu_rt::event::MovieHostFactory>,

    pub compat: CompatMode,
}

impl Default for EngineOptions {
    fn default() -> Self {
        Self {
            render: true,
            tuning: yu_render::core::RenderTuning::default(),
            gpu_backend: GpuBackend::Auto,
            gpu_adapter: None,
            backend: Backend::Soft,
            entry: "SYSTEM_START".to_string(),
            record_events: false,
            fps: 60,
            local_time: None,
            debug_mode: false,
            screen_color: 32,
            dx_mode: 0,
            os_sound: true,
            media_readonly: false,
            reconcile: false,
            save_root: None,
            math3d_position_scale: None,
            gpu_context: None,
            font_bytes: Vec::new(),
            warm_text: false,
            path_overrides: HostPathOverrides::default(),
            font: FontChoice::Script,
            font_lock: false,
            script_key: None,
            save_codec: None,
            with_icon: false,
            patch: crate::patch::PatchSelection::default(),
            translate: None,
            true_names: false,
            movie_backend: yu_rt::event::MovieBackend::Auto,
            movie_external_factory: None,
            compat: CompatMode::Auto,
        }
    }
}

impl EngineOptions {
    pub fn frame_ms(&self) -> u32 {
        match 1000u32.checked_div(self.fps) {
            Some(value) => value.max(1),
            None => 16,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct FrameReport {
    pub frame: u64,
    pub ops: u32,
    pub skipped: u32,
    pub executed: u32,
    pub passes: u32,
    pub layers: u32,

    pub active_layers: u32,
    pub visible: u32,
    /// Time inside Vm::tick_at, including callbacks made by the VM.
    pub vm_ms: f64,
    pub tick_ms: f64,
    /// Asset scan and synchronous misses between the tick and renderer.
    pub sweep_ms: f64,
    pub render_ms: f64,
    pub capture_ms: f64,
    /// Elapsed engine time including the sweep, capture and frame bookkeeping.
    /// Platform presentation and frame pacing happen outside the engine.
    pub ms: f64,
    pub rendered: bool,
    pub drawable: bool,

    pub clock_ms: u32,

    pub lag_ms: u32,

    pub commands: u32,

    pub sound_decode_ms: f64,

    pub sound_stream_ms: f64,

    pub sound_decodes: u32,

    pub sound_stream_frames: u32,

    pub sound_underruns: u32,

    pub sound_seeks: u32,
    pub sound_slow_seeks: u32,
}

impl FrameReport {
    fn empty(frame: u64) -> Self {
        Self {
            frame,
            ..Self::default()
        }
    }
}

pub struct RenderedFrame {
    /// CPU surface. In streaming mode the current image is on the GPU.
    pub surface: Arc<Surface>,
    pub report: FrameReport,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FrameOpSummary {
    pub screen_passes: usize,
    pub offscreen_passes: usize,
    pub texture_passes: usize,
    pub layer_ops: usize,
    pub group_ops: usize,
    pub transition_ops: usize,
    pub mask_ops: usize,
    pub copy_ops: usize,
    pub image_ops: usize,

    pub image_actions: Vec<(String, usize)>,

    pub image_log_len: usize,
    pub copy_log_len: usize,

    pub top_targets: Vec<(String, usize)>,

    pub screen_layers: Vec<String>,

    pub image_chain: Vec<String>,

    pub image_log_all: Vec<String>,

    pub copy_chain: Vec<String>,

    pub sprite_layers: Vec<String>,

    pub transition_chain: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaitingTask {
    pub id: String,
    pub main: bool,
    pub script: u32,
    pub pc: u32,
    pub wait_frames: u32,
    pub deadline_ms: Option<u32>,
    pub text_rest: bool,
    pub enabled: bool,
}

#[derive(Clone, Debug, Default)]
pub struct DiagReport {
    pub frame: u64,

    pub waiting_tasks: Vec<WaitingTask>,

    pub unimplemented_cmds: Vec<(String, u64)>,

    pub script_errors: Vec<String>,

    pub diags: Vec<yu_log::Diag>,
    pub sound_layers: usize,
    pub save_slots: usize,
    pub save_reservations: usize,
    pub save_calls: u64,
    pub load_calls: u64,
    pub saveend_calls: u64,
    pub fileact_calls: u64,

    pub sound_diags_dropped: u64,
}

struct FrameDiagTotal {
    severity: &'static str,
    total: u64,
    at: Vec<yu_gfx::DiagAt>,
    at_more: u64,
}

struct Probe {
    playing: bool,

    volume: i64,

    file: Option<Vec<u8>>,

    backend: &'static str,

    info: Option<yu_rt::event::MovieAudioInfo>,

    samples: usize,

    written: Option<f64>,
}

struct MovieAudioDelta {
    pushed: u64,
    played: u64,
    dropped: u64,
    underrun: u64,
}

pub fn frame_total_to_diag(frame_diag: &yu_gfx::FrameDiag) -> yu_log::Diag {
    let severity = yu_log::Severity::parse_str(frame_diag.severity).unwrap_or(yu_log::Severity::Recoverable);
    let where_ = match frame_diag.at.first() {
        Some(at) => yu_log::Loc::script(at.script.clone(), None, at.pc, at.cmd.clone()),
        None => yu_log::Loc::None,
    };
    let detail = if frame_diag.command.is_empty() {
        frame_diag.detail.clone()
    } else {
        format!("{}: {}", frame_diag.command, frame_diag.detail)
    };
    yu_log::Diag::from_fields(yu_log::DiagFields {
        code: std::borrow::Cow::Owned(frame_diag.code.clone()),
        severity,
        boundary: yu_log::Boundary::Domain,
        where_,
        detail,
        causes: Vec::new(),
    })
}

enum Renderer {
    Soft(SoftRenderer),
    Wgpu {
        renderer: Box<WgpuRenderer>,

        check: Option<SoftRenderer>,

        configured: bool,
    },
}

impl Renderer {
    fn backend_name(&self) -> &'static str {
        match self {
            Renderer::Soft(_) => "soft",
            Renderer::Wgpu { .. } => "wgpu",
        }
    }

    fn is_wgpu(&self) -> bool {
        match self {
            Renderer::Soft(_) => false,
            Renderer::Wgpu { .. } => true,
        }
    }

    fn reset(&mut self) {
        match self {
            Renderer::Soft(renderer) => renderer.reset(),
            Renderer::Wgpu { renderer, check, .. } => {
                renderer.reset();
                if let Some(soft) = check.as_mut() {
                    soft.reset();
                }
            }
        }
    }

    fn preload_assets(&mut self, keys: &[Vec<u8>]) -> (u64, u64) {
        match self {
            Renderer::Soft(renderer) => renderer.preload_assets(keys),
            Renderer::Wgpu { renderer, .. } => renderer.preload_assets(keys),
        }
    }

    fn asset_cached(&self, key: &[u8]) -> bool {
        match self {
            Renderer::Soft(renderer) => renderer.asset_cached(key),
            Renderer::Wgpu { renderer, .. } => renderer.asset_cached(key),
        }
    }

    fn prefetch_assets(&mut self, keys: &[Vec<u8>]) -> u64 {
        match self {
            Renderer::Soft(renderer) => renderer.prefetch_assets(keys),
            Renderer::Wgpu { renderer, .. } => renderer.prefetch_assets(keys),
        }
    }

    fn prefetch_enabled(&self) -> bool {
        match self {
            Renderer::Soft(renderer) => renderer.prefetch_enabled(),
            Renderer::Wgpu { renderer, .. } => renderer.prefetch_enabled(),
        }
    }

    fn add_font_bytes(&mut self, bytes: &[Vec<u8>]) {
        match self {
            Renderer::Soft(renderer) => renderer.text_composer().add_font_bytes(bytes),
            Renderer::Wgpu { renderer, check, .. } => {
                renderer.text_composer().add_font_bytes(bytes);
                if let Some(soft) = check.as_mut() {
                    soft.text_composer().add_font_bytes(bytes);
                }
            }
        }
    }

    pub fn warm_text(&mut self) {
        match self {
            Renderer::Soft(renderer) => renderer.warm_text(),
            Renderer::Wgpu { renderer, check, .. } => {
                renderer.warm_text();
                if let Some(soft) = check.as_mut() {
                    soft.warm_text();
                }
            }
        }
    }

    #[must_use]
    pub fn font_summary(&self) -> Option<&str> {
        match self {
            Renderer::Soft(renderer) => renderer.font_summary(),
            Renderer::Wgpu { renderer, .. } => renderer.font_summary(),
        }
    }

    #[must_use]
    pub fn glyph_cache_stats(&self) -> Option<yu_font::CacheStats> {
        match self {
            Renderer::Soft(renderer) => renderer.glyph_cache_stats(),
            Renderer::Wgpu { renderer, check, .. } => renderer
                .glyph_cache_stats()
                .or_else(|| check.as_ref().and_then(|soft| soft.glyph_cache_stats())),
        }
    }

    fn force_font(&self) -> Option<&str> {
        match self {
            Renderer::Soft(renderer) => renderer.force_font(),
            Renderer::Wgpu { renderer, .. } => renderer.force_font(),
        }
    }

    fn set_force_font(&mut self, family: Option<String>) {
        match self {
            Renderer::Soft(renderer) => renderer.set_force_font(family),
            Renderer::Wgpu { renderer, .. } => renderer.set_force_font(family),
        }
    }

    fn set_default_font(&mut self, family: Option<String>) {
        match self {
            Renderer::Soft(renderer) => renderer.text_composer().set_default_font(family),
            Renderer::Wgpu { renderer, check, .. } => {
                renderer.text_composer().set_default_font(family.clone());
                if let Some(soft) = check.as_mut() {
                    soft.text_composer().set_default_font(family);
                }
            }
        }
    }

    fn host_default_cp932(&mut self) -> Option<Vec<u8>> {
        match self {
            Renderer::Soft(renderer) => renderer.text_composer().host_default_cp932(),
            Renderer::Wgpu { renderer, .. } => renderer.text_composer().host_default_cp932(),
        }
    }

    fn engine_default_names_cp932(&mut self) -> Vec<Vec<u8>> {
        match self {
            Renderer::Soft(renderer) => renderer.text_composer().engine_default_names_cp932(),
            Renderer::Wgpu { renderer, .. } => renderer.text_composer().engine_default_names_cp932(),
        }
    }

    fn set_text_tunnel(&mut self, tunnel: Option<yu_format::text::TunnelTable>) {
        match self {
            Renderer::Soft(renderer) => renderer.text_composer().set_tunnel(tunnel),
            Renderer::Wgpu { renderer, check, .. } => {
                renderer.text_composer().set_tunnel(tunnel.clone());
                if let Some(soft) = check.as_mut() {
                    soft.text_composer().set_tunnel(tunnel);
                }
            }
        }
    }

    fn set_text_transform(&mut self, transform: std::sync::Arc<yu_format::text::TextTransform>) {
        match self {
            Renderer::Soft(renderer) => renderer.text_composer().set_transform(Some(transform)),
            Renderer::Wgpu { renderer, check, .. } => {
                renderer.text_composer().set_transform(Some(transform.clone()));
                if let Some(soft) = check.as_mut() {
                    soft.text_composer().set_transform(Some(transform));
                }
            }
        }
    }

    fn textures_mut(&mut self) -> &mut TextureStore {
        match self {
            Renderer::Soft(renderer) => renderer.textures_mut(),
            Renderer::Wgpu { renderer, .. } => renderer.textures_mut(),
        }
    }

    fn font_families(&mut self) -> Vec<Vec<u8>> {
        match self {
            Renderer::Soft(renderer) => renderer.text_composer().catalog_cp932(),
            Renderer::Wgpu { renderer, .. } => renderer.text_composer().catalog_cp932(),
        }
    }

    fn render(
        &mut self,
        frame: &CompositorFrame,
    ) -> Result<(Arc<Surface>, Arc<RenderReport>, Option<(u64, u32, u32)>), Failure> {
        match self {
            Renderer::Soft(renderer) => {
                let out = renderer.render_frame(frame);
                Ok((out.surface, Arc::new(out.report), None))
            }
            Renderer::Wgpu { renderer, check, .. } => {
                if check.is_none() {
                    let streaming = renderer
                        .render_frame_streaming(frame)
                        .map_err(|d| Failure::runtime(format!("wgpu render failed: {d}")))?;
                    let screen = Some((streaming.screen_id, streaming.screen_width, streaming.screen_height));
                    return Ok((streaming.surface, Arc::new(streaming.report), screen));
                }

                let out = renderer
                    .render_frame(frame)
                    .map_err(|d| Failure::runtime(format!("wgpu render failed: {d}")))?;
                if let Some(soft) = check.as_mut() {
                    let soft_out = soft.render_frame(frame);
                    compare_reports(&soft_out.report, &out.report)?;
                    *check = None;
                }
                Ok((out.surface, Arc::new(out.report), None))
            }
        }
    }
}

const SUBTITLE_KEY: &[u8] = b":subtitle/current";

pub struct Engine {
    project: Project,
    opts: EngineOptions,

    identity: crate::identity::Identity,

    uif: Option<crate::uif::UifProfile>,
    vm: Option<Vm>,
    state: Option<Rc<RefCell<GfxState>>>,

    text_applied: usize,
    text_page_seq: u64,
    text_layer_seq: Vec<u8>,

    sound: Option<Arc<Mutex<SoundState>>>,

    save_host: Option<SaveHost>,

    sound_diags: Vec<yu_log::Diag>,

    sound_diags_dropped: u64,

    drained_diags: u64,

    frame_diag_totals: BTreeMap<(String, String, String), FrameDiagTotal>,

    audio: Option<Box<dyn AudioOut>>,

    movie_audio_buf: Vec<i16>,

    movie_audio_file: Option<Vec<u8>>,

    movie_audio_samples: u64,

    movie_audio_track: bool,

    movie_audio_born: bool,

    movie_audio_rate_pending: bool,

    movie_audio_silent_ticks: u32,

    movie_audio_stats_base: yu_sound::movie::MovieAudioStats,

    movie_audio_silent_warned: bool,

    movie_clock: Option<(f64, u64, f64)>,

    clock: RealtimeClock,

    last_clock_drop_ms: u32,
    renderer: Renderer,

    last_render_out: Option<(Arc<Surface>, Arc<RenderReport>, Option<(u64, u32, u32)>)>,
    prefetch_scripts: Vec<u32>,
    prefetch_scripts_scratch: Vec<u32>,
    viewport: Viewport,
    frame: u64,
    timeline: InputTimeline,
    held: BTreeSet<String>,

    pressed_for: std::collections::BTreeMap<String, u64>,

    deferred_release: BTreeSet<String>,

    pulses: BTreeSet<String>,
    cursor: (i64, i64),
    last_frame: Option<CompositorFrame>,
    last_frame_revision: u64,
    // Movie/subtitle pixels can change while the layer key and geometry stay equal.
    redraw_pending: bool,
    last_surface: Option<Arc<Surface>>,

    last_screen: Option<(u64, u32, u32)>,
    last_report: FrameReport,
    last_render: Option<Arc<RenderReport>>,

    last_capture_ms: f64,

    last_frame_build_ms: f64,

    last_preload_ms: f64,
    last_preload_assets: u64,
    last_preload_errors: u64,
    tick_history: VecDeque<f64>,
    render_history: VecDeque<f64>,
    boot_ms: f64,
    events_drained: u64,

    main_finished: bool,

    restart_requested: bool,

    exited: bool,

    suspended: bool,

    capture_bridge: Option<crate::capture::SharedCapture>,

    subtitles: Option<crate::subtitles::SubtitleStore>,
    subtitles_checked: bool,

    subtitle_raster: Option<crate::subtitles::SubtitleRasterizer>,
    subtitle_raster_failed: bool,

    subtitle_current: Option<(Vec<u8>, usize)>,

    last_movie_av_clock: Option<u64>,
}

impl Engine {
    pub fn set_render_enabled(&mut self, enabled: bool) {
        self.opts.render = enabled;
    }

    pub fn new(mut project: Project, mut opts: EngineOptions) -> CliResult<Self> {
        let boot_started = Instant::now();

        if opts.translate.is_some() {
            opts.tuning.font_fallback = true;
        }

        let samples = TextureSamples::default();
        let requested_compat = opts.compat;
        let (boot_bundle, resolved_compat) = match requested_compat {
            CompatMode::Auto => {
                project.set_checksum_policy(CompatMode::Strict.checksum_policy());
                match boot(&project, &opts, &samples) {
                    Ok(bundle) => (bundle, CompatMode::Strict),
                    Err(strict_failure) => {
                        log::warn!(
                            target: "yu-kernel",
                            "[boot] compat-mode=auto: strict startup failed; retrying loose: {strict_failure}"
                        );
                        project.set_checksum_policy(CompatMode::Loose.checksum_policy());
                        match boot(&project, &opts, &samples) {
                            Ok(bundle) => (bundle, CompatMode::Loose),
                            Err(loose_failure) => {
                                return Err(Failure::new(
                                    strict_failure.exit,
                                    format!(
                                        "compat mode auto: both strict and loose startup failed\n\
                                         严格: {strict_failure}\n\
                                         宽松: {loose_failure}"
                                    ),
                                ));
                            }
                        }
                    }
                }
            }
            mode => {
                project.set_checksum_policy(mode.checksum_policy());
                (boot(&project, &opts, &samples)?, mode)
            }
        };
        opts.compat = resolved_compat;
        log::info!(
            target: "yu-kernel",
            "[boot] compat-mode: requested={} resolved={} checksum-policy={:?}",
            requested_compat.as_str(),
            resolved_compat.as_str(),
            project.checksum_policy()
        );
        let BootBundle {
            mut vm,
            state,
            sound,
            save_host,
            viewport,
            probe_order,
            mut capture_bridge,
            identity,
            display,
            patch_font,
            uif,
            font_fallback,
        } = boot_bundle;

        if font_fallback {
            opts.tuning.font_fallback = true;
            log::info!(
                target: "yu-font",
                "[patch] non-CP932 patch route: enabling per-glyph missing-glyph fallback"
            );
        }

        if let Some(font) = patch_font.as_ref() {
            apply_patch_font(&mut opts, font)?;
        }

        if opts.tuning.vm_profile {
            vm.set_command_profile(true);
            vm.set_command_profile_sample(1);
            log::warn!(target: "yu-kernel", "[boot] VM opcode profiling ON");
        }
        let boot_ms = boot_started.elapsed().as_secs_f64() * 1000.0;

        let renderer_started = Instant::now();
        let store = TextureStore::new_with_tuning(Box::new(project.mount()?), CODEC, probe_order.clone(), opts.tuning)
            .with_samples(samples);
        let mut renderer = match opts.backend {
            Backend::Soft => Renderer::Soft(SoftRenderer::new_with_tuning(store, opts.tuning)),
            Backend::Wgpu => {
                let wgpu = match &opts.gpu_context {
                    Some(context) => WgpuRenderer::new_with_context_and_tuning(store, context.clone(), opts.tuning),
                    None => {
                        let device = device_options(&opts);
                        WgpuRenderer::new_with_options_and_tuning(store, &device, opts.tuning)
                    }
                }
                .map_err(|d| {
                    Failure::runtime(format!(
                        "wgpu init failed: {d}; try --wgpu-backend/--wgpu-adapter, or switch to --backend soft"
                    ))
                })?;
                let configured = opts.reconcile;
                let check = if opts.reconcile {
                    let store =
                        TextureStore::new_with_tuning(Box::new(project.mount()?), CODEC, probe_order, opts.tuning);
                    Some(SoftRenderer::new_with_tuning(store, opts.tuning))
                } else {
                    None
                };
                Renderer::Wgpu {
                    renderer: Box::new(wgpu),
                    check,
                    configured,
                }
            }
        };
        if let Some(bridge) = capture_bridge.as_mut() {
            match &renderer {
                Renderer::Wgpu { renderer, .. } => {
                    bridge.set_source(renderer.snapshot_source());
                    bridge.set_eager(false);
                }
                Renderer::Soft(_) => bridge.set_eager(true),
            }
        }

        if display.tunnel.is_some() {
            renderer.set_text_tunnel(display.tunnel.clone());
        }

        if let Some(transform) = display.transform.clone() {
            renderer.set_text_transform(transform);
        }

        if !opts.font_bytes.is_empty() {
            renderer.add_font_bytes(&opts.font_bytes);
        }
        let text_warm_ms = if opts.warm_text {
            let started = Instant::now();
            renderer.warm_text();
            started.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };

        match &opts.font {
            FontChoice::Script => {}
            FontChoice::Family(family) => {
                if opts.font_lock {
                    renderer.set_force_font(Some(family.clone()));
                    log::info!(
                        target: "yu-font",
                        "[font] locked by host: all FONT requests -> family \"{family}\" \
                         (script NAME/NO/BNO and in-game selection ignored)"
                    );
                } else {
                    renderer.set_default_font(Some(family.clone()));
                    log::info!(
                        target: "yu-font",
                        "[font] host default family \"{family}\" \
                         (engine-default/empty names map to it; explicit in-game choice still wins)"
                    );
                }
            }
            FontChoice::HostFont(index) => {
                let bytes = opts.font_bytes.get(*index).ok_or_else(|| {
                    Failure::runtime(format!(
                        "FontChoice::HostFont({index}) out of range: font_bytes has {} entries",
                        opts.font_bytes.len()
                    ))
                })?;
                let family = yu_font::families_from_bytes(bytes).into_iter().next().ok_or_else(|| {
                    Failure::runtime(format!(
                        "font_bytes[{index}] has no usable family (fontdb did not recognize it)"
                    ))
                })?;
                if opts.font_lock {
                    renderer.set_force_font(Some(family.clone()));
                    log::info!(
                        target: "yu-font",
                        "[font] locked by host: font_bytes[{index}] -> family \"{family}\""
                    );
                } else {
                    renderer.set_default_font(Some(family.clone()));
                    log::info!(
                        target: "yu-font",
                        "[font] host default from font_bytes[{index}] -> family \"{family}\""
                    );
                }
            }
        }

        {
            let families = renderer.font_families();
            let default_name = renderer.host_default_cp932();
            let mut engine_families = renderer.engine_default_names_cp932();
            for name in yu_font::ENGINE_DEFAULT_FAMILIES {
                let Ok(bytes) = yu_format::Codec::Cp932.encode(name, b"fontlist") else {
                    continue;
                };
                if !bytes.is_empty() && !engine_families.contains(&bytes) {
                    engine_families.push(bytes);
                }
            }

            for name in ["MS Gothic", "MS PGothic", "MS Mincho", "MS PMincho"] {
                let Ok(bytes) = yu_format::Codec::Cp932.encode(name, b"fontlist") else {
                    continue;
                };
                if !bytes.is_empty() && !engine_families.contains(&bytes) {
                    engine_families.push(bytes);
                }
            }
            log::info!(
                target: "yu-font",
                "[font] host font list for FONTINFO: {} entries ({})",
                families.len(),
                if opts.font_lock {
                    "font lock: in-game selection ignored"
                } else {
                    "in-game selector enabled"
                }
            );
            let mut state = state.borrow_mut();
            state.set_font_families(families);
            state.set_font_selection_meta(default_name, engine_families);
        }
        log::info!(
            target: "yu-cli::engine",
            "startup: boot={boot_ms:.1}ms renderer={:.1}ms text_warm={text_warm_ms:.1}ms total={:.1}ms",
            renderer_started.elapsed().as_secs_f64() * 1000.0,
            boot_started.elapsed().as_secs_f64() * 1000.0
        );

        Ok(Self {
            project,
            opts,
            identity,
            uif,
            vm: Some(vm),
            state: Some(state),
            text_applied: 0,
            text_page_seq: 0,
            text_layer_seq: Vec::new(),
            sound,
            save_host,
            sound_diags: Vec::new(),
            sound_diags_dropped: 0,
            drained_diags: 0,
            frame_diag_totals: BTreeMap::new(),
            audio: None,
            movie_audio_buf: Vec::new(),
            movie_audio_file: None,
            movie_audio_samples: 0,
            movie_audio_track: false,
            movie_audio_born: false,
            movie_audio_rate_pending: false,
            movie_audio_silent_ticks: 0,
            movie_audio_stats_base: yu_sound::movie::MovieAudioStats::default(),
            movie_audio_silent_warned: false,
            movie_clock: None,
            subtitles: None,
            subtitles_checked: false,
            subtitle_raster: None,
            subtitle_raster_failed: false,
            subtitle_current: None,
            last_movie_av_clock: None,
            clock: RealtimeClock::new(Instant::now()),
            last_clock_drop_ms: 0,
            renderer,
            last_render_out: None,
            prefetch_scripts: Vec::new(),
            prefetch_scripts_scratch: Vec::new(),
            viewport,
            frame: 0,
            timeline: InputTimeline::new(),
            held: BTreeSet::new(),
            pressed_for: std::collections::BTreeMap::new(),
            deferred_release: BTreeSet::new(),
            pulses: BTreeSet::new(),
            cursor: (0, 0),
            last_frame: None,
            last_frame_revision: 0,
            redraw_pending: false,
            last_surface: None,
            last_screen: None,
            last_report: FrameReport::empty(0),
            last_render: None,
            last_capture_ms: 0.0,
            last_frame_build_ms: 0.0,
            last_preload_ms: 0.0,
            last_preload_assets: 0,
            last_preload_errors: 0,
            tick_history: VecDeque::with_capacity(120),
            render_history: VecDeque::with_capacity(120),
            boot_ms,
            events_drained: 0,
            main_finished: false,
            restart_requested: false,
            exited: false,
            suspended: false,
            capture_bridge,
        })
    }

    pub fn attach_audio(&mut self, mut audio: Box<dyn AudioOut>) {
        if let Some(sound) = &self.sound {
            audio.attach(Arc::clone(sound));
        }
        self.audio = Some(audio);
    }

    pub fn viewport(&self) -> Viewport {
        self.viewport
    }

    pub fn warm_text(&mut self) {
        self.renderer.warm_text();
    }

    #[must_use]
    pub fn font_summary(&self) -> Option<&str> {
        self.renderer.font_summary()
    }

    #[must_use]
    pub fn glyph_cache_stats(&self) -> Option<yu_font::CacheStats> {
        self.renderer.glyph_cache_stats()
    }

    #[must_use]
    pub fn forced_font(&self) -> Option<&str> {
        self.renderer.force_font()
    }

    pub fn set_force_font(&mut self, family: Option<String>) {
        self.renderer.set_force_font(family);
    }

    pub fn set_default_font(&mut self, family: Option<String>) {
        self.renderer.set_default_font(family);
    }

    pub fn entry(&self) -> &str {
        &self.opts.entry
    }

    pub fn identity(&self) -> &crate::identity::Identity {
        &self.identity
    }

    #[must_use]
    pub fn uif_profile(&self) -> Option<&crate::uif::UifProfile> {
        self.uif.as_ref()
    }

    #[must_use]
    pub fn window_title(&self) -> String {
        let Some(uif) = self.uif.as_ref() else {
            return self.identity.window_title();
        };
        if let Some(title) = uif.window_title.as_deref() {
            return title.to_string();
        }
        let display = uif.apply_ui(self.identity.display_title());
        self.identity.window_title_for(&display)
    }

    pub fn backend(&self) -> &'static str {
        self.renderer.backend_name()
    }

    pub fn movie_active(&self) -> bool {
        self.vm.as_ref().is_some_and(|vm| vm.movie_mode())
    }

    pub fn movie_backend_active(&mut self) -> &'static str {
        match self.vm.as_mut().and_then(|vm| vm.movie_host_mut()) {
            Some(host) => host.backend_label(),
            None => "none",
        }
    }

    pub fn wgpu_renderer(&self) -> Option<&WgpuRenderer> {
        match &self.renderer {
            Renderer::Wgpu { renderer, .. } => Some(renderer),
            Renderer::Soft(_) => None,
        }
    }

    pub fn wgpu_renderer_mut(&mut self) -> Option<&mut WgpuRenderer> {
        match &mut self.renderer {
            Renderer::Wgpu { renderer, .. } => Some(renderer),
            Renderer::Soft(_) => None,
        }
    }

    pub fn project(&self) -> &Project {
        &self.project
    }

    pub fn frame(&self) -> u64 {
        self.frame
    }

    pub fn boot_ms(&self) -> f64 {
        self.boot_ms
    }

    pub fn events_drained(&self) -> u64 {
        self.events_drained
    }

    pub fn events_dropped(&self) -> u64 {
        self.vm.as_ref().map(|vm| vm.events_dropped()).unwrap_or(0)
    }

    pub fn last_report(&self) -> &FrameReport {
        &self.last_report
    }

    /// Last CPU surface. In streaming mode call refresh_screen_surface first
    /// to replace the reusable fallback with the current pixels.
    pub fn last_surface(&self) -> Option<&Surface> {
        self.last_surface.as_deref()
    }

    /// Shared form of last_surface, with the same streaming refresh requirement.
    #[must_use]
    pub fn last_surface_shared(&self) -> Option<Arc<Surface>> {
        self.last_surface.as_ref().map(Arc::clone)
    }

    pub fn display_json(&self) -> Option<String> {
        self.last_frame.as_ref().map(json::to_display_json)
    }

    pub fn last_frame(&self) -> Option<&CompositorFrame> {
        self.last_frame.as_ref()
    }

    pub fn render_report(&self) -> Option<&RenderReport> {
        self.last_render.as_deref()
    }

    pub fn capture_ms(&self) -> f64 {
        self.last_capture_ms
    }

    pub fn gpu_resource_counts(&self) -> Option<(usize, usize, usize)> {
        match &self.renderer {
            Renderer::Wgpu { renderer, .. } => Some(renderer.resource_counts()),
            Renderer::Soft(_) => None,
        }
    }

    pub fn target_bytes(&self) -> Option<usize> {
        match &self.renderer {
            Renderer::Wgpu { renderer, .. } => Some(renderer.target_bytes()),
            Renderer::Soft(_) => None,
        }
    }

    pub fn frame_build_ms(&self) -> f64 {
        self.last_frame_build_ms
    }

    pub fn preload_ms(&self) -> f64 {
        self.last_preload_ms
    }

    pub fn preload_counts(&self) -> (u64, u64) {
        (self.last_preload_assets, self.last_preload_errors)
    }

    pub fn frame_op_summary(&self, top: usize) -> Option<FrameOpSummary> {
        let frame = self.last_frame.as_ref()?;
        let mut summary = FrameOpSummary::default();
        let mut targets: BTreeMap<String, usize> = BTreeMap::new();
        let mut screen_layers: Vec<String> = Vec::new();
        let mut image_chain: Vec<String> = Vec::new();
        let mut copy_chain: Vec<String> = Vec::new();
        let mut image_actions: BTreeMap<String, usize> = BTreeMap::new();

        let mut sprite_layers: Vec<String> = Vec::new();
        for layer in &frame.layers {
            let name = layer.id.display();
            if !name.contains("SPL") {
                continue;
            }
            let tex = match &layer.texture {
                yu_gfx::TextureRef::Asset(key) => format!("asset:{}", String::from_utf8_lossy(key)),
                yu_gfx::TextureRef::Snapshot(id) => format!("snap:{}", id.0),
                yu_gfx::TextureRef::SolidBlack1x1 => "solid1x1".to_string(),
                yu_gfx::TextureRef::Offscreen(id) => format!("off:{}", id.display()),
                yu_gfx::TextureRef::Movie { frame, .. } => format!("movie:{frame}"),
                yu_gfx::TextureRef::None => "none".to_string(),
            };
            sprite_layers.push(format!(
                "{name} a={} vis={} xy=({:.1},{:.1}) tex={} fill={:?} size={:?}",
                layer.alpha,
                layer.visible,
                layer.transform.x,
                layer.transform.y,
                tex,
                layer.fill.map(|p| (p[0], p[1], p[2], p[3])),
                layer.image_size().map(|s| (s.width, s.height)),
            ));
        }
        for pass in &frame.passes {
            let on_screen = matches!(&pass.target, PassTarget::Screen);
            match &pass.target {
                PassTarget::Screen => summary.screen_passes += 1,
                PassTarget::Offscreen(_) => summary.offscreen_passes += 1,
                PassTarget::Texture(_) => summary.texture_passes += 1,
            }
            for op in &pass.ops {
                let target = match op {
                    Op::Layer(layer) => {
                        summary.layer_ops += 1;
                        if on_screen {
                            let tex = match &layer.texture {
                                yu_gfx::TextureRef::Asset(key) => {
                                    format!("asset:{}", String::from_utf8_lossy(key))
                                }
                                yu_gfx::TextureRef::Snapshot(id) => format!("snap:{}", id.0),
                                yu_gfx::TextureRef::SolidBlack1x1 => "solid1x1".to_string(),
                                yu_gfx::TextureRef::Offscreen(id) => {
                                    format!("off:{}", id.display())
                                }
                                yu_gfx::TextureRef::Movie { frame, .. } => {
                                    format!("movie:{frame}")
                                }
                                yu_gfx::TextureRef::None => "none".to_string(),
                            };
                            screen_layers.push(format!(
                                "{}@{}[{}]{} xy=({:.1},{:.1}) size={:?}",
                                layer.id.display(),
                                layer.alpha,
                                tex,
                                if layer.fill.is_some() { "+fill" } else { "" },
                                layer.transform.x,
                                layer.transform.y,
                                layer.image_size().map(|s| (s.width, s.height))
                            ));
                        }
                        layer.id.display()
                    }
                    Op::Group(group) => {
                        summary.group_ops += 1;
                        group.layer.id.display()
                    }
                    Op::Transition(transition) => {
                        summary.transition_ops += 1;
                        summary.transition_chain.push(format!(
                            "{} from={:?} to={:?} fade={:.1} t={} ta={} tid={} from_layer={:?} to_layer={:?}",
                            transition.layer.id.display(),
                            transition.from,
                            transition.to,
                            transition.fade,
                            transition.t,
                            transition.ta,
                            transition
                                .tid
                                .as_ref()
                                .map(|t| t.display())
                                .unwrap_or_else(|| "<none>".into()),
                            transition.from_layer.as_ref().map(|l| l.display()),
                            transition.to_layer.as_ref().map(|l| l.display()),
                        ));
                        transition.layer.id.display()
                    }
                    Op::Mask(mask) => {
                        summary.mask_ops += 1;
                        mask.layer.id.display()
                    }
                    Op::Copy(copy) => {
                        summary.copy_ops += 1;
                        copy_chain.push(format!("{:?}→{} {:?}", copy.source, copy.dest.display(), copy.kind));
                        copy.dest.display()
                    }
                    Op::Image(image) => {
                        summary.image_ops += 1;
                        *image_actions.entry(image.action.name().to_string()).or_insert(0) += 1;
                        image_chain.push(format!(
                            "{}→{}{}{}{}{}",
                            image.source.display(),
                            image
                                .target
                                .as_ref()
                                .map(|t| t.display())
                                .unwrap_or_else(|| "(in-place)".to_string()),
                            image.action.name(),
                            image
                                .source2
                                .as_ref()
                                .map(|t| format!(" ID2={}", t.display()))
                                .unwrap_or_default(),
                            image
                                .set
                                .as_ref()
                                .and_then(|v| v.as_int())
                                .map(|v| format!(" set={v}"))
                                .unwrap_or_default(),
                            match (image.sx, image.sy) {
                                (Some(w), Some(h)) => format!(" sx={w:.0} sy={h:.0}"),
                                (Some(w), None) => format!(" sx={w:.0}"),
                                (None, Some(h)) => format!(" sy={h:.0}"),
                                (None, None) => String::new(),
                            }
                            .to_string()
                                + &match (image.x, image.y, image.x2, image.y2) {
                                    (Some(x), Some(y), Some(x2), Some(y2)) => {
                                        format!(" x={x:.1} y={y:.1} x2={x2:.1} y2={y2:.1}")
                                    }
                                    _ => String::new(),
                                }
                        ));
                        image.target.as_ref().unwrap_or(&image.source).display()
                    }
                };
                *targets.entry(target).or_insert(0) += 1;
            }
        }
        let mut rows: Vec<(String, usize)> = targets.into_iter().collect();
        rows.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        rows.truncate(top);
        summary.top_targets = rows;
        summary.screen_layers = screen_layers;
        summary.image_chain = image_chain;
        summary.copy_chain = copy_chain;
        summary.sprite_layers = sprite_layers;
        let mut actions: Vec<(String, usize)> = image_actions.into_iter().collect();
        actions.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        summary.image_actions = actions;
        if let Some(state) = &self.state {
            let state = state.borrow();
            summary.image_log_len = state.images().len();
            summary.copy_log_len = state.copies().len();
        }
        summary.image_log_all = self
            .state
            .as_ref()
            .map(|state| {
                state
                    .borrow()
                    .images()
                    .iter()
                    .map(|op| {
                        format!(
                            "seq={} {}→{} {} set={:?} set2={:?} sx={:?} sy={:?} region=({:?},{:?},{:?},{:?}) status={:?}",
                            op.seq,
                            op.source.display(),
                            op.target
                                .as_ref()
                                .map(|t| t.display())
                                .unwrap_or_else(|| "(in-place)".into()),
                            op.action.name(),
                            op.set.as_ref().and_then(|v| v.as_int()),
                            op.set2.as_ref().and_then(|v| v.as_int()),
                            op.sx,
                            op.sy,
                            op.x,
                            op.y,
                            op.x2,
                            op.y2,
                            op.status
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        Some(summary)
    }

    pub fn render_phases(&self) -> Option<RenderPhases> {
        if !self.last_report.rendered {
            return None;
        }
        match &self.renderer {
            Renderer::Wgpu { renderer, .. } => Some(renderer.render_phases()),
            Renderer::Soft(_) => None,
        }
    }

    pub fn wgpu_reconciled(&self) -> Option<bool> {
        match &self.renderer {
            Renderer::Wgpu { check, configured, .. } => {
                if !*configured {
                    return None;
                }
                Some(check.is_none())
            }
            Renderer::Soft(_) => None,
        }
    }

    pub fn textures_cached(&self) -> usize {
        match &self.renderer {
            Renderer::Soft(r) => r.textures().cache_len(),
            Renderer::Wgpu { renderer, .. } => renderer.textures().cache_len(),
        }
    }

    pub fn textures_decoded(&self) -> usize {
        match &self.renderer {
            Renderer::Soft(r) => r.textures().decoded_count() as usize,
            Renderer::Wgpu { renderer, .. } => renderer.textures().decoded_count() as usize,
        }
    }

    pub fn texture_cache_bytes(&self) -> (usize, u64) {
        match &self.renderer {
            Renderer::Soft(r) => {
                let store = r.textures();
                (store.resident_bytes(), store.evicted_count())
            }
            Renderer::Wgpu { renderer, .. } => {
                let store = renderer.textures();
                (store.resident_bytes(), store.evicted_count())
            }
        }
    }

    pub fn tick_avg_ms(&self) -> f64 {
        average(&self.tick_history)
    }

    pub fn render_avg_ms(&self) -> f64 {
        average(&self.render_history)
    }

    pub fn tick(&mut self) -> CliResult<RenderedFrame> {
        let now_ms = (self.frame as u32).saturating_mul(self.opts.frame_ms());
        self.last_clock_drop_ms = 0;

        if let Some(vm) = self.vm.as_mut() {
            vm.set_live_clock(None);
        }
        self.tick_inner(now_ms, 0)
    }

    pub fn tick_realtime(&mut self) -> CliResult<RenderedFrame> {
        self.tick_realtime_at(Instant::now())
    }

    pub fn tick_realtime_at(&mut self, now: Instant) -> CliResult<RenderedFrame> {
        let (now_ms, delta_ms, dropped_ms) = self.clock.advance(now);
        self.last_clock_drop_ms = dropped_ms;
        if dropped_ms > 0 && (self.clock.dropped_frames <= 3 || self.clock.dropped_frames % 600 == 0) {
            log::warn!(
                target: "yu-cli::engine",
                "[clock] explicit max_step cap dropped {dropped_ms}ms this frame; {}ms / {} frames total —— \
                 this path lets animation fall behind real time; debug only",
                self.clock.dropped_total_ms,
                self.clock.dropped_frames
            );
        }

        if let Some(vm) = self.vm.as_mut() {
            vm.set_live_clock(Some(HostClock::new(now, now_ms)));
        }
        let result = self.tick_inner(now_ms, delta_ms);
        self.timeline.prune_before(self.frame);
        result
    }

    pub fn reset_realtime_clock(&mut self) {
        self.clock.reset(Instant::now());
    }

    pub fn set_max_step_ms(&mut self, ms: u32) {
        self.clock.cap_ms = Some(ms.max(1));
    }

    pub fn clear_max_step_ms(&mut self) {
        self.clock.cap_ms = None;
    }

    pub fn max_step_ms(&self) -> u32 {
        self.clock.cap_ms.unwrap_or(0)
    }

    pub fn clock_dropped_ms(&self) -> u64 {
        self.clock.dropped_total_ms
    }

    pub fn set_pump_cap(&mut self, cap: Option<usize>) {
        if let Some(vm) = self.vm.as_mut() {
            vm.set_pump_cap(cap);
        }
    }

    fn tick_inner(&mut self, now_ms: u32, _audio_delta_ms: u32) -> CliResult<RenderedFrame> {
        let vm = self.vm.as_mut().ok_or_else(|| Failure::runtime("engine not started"))?;
        let tick_started = Instant::now();

        if self.renderer.prefetch_enabled() {
            vm.active_script_ids(&mut self.prefetch_scripts_scratch);
            if self.frame % 60 == 0 || self.prefetch_scripts_scratch != self.prefetch_scripts {
                std::mem::swap(&mut self.prefetch_scripts, &mut self.prefetch_scripts_scratch);
                let keys = vm.prefetch_declarations(self.opts.tuning.prefetch_window);
                if !keys.is_empty() {
                    let queued = self.renderer.prefetch_assets(&keys);
                    if queued > 0 && self.opts.tuning.asset_timing {
                        log::warn!(
                            target: "yu-engine",
                            "[prefetch] frame={} candidates={} queued={}",
                            self.frame.wrapping_add(1),
                            keys.len(),
                            queued
                        );
                    }
                }
            }
        }

        {
            let layer = vm.text_layer_id().to_vec();
            let size = self.state.as_ref().and_then(|state| {
                if layer.is_empty() {
                    None
                } else {
                    state.borrow().text_layer_surface(&layer)
                }
            });
            vm.set_text_window(size);
        }
        let vm_started = tick_started.elapsed();
        let chain = vm.tick_at(now_ms, &self.timeline);

        let t_vm = tick_started.elapsed();
        let vm_ms = (t_vm - vm_started).as_secs_f64() * 1000.0;
        if self.renderer.prefetch_enabled() {
            vm.active_script_ids(&mut self.prefetch_scripts_scratch);
            if self.prefetch_scripts_scratch != self.prefetch_scripts {
                std::mem::swap(&mut self.prefetch_scripts, &mut self.prefetch_scripts_scratch);
                let keys = vm.prefetch_declarations(self.opts.tuning.prefetch_window);
                if !keys.is_empty() {
                    let queued = self.renderer.prefetch_assets(&keys);
                    if queued > 0 && self.opts.tuning.asset_timing {
                        log::warn!(
                            target: "yu-engine",
                            "[prefetch] frame={} candidates={} queued={}",
                            self.frame.wrapping_add(1),
                            keys.len(),
                            queued
                        );
                    }
                }
            }
        }
        let commands_pumped = chain.commands_pumped;
        self.main_finished |= chain.main_finished;
        if let Some(exit) = chain.program_exit {
            self.main_finished = true;
            self.restart_requested = exit.restart;
            self.exited = true;
        }
        let mut sound_stats = yu_sound::DecodeStats::default();
        if let Some(sound) = &self.sound {
            let mut guard = sound.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            sound_stats = guard.take_decode_stats();
            let mut fresh = guard.take_diags();
            self.sound_diags.append(&mut fresh);
            if self.sound_diags.len() > SOUND_DIAG_CAP {
                let drop = self.sound_diags.len() / 2;
                self.sound_diags.drain(..drop);
                self.sound_diags_dropped += drop as u64;
            }
        }
        self.frame = self.frame.saturating_add(1);

        let events = vm.take_events();
        self.events_drained += events.len() as u64;

        let text_frame = if vm.text_output_mode() == 1 {
            let same =
                vm.text_layer_id() == self.text_layer_seq.as_slice() && vm.text_page_clear_seq() == self.text_page_seq;
            let since = if same { self.text_applied } else { 0 };
            let frame = vm.text_frame(since);
            self.text_applied = frame.total_steps;
            self.text_page_seq = frame.page_clear_seq;
            self.text_layer_seq = frame.layer_id.clone();
            Some(frame)
        } else {
            None
        };

        let warp = vm.input_state_mut().take_cursor_warp();
        let (cursor_x, cursor_y) = vm.input().cursor();
        if let Some((x, y)) = warp {
            self.cursor = (x.unwrap_or(cursor_x), y.unwrap_or(cursor_y));
            self.sync_input();
        }

        self.pulses.clear();

        if !self.deferred_release.is_empty() {
            let releases = std::mem::take(&mut self.deferred_release);
            for name in releases {
                self.held.remove(&name);
                self.pressed_for.remove(&name);
            }
            self.sync_input();
        }

        let preloads = self
            .state
            .as_ref()
            .map(|state| state.borrow_mut().take_preloads())
            .unwrap_or_default();
        if preloads.is_empty() {
            self.last_preload_ms = 0.0;
            self.last_preload_assets = 0;
            self.last_preload_errors = 0;
        } else if self.renderer.prefetch_enabled() {
            let started = Instant::now();
            let queued = self.renderer.prefetch_assets(&preloads);
            self.last_preload_ms = started.elapsed().as_secs_f64() * 1000.0;
            self.last_preload_assets = preloads.len() as u64;
            self.last_preload_errors = 0;
            if self.opts.tuning.asset_timing {
                log::warn!(
                    target: "yu-engine",
                    "[preload] frame={} async declared={} queued={} submit_ms={:.1}",
                    self.frame.wrapping_add(1),
                    preloads.len(),
                    queued,
                    self.last_preload_ms
                );
            }
        } else {
            let started = Instant::now();
            let (assets, errors) = self.renderer.preload_assets(&preloads);
            self.last_preload_ms = started.elapsed().as_secs_f64() * 1000.0;
            self.last_preload_assets = assets;
            self.last_preload_errors = errors;
            if self.opts.tuning.asset_timing {
                log::warn!(
                    target: "yu-engine",
                    "[preload] frame={} assets={} errors={} ms={:.1}",
                    self.frame.wrapping_add(1),
                    assets,
                    errors,
                    self.last_preload_ms
                );
            }
        }
        let t_after_preload = tick_started.elapsed();
        self.sync_movie_overlay(u64::from(now_ms));
        self.sync_movie_audio();
        self.sync_subtitles(u64::from(now_ms));

        let t_after_movie = tick_started.elapsed();

        {
            let state = self
                .state
                .as_ref()
                .ok_or_else(|| Failure::runtime("engine not started"))?;
            let mut gfx = state.borrow_mut();
            match text_frame {
                Some(frame) => {
                    gfx.apply_text_frame(&frame);
                }
                None => {
                    gfx.clear_text_pending();
                }
            }
        }
        let t_after_text = tick_started.elapsed();
        let build_started = Instant::now();
        let (frame, revision, reused) = {
            let gfx = self
                .state
                .as_ref()
                .ok_or_else(|| Failure::runtime("engine not started"))?
                .borrow();
            let revision = gfx.frame_revision();
            use yu_gfx::state::FrameRefresh;
            let refresh = self.last_frame.as_mut().map_or(FrameRefresh::Rebuild, |previous| {
                gfx.refresh_frame(previous, self.last_frame_revision)
            });
            let frame = if refresh == FrameRefresh::Rebuild {
                gfx.frame()
            } else {
                self.last_frame.take().expect("frame just refreshed")
            };
            (frame, revision, refresh == FrameRefresh::Unchanged)
        };
        self.last_frame_build_ms = build_started.elapsed().as_secs_f64() * 1000.0;
        let tick_ms = tick_started.elapsed().as_secs_f64() * 1000.0;
        if self.opts.tuning.tick_split && tick_ms >= 8.0 {
            log::warn!(
                target: "yu-kernel",
                "[ticksplit] frame={} total={:.1}ms vm={:.1} preload={:.1} movie={:.1} text={:.1} build={:.1} cmds={}",
                self.frame,
                tick_ms,
                vm_ms,
                (t_after_preload - t_vm).as_secs_f64() * 1e3,
                (t_after_movie - t_after_preload).as_secs_f64() * 1e3,
                (t_after_text - t_after_movie).as_secs_f64() * 1e3,
                self.last_frame_build_ms,
                commands_pumped
            );
        }
        let drawable = if reused {
            self.last_report.drawable
        } else {
            frame_has_drawable_output(&frame)
        };

        let unchanged = reused
            || self
                .last_frame
                .as_ref()
                .is_some_and(|previous| frame.same_output(previous));
        self.redraw_pending |= !unchanged;
        let will_render = (self.opts.render && self.redraw_pending) || self.last_render_out.is_none();

        let mut sweep_ms = 0.0;
        if will_render {
            let sweep_started = Instant::now();
            let mut missing_assets: Vec<Vec<u8>> = Vec::new();
            {
                let mut seen: std::collections::BTreeSet<&[u8]> = std::collections::BTreeSet::new();
                for layer in &frame.layers {
                    if let TextureRef::Asset(key) = &layer.texture {
                        if !self.renderer.asset_cached(key) && seen.insert(key.as_slice()) {
                            missing_assets.push(key.clone());
                        }
                    }
                }
                for draw in frame.text_draws.iter() {
                    let Some(image) = &draw.image else { continue };
                    if !self.renderer.asset_cached(&image.asset) && seen.insert(image.asset.as_slice()) {
                        missing_assets.push(image.asset.clone());
                    }
                }
            }
            if !missing_assets.is_empty() {
                let (assets, errors) = self.renderer.preload_assets(&missing_assets);
                let ms = sweep_started.elapsed().as_secs_f64() * 1000.0;
                self.last_preload_ms += ms;
                self.last_preload_assets += assets;
                self.last_preload_errors += errors;
                if self.opts.tuning.asset_timing {
                    log::warn!(
                        target: "yu-engine",
                        "[preload] frame={} sweep={} errors={} ms={:.1}",
                        self.frame.wrapping_add(1),
                        assets,
                        errors,
                        ms
                    );
                }
            }
            sweep_ms = sweep_started.elapsed().as_secs_f64() * 1000.0;
        }

        let render_started = Instant::now();

        let (surface, report, screen, rendered_now) = if will_render {
            let out = self.renderer.render(&frame)?;
            self.redraw_pending = false;
            self.last_render_out = Some(out.clone());
            (out.0, out.1, out.2, true)
        } else {
            (
                self.last_render_out
                    .as_ref()
                    .map(|out| out.0.clone())
                    .ok_or_else(|| Failure::runtime("no cached render output"))?,
                self.last_render_out
                    .as_ref()
                    .map(|out| Arc::clone(&out.1))
                    .ok_or_else(|| Failure::runtime("no cached render output"))?,
                self.last_render_out.as_ref().and_then(|out| out.2.clone()),
                false,
            )
        };

        if let Some(state) = &self.state {
            if rendered_now && self.renderer.is_wgpu() {
                state.borrow().commit_baked(&report.failed_targets);
            } else {
                state.borrow().discard_baked();
            }
        }
        self.last_screen = screen;
        let render_ms = render_started.elapsed().as_secs_f64() * 1000.0;
        let capture_started = Instant::now();
        if let Renderer::Wgpu { renderer, .. } = &self.renderer {
            renderer.refresh_snapshot_registry();
        }

        if let Some(bridge) = &self.capture_bridge {
            bridge.set_last_screen(Some(Arc::clone(&surface)));
        }

        if let Some(bridge) = &self.capture_bridge {
            let fresh = bridge.0.borrow_mut().observe(&frame);
            if !fresh.is_empty() {
                match &mut self.renderer {
                    Renderer::Wgpu { renderer, .. } => {
                        for id in fresh {
                            if let Some(surface) = renderer.read_snapshot(id) {
                                bridge
                                    .0
                                    .borrow_mut()
                                    .insert_mirror(id, surface.width, surface.height, surface.rgba);
                            }
                        }
                    }
                    Renderer::Soft(soft) => {
                        for id in fresh {
                            if let Some(surface) = soft.snapshot_surface(id) {
                                bridge.0.borrow_mut().insert_mirror(
                                    id,
                                    surface.width,
                                    surface.height,
                                    surface.rgba.clone(),
                                );
                            }
                        }
                    }
                }
            }
        }
        self.last_capture_ms = capture_started.elapsed().as_secs_f64() * 1000.0;

        let mut out = FrameReport {
            frame: frame.frame,
            ops: report.ops_total as u32,
            skipped: report.skipped_ops_total,
            executed: report.ops_drawn as u32,
            passes: report.passes as u32,
            layers: report.layers as u32,
            active_layers: report.active_layers as u32,
            visible: report.visible_layers as u32,
            vm_ms,
            tick_ms,
            sweep_ms,
            render_ms,
            capture_ms: self.last_capture_ms,
            ms: 0.0,
            rendered: rendered_now,
            drawable,
            clock_ms: now_ms,
            lag_ms: self.last_clock_drop_ms,
            commands: u32::try_from(commands_pumped).unwrap_or(u32::MAX),
            sound_decode_ms: sound_stats.tick_decode_us as f64 / 1000.0,
            sound_stream_ms: sound_stats.decode_us as f64 / 1000.0,
            sound_decodes: u32::try_from(sound_stats.full_decodes).unwrap_or(u32::MAX),
            sound_stream_frames: u32::try_from(sound_stats.decoded_frames).unwrap_or(u32::MAX),
            sound_underruns: u32::try_from(sound_stats.underruns).unwrap_or(u32::MAX),
            sound_seeks: u32::try_from(sound_stats.seeks).unwrap_or(u32::MAX),
            sound_slow_seeks: u32::try_from(sound_stats.slow_seeks).unwrap_or(u32::MAX),
        };
        self.accumulate_frame_diags(&frame);
        self.last_frame_revision = revision;
        self.last_frame = Some(frame);
        self.last_surface = Some(Arc::clone(&surface));
        self.last_render = Some(report);
        push_history(&mut self.tick_history, tick_ms);
        push_history(&mut self.render_history, render_ms);
        out.ms = tick_started.elapsed().as_secs_f64() * 1000.0;
        self.last_report = out.clone();
        Ok(RenderedFrame { surface, report: out })
    }

    pub fn set_timeline(&mut self, timeline: InputTimeline) {
        self.timeline = timeline;
        self.held.clear();
        self.pressed_for.clear();
        self.deferred_release.clear();
        self.pulses.clear();
    }

    pub fn set_input(&mut self, button: &str, pressed: bool) {
        if pressed {
            self.deferred_release.remove(button);
            if self.held.insert(button.to_string()) {
                self.pressed_for
                    .insert(button.to_string(), self.frame.saturating_add(1));
            }
        } else if let Some(at) = self.pressed_for.get(button).copied() {
            if at >= self.frame.saturating_add(1) {
                self.deferred_release.insert(button.to_string());
                return;
            }
            self.held.remove(button);
            self.pressed_for.remove(button);
        } else {
            self.held.remove(button);
        }
        self.sync_input();
    }

    pub fn set_cursor(&mut self, x: i64, y: i64) {
        self.cursor = (x, y);
        self.sync_input();
    }

    pub fn cursor(&self) -> (i64, i64) {
        self.cursor
    }

    pub fn pulse_input(&mut self, button: &str) {
        self.pulses.insert(button.to_string());
        self.sync_input();
    }

    pub fn release_all_inputs(&mut self) {
        self.held.clear();
        self.pressed_for.clear();
        self.deferred_release.clear();
        self.pulses.clear();
        self.sync_input();
    }

    pub fn input_settings(&self) -> Option<&yu_rt::input::InputSettings> {
        self.vm.as_ref().map(|vm| vm.input_settings())
    }

    pub fn main_finished(&self) -> bool {
        self.main_finished
    }

    #[must_use]
    pub fn live_tasks(&self) -> usize {
        self.vm.as_ref().map_or(0, Vm::live_tasks)
    }

    pub fn read_variable(
        &self,
        var: yu_rt::value::VarRef,
        indices: &[i64],
    ) -> Option<Result<yu_rt::value::Value, yu_log::Diag>> {
        self.vm.as_ref().map(|vm| vm.store().read(var, indices))
    }

    pub fn input_cursor(&self) -> Option<(i64, i64)> {
        self.vm.as_ref().map(|vm| vm.input().cursor())
    }

    pub fn input_inp(&self, index: i64) -> Option<Result<i64, yu_log::Diag>> {
        self.vm.as_ref().map(|vm| vm.input().inp(index))
    }

    pub fn vm_time(&self) -> Option<(u32, u32)> {
        self.vm.as_ref().map(|vm| (vm.tick_now_ms(), vm.start_ms()))
    }

    pub fn read_sysvar(&self, id: u16, indices: &[i64]) -> Option<Result<yu_rt::value::Value, yu_log::Diag>> {
        self.vm.as_ref().map(|vm| vm.debug_sysvar(id, indices))
    }

    pub fn restart_requested(&self) -> bool {
        self.restart_requested
    }

    #[must_use]
    pub fn lifecycle(&self) -> Lifecycle {
        if self.exited {
            Lifecycle::Exited {
                restart: self.restart_requested,
            }
        } else if self.main_finished && self.live_tasks() == 0 {
            Lifecycle::Finished
        } else {
            Lifecycle::Running
        }
    }

    pub fn suspend(&mut self) {
        if self.suspended {
            return;
        }
        self.suspended = true;
        self.clock.reset(Instant::now());
        if let Some(audio) = self.audio.as_mut() {
            audio.detach();
        }
    }

    pub fn resume(&mut self) {
        if !self.suspended {
            return;
        }
        self.suspended = false;
        self.clock.reset(Instant::now());
        if let Some(sound) = self.sound.clone() {
            if let Some(audio) = self.audio.as_mut() {
                audio.attach(sound);
            }
        }
    }

    #[must_use]
    pub fn is_suspended(&self) -> bool {
        self.suspended
    }

    pub fn script_errors(&self) -> Vec<String> {
        self.vm
            .as_ref()
            .map(|vm| vm.script_errors().to_vec())
            .unwrap_or_default()
    }

    pub fn take_diags(&mut self) -> Vec<yu_log::Diag> {
        self.vm.as_mut().map(|vm| vm.take_diags()).unwrap_or_default()
    }

    pub fn set_registry_host(&mut self, host: Box<dyn yu_rt::event::RegistryHost>) {
        if let Some(vm) = self.vm.as_mut() {
            vm.set_registry_host(host);
        }
    }

    pub fn request_window_close(&mut self) {
        if let Some(vm) = self.vm.as_mut() {
            vm.request_window_close();
        }
    }

    pub fn request_window_minimize(&mut self) {
        if let Some(vm) = self.vm.as_mut() {
            vm.request_window_minimize();
        }
    }

    pub fn pending_dialogs(&self) -> &[yu_rt::dialog::DialogRequest] {
        match self.vm.as_ref() {
            Some(vm) => vm.pending_dialogs(),
            None => &[],
        }
    }

    pub fn answer_dialog(&mut self, id: u64, button: u8, text: Option<&[u8]>) -> Result<(), yu_log::Diag> {
        match self.vm.as_mut() {
            Some(vm) => vm.answer_dialog(id, button, text),
            None => Err(yu_rt::diag::recoverable(
                yu_rt::code::rt::CMD_SLOT,
                yu_log::Boundary::Script,
                format!("DIALOG#{id} cannot be answered: engine not started (no VM)"),
            )),
        }
    }

    pub fn held_buttons(&self) -> Vec<String> {
        self.held.iter().cloned().collect()
    }

    #[doc(hidden)]
    pub fn debug_text_state(&self) -> Option<(Vec<u8>, Vec<u8>)> {
        self.vm.as_ref().map(|vm| (vm.text_bytes().to_vec(), vm.text_flags()))
    }

    #[doc(hidden)]
    pub fn debug_var_int(&self, id: u16) -> Option<i64> {
        self.vm.as_ref().and_then(|vm| {
            vm.store()
                .scalar_int(yu_rt::value::VarRef::new(yu_rt::value::VarSpace::At, id))
        })
    }

    #[doc(hidden)]
    pub fn debug_var_value(&self, id: u16) -> Option<yu_rt::value::Value> {
        self.vm.as_ref().and_then(|vm| {
            let r = yu_rt::value::VarRef::new(yu_rt::value::VarSpace::Dollar, id);
            vm.store().slot(r).and_then(|s| s.data.first().cloned())
        })
    }

    fn sync_input(&mut self) {
        let next = self.frame.saturating_add(1);
        let mut frame = InputFrame::new(self.held.iter().cloned()).with_cursor(self.cursor.0, self.cursor.1);
        for button in &self.pulses {
            frame.pulses.insert(button.clone());
        }
        self.timeline.set(next, frame);
    }

    pub fn take_sound_diags(&mut self) -> Vec<yu_log::Diag> {
        std::mem::take(&mut self.sound_diags)
    }

    pub fn take_save_diags(&mut self) -> Vec<yu_log::Diag> {
        self.save_host
            .as_ref()
            .map(|host| {
                host.state()
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .take_diags()
            })
            .unwrap_or_default()
    }

    pub fn drain_diags(&mut self) {
        self.drained_diags += self.take_diags().len() as u64;
        self.drained_diags += self.take_save_diags().len() as u64;
        self.drained_diags += self.sound_diags.len() as u64;
        self.sound_diags.clear();
    }

    pub fn diags_drained(&self) -> u64 {
        self.drained_diags
    }

    pub fn sound_diags_dropped(&self) -> u64 {
        self.sound_diags_dropped
    }

    pub fn frame_diagnostics(&self) -> Vec<yu_gfx::FrameDiag> {
        self.last_frame
            .as_ref()
            .map(|frame| frame.diagnostics.clone())
            .unwrap_or_default()
    }

    pub fn gfx_state(&self) -> Option<std::cell::Ref<'_, yu_gfx::GfxState>> {
        self.state.as_ref().map(|state| state.borrow())
    }

    pub fn take_frame_diag_totals(&mut self) -> Vec<(yu_gfx::FrameDiag, u64)> {
        let totals = std::mem::take(&mut self.frame_diag_totals);
        totals
            .into_iter()
            .map(|((code, command, detail), acc)| {
                (
                    yu_gfx::FrameDiag {
                        code,
                        severity: acc.severity,
                        command,
                        detail,
                        count: 0,
                        at: acc.at,
                        at_more: acc.at_more,
                    },
                    acc.total,
                )
            })
            .collect()
    }

    fn movie_audible_clock_ms(&mut self, now_ms: u64, playing: bool) -> Option<u64> {
        if !playing {
            if let Some((pts, _, raw)) = self.movie_clock {
                self.movie_clock = Some((pts, now_ms, raw));
                return Some(pts.max(0.0) as u64);
            }
            return None;
        }
        let audio_track = self.movie_audio_track;
        let (raw_pts_ms, device_ms) = {
            let sound = self.sound.as_ref()?;
            let state = sound.lock().ok()?;
            let pts = state.movie_audio_audible_pts().map(|pts| pts * 1000.0);
            let device_ms = self.audio.as_ref().map_or(0, |audio| u64::from(audio.latency_ms()));
            (pts, device_ms)
        };

        let Some(raw_pts_ms) = raw_pts_ms.or(if audio_track { Some(0.0) } else { None }) else {
            return None;
        };
        let measured = (raw_pts_ms - device_ms as f64).max(0.0);
        let Some((pts, at, _raw)) = self.movie_clock else {
            self.movie_clock = Some((measured, now_ms, raw_pts_ms));
            return Some(measured as u64);
        };
        let predicted = pts + now_ms.saturating_sub(at) as f64;
        let error = measured - predicted;
        let next = if error.abs() > 250.0 {
            measured
        } else {
            predicted + error * 0.05
        };
        self.movie_clock = Some((next, now_ms, raw_pts_ms));
        Some(next.max(0.0) as u64)
    }

    fn sync_movie_overlay(&mut self, now_ms: u64) {
        const MOVIE_KEY: &[u8] = b":movie/current";

        let state = self.state.clone();

        let playing = self.vm.as_ref().is_some_and(|vm| vm.movie_state().playing);
        let av_clock = self.movie_audible_clock_ms(now_ms, playing);
        self.last_movie_av_clock = av_clock;
        let Some(vm) = self.vm.as_mut() else {
            if let Some(state) = &state {
                state.borrow_mut().set_movie_overlay(None);
            }
            return;
        };
        if !vm.movie_mode() {
            if let Some(state) = &state {
                state.borrow_mut().set_movie_overlay(None);
            }
            return;
        }
        let want_pixels = state.is_some();
        let mut media = None;
        let mut pixels = None;
        if let Some(host) = vm.movie_host_mut() {
            media = host.media_size();
            host.set_av_clock(av_clock);

            if want_pixels {
                if let Some((width, height, rgba)) = host.take_frame(now_ms) {
                    pixels = Some((width, height, rgba));
                }
            } else {
                let _ = host.frame(now_ms);
            }
        }
        let Some(state) = state else {
            return;
        };

        let mut spare_frame = None;
        if let Some((width, height, rgba)) = pixels {
            spare_frame = self.renderer.textures_mut().insert_rgba(MOVIE_KEY, width, height, rgba);
            self.redraw_pending = true;
        }
        let geometry = vm.movie_state().geometry;
        let (win_w, win_h) = (self.viewport.width as f64, self.viewport.height as f64);
        let (movie_w, movie_h) = media.map_or((win_w, win_h), |(w, h)| (w as f64, h as f64));

        let sx = if geometry.sx > 0.0 { geometry.sx } else { movie_w };
        let sy = if geometry.sy > 0.0 { geometry.sy } else { movie_h };
        let width = (sx * win_w / movie_w.max(1.0)).round() as i64;
        let height = (sy * win_h / movie_h.max(1.0)).round() as i64;
        let rect = yu_gfx::RectI {
            x: geometry.x.round() as i64,
            y: geometry.y.round() as i64,
            width: width.max(1),
            height: height.max(1),
        };
        state.borrow_mut().set_movie_overlay(Some(yu_gfx::MovieOverlay {
            asset: MOVIE_KEY.to_vec(),
            rect,
        }));
        if let Some(spare) = spare_frame {
            if let Some(host) = vm.movie_host_mut() {
                host.recycle_frame_buffer(spare);
            }
        }
    }

    fn sync_subtitles(&mut self, _now_ms: u64) {
        if !self.subtitles_checked {
            self.subtitles_checked = true;
            self.subtitles =
                crate::subtitles::SubtitleStore::discover_with_fallback(self.project.root(), self.project.patch_root());
        }
        if self.subtitles.is_none() {
            return;
        }

        let Some((file, clock_ms)) = self.pick_subtitle_track() else {
            self.clear_subtitle_overlay();
            return;
        };
        let hit = self
            .subtitles
            .as_ref()
            .and_then(|store| store.track_for_key(&file))
            .and_then(|track| track.line_at(clock_ms))
            .map(|(index, line)| (index, line.text.clone()));
        let Some((index, text)) = hit else {
            self.clear_subtitle_overlay();
            return;
        };
        if self
            .subtitle_current
            .as_ref()
            .is_some_and(|(key, idx)| *key == file && *idx == index)
        {
            return;
        }

        if let Err(error) = self.draw_subtitle(&text) {
            if !self.subtitle_raster_failed {
                self.subtitle_raster_failed = true;
                log::warn!(
                    target: "yu-engine::subtitles",
                    "[subtitles] subtitle rasterization failed; later subtitles disabled: {error}"
                );
            }
            self.subtitles = None;
            self.clear_subtitle_overlay();
            return;
        }
        self.subtitle_current = Some((file, index));
    }

    fn pick_subtitle_track(&self) -> Option<(Vec<u8>, u64)> {
        let store = self.subtitles.as_ref()?;
        let movie = self.vm.as_ref().map(|vm| vm.movie_state());
        if let Some(state) = movie {
            if state.playing {
                if let (Some(file), Some(clock)) = (state.file.as_deref(), self.last_movie_av_clock) {
                    if store.track_for_key(file).is_some() {
                        return Some((file.to_vec(), clock));
                    }
                }
            }
        }
        let sound = self.sound.as_ref()?.lock().ok()?;
        let mut candidates: Vec<(Vec<u8>, i64)> = sound
            .snapshot()
            .into_iter()
            .filter(|s| s.state.audible() && !s.paused && s.enabled)
            .filter(|s| store.track_for_key(&s.file).is_some())
            .map(|s| (s.file, s.time_ms))
            .collect();
        candidates.sort();
        candidates
            .into_iter()
            .next()
            .map(|(file, time_ms)| (file, u64::try_from(time_ms).unwrap_or(0)))
    }

    fn draw_subtitle(&mut self, text: &str) -> Result<(), String> {
        if self.subtitle_raster.is_none() {
            let viewport_h = i64::from(self.viewport.height);
            self.subtitle_raster = Some(crate::subtitles::SubtitleRasterizer::new(
                &self.opts.font_bytes,
                viewport_h,
            )?);
        }
        let bitmap = self
            .subtitle_raster
            .as_mut()
            .expect("already initialized above")
            .render(text);

        let _ = self
            .renderer
            .textures_mut()
            .insert_rgba(SUBTITLE_KEY, bitmap.width, bitmap.height, bitmap.rgba);
        self.redraw_pending = true;

        let (win_w, win_h) = (i64::from(self.viewport.width), i64::from(self.viewport.height));
        let margin = ((60 * win_h) / 806).max(8);
        let rect = yu_gfx::RectI {
            x: ((win_w - i64::from(bitmap.width)) / 2).max(0),
            y: (win_h - i64::from(bitmap.height) - margin).max(0),
            width: i64::from(bitmap.width),
            height: i64::from(bitmap.height),
        };
        if let Some(state) = &self.state {
            state.borrow_mut().set_subtitle_overlay(Some(yu_gfx::SubtitleOverlay {
                asset: SUBTITLE_KEY.to_vec(),
                rect,
            }));
        }
        Ok(())
    }

    fn clear_subtitle_overlay(&mut self) {
        if self.subtitle_current.take().is_some() {
            if let Some(state) = &self.state {
                state.borrow_mut().set_subtitle_overlay(None);
            }
        }
    }

    fn sync_movie_audio(&mut self) {
        let mut buf = std::mem::take(&mut self.movie_audio_buf);
        buf.clear();

        let audio_free = self
            .sound
            .as_ref()
            .and_then(|sound| sound.lock().ok().map(|state| state.movie_audio_free_frames()))
            .unwrap_or(usize::MAX);
        let probe = {
            let Some(vm) = self.vm.as_mut() else {
                self.movie_audio_buf = buf;
                return;
            };
            if !vm.movie_mode() {
                None
            } else {
                let (playing, volume, file, backend) = {
                    let state = vm.movie_state();
                    (
                        state.playing,
                        state.volume,
                        state.file.clone(),
                        vm.movie_host_mut().map_or("none", |host| host.backend_label()),
                    )
                };

                let info = vm
                    .movie_host_mut()
                    .and_then(|host| host.take_audio_limited(&mut buf, audio_free));
                let written = vm.movie_host_mut().and_then(|host| host.audio_written_pts());
                Some(Probe {
                    playing,
                    volume,
                    file,
                    backend,
                    info,
                    samples: buf.len(),
                    written,
                })
            }
        };

        match probe {
            None => {
                self.finish_movie_audio("movie ended");
                self.movie_clock = None;
            }
            Some(probe) => {
                let changed = match (self.movie_audio_file.as_deref(), probe.file.as_deref()) {
                    (Some(old), Some(new)) => old != new,
                    (None, None) => false,
                    _ => true,
                };
                if changed {
                    if self.movie_audio_file.is_some() {
                        self.finish_movie_audio("movie change");
                    }
                    self.movie_audio_file = probe.file.clone();
                    self.movie_audio_samples = 0;
                    self.movie_audio_track = false;
                    self.movie_audio_born = false;
                    self.movie_audio_rate_pending = false;
                    self.movie_audio_silent_ticks = 0;
                    self.movie_audio_silent_warned = false;
                    self.movie_clock = None;
                    if let Some(sound) = &self.sound {
                        let mut state = sound.lock().unwrap();
                        state.movie_audio_clear();
                        self.movie_audio_stats_base = state.movie_audio_stats();
                    }

                    log::warn!(
                        target: "yu-kernel",
                        "[movie] audio start backend={} file={} MOVIE[VOLUME]={} (0..256 ⇒ amplitude {:.0}%)",
                        probe.backend,
                        String::from_utf8_lossy(probe.file.as_deref().unwrap_or(b"?")),
                        probe.volume,
                        100.0 * yu_sound::mixer::volume_gain(probe.volume),
                    );
                }

                if probe.info.is_some() && probe.samples > 0 {
                    self.movie_audio_samples += probe.samples as u64;
                }
                if let Some(sound) = &self.sound {
                    let mut state = sound.lock().unwrap();

                    if let Some(info) = probe.info {
                        self.movie_audio_track = true;
                        state.movie_audio_set_playing(probe.playing);
                        state.movie_audio_set_volume(probe.volume);
                        if probe.samples > 0 {
                            state.movie_audio_push_with_pts(info, &buf, probe.written);
                            if !self.movie_audio_born {
                                let (src, out) = state.movie_audio_rates();
                                if out > 0 {
                                    self.movie_audio_born = true;
                                    let resample = if src == out { "passthrough" } else { "resampled" };
                                    log::warn!(
                                        target: "yu-kernel",
                                        "[movie] audio ready {}Hz {}ch → device {}Hz ({resample}, first chunk {} i16)",
                                        info.sample_rate,
                                        info.channels,
                                        out,
                                        probe.samples,
                                    );
                                } else if !self.movie_audio_rate_pending {
                                    self.movie_audio_rate_pending = true;
                                    log::warn!(
                                        target: "yu-kernel",
                                        "[movie] audio ready {}Hz {}ch (device rate pending the first mix callback)",
                                        info.sample_rate,
                                        info.channels,
                                    );
                                }
                            }
                        }
                    } else if !probe.playing {
                        state.movie_audio_set_playing(false);
                    }
                }

                if probe.playing && self.movie_audio_samples == 0 {
                    self.movie_audio_silent_ticks = self.movie_audio_silent_ticks.saturating_add(1);
                    if self.movie_audio_silent_ticks >= 120 && !self.movie_audio_silent_warned {
                        self.movie_audio_silent_warned = true;
                        log::warn!(
                            target: "yu-kernel",
                            "[movie] the movie is playing but delivered no audio samples (backend={}, track={}, {} ticks passed):\
                             the movie will be silent. If track=unavailable, check the [movie] track-probe/decoder lines;\
                             若后端=none,查外置/内置选择日志",
                            probe.backend,
                            if probe.info.is_some() {
                                "selected but no data"
                            } else {
                                "unavailable"
                            },
                            self.movie_audio_silent_ticks,
                        );
                    }
                }
            }
        }
        self.movie_audio_buf = buf;
    }

    fn finish_movie_audio(&mut self, reason: &str) {
        if self.movie_audio_file.take().is_none() {
            return;
        }

        let (src_rate, out_rate) = self
            .sound
            .as_ref()
            .map(|sound| match sound.lock() {
                Ok(state) => state.movie_audio_rates(),
                Err(poisoned) => poisoned.into_inner().movie_audio_rates(),
            })
            .unwrap_or((0, 0));
        let ended = if let Some(sound) = &self.sound {
            let mut guard = match sound.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            let state = &mut *guard;
            let stats = state.movie_audio_stats();
            let base = self.movie_audio_stats_base;
            state.movie_audio_clear();
            Some(MovieAudioDelta {
                pushed: stats.pushed_frames.saturating_sub(base.pushed_frames),
                played: stats.played_frames.saturating_sub(base.played_frames),
                dropped: stats.dropped_frames.saturating_sub(base.dropped_frames),
                underrun: stats.underrun_frames.saturating_sub(base.underrun_frames),
            })
        } else {
            None
        };

        let frames = self.movie_audio_samples / 2;

        match (ended, frames > 0) {
            (Some(delta), true) => log::warn!(
                target: "yu-kernel",
                "[movie] audio end ({reason}): delivered {} frames, mix pushed={} played={} under={} drop={}, source={}Hz device={}Hz",
                frames,
                delta.pushed,
                delta.played,
                delta.underrun,
                delta.dropped,
                src_rate,
                out_rate,
            ),

            (None, true) => log::warn!(
                target: "yu-kernel",
                "[movie] audio end ({reason}): delivered {} frames (sound domain not mounted; no mix-side counters), source={}Hz device={}Hz",
                frames,
                src_rate,
                out_rate,
            ),

            _ => log::warn!(
                target: "yu-kernel",
                "[movie] audio end ({reason}): **no audio samples delivered at all** (this movie is silent);\
                 no data on the mix side (source={}Hz device={}Hz). Check the [movie] track-probe/decoder lines",
                src_rate,
                out_rate,
            ),
        }
        self.movie_audio_samples = 0;
        self.movie_audio_track = false;
        self.movie_audio_born = false;
        self.movie_audio_rate_pending = false;
        self.movie_audio_silent_ticks = 0;
        self.movie_audio_silent_warned = false;
    }

    fn accumulate_frame_diags(&mut self, frame: &CompositorFrame) {
        for d in &frame.diagnostics {
            let acc = self
                .frame_diag_totals
                .entry((d.code.clone(), d.command.clone(), d.detail.clone()))
                .or_insert(FrameDiagTotal {
                    severity: d.severity,
                    total: 0,
                    at: Vec::new(),
                    at_more: 0,
                });
            acc.total += d.count as u64;
            for at in &d.at {
                if acc.at.contains(at) {
                    continue;
                }
                if acc.at.len() < yu_gfx::MAX_FRAME_AT {
                    acc.at.push(at.clone());
                } else {
                    acc.at_more += 1;
                }
            }
        }
    }

    pub fn take_diag_report(&mut self) -> DiagReport {
        let mut diags = self.take_diags();

        diags.extend(self.take_save_diags());
        diags.extend(self.take_sound_diags());
        let mut report = DiagReport {
            frame: self.frame,
            diags,
            sound_diags_dropped: self.sound_diags_dropped,
            ..DiagReport::default()
        };
        if let Some(vm) = self.vm.as_ref() {
            report.script_errors = vm.script_errors().to_vec();
            report.unimplemented_cmds = vm
                .unimplemented_cmds()
                .iter()
                .map(|(name, hits)| (name.clone(), *hits))
                .collect();
            for node in vm.scheduler().nodes() {
                let waiting = node.wait_frames > 0 || node.deadline_ms.is_some() || node.text_rest;
                if waiting {
                    report.waiting_tasks.push(WaitingTask {
                        id: node.id.to_string(),
                        main: node.main,
                        script: node.script_id,
                        pc: node.pc,
                        wait_frames: node.wait_frames,
                        deadline_ms: node.deadline_ms,
                        text_rest: node.text_rest,
                        enabled: node.enabled,
                    });
                }
            }
        }
        report.sound_layers = self.sound_layers();
        if let Some(snapshot) = self.save_snapshot() {
            report.save_slots = snapshot.slots.len();
            report.save_reservations = snapshot.reservations.len();
            report.save_calls = snapshot.save_calls;
            report.load_calls = snapshot.load_calls;
            report.saveend_calls = snapshot.saveend_calls;
            report.fileact_calls = snapshot.fileact_calls;
        }
        report
    }

    pub fn save_snapshot(&self) -> Option<yu_save::SaveSnapshot> {
        self.save_host.as_ref().map(|host| {
            host.state()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .snapshot()
        })
    }

    pub fn start_audio_capture(&self, samples: usize) {
        if let Some(sound) = &self.sound {
            if let Ok(state) = sound.lock() {
                let _ = state.start_debug_capture(samples);
            }
        }
    }

    #[must_use]
    pub fn take_audio_capture(&self) -> Option<Vec<f32>> {
        self.sound
            .as_ref()
            .and_then(|sound| sound.lock().ok().and_then(|state| state.take_debug_capture()))
    }

    #[must_use]
    pub fn sound_clipped_samples(&self) -> u64 {
        self.sound
            .as_ref()
            .and_then(|sound| sound.lock().ok().map(|state| state.clipped_samples()))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn sound_rt_silence_samples(&self) -> u64 {
        self.sound
            .as_ref()
            .and_then(|sound| sound.lock().ok().map(|state| state.rt_silence_samples()))
            .unwrap_or(0)
    }

    #[must_use]
    pub fn movie_audio_stats(&self) -> Option<yu_sound::movie::MovieAudioStats> {
        self.sound
            .as_ref()
            .and_then(|sound| sound.lock().ok().map(|state| state.movie_audio_stats()))
    }

    #[must_use]
    pub fn sound_rt_miss_samples(&self) -> u64 {
        self.sound
            .as_ref()
            .and_then(|sound| sound.lock().ok().map(|state| state.rt_miss_samples()))
            .unwrap_or(0)
    }

    pub fn sound_snapshot(&self) -> Vec<yu_sound::state::SoundSnapshot> {
        self.sound
            .as_ref()
            .map(|state| state.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).snapshot())
            .unwrap_or_default()
    }

    pub fn sound_layers(&self) -> usize {
        self.sound
            .as_ref()
            .map(|state| {
                state
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .layers_len()
            })
            .unwrap_or(0)
    }

    pub fn top_commands(&self, limit: usize) -> Vec<(String, u64)> {
        self.vm.as_ref().map(|vm| vm.top_commands(limit)).unwrap_or_default()
    }

    pub fn set_command_profile_sample(&mut self, sample: u64) {
        if let Some(vm) = self.vm.as_mut() {
            vm.set_command_profile_sample(sample);
        }
    }

    pub fn set_command_profile(&mut self, on: bool) {
        if let Some(vm) = self.vm.as_mut() {
            vm.set_command_profile(on);
        }
    }

    pub fn take_command_hit_deltas(&mut self) -> Vec<(u8, u64)> {
        self.vm
            .as_mut()
            .map(|vm| vm.take_command_hit_deltas())
            .unwrap_or_default()
    }

    pub fn command_name(&self, opcode: u8) -> String {
        self.vm
            .as_ref()
            .map(|vm| vm.command_name(opcode))
            .unwrap_or_else(|| format!("#{opcode}"))
    }

    pub fn current_position(&self) -> Option<(String, u32, String)> {
        self.vm.as_ref().map(|vm| vm.current_position())
    }

    pub fn reset_command_profile(&mut self) {
        if let Some(vm) = self.vm.as_mut() {
            vm.reset_command_profile();
        }
    }

    pub fn take_command_profile(&mut self, limit: usize) -> (Vec<(String, u64, u64)>, u64) {
        self.vm
            .as_mut()
            .map(|vm| vm.take_command_profile(limit))
            .unwrap_or_default()
    }

    pub fn varact_stats(&self) -> [u64; 6] {
        self.vm.as_ref().map(|vm| vm.varact_stats()).unwrap_or([0; 6])
    }

    pub fn translation_stats(&self) -> Option<yu_rt::translation::TranslationStats> {
        self.vm.as_ref().and_then(Vm::translation_stats)
    }

    pub fn translation_counts(&self) -> Option<(usize, usize, usize)> {
        self.vm.as_ref().and_then(Vm::translation_counts)
    }

    pub fn take_varact_sites(&mut self, limit: usize) -> Vec<((u32, u32), u64)> {
        self.vm
            .as_mut()
            .map(|vm| vm.take_varact_sites(limit))
            .unwrap_or_default()
    }

    pub fn script_name(&self, script: u32) -> String {
        self.vm
            .as_ref()
            .map(|vm| vm.script_name(script))
            .unwrap_or_else(|| format!("s{script}"))
    }

    pub fn script_running(&self, script_file: &str) -> bool {
        let Some(vm) = self.vm.as_ref() else {
            return false;
        };
        let script_file = script_file.to_ascii_lowercase();
        vm.task_positions().iter().any(|(_, script, _)| {
            vm.script_name(*script)
                .replace('\\', "/")
                .to_ascii_lowercase()
                .ends_with(&script_file)
        })
    }

    pub fn call_task_at_label(&mut self, task: &str, label: &[u8]) -> Result<bool, yu_rt::VmError> {
        self.vm
            .as_mut()
            .map(|vm| vm.call_task_at_label(task, label))
            .unwrap_or(Ok(false))
    }

    pub fn debug_jump_task(&mut self, task: &str, script_id: u32, pc: u32) -> Result<bool, yu_rt::VmError> {
        self.vm
            .as_mut()
            .map(|vm| vm.debug_jump_task(task, script_id, pc))
            .unwrap_or(Ok(false))
    }

    pub fn script_position(&self, script: u32, pc: u32) -> Option<u32> {
        self.vm.as_ref().and_then(|vm| vm.script_position(script, pc))
    }

    pub fn take_profile_sites(&mut self, limit: usize) -> Vec<(String, u32, u32, u64)> {
        self.vm
            .as_mut()
            .map(|vm| vm.take_profile_sites(limit))
            .unwrap_or_default()
    }

    pub fn task_positions(&self) -> Vec<(String, u32, u32)> {
        self.vm.as_ref().map(|vm| vm.task_positions()).unwrap_or_default()
    }

    pub fn varact_op_stats(&self) -> ([u64; 8], u64) {
        self.vm.as_ref().map(|vm| vm.varact_op_stats()).unwrap_or(([0; 8], 0))
    }

    pub fn restart(&mut self) -> CliResult<()> {
        self.vm = None;
        self.state = None;
        self.timeline = InputTimeline::new();
        self.held.clear();
        self.pressed_for.clear();
        self.deferred_release.clear();
        self.pulses.clear();
        self.cursor = (0, 0);
        self.frame = 0;
        self.main_finished = false;
        self.restart_requested = false;
        self.exited = false;
        self.suspended = false;
        self.last_frame = None;
        self.last_surface = None;
        self.last_report = FrameReport::empty(0);
        self.last_render = None;
        self.last_capture_ms = 0.0;
        self.last_frame_build_ms = 0.0;
        self.last_preload_ms = 0.0;
        self.last_preload_assets = 0;
        self.last_preload_errors = 0;
        self.prefetch_scripts.clear();
        self.prefetch_scripts_scratch.clear();
        self.tick_history.clear();
        self.render_history.clear();
        self.events_drained = 0;
        self.sound_diags.clear();
        self.sound_diags_dropped = 0;
        self.drained_diags = 0;
        self.frame_diag_totals.clear();
        if let Some(audio) = &mut self.audio {
            audio.detach();
        }
        let started = Instant::now();

        let mut restart_opts = self.opts.clone();
        restart_opts.with_icon = false;
        let BootBundle {
            vm,
            state,
            sound,
            save_host,
            viewport,
            capture_bridge,
            ..
        } = boot(&self.project, &restart_opts, &self.renderer.textures_mut().samples())?;
        self.boot_ms = started.elapsed().as_secs_f64() * 1000.0;
        self.vm = Some(vm);
        self.state = Some(state);
        self.sound = sound;
        self.movie_audio_file = None;
        self.movie_audio_buf.clear();
        self.movie_audio_samples = 0;
        self.movie_audio_track = false;
        self.movie_audio_born = false;
        self.movie_audio_silent_ticks = 0;
        self.movie_audio_stats_base = yu_sound::movie::MovieAudioStats::default();
        self.movie_audio_silent_warned = false;
        self.save_host = save_host;
        self.capture_bridge = capture_bridge;
        if let Some(bridge) = self.capture_bridge.as_mut() {
            match &self.renderer {
                Renderer::Wgpu { renderer, .. } => {
                    bridge.set_source(renderer.snapshot_source());
                    bridge.set_eager(false);
                }
                Renderer::Soft(_) => bridge.set_eager(true),
            }
        }
        if let (Some(audio), Some(sound)) = (&mut self.audio, &self.sound) {
            audio.attach(Arc::clone(sound));
        }
        self.viewport = viewport;
        self.renderer.reset();

        self.clock = RealtimeClock::new(Instant::now());
        self.last_clock_drop_ms = 0;
        Ok(())
    }

    pub fn write_png(&self, path: &std::path::Path) -> CliResult<usize> {
        let surface = self
            .last_surface()
            .ok_or_else(|| Failure::runtime("no frame to write"))?;
        // A streamed frame's CPU surface can be a placeholder. Only a screenshot
        // request needs to wait for a current, opaque copy of the screen.
        let pixels;
        let surface = match (&self.renderer, self.last_screen) {
            (Renderer::Wgpu { renderer, .. }, Some(_)) => {
                pixels = renderer
                    .snapshot_source()
                    .read_screen()
                    .ok_or_else(|| Failure::runtime("screen readback failed while writing PNG"))?;
                &pixels
            }
            _ => surface,
        };
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| Failure::runtime(format!("failed to create {}: {e}", parent.display())))?;
        }
        let bytes = png::png_bytes(surface).map_err(|e| Failure::runtime(format!("PNG encode failed: {e}")))?;
        std::fs::write(path, &bytes)
            .map_err(|e| Failure::runtime(format!("failed to write {}: {e}", path.display())))?;
        Ok(bytes.len())
    }

    pub fn dump_layers(&mut self, dir: &std::path::Path, filter: &str) -> CliResult<usize> {
        let out_dir = dir.join("layers");
        std::fs::create_dir_all(&out_dir)
            .map_err(|e| Failure::runtime(format!("failed to create {}: {e}", out_dir.display())))?;
        let mut failures: Vec<String> = Vec::new();
        let count = {
            let Renderer::Wgpu { renderer, .. } = &mut self.renderer else {
                return Err(Failure::runtime("layer export supports the wgpu backend only"));
            };
            renderer
                .dump_layers(filter, |name, surface| {
                    let safe: String = name
                        .chars()
                        .map(|c| match c {
                            '/' | ':' | '\\' | '*' | '?' | '"' | '<' | '>' | '|' => '_',
                            other => other,
                        })
                        .collect();
                    let path = out_dir.join(format!("{safe}.png"));
                    if let Err(error) = yu_render::core::png::write_png(&path, surface) {
                        failures.push(format!("{}: {error}", path.display()));
                    }
                })
                .map_err(|d| Failure::runtime(format!("layer readback failed: {d}")))?
        };
        if let Some(first) = failures.first() {
            return Err(Failure::runtime(format!(
                "{} layers failed to write (first: {first})",
                failures.len()
            )));
        }
        Ok(count)
    }

    pub fn sprite_surface_sizes(&self) -> Vec<(String, u32, u32)> {
        let Renderer::Wgpu { renderer, .. } = &self.renderer else {
            return Vec::new();
        };
        renderer
            .materialized_layer_sizes()
            .into_iter()
            .filter(|(name, _, _)| name.contains("SPL"))
            .collect()
    }

    pub fn render_resource_snapshot(&self) -> Option<String> {
        match &self.renderer {
            Renderer::Wgpu { renderer, .. } => Some(renderer.resource_snapshot()),
            Renderer::Soft(_) => None,
        }
    }

    pub fn snapshot_count(&self) -> Option<usize> {
        self.gpu_resource_counts().map(|(_, _, snapshots)| snapshots)
    }

    pub fn screen_handle(&self) -> Option<(u64, u32, u32)> {
        self.last_screen
    }

    pub fn screen_texture(&self) -> Option<(u64, u32, u32, &wgpu::Texture)> {
        match &self.renderer {
            Renderer::Wgpu { renderer, .. } => {
                let (id, w, h, texture) = renderer.screen_target()?;
                Some((id, w, h, texture))
            }
            Renderer::Soft(_) => None,
        }
    }

    pub fn refresh_screen_surface(&mut self) -> CliResult<()> {
        let fresh = match &mut self.renderer {
            Renderer::Wgpu { renderer, .. } => Some(
                renderer
                    .read_screen_now()
                    .map_err(|d| Failure::runtime(format!("screen readback failed: {d}")))?,
            ),
            Renderer::Soft(_) => None,
        };
        if let Some(surface) = fresh {
            self.last_surface = Some(Arc::new(surface));
        }
        Ok(())
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.finish_movie_audio("process exit");

        log::logger().flush();
    }
}

struct VfsSoundLoader {
    source: Box<dyn yu_vfs::DataSource>,
}

impl SoundLoader for VfsSoundLoader {
    fn load(&self, name: &[u8]) -> Result<Option<Vec<u8>>, yu_log::Diag> {
        let key = yu_vfs::LookupKey::new(name, CODEC).map_err(|d| {
            yu_sound::error::recoverable(yu_sound::error::code::FILE_READ, format!("invalid sound path: {d}"))
        })?;
        if !self.source.exists(&key) {
            return Ok(None);
        }
        self.source.open(&key).map(Some).map_err(|d| {
            yu_sound::error::recoverable(
                yu_sound::error::code::FILE_READ,
                format!("failed to read the sound file: {d}"),
            )
        })
    }
}

fn apply_patch_font(opts: &mut EngineOptions, font: &crate::patch::PatchFont) -> CliResult<()> {
    let bytes = font.load()?;
    let family = yu_font::families_from_bytes(&bytes).into_iter().next().ok_or_else(|| {
        Failure::runtime(format!(
            "patch font {} has no usable family (fontdb did not recognize it)",
            font.path.display()
        ))
    })?;
    if !font.force {
        if !font_bytes_has_family(opts, &family) {
            opts.font_bytes.push(bytes);
        }
        log::info!(
            target: "yu-font",
            "[patch] patch font {} -> family \"{family}\"; added to the font list only (not forced)",
            font.path.display()
        );
        return Ok(());
    }
    match host_font_family(opts) {
        None => {
            let index = opts.font_bytes.len();
            opts.font_bytes.push(bytes);
            opts.font = FontChoice::HostFont(index);
            opts.font_lock = true;
            log::info!(
                target: "yu-font",
                "[patch] patch font {} -> family \"{family}\"; FONTCHANGER-style, forcing all FONT requests",
                font.path.display()
            );
        }
        Some(chosen) if same_font_family(&chosen, &family) => {
            if !font_bytes_has_family(opts, &family) {
                opts.font_bytes.push(bytes);
            }
            opts.font_lock = true;
            log::info!(
                target: "yu-font",
                "[patch] host font \"{chosen}\" is the patch font \"{family}\"; promoted to forcing all FONT requests"
            );
        }
        Some(chosen) if opts.font_lock => {
            log::warn!(
                target: "yu-font",
                "[patch] detected patch font \"{family}\" ({}), but the host `--font-lock` pinned \
                 \"{chosen}\"; keeping the host-forced font (carrier glyphs may render wrong)",
                font.path.display()
            );
        }
        Some(chosen) => {
            let index = opts.font_bytes.len();
            opts.font_bytes.push(bytes);
            opts.font = FontChoice::HostFont(index);
            opts.font_lock = true;
            log::warn!(
                target: "yu-font",
                "[patch] host font \"{chosen}\" is not locked; taken over by the patch font \"{family}\" \
                 ({}); to keep the host font, add `--font-lock`/an explicit lock",
                font.path.display()
            );
        }
    }
    Ok(())
}

fn host_font_family(opts: &EngineOptions) -> Option<String> {
    match &opts.font {
        FontChoice::Script => None,
        FontChoice::Family(name) => Some(name.clone()),
        FontChoice::HostFont(index) => opts
            .font_bytes
            .get(*index)
            .and_then(|bytes| yu_font::families_from_bytes(bytes).into_iter().next()),
    }
}

fn same_font_family(a: &str, b: &str) -> bool {
    yu_font::source::normalize_name(a) == yu_font::source::normalize_name(b)
}

fn font_bytes_has_family(opts: &EngineOptions, family: &str) -> bool {
    opts.font_bytes.iter().any(|bytes| {
        yu_font::families_from_bytes(bytes)
            .iter()
            .any(|candidate| same_font_family(candidate, family))
    })
}

struct BootBundle {
    vm: Vm,
    state: Rc<RefCell<GfxState>>,
    sound: Option<Arc<Mutex<SoundState>>>,
    save_host: Option<SaveHost>,
    viewport: Viewport,
    probe_order: Vec<yu_gfx::ImageFormat>,
    capture_bridge: Option<crate::capture::SharedCapture>,
    identity: crate::identity::Identity,

    display: yu_format::text::DisplayConfig,

    patch_font: Option<crate::patch::PatchFont>,

    uif: Option<crate::uif::UifProfile>,

    font_fallback: bool,
}

struct StoreSampler {
    store: TextureStore,
    samples: TextureSamples,
}

impl StoreSampler {
    fn inspect<T>(&mut self, texture: &TextureRef, read: impl FnOnce(&Texture) -> T) -> Option<T> {
        if let TextureRef::Asset(key) = texture {
            if let Some(tex) = self.samples.get(key) {
                return Some(read(&tex));
            }
            // This auxiliary store has no render-frame loop of its own. Give
            // it a chance to evict cold entries before decoding another miss.
            if !self.store.cached(key) {
                self.store.begin_frame();
                let _ = self.store.take_evicted_keys();
            }
        }
        self.store.resolve_ref(texture).ok().map(read)
    }

    fn resolve_size(&mut self, texture: &TextureRef) -> Option<(u32, u32)> {
        self.inspect(texture, |tex| (tex.width, tex.height))
    }

    fn resolve_pixel(&mut self, texture: &TextureRef, x: i64, y: i64) -> Option<[u8; 4]> {
        if x < 0 || y < 0 {
            return None;
        }
        self.inspect(texture, |tex| tex.pixel(x as u32, y as u32)).flatten()
    }
}

impl TextureSampler for StoreSampler {
    fn size(&mut self, texture: &TextureRef) -> Option<SizeU32> {
        let (width, height) = self.resolve_size(texture)?;
        Some(SizeU32 { width, height })
    }

    fn sample(&mut self, texture: &TextureRef, x: i64, y: i64) -> Option<[u8; 4]> {
        self.resolve_pixel(texture, x, y)
    }
}

fn resolve_math3d_scale(opts: &EngineOptions, project: &Project) -> f64 {
    if let Some(scale) = opts.math3d_position_scale {
        return scale;
    }
    match crate::math3d_scale::detect(project.root()) {
        Some((scale, path)) => {
            log::info!(
                target: "yu-cli::engine",
                "math3d: auto-detected position scale {scale} ({})",
                path.display()
            );
            scale
        }
        None => 1.0,
    }
}

fn boot(project: &Project, opts: &EngineOptions, samples: &TextureSamples) -> CliResult<BootBundle> {
    let boot_started = Instant::now();

    struct ResetBootProgress;
    impl Drop for ResetBootProgress {
        fn drop(&mut self) {
            crate::host_ui::finish_boot_progress();
        }
    }
    let _boot_progress_reset = ResetBootProgress;
    crate::host_ui::report_boot_progress("project", "reading project data…");

    let save_root: std::path::PathBuf = match &opts.save_root {
        Some(dir) => dir.clone(),
        None => project.root().join("save"),
    };
    yu_save::ensure_save_root_with(&save_root, &NativeSaveFs::default())
        .map_err(|e| Failure::runtime(format!("failed to create the save root {}: {e}", save_root.display())))?;
    let source = project.open_source()?;
    let aux = project.open_aux()?;
    crate::host_ui::report_boot_progress("mount", "mounting game data…");

    let script_key = project.resolve_script_key(opts.script_key)?;
    log::info!(
        target: "yu-cli::engine",
        "script key: {} (source={})",
        script_key.hex(),
        script_key.source.describe()
    );

    let patch_profile = opts.patch.profile(project)?;
    log::info!(
        target: "yu-cli::engine",
        "patch: {} evidence={:?}",
        patch_profile.summary(),
        patch_profile.evidence
    );
    let mut display = patch_profile.display();

    let translation = match &opts.translate {
        Some(path) => {
            let loaded = crate::translation::load(
                path,
                &patch_profile,
                source.as_ref(),
                Some(aux.as_ref()),
                script_key.bytes,
                opts.true_names,
            )?;
            for warning in &loaded.report.warnings {
                log::warn!(target: "yu-cli::engine", "translate: {warning}");
            }
            log::info!(
                target: "yu-cli::engine",
                "translate: {} (source={})",
                loaded.report.summary(),
                path.display()
            );
            display = loaded.display;
            Some(loaded.table)
        }
        None => None,
    };

    let patch_font = patch_profile.font.clone();
    let uif = patch_profile.uif.clone();

    let font_fallback = patch_profile.execution != yu_format::Codec::Cp932;
    let boot = BootConfig {
        entry_label: opts.entry.clone(),
        fps: opts.fps,

        local_time: opts.local_time,
        record_events: opts.record_events,
        debug_mode: opts.debug_mode,
        screen_color: opts.screen_color,
        dx_mode: opts.dx_mode,
        os_sound: opts.os_sound,
        media_readonly: opts.media_readonly,
        frame_ms: opts.frame_ms(),
        script_key: script_key.bytes,

        paths: host_paths(&save_root, &opts.path_overrides),

        save_root: Some(save_root.clone()),
        system_root: Some(crate::host_paths::resolve_system_root(&save_root, &opts.path_overrides)),

        save_path_type: i64::from(read_save_path_type(project.root(), project.aux_root())),

        disk_free_bytes: yu_platform::disk::free_bytes(&save_root),
        codecs: patch_profile.codecs(),
        display: display.clone(),
        translation,
        math3d_position_scale: resolve_math3d_scale(opts, project),
        ..BootConfig::default()
    };
    crate::host_ui::report_boot_progress("tables", "loading scripts and tables…");
    let mut vm =
        Vm::boot_with_aux(source, Some(aux), boot).map_err(|d| Failure::runtime(format!("boot failed: {d}")))?;
    crate::host_ui::report_boot_progress("vm", "initializing the VM…");

    if vm.semantics().is_v555_family() {
        vm.install_other_runtime();
    }

    let identity = crate::identity::Identity::from_boot(
        project,
        &vm.tables().boot.config.title,
        vm.tables().boot.yscm.version,
        opts.with_icon,
    );
    log::info!(target: "yu-cli::engine", "identity: {}", identity.summary());
    log::info!(
        target: "yu-cli::engine",
        "startup: vm boot (tables/entry/script)={:.1}ms",
        boot_started.elapsed().as_secs_f64() * 1000.0
    );
    let viewport = Viewport::new(vm.tables().boot.config.width, vm.tables().boot.config.height);
    if viewport.width == 0 || viewport.height == 0 {
        return Err(Failure::runtime(format!(
            "invalid project yscfg viewport: {}x{}",
            viewport.width, viewport.height
        )));
    }
    let probe_order = {
        let from_config = if vm.tables().boot.yscm.version == 500 {
            probe_order_from_codes_v500(&vm.tables().boot.config.image_ext_order)
        } else {
            probe_order_from_codes(&vm.tables().boot.config.image_ext_order)
        };
        if from_config.is_empty() {
            yu_gfx::frame::default_probe_order()
        } else {
            from_config
        }
    };
    let mut gfx_config = GfxConfig::new(viewport)
        .with_display(display.clone())
        .with_button_number_info(vm.semantics().is_v555_family());

    if !vm.tables().boot.config.layout.has_image_ext_order() {
        gfx_config = gfx_config.with_image_probe_order(probe_order.clone());
    }
    gfx_config.cg_timing = opts.tuning.cg_timing;
    crate::host_ui::report_boot_progress("render", "initializing rendering…");
    let mut gfx_state = GfxState::from_tables(vm.tables(), gfx_config)
        .map_err(|d| Failure::runtime(format!("GfxState construction failed: {d}")))?;

    gfx_state.set_filter(yu_gfx::TextureFilter::engine_settings(
        yu_gfx::FilterMode::Linear,
        yu_gfx::FilterMode::Linear,
        yu_gfx::MipFilter::Point,
    ));
    let state = Rc::new(RefCell::new(gfx_state));

    {
        let gfx = Rc::clone(&state);
        vm.set_text_layer_probe(Some(Box::new(move |id: &[u8]| {
            gfx.try_borrow().ok().and_then(|g| g.text_layer_surface(id))
        })));
    }
    let mut gfx_host = GfxHost::new(state.clone());

    // The sampler and save capture never submit speculative jobs.
    let mut auxiliary_tuning = opts.tuning;
    auxiliary_tuning.prefetch = false;
    if let Ok(source) = project.open_source() {
        gfx_host.set_texture_sampler(Box::new(StoreSampler {
            store: TextureStore::new_with_tuning(source, CODEC, probe_order.clone(), auxiliary_tuning),
            samples: samples.clone(),
        }));
    }

    let capture_bridge = if let Ok(source) = project.open_source() {
        let capture = Rc::new(RefCell::new(crate::capture::GfxCapture::new(
            TextureStore::new_with_tuning(source, CODEC, probe_order.clone(), auxiliary_tuning),
            project.overlay().clone(),
        )));
        gfx_host.set_layer_capture(Box::new(crate::capture::SharedCapture(capture.clone())));
        Some(crate::capture::SharedCapture(capture))
    } else {
        None
    };
    vm.set_graphics_host(Box::new(gfx_host));

    vm.set_movie_host(crate::movie::build_movie_host(opts));
    let sound_state = if opts.os_sound {
        let loader = VfsSoundLoader {
            source: project.open_source()?,
        };

        let sound_state = Arc::new(Mutex::new({
            let mut sound = SoundState::new(Box::new(loader));

            sound.set_probe_opus(vm.semantics().is_v555_family());
            sound
        }));
        let yscm = vm.tables().boot.yscm.clone();
        vm.set_sound_host(Box::new(SoundHost::new(sound_state.clone(), yscm)));
        Some(sound_state)
    } else {
        None
    };

    let save_host = {
        let save_state = Arc::new(Mutex::new(SaveState::new(save_root.clone(), true)));

        if let Ok(mut state) = save_state.lock() {
            let codec = opts.save_codec.unwrap_or_else(|| detect_block_codec(project.root()));
            state.set_block_codec(codec);

            if vm.semantics().save_image == yu_rt::semantics::SaveImageMode::V555 {
                state.set_image_layout_override(Some(yu_save::image_block::LAYOUT_V555));
            }

            state.set_duplicate_dno_error(vm.semantics().save_mem_pack);

            if let Some(version) = detect_save_container_version(project.root()) {
                state.set_container_version(version);

                let wire = yu_save::profile::profile_for(version)
                    .map(|p| p.scriptpos)
                    .unwrap_or(yu_rt::scriptpos::WIRE_GOSUB_U8);
                vm.set_scriptpos_wire(wire);
            }
        }
        let yscm = vm.tables().boot.yscm.clone();
        let host = SaveHost::new(save_state, yscm);

        host.state()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .refresh_slots();
        vm.set_save_host(Box::new(host.clone()));
        Some(host)
    };
    log::info!(
        target: "yu-cli::engine",
        "startup: boot rest (gfx/sound/save)={:.1}ms",
        boot_started.elapsed().as_secs_f64() * 1000.0
    );
    Ok(BootBundle {
        vm,
        state,
        sound: sound_state,
        save_host,
        viewport,
        probe_order,
        capture_bridge,
        identity,
        display,
        patch_font,
        uif,
        font_fallback,
    })
}

fn compare_reports(soft: &RenderReport, wgpu: &RenderReport) -> Result<(), Failure> {
    let fields = [
        ("layers", soft.layers as i64, wgpu.layers as i64),
        ("visible_layers", soft.visible_layers as i64, wgpu.visible_layers as i64),
        ("passes", soft.passes as i64, wgpu.passes as i64),
        (
            "offscreen_passes",
            soft.offscreen_passes as i64,
            wgpu.offscreen_passes as i64,
        ),
        ("ops_total", soft.ops_total as i64, wgpu.ops_total as i64),
        ("ops_drawn", soft.ops_drawn as i64, wgpu.ops_drawn as i64),
        (
            "skipped_ops_total",
            soft.skipped_ops_total as i64,
            wgpu.skipped_ops_total as i64,
        ),
    ];
    let mut diffs = Vec::new();
    for (name, left, right) in fields {
        if left != right {
            diffs.push(format!("{name}: soft={left} wgpu={right}"));
        }
    }
    if diffs.is_empty() {
        Ok(())
    } else {
        Err(Failure::runtime(format!(
            "backend counts disagree (exit 2): {}",
            diffs.join("; ")
        )))
    }
}

fn push_history(history: &mut VecDeque<f64>, value: f64) {
    if history.len() == 120 {
        history.pop_front();
    }
    history.push_back(value);
}

fn average(history: &VecDeque<f64>) -> f64 {
    if history.is_empty() {
        return 0.0;
    }
    history.iter().sum::<f64>() / history.len() as f64
}

fn device_options(opts: &EngineOptions) -> DeviceOptions {
    DeviceOptions {
        backends: opts.gpu_backend.backends(),
        adapter_name: opts
            .gpu_adapter
            .as_ref()
            .map(|name| name.trim().to_string())
            .filter(|name| !name.is_empty()),
        ..DeviceOptions::default()
    }
}

fn host_paths(save_root: &std::path::Path, overrides: &HostPathOverrides) -> yu_rt::vm::HostPaths {
    crate::host_paths::resolve_host_paths(save_root, overrides, &HostPlatformHome::resolve())
}

fn read_save_path_type(root: &std::path::Path, aux: &std::path::Path) -> u32 {
    for dir in [root, aux] {
        if let Ok(bytes) = std::fs::read(dir.join("yssfs.dat")) {
            return yu_format::yssfs::save_path_type(&bytes);
        }
    }
    0
}

fn detect_block_codec(root: &std::path::Path) -> yu_format::yssd::BlockCodec {
    if root.join("YSSnp.dll").is_file() {
        yu_format::yssd::BlockCodec::Snappy
    } else {
        yu_format::yssd::BlockCodec::Zlib
    }
}

fn detect_save_container_version(root: &std::path::Path) -> Option<u32> {
    const MAGIC_CMP: [u8; 6] = [0x81, 0xFA, b'Y', b'S', b'S', b'D'];
    const WINDOW: usize = 96;
    const MAX_EXE_BYTES: u64 = 64 * 1024 * 1024;
    let mut exes: Vec<(u64, std::path::PathBuf)> = std::fs::read_dir(root)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| {
            path.is_file()
                && path
                    .extension()
                    .is_some_and(|ext| ext.to_string_lossy().eq_ignore_ascii_case("exe"))
                && !crate::patch::is_helper_exe(path)
        })
        .filter_map(|path| {
            let len = path.metadata().ok()?.len();
            (len > 0 && len <= MAX_EXE_BYTES).then_some((len, path))
        })
        .collect();
    exes.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    for (_, path) in exes {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let mut candidates = Vec::new();
        let mut at = 0usize;
        while let Some(found) = find_subslice(&bytes[at..], &MAGIC_CMP) {
            let start = at + found + MAGIC_CMP.len();
            let end = (start + WINDOW).min(bytes.len());
            if let Some(version) = first_version_cmp(&bytes[start..end]) {
                candidates.push(version);
            }
            at = start;
        }
        if candidates.is_empty() {
            continue;
        }
        let first = candidates[0];
        if candidates.iter().all(|&version| version == first) {
            log::debug!(
                target: "yu-engine::save",
                "save container version {first:#x} from {}",
                path.display()
            );
            return Some(first);
        }
    }
    None
}

fn first_version_cmp(window: &[u8]) -> Option<u32> {
    let read = |at: usize| u32::from_le_bytes([window[at], window[at + 1], window[at + 2], window[at + 3]]);
    let mut at = 0usize;
    while at < window.len() {
        let imm = match window[at] {
            0x81 if at + 6 <= window.len() && matches!(window[at + 1], 0xFA | 0xF9 | 0xFE | 0xFF | 0xFB | 0xFD) => {
                Some(read(at + 2))
            }

            0x3D if at + 5 <= window.len() => Some(read(at + 1)),
            _ => None,
        };

        if let Some(version) = imm.filter(|version| (0x10..=0xFFFF).contains(version)) {
            return Some(version);
        }
        at += 1;
    }
    None
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|window| window == needle)
}

#[cfg(test)]
mod save_version_probe_tests {
    use super::{detect_save_container_version, first_version_cmp};

    #[test]
    fn version_cmp_reads_register_immediate() {
        assert_eq!(first_version_cmp(&[0x81, 0xFA, 0xE0, 0x01, 0x00, 0x00]), Some(0x1E0));
        assert_eq!(first_version_cmp(&[0x81, 0xF9, 0x38, 0x01, 0x00, 0x00]), Some(0x138));

        assert_eq!(first_version_cmp(&[0x3D, 0xC0, 0x00, 0x00, 0x00]), Some(0x0C0));

        assert_eq!(first_version_cmp(&[0x81, 0xFA, 0x00, 0x00, 0x00, 0x00]), None);
        assert_eq!(first_version_cmp(&[0x81, 0xFA, 0x59, 0x53, 0x53, 0x44]), None);
    }

    #[test]
    fn detect_skips_exe_without_pattern() {
        let root = super::tests_support_temp_root("sv-probe-empty");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("dummy.exe"), b"not a pe").unwrap();
        assert_eq!(detect_save_container_version(&root), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    fn synthetic_exe(version: u32, len: usize) -> Vec<u8> {
        let mut bytes = vec![0x90u8; len.max(64)];
        bytes[8..14].copy_from_slice(&[0x81, 0xFA, b'Y', b'S', b'S', b'D']);
        bytes[14] = 0x81;
        bytes[15] = 0xFA;
        bytes[16..20].copy_from_slice(&version.to_le_bytes());
        bytes
    }

    #[test]
    fn detect_skips_installer_exe() {
        let root = super::tests_support_temp_root("sv-probe-installer");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("inst.exe"), synthetic_exe(0x0C0, 4096)).unwrap();
        std::fs::write(root.join("game.exe"), synthetic_exe(0x138, 2048)).unwrap();
        assert_eq!(detect_save_container_version(&root), Some(0x138));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn detect_reads_official_0495_constant() {
        let Some(sdk) = std::env::var_os("YURIS_SAMPLE_SDK0495") else {
            eprintln!("skip: YURIS_SAMPLE_SDK0495 not set (no official SDK sample; skipping explicitly)");
            return;
        };
        let sdk = std::path::PathBuf::from(&sdk);
        let dir = [sdk.clone(), sdk.join("システム")]
            .into_iter()
            .find(|dir| dir.join("yu-ris.exe").is_file())
            .unwrap_or_else(|| panic!("the official yu-ris.exe is unreadable: {}", sdk.display()));
        assert_eq!(detect_save_container_version(&dir), Some(0x1E0));
    }
}

#[cfg(test)]
fn tests_support_temp_root(tag: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/tmp")
        .join(tag)
}

#[cfg(test)]
mod realtime_clock_tests {
    use super::RealtimeClock;
    use std::time::{Duration, Instant};

    #[test]
    fn long_gap_advances_full_wall_time() {
        let t0 = Instant::now();
        let mut clock = RealtimeClock::new(t0);
        let (now_ms, delta_ms, dropped_ms) = clock.advance(t0 + Duration::from_millis(700));
        assert_eq!((now_ms, delta_ms, dropped_ms), (700, 700, 0));
        assert_eq!(clock.dropped_total_ms, 0);
    }

    #[test]
    fn explicit_cap_is_counted_not_silent() {
        let t0 = Instant::now();
        let mut clock = RealtimeClock::new(t0);
        clock.cap_ms = Some(500);
        let (now_ms, delta_ms, dropped_ms) = clock.advance(t0 + Duration::from_millis(700));
        assert_eq!((now_ms, delta_ms, dropped_ms), (500, 500, 200));
        assert_eq!(clock.dropped_total_ms, 200);
        assert_eq!(clock.dropped_frames, 1);
    }

    #[test]
    fn clearing_cap_restores_lossless_clock() {
        let t0 = Instant::now();
        let mut clock = RealtimeClock::new(t0);
        clock.cap_ms = Some(500);
        clock.advance(t0 + Duration::from_millis(700));
        clock.cap_ms = None;
        let (now_ms, delta_ms, dropped_ms) = clock.advance(t0 + Duration::from_millis(1400));
        assert_eq!((now_ms, delta_ms, dropped_ms), (1200, 700, 0));
        assert_eq!(clock.dropped_total_ms, 200, "no new drops once the cap is cleared");
    }

    #[test]
    fn pause_reset_discards_without_rewinding() {
        let t0 = Instant::now();
        let mut clock = RealtimeClock::new(t0);
        let (before, ..) = clock.advance(t0 + Duration::from_millis(100));
        assert_eq!(before, 100);

        clock.reset(t0 + Duration::from_secs(5));
        let (after, delta_ms, _) = clock.advance(t0 + Duration::from_secs(5) + Duration::from_millis(16));
        assert_eq!(after, 116);
        assert_eq!(delta_ms, 16);
    }

    #[test]
    fn sixty_hz_microseconds_average_to_one_second() {
        let t0 = Instant::now();
        let mut clock = RealtimeClock::new(t0);
        let mut sum = 0u32;
        for i in 1..=60u32 {
            let (_, delta_ms, _) = clock.advance(t0 + Duration::from_micros(16_667 * u64::from(i)));
            sum += delta_ms;
        }
        assert_eq!(clock.last_ms, 1000, "60×16.667ms should round to 1000ms");
        assert_eq!(
            sum, 1000,
            "the sum of per-frame increments must equal the total advance; no lost milliseconds"
        );
    }
}

#[cfg(test)]
mod patch_font_engine_tests {
    use super::*;

    #[test]
    fn real_patch_font_is_detected_and_forced() {
        let Some(root) = std::env::var_os("YURIS_SAMPLE_FONT_PATCH") else {
            eprintln!("skip: YURIS_SAMPLE_FONT_PATCH not set (no font patch sample; skipping explicitly)");
            return;
        };
        let font = crate::patch::detect_patch_font_in(std::path::Path::new(&root))
            .unwrap()
            .expect("the patch font should be detected");
        let actual = yu_font::families_from_bytes(&font.load().unwrap())
            .into_iter()
            .next()
            .expect("the font should have a family");

        let mut opts = EngineOptions::default();
        apply_patch_font(&mut opts, &font).unwrap();
        assert!(
            opts.font_lock,
            "patch fonts must be forced, or text named by scripts renders with the wrong glyphs"
        );
        assert_eq!(opts.font_bytes.len(), 1);
        assert!(matches!(opts.font, FontChoice::HostFont(0)));

        let mut opts = EngineOptions {
            font: FontChoice::Family(actual.clone()),
            ..EngineOptions::default()
        };
        apply_patch_font(&mut opts, &font).unwrap();
        assert!(
            opts.font_lock,
            "a host choice of the same family must also be promoted to forced"
        );
        assert_eq!(
            opts.font_bytes.len(),
            1,
            "a name without bytes must be injected on demand"
        );

        let mut opts = EngineOptions {
            font: FontChoice::Family("MS Gothic".to_string()),
            ..EngineOptions::default()
        };
        apply_patch_font(&mut opts, &font).unwrap();
        assert!(opts.font_lock, "an unlocked host font cannot decode the carrier glyphs");
        assert_eq!(opts.font_bytes.len(), 1);

        let mut opts = EngineOptions {
            font: FontChoice::Family("MS Gothic".to_string()),
            font_lock: true,
            ..EngineOptions::default()
        };
        apply_patch_font(&mut opts, &font).unwrap();
        assert!(opts.font_lock);
        assert!(opts.font_bytes.is_empty(), "an explicitly locked host font wins");
    }

    #[test]
    fn compat_mode_parse_and_policy_mapping() {
        assert_eq!(CompatMode::default(), CompatMode::Auto);
        assert!(CompatMode::parse("AUDO").is_err());
        for value in ["auto", " Auto ", "strict", "LOOSE"] {
            assert!(CompatMode::parse(value).is_ok(), "{value}");
        }
        assert!(CompatMode::parse("relaxed").is_err());
        assert_eq!(CompatMode::parse("strict").unwrap(), CompatMode::Strict);
        assert_eq!(CompatMode::parse("loose").unwrap(), CompatMode::Loose);

        assert_eq!(CompatMode::Auto.checksum_policy(), ChecksumPolicy::Strict);
        assert_eq!(CompatMode::Loose.checksum_policy(), ChecksumPolicy::Loose);
        assert_eq!(CompatMode::Strict.checksum_policy(), ChecksumPolicy::Strict);
    }
}
