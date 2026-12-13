#![forbid(unsafe_code)]
#![allow(clippy::result_large_err)]

pub mod device;
pub mod passes;
pub mod pipelines;
pub(crate) mod plan;
pub mod readback;
mod shaders;
pub mod surfaces;
mod text_gpu;
pub mod textures;

pub use device::{AdapterSummary, AndroidNdkDisplay, DeviceOptions, GpuBackend, GpuContext};
pub use readback::ReadbackCache;
pub use textures::{GpuTexture, RenderTarget, TextureCache};

pub use crate::core::{AssetIssue, RenderReport, SkippedOp, Surface, TextureStore};

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;

use yu_gfx::{BlendMode, CompositorFrame, CopyId, Viewport};
use yu_log::Diag;

use crate::wgpu::device::backend_name;
use crate::wgpu::passes::PlannedTarget;
use crate::wgpu::pipelines::PipelineCache;
use crate::wgpu::surfaces::LayerSurfaces;
use crate::wgpu::textures::{TargetSet, Vertex};

#[derive(Clone, Debug)]
pub struct GpuStats {
    pub adapter: AdapterSummary,

    pub draw_calls: u64,

    pub texture_uploads: u64,

    pub upload_bytes: u64,

    pub total_texture_uploads: u64,

    pub total_upload_bytes: u64,

    pub pipelines_created: u64,

    pub bind_groups_created: u64,

    pub pipelines: usize,

    pub bind_groups: usize,

    pub cached_textures: usize,

    pub offscreen_targets: usize,

    pub layer_composites: usize,

    pub vertex_bytes: u64,

    pub readback_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct WgpuRenderOutput {
    pub surface: Arc<Surface>,

    pub report: RenderReport,
    pub stats: GpuStats,
}

pub struct StreamingFrameOutput {
    /// CPU fallback only. Use WgpuRenderer::read_screen_now for the current frame's pixels.
    pub surface: Arc<Surface>,
    pub report: RenderReport,
    pub stats: GpuStats,
    pub screen_id: u64,
    pub screen_width: u32,
    pub screen_height: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleFilter {
    Sharp,

    Bicubic,
}

struct VertexBufferSlot {
    buffer: wgpu::Buffer,
    capacity: u64,
    bytes: Vec<u8>,
}

// Upload a single aligned span. Adjacent identical sprites can reuse both ends
// of the existing buffer even when several vertices in the middle change.
fn changed_vertices(old: &[u8], new: &[u8]) -> std::ops::Range<usize> {
    let stride = std::mem::size_of::<Vertex>();
    let first = old
        .chunks_exact(stride)
        .zip(new.chunks_exact(stride))
        .take_while(|(a, b)| a == b)
        .count()
        * stride;
    let end = if old.len() != new.len() {
        new.len()
    } else {
        new.len()
            - old[first..]
                .rchunks_exact(stride)
                .zip(new[first..].rchunks_exact(stride))
                .take_while(|(a, b)| a == b)
                .count()
                * stride
    };
    first..end
}

// A streaming host can combine the scene and the display pass in one submit.
// Snapshot readers share this slot so even a reader created at boot observes
// the scene before issuing its own copy.
struct SceneQueue {
    queue: wgpu::Queue,
    batching: Cell<bool>,
    pending: Cell<Option<wgpu::CommandBuffer>>,
}

impl SceneQueue {
    fn flush(&self) {
        if let Some(scene) = self.pending.take() {
            self.queue.submit([scene]);
        }
    }
}

/// Scoped to one host tick. An acquire timeout, skipped present or early
/// return still submits a completed scene before the next tick.
#[must_use]
pub struct PresentationBatch(Rc<SceneQueue>);

impl PresentationBatch {
    pub fn submit(self, display: wgpu::CommandBuffer) {
        match self.0.pending.take() {
            Some(scene) => self.0.queue.submit([scene, display]),
            None => self.0.queue.submit([display]),
        };
    }
}

impl Drop for PresentationBatch {
    fn drop(&mut self) {
        self.0.batching.set(false);
        self.0.flush();
    }
}

struct WgpuSnapshotSource {
    ctx: GpuContext,
    scene: Rc<SceneQueue>,
    readback: readback::ReadbackCache,
    registry: Rc<RefCell<BTreeMap<CopyId, Rc<surfaces::TexRef>>>>,

    screen_surface: Rc<RefCell<Option<surfaces::TexRef>>>,
}

impl crate::core::SnapshotSource for WgpuSnapshotSource {
    fn read(&mut self, id: CopyId) -> Option<Surface> {
        self.scene.flush();
        let (width, height, texture) = {
            let registry = self.registry.borrow();
            let target = registry.get(&id)?;
            (target.width, target.height, target.texture.clone())
        };
        let encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("yu-backend-wgpu snapshot source"),
        });
        self.readback.read_now(&self.ctx, &texture, width, height, encoder).ok()
    }

    fn read_screen(&mut self) -> Option<Surface> {
        self.scene.flush();
        let (width, height, texture) = {
            let screen = self.screen_surface.borrow();
            let target = screen.as_ref()?;
            (target.width, target.height, target.texture.clone())
        };
        let encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("yu-backend-wgpu screen source"),
        });
        let mut surface = self
            .readback
            .read_now(&self.ctx, &texture, width, height, encoder)
            .ok()?;
        force_opaque(&mut surface);
        Some(surface)
    }
}

pub struct WgpuRenderer {
    ctx: GpuContext,
    scene: Rc<SceneQueue>,
    textures: TextureStore,
    gpu_textures: TextureCache,
    pipelines: PipelineCache,
    targets: TargetSet,
    vertex_buffer: Option<VertexBufferSlot>,
    readback: ReadbackCache,

    scale_readback: ReadbackCache,

    snapshot_readback: ReadbackCache,

    frame_copy_bytes: u64,
    frame_copy_count: u64,
    total_draw_calls: u64,
    plan_scratch: passes::FramePlan,

    surfaces: LayerSurfaces,

    text_uploads: plan::TextUploads,

    backbuffer: Option<Arc<Surface>>,

    backbuffer_gpu: Option<(u64, u64)>,

    screen_surface: Rc<RefCell<Option<surfaces::TexRef>>>,

    text: crate::core::TextComposer,

    text_gpu: Option<text_gpu::TextGpuRenderer>,

    snapshot_registry: Rc<RefCell<BTreeMap<CopyId, Rc<surfaces::TexRef>>>>,

    snapshot_registry_rev: std::cell::Cell<u64>,

    live_tex_scratch: std::collections::BTreeSet<u64>,

    last_surface_released: u64,

    last_phases: crate::core::RenderPhases,

    force_bilinear_scale: bool,

    tuning: crate::core::RenderTuning,
}

impl WgpuRenderer {
    pub fn new(textures: TextureStore) -> Result<Self, Diag> {
        Self::new_with_options(textures, &DeviceOptions::default())
    }

    pub fn preload_assets(&mut self, keys: &[Vec<u8>]) -> (u64, u64) {
        self.textures.preload_parallel(keys);
        let mut errors = 0u64;
        for key in keys {
            if let Err(diag) = self.textures.resolve(key) {
                errors += 1;

                log::debug!(
                    target: "yu-render",
                    "[asset] preload miss key={}: {} {}",
                    String::from_utf8_lossy(key),
                    diag.code,
                    diag.detail
                );
            }
        }
        (keys.len() as u64, errors)
    }

    pub fn prefetch_assets(&mut self, keys: &[Vec<u8>]) -> u64 {
        self.textures.prefetch_request(keys)
    }

    pub fn prefetch_enabled(&self) -> bool {
        self.textures.prefetch_enabled()
    }

    pub fn set_defer_snapshots(&mut self, enabled: bool) {
        self.targets.set_defer_enabled(enabled);
    }

    pub fn defer_snapshots_enabled(&self) -> bool {
        self.targets.defer_enabled()
    }

    pub fn set_force_bilinear_scale(&mut self, enabled: bool) {
        self.force_bilinear_scale = enabled;
    }

    pub fn refresh_snapshot_registry(&self) {
        let rev = self.targets.snapshot_rev();
        if self.snapshot_registry_rev.get() == rev {
            return;
        }
        *self.snapshot_registry.borrow_mut() = self.targets.snapshot_refs();
        self.snapshot_registry_rev.set(rev);
    }

    pub fn snapshot_source(&self) -> Box<dyn crate::core::SnapshotSource> {
        Box::new(WgpuSnapshotSource {
            ctx: self.ctx.clone(),
            scene: Rc::clone(&self.scene),
            readback: readback::ReadbackCache::new(),
            registry: Rc::clone(&self.snapshot_registry),
            screen_surface: Rc::clone(&self.screen_surface),
        })
    }

    pub fn new_with_context(textures: TextureStore, ctx: GpuContext) -> Result<Self, Diag> {
        Self::new_with_context_and_tuning(textures, ctx, Default::default())
    }

    pub fn new_with_options(textures: TextureStore, options: &DeviceOptions) -> Result<Self, Diag> {
        Self::new_with_options_and_tuning(textures, options, Default::default())
    }

    pub fn new_with_context_and_tuning(
        textures: TextureStore,
        ctx: GpuContext,
        tuning: crate::core::RenderTuning,
    ) -> Result<Self, Diag> {
        Self::from_context(textures, ctx, tuning)
    }

    pub fn new_with_options_and_tuning(
        textures: TextureStore,
        options: &DeviceOptions,
        tuning: crate::core::RenderTuning,
    ) -> Result<Self, Diag> {
        let ctx = GpuContext::new(options)?;
        Self::from_context(textures, ctx, tuning)
    }

    fn from_context(textures: TextureStore, ctx: GpuContext, tuning: crate::core::RenderTuning) -> Result<Self, Diag> {
        let mut pipelines = PipelineCache::new(&ctx)?;

        if tuning.pipeline_prewarm {
            pipelines.prewarm(&ctx);
        }
        let text_gpu = if tuning.text_gpu && text_gpu::TextGpuRenderer::supported(&ctx) {
            match text_gpu::TextGpuRenderer::new(&ctx) {
                Ok(renderer) => Some(renderer),
                Err(diag) => {
                    log::warn!(
                        target: "yu-render",
                        "[text-gpu] disabled, falling back to CPU composition: {}",
                        diag.detail
                    );
                    None
                }
            }
        } else {
            None
        };
        let mut gpu_textures = TextureCache::new();
        gpu_textures.set_asset_timing(tuning.asset_timing);
        let mut targets = TargetSet::new();
        targets.set_defer_enabled(tuning.snapshot_defer);
        Ok(Self {
            scene: Rc::new(SceneQueue {
                queue: ctx.queue.clone(),
                batching: Cell::new(false),
                pending: Cell::new(None),
            }),
            ctx,
            textures,
            gpu_textures,
            pipelines,
            targets,
            vertex_buffer: None,
            readback: ReadbackCache::new(),
            scale_readback: ReadbackCache::new(),
            snapshot_readback: ReadbackCache::new(),
            frame_copy_bytes: 0,
            frame_copy_count: 0,
            total_draw_calls: 0,
            plan_scratch: passes::FramePlan::default(),
            surfaces: LayerSurfaces::new(),
            text_uploads: plan::TextUploads::default(),
            backbuffer: None,
            backbuffer_gpu: None,
            screen_surface: Rc::new(RefCell::new(None)),
            text: crate::core::TextComposer::with_tuning(tuning),
            text_gpu,
            snapshot_registry: Rc::new(RefCell::new(BTreeMap::new())),
            snapshot_registry_rev: std::cell::Cell::new(0),
            live_tex_scratch: std::collections::BTreeSet::new(),
            last_surface_released: 0,
            last_phases: crate::core::RenderPhases::default(),
            force_bilinear_scale: tuning.bilinear_scale,
            tuning,
        })
    }

    pub fn with_text_source(mut self, source: yu_font::FontSource) -> Self {
        self.text = crate::core::TextComposer::with_source(source);
        self
    }

    pub fn text_composer(&mut self) -> &mut crate::core::TextComposer {
        &mut self.text
    }

    #[must_use]
    pub fn render_phases(&self) -> crate::core::RenderPhases {
        self.last_phases
    }

    #[must_use]
    pub fn resource_counts(&self) -> (usize, usize, usize) {
        (
            self.surfaces.stats().live_surfaces,
            self.targets.offscreen_count(),
            self.targets.snapshot_count(),
        )
    }

    #[must_use]
    pub fn surface_stats(&self) -> crate::wgpu::surfaces::SurfaceStats {
        self.surfaces.stats()
    }

    #[must_use]
    pub fn target_bytes(&self) -> usize {
        self.targets.allocated_bytes() + self.surfaces.total_bytes()
    }

    #[must_use]
    pub fn has_snapshot(&self, id: CopyId) -> bool {
        self.targets.snapshot(id).is_some()
    }

    pub fn warm_text(&mut self) {
        let _ = self.text.warm();
    }

    #[must_use]
    pub fn font_summary(&self) -> Option<&str> {
        self.text.source_summary()
    }

    #[must_use]
    pub fn glyph_cache_stats(&self) -> Option<yu_font::CacheStats> {
        self.text.glyph_cache_stats()
    }

    #[must_use]
    pub fn force_font(&self) -> Option<&str> {
        self.text.force_font()
    }

    pub fn set_force_font(&mut self, family: Option<String>) {
        self.text.set_force_font(family);
    }

    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn adapter(&self) -> &AdapterSummary {
        &self.ctx.adapter_info
    }

    pub fn gpu(&self) -> &GpuContext {
        &self.ctx
    }

    pub fn backend(&self) -> &'static str {
        backend_name(self.ctx.backend)
    }

    pub fn reset(&mut self) {
        self.scene.flush();
        self.backbuffer = None;
        self.backbuffer_gpu = None;
        self.plan_scratch = passes::FramePlan::default();
        *self.screen_surface.borrow_mut() = None;
        self.surfaces.reset();
        for id in self.text_uploads.clear() {
            self.gpu_textures.remove(id, &mut self.pipelines);
        }
        if let Some(text_gpu) = &mut self.text_gpu {
            text_gpu.clear();
        }
        self.snapshot_registry.borrow_mut().clear();
        self.targets.clear_snapshots(&mut self.pipelines);
        self.targets.clear_offscreen(&mut self.pipelines);

        self.gpu_textures.clear_transient(&mut self.pipelines);
        self.pipelines.clear_runtime_groups();
        self.readback = ReadbackCache::new();

        self.text.clear_text_caches();
    }

    pub fn textures(&self) -> &TextureStore {
        &self.textures
    }

    pub fn textures_mut(&mut self) -> &mut TextureStore {
        &mut self.textures
    }

    pub fn asset_cached(&self, key: &[u8]) -> bool {
        self.textures.cached(key)
    }

    pub fn total_draw_calls(&self) -> u64 {
        self.total_draw_calls
    }

    pub fn render_frame(&mut self, frame: &CompositorFrame) -> Result<WgpuRenderOutput, Diag> {
        self.render_inner(frame, None, false).map(|(out, _)| out)
    }

    pub fn render_frame_scaled(
        &mut self,
        frame: &CompositorFrame,
        output: Viewport,
        filter: ScaleFilter,
    ) -> Result<WgpuRenderOutput, Diag> {
        self.render_inner(frame, Some((output, filter)), false)
            .map(|(out, _)| out)
    }

    /// Defer streaming submissions for this presentation only. The caller
    /// must use the returned batch for the display pass on the same device.
    pub fn begin_presentation(&self) -> PresentationBatch {
        assert!(!self.scene.batching.replace(true), "nested presentation");
        PresentationBatch(Rc::clone(&self.scene))
    }

    pub fn render_frame_streaming(&mut self, frame: &CompositorFrame) -> Result<StreamingFrameOutput, Diag> {
        let (out, screen) = self.render_inner(frame, None, true)?;
        let Some(screen) = screen else {
            return Err(Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                .with_detail("a streaming frame has no screen target"));
        };
        Ok(StreamingFrameOutput {
            surface: out.surface,
            report: out.report,
            stats: out.stats,
            screen_id: screen.0,
            screen_width: screen.1,
            screen_height: screen.2,
        })
    }

    #[must_use]
    pub fn screen_target(&self) -> Option<(u64, u32, u32, &wgpu::Texture)> {
        let target = self.targets.screen()?;
        Some((target.id, target.width, target.height, &target.texture))
    }

    pub fn read_snapshot(&mut self, id: CopyId) -> Option<Surface> {
        self.scene.flush();
        let (width, height, texture) = {
            let target = self.targets.snapshot(id)?;
            (target.width, target.height, target.texture.clone())
        };
        let encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("yu-backend-wgpu read snapshot"),
        });
        let surface = self
            .snapshot_readback
            .read_now(&self.ctx, &texture, width, height, encoder)
            .ok()?;
        Some(surface)
    }

    pub fn read_screen_now(&mut self) -> Result<Surface, Diag> {
        self.scene.flush();
        let (width, height, texture) = {
            let target = self.targets.screen().ok_or_else(|| {
                Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform).with_detail("no screen target to read")
            })?;
            (target.width, target.height, target.texture.clone())
        };
        let encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("yu-backend-wgpu read screen now"),
        });
        let mut surface = self.readback.read_now(&self.ctx, &texture, width, height, encoder)?;
        force_opaque(&mut surface);
        Ok(surface)
    }

    pub fn materialized_layer_sizes(&self) -> Vec<(String, u32, u32)> {
        self.surfaces
            .materialized_layer_logical()
            .into_iter()
            .map(|(id, w, h)| (id.display(), w, h))
            .collect()
    }

    pub fn resource_snapshot(&self) -> String {
        let s = self.surfaces.stats();
        let (composites, offscreen, snapshots) = self.targets.resource_counts();
        let atlas = self
            .text_gpu
            .as_ref()
            .map_or_else(|| "-".to_string(), |text| text.atlas_stats());
        let (pf_hits, _, pf_errors, pf_bytes, pf_pending) = self.textures.prefetch_stats();
        format!(
            "created={} reused={} released={} mat={} passes={} blits={} dd={} dfr={} \
             dsw={} tel={} live={}/{}MB pooled={}/{}MB comps={} off={} snap={} \
             bg={} atlas={} pf={}h/{}e/{}MB/{}p vram={}MB",
            s.created,
            s.reused,
            s.released,
            s.materialized,
            s.surface_passes,
            s.blits,
            s.snapshot_deduped,
            s.snapshots_deferred,
            s.dead_writes,
            s.transitions_elided,
            s.live_surfaces,
            s.live_bytes / (1024 * 1024),
            s.pooled,
            s.pooled_bytes / (1024 * 1024),
            composites,
            offscreen,
            snapshots,
            self.pipelines.bind_group_count(),
            atlas,
            pf_hits,
            pf_errors,
            pf_bytes / (1024 * 1024),
            pf_pending,
            self.target_bytes() / (1024 * 1024),
        )
    }

    pub fn bind_group_count(&self) -> usize {
        self.pipelines.bind_group_count()
    }

    pub fn dump_layers(&mut self, filter: &str, mut emit: impl FnMut(&str, &Surface)) -> Result<usize, Diag> {
        self.scene.flush();
        let items = self.surfaces.materialized_layers();
        let mut written = 0usize;
        for (id, tex) in items {
            let name = id.display();
            if !filter.is_empty() && !name.contains(filter) {
                continue;
            }
            let encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("yu-backend-wgpu dump layer"),
            });
            let surface = self
                .readback
                .read_now(&self.ctx, &tex.texture, tex.width, tex.height, encoder)?;
            emit(&name, &surface);
            written += 1;
        }

        let snaps: Vec<(u64, Rc<crate::wgpu::surfaces::TexRef>)> = self
            .targets
            .snapshot_refs()
            .into_iter()
            .map(|(id, tex)| (id.0, tex))
            .collect();
        for (copy_id, tex) in snaps {
            let encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("yu-backend-wgpu dump snapshot"),
            });
            let surface = self
                .readback
                .read_now(&self.ctx, &tex.texture, tex.width, tex.height, encoder)?;
            emit(&format!("snap{copy_id}"), &surface);
            written += 1;
        }
        Ok(written)
    }

    fn render_inner(
        &mut self,
        frame: &CompositorFrame,
        scale: Option<(Viewport, ScaleFilter)>,
        streaming: bool,
    ) -> Result<(WgpuRenderOutput, Option<(u64, u32, u32)>), Diag> {
        // Never let writes or readbacks for a second render overtake the first.
        self.scene.flush();
        let timing = self.tuning.render_timing;
        let started = std::time::Instant::now();

        self.textures.begin_frame_for(frame);

        let evicted = self.textures.take_evicted_keys();
        if !evicted.is_empty() {
            let released = self.gpu_textures.release_evicted(&evicted, &mut self.pipelines);
            log::debug!(
                target: "yu-render",
                "[asset] gpu textures released={released} (cache evicted={})",
                evicted.len()
            );
        }
        self.frame_copy_bytes = 0;
        self.frame_copy_count = 0;
        let snapshots_before = self.targets.resource_counts().2;
        let uploads_before = self.gpu_textures.total_uploads;
        let bytes_before = self.gpu_textures.total_upload_bytes;
        let asset_before = self.gpu_textures.asset_upload_bytes;

        let (mut plan, report, mut phases) = plan::plan(
            &self.ctx,
            frame,
            &mut self.textures,
            &mut self.gpu_textures,
            &mut self.pipelines,
            &mut self.targets,
            &mut self.surfaces,
            &mut self.text_uploads,
            self.backbuffer.as_deref(),
            &mut self.backbuffer_gpu,
            self.screen_surface.borrow().as_ref(),
            &mut self.text,
            &mut self.text_gpu,
            self.force_bilinear_scale,
            self.tuning,
            std::mem::take(&mut self.plan_scratch),
        )?;
        let t_plan = started.elapsed();

        let vertex_bytes = bytemuck::cast_slice::<Vertex, u8>(&plan.vertices);
        if !plan.vertices.is_empty() {
            self.upload_vertices(vertex_bytes)?;
        }
        let mut encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("yu-backend-wgpu frame"),
        });
        if let Some(text_gpu) = &self.text_gpu {
            text_gpu.encode(&plan.text_jobs, &mut encoder);
        }
        let encoded_draws = self.encode_passes(&plan, &mut encoder)?;
        let draw_calls = encoded_draws + u64::from(scale.is_some());
        self.total_draw_calls += draw_calls;

        let t_encode = started.elapsed() - t_plan;

        let surface_released = self.surfaces.stats().released;
        if !evicted.is_empty()
            || self.gpu_textures.retire_dirty()
            || surface_released != self.last_surface_released
            || frame.frame % 60 == 0
        {
            self.last_surface_released = surface_released;
            self.live_tex_scratch.clear();
            self.surfaces.live_texture_ids(&mut self.live_tex_scratch);
            self.targets.live_texture_ids(&mut self.live_tex_scratch);
            self.text_uploads.live_texture_ids(&mut self.live_tex_scratch);
            self.gpu_textures.collect_retired(&self.live_tex_scratch);
            self.gpu_textures.live_texture_ids(&mut self.live_tex_scratch);
            self.pipelines.retain_textures(&self.live_tex_scratch);
        }

        let screen = self.targets.screen().ok_or_else(|| {
            Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform).with_detail("no screen target at frame end")
        })?;
        let (screen_width, screen_height) = (screen.width, screen.height);
        let t_read0 = started.elapsed();
        let (screen_surface, screen_readback_bytes) = if streaming {
            // Group copies are composed from their offscreen targets. Capture clients
            // request exact pixels from the GPU on demand via snapshot_source().
            if self.scene.batching.get() {
                self.scene.pending.set(Some(encoder.finish()));
            } else {
                self.ctx.queue.submit([encoder.finish()]);
            }
            (
                streaming_surface(self.backbuffer.as_ref(), screen_width, screen_height),
                0u64,
            )
        } else {
            let mut out = self
                .readback
                .read_now(&self.ctx, &screen.texture, screen_width, screen_height, encoder)?;
            if self.tuning.readback_debug {
                log::warn!(
                    target: "yu-kernel",
                    "[rbtime] frame={} screen={}x{} read={}us",
                    frame.frame,
                    screen_width,
                    screen_height,
                    (started.elapsed() - t_read0).as_micros()
                );
            }
            force_opaque(&mut out);
            let bytes = out.rgba.len() as u64;
            (Arc::new(out), bytes)
        };
        // Copies from the last screen are materialized before the next screen pass.
        // Keep its handle across resizes, without copying the whole texture on every draw.
        {
            let mut last = self.screen_surface.borrow_mut();
            if last.as_ref().is_none_or(|previous| previous.id != screen.id) {
                *last = Some(surfaces::TexRef::from_target(screen));
            }
        }
        let t_readback = started.elapsed() - t_read0;
        phases.plan_us = t_plan.as_micros() as u64;
        phases.encode_us = t_encode.as_micros() as u64;
        phases.readback_us = t_readback.as_micros() as u64;
        phases.draw_calls = draw_calls;
        phases.copy_bytes = self.frame_copy_bytes;
        phases.copy_count = self.frame_copy_count;
        phases.snapshot_alloc = self.targets.resource_counts().2.saturating_sub(snapshots_before) as u64;
        phases.uploads = self.gpu_textures.total_uploads - uploads_before;
        phases.upload_bytes = self.gpu_textures.total_upload_bytes - bytes_before;
        phases.upload_asset_bytes = self.gpu_textures.asset_upload_bytes.saturating_sub(asset_before);

        let readback_bytes;
        let surface = match scale {
            Some((output, filter)) => {
                let mut encoder = self.ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("yu-backend-wgpu display scale"),
                });
                self.encode_scale(filter, output, &mut encoder)?;
                let target = self.targets.scale().ok_or_else(|| {
                    Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                        .with_detail("missing the display scale target")
                })?;

                let mut surface =
                    self.scale_readback
                        .read_now(&self.ctx, &target.texture, output.width, output.height, encoder)?;
                force_opaque(&mut surface);
                readback_bytes = screen_readback_bytes + surface.rgba.len() as u64;
                Arc::new(surface)
            }
            None => {
                readback_bytes = screen_readback_bytes;
                Arc::clone(&screen_surface)
            }
        };
        let screen_handle = if streaming {
            self.targets
                .screen()
                .map(|target| (target.id, target.width, target.height))
        } else {
            None
        };
        if timing {
            let total = started.elapsed();
            log::trace!(
                target: "yu-render",
                "[rt] host render_total={:.2}ms plan={:.2} encode={:.2} readback={:.2} tail={:.2} uploads={} bytes={}",
                total.as_secs_f64() * 1e3,
                t_plan.as_secs_f64() * 1e3,
                t_encode.as_secs_f64() * 1e3,
                t_readback.as_secs_f64() * 1e3,
                (total - t_plan - t_encode - t_readback).as_secs_f64() * 1e3,
                self.gpu_textures.total_uploads - uploads_before,
                self.gpu_textures.total_upload_bytes - bytes_before,
            );
        }

        self.backbuffer = Some(screen_surface);
        phases.tail_us = (started.elapsed().as_micros() as u64)
            .saturating_sub(phases.plan_us + phases.encode_us + phases.readback_us);
        phases.readback_bytes = readback_bytes;
        self.last_phases = phases;
        let stats = GpuStats {
            adapter: self.ctx.adapter_info.clone(),
            draw_calls,
            texture_uploads: self.gpu_textures.total_uploads - uploads_before,
            upload_bytes: self.gpu_textures.total_upload_bytes - bytes_before,
            total_texture_uploads: self.gpu_textures.total_uploads,
            total_upload_bytes: self.gpu_textures.total_upload_bytes,
            pipelines_created: self.pipelines.total_pipelines_created,
            bind_groups_created: self.pipelines.total_bind_groups_created,
            pipelines: self.pipelines.pipelines(),
            bind_groups: self.pipelines.bind_groups(),
            cached_textures: self.gpu_textures.cached_textures(),
            offscreen_targets: self.targets.offscreen_count(),
            layer_composites: self.surfaces.stats().surface_passes as usize,
            vertex_bytes: vertex_bytes.len() as u64,
            readback_bytes,
        };

        // Retain CPU allocations, never GPU references or commands from the prior frame.
        plan.clear();
        self.plan_scratch = plan;
        Ok((WgpuRenderOutput { surface, report, stats }, screen_handle))
    }

    fn upload_vertices(&mut self, bytes: &[u8]) -> Result<(), Diag> {
        let needed = bytes.len() as u64;
        let recreate = self.vertex_buffer.as_ref().is_none_or(|slot| slot.capacity < needed);
        if recreate {
            let capacity = needed.next_power_of_two().max(64 * 1024);
            let buffer = self.ctx.checked_oom(&format!("vertex buffer {capacity}B"), || {
                self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("yu-backend-wgpu vertices"),
                    size: capacity,
                    usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })?;
            self.vertex_buffer = Some(VertexBufferSlot {
                buffer,
                capacity,
                bytes: Vec::new(),
            });
        }
        let slot = self.vertex_buffer.as_mut().expect("vertex buffer created above");
        if slot.bytes == bytes {
            return Ok(());
        }
        let changed = changed_vertices(&slot.bytes, bytes);
        slot.bytes.resize(bytes.len(), 0);
        if !changed.is_empty() {
            slot.bytes[changed.clone()].copy_from_slice(&bytes[changed.clone()]);
            self.ctx
                .queue
                .write_buffer(&slot.buffer, changed.start as u64, &bytes[changed]);
        }
        Ok(())
    }

    fn encode_passes(&mut self, plan: &passes::FramePlan, encoder: &mut wgpu::CommandEncoder) -> Result<u64, Diag> {
        let mut draw_calls = 0u64;
        let pipelines = &self.pipelines;
        let targets = &self.targets;
        let gpu = &self.gpu_textures;
        let vertex_buffer = self.vertex_buffer.as_ref().map(|slot| &slot.buffer);
        let resolve_view = |id: u64| -> Option<&wgpu::TextureView> {
            plan.views
                .get(&id)
                .or_else(|| gpu.get(id).map(|texture| &texture.view))
                .or_else(|| targets.view_by_id(id))
        };
        let resolve_texture = |id: u64| -> Option<&wgpu::Texture> {
            plan.textures
                .get(&id)
                .or_else(|| gpu.get(id).map(|texture| &texture.texture))
                .or_else(|| targets.texture_by_id(id))
        };
        for pass in &plan.passes {
            for id in &pass.clear_targets {
                let Some(view) = resolve_view(*id) else {
                    return Err(Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                        .with_detail(format!("clear target {id} missing")));
                };
                let attachments = [Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })];
                let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
                    label: Some("yu-backend-wgpu clear"),
                    color_attachments: &attachments,
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }

            for (id, color) in &pass.clear_colors {
                let Some(view) = resolve_view(*id) else {
                    return Err(Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                        .with_detail(format!("solid clear target {id} missing")));
                };
                let attachments = [Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: f64::from(color[0]),
                            g: f64::from(color[1]),
                            b: f64::from(color[2]),
                            a: f64::from(color[3]),
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })];
                let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    multiview_mask: None,
                    label: Some("yu-backend-wgpu clear color"),
                    color_attachments: &attachments,
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
            }
            let Some(planned_target) = pass.target.as_ref() else {
                continue;
            };
            if matches!(planned_target, PlannedTarget::Commands) {
                for blit in &pass.blits {
                    let source = resolve_texture(blit.source_id).ok_or_else(|| {
                        Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform).with_detail(format!(
                            "blit({}) source texture {} missing",
                            blit.label, blit.source_id
                        ))
                    })?;
                    let dest = resolve_texture(blit.dest_id).ok_or_else(|| {
                        Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                            .with_detail(format!("blit({}) target texture {} missing", blit.label, blit.dest_id))
                    })?;
                    encoder.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: source,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: blit.src_origin.0,
                                y: blit.src_origin.1,
                                z: 0,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: dest,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: blit.dst_origin.0,
                                y: blit.dst_origin.1,
                                z: 0,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::Extent3d {
                            width: blit.width,
                            height: blit.height,
                            depth_or_array_layers: 1,
                        },
                    );
                    self.frame_copy_bytes = self.frame_copy_bytes.saturating_add(
                        u64::from(blit.width)
                            .saturating_mul(u64::from(blit.height))
                            .saturating_mul(8),
                    );
                    self.frame_copy_count += 1;
                }

                for paint in &pass.paints {
                    let Some(view) = resolve_view(paint.target_id) else {
                        return Err(Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                            .with_detail(format!("fill target {} missing", paint.target_id)));
                    };
                    let pipeline = pipelines.paint_pipeline(paint.alpha_only).ok_or_else(|| {
                        Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                            .with_detail("fill pipeline missing")
                    })?;
                    let bind = pipelines
                        .paint_bind_group(paint.alpha_only, paint.color)
                        .ok_or_else(|| {
                            Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                                .with_detail("fill bind group missing")
                        })?;
                    let attachments = [Some(wgpu::RenderPassColorAttachment {
                        view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                    })];
                    let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        multiview_mask: None,
                        label: Some("yu-backend-wgpu surface paint"),
                        color_attachments: &attachments,
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    if let Some(buffer) = vertex_buffer {
                        render_pass.set_vertex_buffer(0, buffer.slice(..));
                    }
                    render_pass.set_pipeline(pipeline);
                    render_pass.set_bind_group(0, bind, &[]);
                    render_pass.draw(paint.first_vertex..paint.first_vertex + 6, 0..1);
                }
                continue;
            }
            let target_view: &wgpu::TextureView = match planned_target {
                PlannedTarget::Screen => targets.screen().map(|target| &target.view).ok_or_else(|| {
                    Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                        .with_detail("missing the screen target")
                })?,
                PlannedTarget::Offscreen(id) => targets.offscreen(id).map(|target| &target.view).ok_or_else(|| {
                    Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                        .with_detail(format!("missing offscreen target {}", id.display()))
                })?,
                PlannedTarget::Surface(id) => resolve_view(*id).ok_or_else(|| {
                    Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                        .with_detail(format!("missing layer surface {id}"))
                })?,
                PlannedTarget::Commands => unreachable!("handled above"),
            };
            let load = if pass.load {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(pass.clear)
            };
            let attachments = [Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load,
                    store: wgpu::StoreOp::Store,
                },
            })];
            let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                multiview_mask: None,
                label: Some("yu-backend-wgpu pass"),
                color_attachments: &attachments,
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if let Some(buffer) = vertex_buffer {
                if !pass.draws.is_empty() {
                    render_pass.set_vertex_buffer(0, buffer.slice(..));
                }
            }
            let mut current_pipeline: Option<(BlendMode, u8)> = None;
            let mut current_bind = None;
            let mut index = 0usize;
            while index < pass.draws.len() {
                let draw = &pass.draws[index];
                let (pipeline, pipe_kind) = match &draw.kind {
                    passes::DrawKind::Quad => (pipelines.pipeline(draw.blend, false), 0u8),
                    passes::DrawKind::GroupQuad => (pipelines.pipeline(draw.blend, true), 4u8),
                    passes::DrawKind::TransitionPsc { .. } => (pipelines.psc_pipeline(draw.blend), 2),
                    passes::DrawKind::TransitionPsd { .. } => (pipelines.psd_pipeline(draw.blend), 3),
                    passes::DrawKind::Aux { pipeline, .. } => match pipeline {
                        passes::AuxPipeline::LayerMerge => (pipelines.layer_merge_pipeline(), 10),
                        passes::AuxPipeline::Composite => (pipelines.composite_pipeline(), 6),
                        passes::AuxPipeline::Lerp => (pipelines.lerp_pipeline(), 7),
                        passes::AuxPipeline::Transition => (pipelines.anchor_transition_pipeline(), 11),
                        passes::AuxPipeline::Transform => (pipelines.transform_pipeline(), 8),
                        passes::AuxPipeline::Resample => (pipelines.resample_pipeline(), 9),
                    },
                };
                let pipeline = pipeline.ok_or_else(|| {
                    Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform).with_detail(format!(
                        "missing the {} pipeline for blend {}",
                        draw.blend.name(),
                        if pipe_kind == 0 { "" } else { "surface write" }
                    ))
                })?;
                let key = (draw.blend, pipe_kind);
                if current_pipeline != Some(key) {
                    render_pass.set_pipeline(pipeline);
                    current_pipeline = Some(key);
                }
                let bind = match &draw.kind {
                    passes::DrawKind::TransitionPsc { bind_index } | passes::DrawKind::TransitionPsd { bind_index } => {
                        &plan.transition_bind_groups[*bind_index as usize]
                    }
                    passes::DrawKind::Aux { bind_index, .. } => &plan.aux_bind_groups[*bind_index as usize],
                    passes::DrawKind::Quad | passes::DrawKind::GroupQuad => {
                        pipelines.bind_group(draw.texture_id, draw.filter).ok_or_else(|| {
                            Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform).with_detail(format!(
                                "missing the bind group for texture {} / {:?}",
                                draw.texture_id, draw.filter
                            ))
                        })?
                    }
                };
                let bind_key = match &draw.kind {
                    passes::DrawKind::TransitionPsc { bind_index } | passes::DrawKind::TransitionPsd { bind_index } => {
                        (u64::MAX - u64::from(*bind_index), draw.filter)
                    }
                    passes::DrawKind::Aux { bind_index, .. } => (u64::MAX / 2 - u64::from(*bind_index), draw.filter),
                    passes::DrawKind::Quad | passes::DrawKind::GroupQuad => (draw.texture_id, draw.filter),
                };
                if current_bind != Some(bind_key) {
                    render_pass.set_bind_group(0, bind, &[]);
                    current_bind = Some(bind_key);
                }

                if matches!(draw.kind, passes::DrawKind::Aux { .. }) {
                    render_pass.draw(0..3, 0..1);
                    draw_calls += 1;
                    index += 1;
                } else if matches!(draw.kind, passes::DrawKind::Quad | passes::DrawKind::GroupQuad) {
                    let mut end = index + 1;
                    while end < pass.draws.len() {
                        let next = &pass.draws[end];
                        let same_kind = matches!(
                            (&draw.kind, &next.kind),
                            (passes::DrawKind::Quad, passes::DrawKind::Quad)
                                | (passes::DrawKind::GroupQuad, passes::DrawKind::GroupQuad)
                        );
                        if same_kind
                            && next.blend == draw.blend
                            && next.texture_id == draw.texture_id
                            && next.filter == draw.filter
                        {
                            end += 1;
                        } else {
                            break;
                        }
                    }
                    let first = pass.first_vertex + (index as u32) * 6;
                    let count = ((end - index) as u32) * 6;
                    render_pass.draw(first..first + count, 0..1);
                    draw_calls += 1;
                    index = end;
                } else {
                    let first = pass.first_vertex + (index as u32) * 6;
                    render_pass.draw(first..first + 6, 0..1);
                    draw_calls += 1;
                    index += 1;
                }
            }
        }
        Ok(draw_calls)
    }

    fn encode_scale(
        &mut self,
        filter: ScaleFilter,
        output: Viewport,
        encoder: &mut wgpu::CommandEncoder,
    ) -> Result<(), Diag> {
        let screen = self.targets.screen().ok_or_else(|| {
            Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                .with_detail("display scale missing the screen source texture")
        })?;
        let source_id = screen.id;
        let source_width = screen.width;
        let source_height = screen.height;
        let source_view = screen.view.clone();

        self.pipelines.ensure_scale_pipeline(&self.ctx, filter)?;

        let param = match filter {
            ScaleFilter::Sharp => [1.25, 1.25],
            ScaleFilter::Bicubic => [2.0 / source_width as f32, 0.0],
        };
        self.pipelines.ensure_scale_bind_group(
            &self.ctx,
            source_id,
            &source_view,
            filter,
            [source_width as f32, source_height as f32],
            param,
        )?;
        self.targets
            .ensure_scale(&self.ctx, output.width, output.height, &mut self.pipelines)?;

        let pipeline = self.pipelines.scale_pipeline(filter).ok_or_else(|| {
            Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                .with_detail("missing the display scale pipeline")
        })?;
        let bind = self
            .pipelines
            .scale_bind_group(source_id, filter, [source_width as f32, source_height as f32], param)
            .ok_or_else(|| {
                Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                    .with_detail("missing the display scale bind group")
            })?;
        let target = self.targets.scale().ok_or_else(|| {
            Diag::fatal(device::code::TARGET, yu_log::Boundary::Platform)
                .with_detail("missing the display scale target")
        })?;

        let attachments = [Some(wgpu::RenderPassColorAttachment {
            view: &target.view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                store: wgpu::StoreOp::Store,
            },
        })];
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            multiview_mask: None,
            label: Some("yu-backend-wgpu display scale"),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(0, bind, &[]);
        render_pass.draw(0..6, 0..1);
        Ok(())
    }
}

fn streaming_surface(previous: Option<&Arc<Surface>>, width: u32, height: u32) -> Arc<Surface> {
    match previous {
        Some(surface) if (surface.width, surface.height) == (width, height) => Arc::clone(surface),
        _ => Arc::new(Surface::new(width, height, [0, 0, 0, 255])),
    }
}

fn force_opaque(surface: &mut Surface) {
    let rgba = &mut surface.rgba;
    let mut chunks = rgba.chunks_exact_mut(64);
    for px in &mut chunks {
        px[3] = 255;
        px[7] = 255;
        px[11] = 255;
        px[15] = 255;
        px[19] = 255;
        px[23] = 255;
        px[27] = 255;
        px[31] = 255;
        px[35] = 255;
        px[39] = 255;
        px[43] = 255;
        px[47] = 255;
        px[51] = 255;
        px[55] = 255;
        px[59] = 255;
        px[63] = 255;
    }
    for px in chunks.into_remainder().chunks_exact_mut(4) {
        px[3] = 255;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yu_gfx::{
        Clear, CopyKind, CopyOp, CopyRegion, CopySource, CopyTiming, LayerId, Op, OpStatus, Pass, PassTarget,
    };

    #[test]
    fn vertex_updates_match_full_buffer_writes() {
        let stride = std::mem::size_of::<Vertex>();
        let mut old = vec![0; 6 * stride];
        for (count, changed) in [(6, 2), (8, 7), (5, 4), (4, 0), (4, 0), (3, 2)] {
            let mut next = old.clone();
            next.resize(count * stride, 0);
            next[changed * stride + 3] = 42;
            let span = changed_vertices(&old, &next);
            assert_eq!(span.start % 4, 0);
            assert_eq!(span.end % 4, 0);
            old.resize(next.len(), 0);
            old[span.clone()].copy_from_slice(&next[span]);
            assert_eq!(old, next);
        }
    }

    #[test]
    fn streaming_screen_fallback_reuses_only_matching_sizes() {
        let initial = streaming_surface(None, 4, 2);
        assert!(Arc::ptr_eq(&initial, &streaming_surface(Some(&initial), 4, 2)));
        let resized = streaming_surface(Some(&initial), 2, 4);
        assert_eq!(*resized, Surface::new(2, 4, [0, 0, 0, 255]));
    }

    fn copy_pass(id: u64, source: CopySource) -> Pass {
        let dest = LayerId::new(format!(":/W0/COPY{id}"));
        let mut pass = Pass::new(PassTarget::Texture(dest.clone()));
        pass.ops.push(Op::Copy(CopyOp {
            seq: id,
            id: CopyId(id),
            kind: CopyKind::Copy,
            source,
            source_texture: None,
            dest_texture_before: None,
            blank_if_source_missing: false,
            texts: Vec::new(),
            dest,
            region: CopyRegion::Full,
            timing: CopyTiming::CommandCurrent,
            status: OpStatus::Executable,
        }));
        pass
    }

    #[test]
    fn independent_group_survives_texture_pass_and_competing_group_writers() {
        use passes::{reusable_groups, PlannedPass, PlannedTarget};
        let mut frame = CompositorFrame::new(1, Viewport::new(8, 8));
        let a = LayerId::new(b"A");
        let b = LayerId::new(b"B");
        let c = LayerId::new(b"C");
        frame.passes.push(copy_pass(1, CopySource::Layer(LayerId::new(b"A/L"))));
        for group in [&a, &b, &c, &c] {
            frame.passes.push(Pass::new(PassTarget::Offscreen(group.clone())));
        }
        let prior = PlannedPass {
            target: Some(PlannedTarget::Offscreen(b.clone())),
            ..Default::default()
        };
        let reusable = reusable_groups(&frame, &[prior]);
        assert_eq!(reusable.len(), 1);
        assert!(reusable.contains(&a));
    }

    #[test]
    #[ignore = "requires a graphics adapter"]
    fn resized_asset_retires_bindings_but_preserves_snapshot_aliases() {
        use pipelines::FilterKind;
        use yu_vfs::{Codec, MemSource};

        let store = TextureStore::new(Box::new(MemSource::new(Codec::Cp932)), Codec::Cp932, Vec::new());
        let mut renderer = WgpuRenderer::new(store).unwrap();
        let key = b":subtitle/current";
        let mut first = None;
        let mut aliases = std::collections::BTreeSet::new();
        for n in 0..16 {
            let width = if n % 2 == 0 { 8 } else { 16 };
            renderer
                .textures
                .insert_rgba(key, width, 1, [n, 0, 0, 255].repeat(width as usize));
            let id = renderer
                .gpu_textures
                .ensure_asset(&renderer.ctx, &mut renderer.textures, key)
                .unwrap();
            let texture = renderer.gpu_textures.get(id).unwrap();
            renderer
                .pipelines
                .ensure_bind_group(&renderer.ctx, id, &texture.view, FilterKind::Point)
                .unwrap();
            if n == 0 {
                first = Some(id);
                renderer.targets.set_snapshot(
                    CopyId(7),
                    Rc::new(surfaces::TexRef {
                        id,
                        width,
                        height: 1,
                        texture: texture.texture.clone(),
                        view: texture.view.clone(),
                    }),
                );
            }
            aliases.clear();
            renderer.targets.live_texture_ids(&mut aliases);
            if n > 0 {
                assert!(renderer.gpu_textures.retire_dirty());
            }
            renderer.gpu_textures.collect_retired(&aliases);
            renderer.gpu_textures.live_texture_ids(&mut aliases);
            renderer.pipelines.retain_textures(&aliases);
            assert!(renderer.gpu_textures.get(first.unwrap()).is_some());
            assert_eq!(renderer.gpu_textures.cached_textures(), if n == 0 { 1 } else { 2 });
        }
        assert_eq!(
            renderer.read_snapshot(CopyId(7)).unwrap(),
            Surface::new(8, 1, [0, 0, 0, 255])
        );
        // Dropping the last alias lets the periodic collection retire its old ID.
        let frame = CompositorFrame::new(60, Viewport::new(8, 8));
        renderer.render_frame_streaming(&frame).unwrap();
        assert!(renderer.gpu_textures.get(first.unwrap()).is_none());
        assert_eq!(renderer.gpu_textures.cached_textures(), 1);
        assert_eq!(renderer.bind_group_count(), 1);
    }

    #[test]
    fn presentation_batch_orders_scene_and_flushes_on_capture_or_skip() {
        use yu_vfs::{Codec, MemSource};
        let ctx = match GpuContext::new(&DeviceOptions::default()) {
            Ok(ctx) => ctx,
            Err(d) if d.code == device::code::ADAPTER_UNAVAILABLE => {
                eprintln!("skipping GPU test: {}", d.detail);
                return;
            }
            Err(d) => panic!("GPU initialization failed: {d:?}"),
        };
        let store = TextureStore::new(Box::new(MemSource::new(Codec::Cp932)), Codec::Cp932, Vec::new());
        let mut renderer = WgpuRenderer::new_with_context(store, ctx).unwrap();
        let mut reader = renderer.snapshot_source();
        let mut scene = CompositorFrame::new(1, Viewport::new(4, 4));
        scene.clear = Clear::explicit([255, 0, 0, 255]);
        let batch = renderer.begin_presentation();
        renderer.render_frame_streaming(&scene).unwrap();
        let pending = renderer.scene.pending.take().expect("scene waits for display");
        renderer.scene.pending.set(Some(pending));
        let screen = renderer.screen_target().unwrap().3;
        let dest = renderer.ctx.device.create_texture(&wgpu::TextureDescriptor {
            texture_binding_view_dimension: None,
            label: Some("presentation batch test"),
            size: screen.size(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: screen.format(),
            usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let mut display = renderer.ctx.device.create_command_encoder(&Default::default());
        display.copy_texture_to_texture(screen.as_image_copy(), dest.as_image_copy(), screen.size());
        batch.submit(display.finish());
        assert_eq!(
            readback::read_texture(&renderer.ctx, &dest, 4, 4).unwrap(),
            Surface::new(4, 4, [255, 0, 0, 255])
        );

        let batch = renderer.begin_presentation();
        scene.clear = Clear::explicit([0, 255, 0, 255]);
        renderer.render_frame_streaming(&scene).unwrap();
        assert_eq!(reader.read_screen().unwrap(), Surface::new(4, 4, [0, 255, 0, 255]));
        assert!(renderer.scene.pending.take().is_none());
        drop(batch);

        // An acquire timeout returns before submitting the display commands.
        let batch = renderer.begin_presentation();
        scene.clear = Clear::explicit([0, 0, 255, 255]);
        renderer.render_frame_streaming(&scene).unwrap();
        drop(batch);
        assert!(renderer.scene.pending.take().is_none());
        assert_eq!(
            renderer.read_screen_now().unwrap(),
            Surface::new(4, 4, [0, 0, 255, 255])
        );

        let batch = renderer.begin_presentation();
        renderer.render_frame_streaming(&scene).unwrap();
        renderer.reset();
        assert!(renderer.scene.pending.take().is_none());
        assert!(reader.read_screen().is_none());
        drop(batch);
    }

    #[test]
    fn streaming_screen_snapshot_precedes_overwrite_and_group_stays_on_gpu() {
        use yu_vfs::{Codec, MemSource};
        let ctx = match GpuContext::new(&DeviceOptions::default()) {
            Ok(ctx) => ctx,
            Err(d) if d.code == device::code::ADAPTER_UNAVAILABLE => {
                eprintln!("skipping GPU test: {}", d.detail);
                return;
            }
            Err(d) => panic!("GPU initialization failed: {d:?}"),
        };
        let store = TextureStore::new(Box::new(MemSource::new(Codec::Cp932)), Codec::Cp932, Vec::new());
        let mut renderer = WgpuRenderer::new_with_context(store, ctx).unwrap();
        renderer.set_defer_snapshots(true);
        let mut source = renderer.snapshot_source();
        assert!(source.read_screen().is_none());

        let mut first = CompositorFrame::new(1, Viewport::new(4, 3));
        first.clear = Clear::explicit([255, 0, 0, 128]);
        let initial = renderer.render_frame_streaming(&first).unwrap();
        assert_eq!(initial.stats.readback_bytes, 0);
        assert_eq!(renderer.screen_surface.borrow().as_ref().unwrap().id, initial.screen_id);
        assert_eq!(source.read_screen().unwrap(), Surface::new(4, 3, [255, 0, 0, 255]));

        let main = LayerId::new(b":/W0/");
        let group = LayerId::new(b":/W0/G/");
        let mut offscreen = Pass::new(PassTarget::Offscreen(group.clone()));
        offscreen.clear = Some(Clear::explicit([0, 255, 0, 255]));
        let mut second = CompositorFrame::new(2, first.viewport);
        second.clear = Clear::explicit([0, 0, 255, 255]);
        second.passes.push(copy_pass(1, CopySource::Screen(main.clone())));
        second.passes.push(copy_pass(2, CopySource::Group(group)));
        second.passes.push(offscreen);
        let next = renderer.render_frame_streaming(&second).unwrap();
        assert_eq!(next.screen_id, initial.screen_id);
        assert_eq!(next.stats.readback_bytes, 0);
        renderer.refresh_snapshot_registry();
        assert_eq!(source.read(CopyId(1)).unwrap(), Surface::new(4, 3, [255, 0, 0, 128]));
        assert_eq!(source.read(CopyId(2)).unwrap(), Surface::new(4, 3, [0, 255, 0, 255]));
        assert_eq!(source.read_screen().unwrap(), Surface::new(4, 3, [0, 0, 255, 255]));

        let mut third = CompositorFrame::new(3, Viewport::new(2, 5));
        third.clear = Clear::explicit([255, 255, 0, 0]);
        third.passes.push(copy_pass(3, CopySource::Screen(main)));
        let cpu = renderer.render_frame(&third).unwrap();
        assert_eq!(cpu.stats.readback_bytes, 2 * 5 * 4);
        assert_eq!(*cpu.surface, Surface::new(2, 5, [255, 255, 0, 255]));
        assert_eq!(
            renderer.read_snapshot(CopyId(3)).unwrap(),
            Surface::new(4, 3, [0, 0, 255, 255])
        );
        assert_eq!(source.read_screen().unwrap(), *cpu.surface);
        renderer.reset();
        assert!(source.read_screen().is_none());
    }

    #[test]
    fn vertex_layout_is_tightly_packed() {
        assert_eq!(Vertex::SIZE, 20);
        let vertex = Vertex {
            position: [1.0, 2.0],
            uv: [3.0, 4.0],
            alpha: 5.0,
        };
        let bytes = bytemuck::bytes_of(&vertex);
        assert_eq!(bytes.len(), 20);
        assert_eq!(f32::from_ne_bytes(bytes[0..4].try_into().unwrap()), 1.0);
        assert_eq!(f32::from_ne_bytes(bytes[16..20].try_into().unwrap()), 5.0);
    }
}
