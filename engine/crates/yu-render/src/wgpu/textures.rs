use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::core::TextureStore;
use bytemuck::Pod;
use yu_gfx::{CopyId, LayerId};

use crate::wgpu::surfaces::{Content, LayerSurfaces, TexRef};
use yu_log::Diag;

use crate::wgpu::device::{code, GpuContext};
use crate::wgpu::pipelines::{PipelineCache, TARGET_FORMAT};

static NEXT_TEXTURE_ID: AtomicU64 = AtomicU64::new(1);

pub(crate) fn allocate_texture_id() -> u64 {
    NEXT_TEXTURE_ID.fetch_add(1, Ordering::Relaxed)
}

const TARGET_USAGE: wgpu::TextureUsages = wgpu::TextureUsages::RENDER_ATTACHMENT
    .union(wgpu::TextureUsages::TEXTURE_BINDING)
    .union(wgpu::TextureUsages::COPY_SRC)
    .union(wgpu::TextureUsages::COPY_DST)
    .union(wgpu::TextureUsages::STORAGE_BINDING);

pub struct GpuTexture {
    pub id: u64,
    pub width: u32,
    pub height: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

const MOVIE_SLOTS: usize = 4;

#[derive(Clone, Copy, Default)]
struct MovieSlot {
    frame: Option<u32>,
    id: u64,
    width: u32,
    height: u32,
}

pub struct TextureCache {
    textures: BTreeMap<u64, GpuTexture>,

    asset_ids: BTreeMap<Vec<u8>, (u64, u64)>,

    asset_texture_ids: std::collections::BTreeSet<u64>,

    asset_keys: BTreeMap<u64, Vec<u8>>,

    // Replaced assets may still be aliased by snapshots or retained surfaces.
    retired_assets: Vec<u64>,
    retire_dirty: bool,

    movie_slots: BTreeMap<Vec<u8>, Vec<MovieSlot>>,
    solid_id: Option<u64>,

    solid_fills: BTreeMap<[u8; 4], u64>,

    pub total_upload_bytes: u64,

    pub asset_upload_bytes: u64,

    pub total_uploads: u64,

    asset_timing: bool,
}

impl TextureCache {
    pub fn new() -> Self {
        Self {
            textures: BTreeMap::new(),
            asset_ids: BTreeMap::new(),
            asset_texture_ids: std::collections::BTreeSet::new(),
            asset_keys: BTreeMap::new(),
            retired_assets: Vec::new(),
            retire_dirty: false,
            movie_slots: BTreeMap::new(),
            solid_id: None,
            solid_fills: BTreeMap::new(),
            total_upload_bytes: 0,
            asset_upload_bytes: 0,
            total_uploads: 0,
            asset_timing: false,
        }
    }

    pub fn set_asset_timing(&mut self, enabled: bool) {
        self.asset_timing = enabled;
    }

    pub fn cached_textures(&self) -> usize {
        self.textures.len()
    }

    pub fn release_evicted(
        &mut self,
        keys: &[Vec<u8>],
        pipelines: &mut crate::wgpu::pipelines::PipelineCache,
    ) -> usize {
        let mut released = 0usize;
        for key in keys {
            let Some((id, _)) = self.asset_ids.remove(key) else {
                continue;
            };
            self.asset_texture_ids.remove(&id);
            self.asset_keys.remove(&id);

            if self.textures.remove(&id).is_some() {
                pipelines.forget_texture(id);
                released += 1;
            }
        }
        released
    }

    pub fn get(&self, id: u64) -> Option<&GpuTexture> {
        self.textures.get(&id)
    }

    pub fn asset_id(&self, key: &[u8]) -> Option<u64> {
        self.asset_ids.get(key).map(|(id, _)| *id)
    }

    pub fn asset_key_for_id(&self, id: u64) -> Option<&[u8]> {
        self.asset_keys.get(&id).map(Vec::as_slice)
    }

    pub fn ensure_asset(&mut self, ctx: &GpuContext, store: &mut TextureStore, key: &[u8]) -> Result<u64, Diag> {
        let texture = store.resolve_shared(key)?;
        let generation = store.generation(key).unwrap_or(0);
        let (width, height) = (texture.width, texture.height);
        if let Some((id, cached)) = self.asset_ids.get(key).copied() {
            if cached == generation {
                return Ok(id);
            }

            let overwritten = self
                .textures
                .get(&id)
                .is_some_and(|entry| entry.width == width && entry.height == height);
            if overwritten {
                let entry = self.textures.get(&id).expect("checked above");
                let upload = wgpu::TexelCopyTextureInfo {
                    texture: &entry.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                };
                ctx.queue.write_texture(
                    upload,
                    &texture.rgba,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 4),
                        rows_per_image: Some(height),
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                self.total_upload_bytes = self.total_upload_bytes.saturating_add(texture.rgba.len() as u64);
                self.total_uploads = self.total_uploads.saturating_add(1);
                self.asset_ids.insert(key.to_vec(), (id, generation));
                return Ok(id);
            }
        }
        let bytes = texture.rgba.len();
        let started = std::time::Instant::now();
        let uploaded = self.upload(ctx, width, height, &texture.rgba, "asset texture")?;
        let upload_us = started.elapsed().as_micros() as u64;
        // Keep the previous mapping intact until the replacement upload succeeds.
        if let Some((old, _)) = self.asset_ids.insert(key.to_vec(), (uploaded, generation)) {
            self.asset_texture_ids.remove(&old);
            self.asset_keys.remove(&old);
            self.retired_assets.push(old);
            self.retire_dirty = true;
        }
        self.asset_texture_ids.insert(uploaded);
        self.asset_keys.insert(uploaded, key.to_vec());
        self.asset_upload_bytes = self.asset_upload_bytes.saturating_add(bytes as u64);
        if self.asset_timing {
            log::warn!(
                target: "yu-render",
                "[asset] upload key={} size={}x{} bytes={} upload={}us",
                String::from_utf8_lossy(key),
                width,
                height,
                bytes,
                upload_us
            );
        }
        Ok(uploaded)
    }

    pub fn ensure_movie(
        &mut self,
        ctx: &GpuContext,
        store: &mut TextureStore,
        asset: &[u8],
        frame: u32,
    ) -> Result<u64, Diag> {
        let index = (frame as usize) % MOVIE_SLOTS;
        if let Some(slot) = self.movie_slots.get(asset).and_then(|s| s.get(index)) {
            if slot.frame == Some(frame) {
                return Ok(slot.id);
            }
        }
        let pixels = store.resolve_movie(asset, frame)?;
        let (width, height, bytes) = (pixels.width, pixels.height, pixels.rgba.as_slice());
        let reusable = self
            .movie_slots
            .get(asset)
            .and_then(|s| s.get(index))
            .filter(|s| s.width == width && s.height == height)
            .map(|s| s.id);
        let id = match reusable {
            Some(id) => {
                let texture = self.textures.get(&id).expect("movie slot texture tracked");
                let upload = wgpu::TexelCopyTextureInfo {
                    texture: &texture.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                };
                ctx.queue.write_texture(
                    upload,
                    bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 4),
                        rows_per_image: Some(height),
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                id
            }
            None => {
                let new_id = self.upload(ctx, width, height, bytes, "movie frame")?;
                self.total_upload_bytes = self.total_upload_bytes.saturating_add(bytes.len() as u64);
                if let Some(old) = self
                    .movie_slots
                    .get(asset)
                    .and_then(|s| s.get(index))
                    .filter(|s| s.id != 0 && s.id != new_id)
                    .map(|s| s.id)
                {
                    self.textures.remove(&old);
                }
                new_id
            }
        };
        let slots = self.movie_slots.entry(asset.to_vec()).or_default();
        while slots.len() <= index {
            slots.push(MovieSlot::default());
        }
        slots[index] = MovieSlot {
            frame: Some(frame),
            id,
            width,
            height,
        };
        Ok(id)
    }

    pub fn ensure_solid_black(&mut self, ctx: &GpuContext) -> Result<u64, Diag> {
        if let Some(id) = self.solid_id {
            return Ok(id);
        }
        let id = self.upload(ctx, 1, 1, &[0, 0, 0, 255], "solid black 1x1")?;
        self.solid_id = Some(id);
        Ok(id)
    }

    pub fn ensure_solid_color(&mut self, ctx: &GpuContext, rgba: [u8; 4]) -> Result<u64, Diag> {
        if let Some(id) = self.solid_fills.get(&rgba) {
            return Ok(*id);
        }
        let id = self.upload(ctx, 1, 1, &rgba, "solid color 1x1")?;
        self.solid_fills.insert(rgba, id);
        Ok(id)
    }

    pub(crate) fn upload(
        &mut self,
        ctx: &GpuContext,
        width: u32,
        height: u32,
        rgba: &[u8],
        label: &str,
    ) -> Result<u64, Diag> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or_else(|| {
                Diag::fatal(code::LIMIT, yu_log::Boundary::Platform)
                    .with_detail(format!("{label} size {width}x{height} overflows usize"))
            })?;
        if rgba.len() != expected {
            return Err(
                Diag::fatal(code::TARGET, yu_log::Boundary::Platform).with_detail(format!(
                    "{label} byte count {} disagrees with {width}x{height}x4={expected}",
                    rgba.len()
                )),
            );
        }
        ctx.check_dimensions(width, height, label)?;

        let descriptor = wgpu::TextureDescriptor {
            texture_binding_view_dimension: None,
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: TARGET_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        };
        let texture = ctx.checked_oom(&format!("{label} {width}x{height}"), || {
            use wgpu::util::DeviceExt as _;
            ctx.device
                .create_texture_with_data(&ctx.queue, &descriptor, wgpu::util::TextureDataOrder::LayerMajor, rgba)
        })?;
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());

        let id = allocate_texture_id();
        self.textures.insert(
            id,
            GpuTexture {
                id,
                width,
                height,
                texture,
                view,
            },
        );
        self.total_upload_bytes += rgba.len() as u64;
        self.total_uploads += 1;
        Ok(id)
    }

    fn is_pinned(&self, id: u64) -> bool {
        self.solid_id == Some(id) || self.asset_texture_ids.contains(&id)
    }

    pub fn live_texture_ids(&self, out: &mut BTreeSet<u64>) {
        out.extend(self.textures.keys().copied());
    }

    pub(crate) fn retire_dirty(&self) -> bool {
        self.retire_dirty
    }

    // Called after encoding. The command buffer owns its references; future
    // passes can still need old IDs via a live layer or a deferred snapshot.
    pub(crate) fn collect_retired(&mut self, aliases: &BTreeSet<u64>) {
        self.retire_dirty = false;
        self.retired_assets.retain(|id| {
            if aliases.contains(id) {
                return true;
            }
            self.textures.remove(id);
            false
        });
    }

    pub fn remove(&mut self, id: u64, pipelines: &mut PipelineCache) {
        if self.is_pinned(id) {
            return;
        }
        if self.textures.remove(&id).is_some() {
            pipelines.forget_texture(id);
        }
    }

    pub fn clear_transient(&mut self, pipelines: &mut PipelineCache) {
        self.retired_assets.clear();
        self.retire_dirty = false;
        let stale: Vec<u64> = self
            .textures
            .keys()
            .filter(|id| !self.is_pinned(**id))
            .copied()
            .collect();
        for id in stale {
            if self.textures.remove(&id).is_some() {
                pipelines.forget_texture(id);
            }
        }
    }
}

impl Default for TextureCache {
    fn default() -> Self {
        Self::new()
    }
}

pub struct RenderTarget {
    pub id: u64,
    pub width: u32,
    pub height: u32,
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

pub struct TargetSet {
    screen: Option<RenderTarget>,
    offscreen: BTreeMap<LayerId, RenderTarget>,

    composites: BTreeMap<(LayerId, u8), RenderTarget>,

    snapshots: BTreeMap<CopyId, std::rc::Rc<TexRef>>,

    snapshot_rev: u64,

    snapshot_contents: BTreeMap<CopyId, Content>,

    snapshot_surfaces: BTreeMap<CopyId, LayerSurfaces>,

    deferred: BTreeMap<CopyId, DeferredSnapshot>,

    defer_enabled: bool,
    scale: Option<RenderTarget>,
}

#[derive(Clone)]
pub(crate) struct DeferredSnapshot {
    pub dest: LayerId,
    pub source: Content,
    pub full: bool,
    pub x0: i64,
    pub y0: i64,
    pub x1: i64,
    pub y1: i64,
    pub out_w: u32,
    pub out_h: u32,
    pub clip_x0: i64,
    pub clip_y0: i64,
    pub clip_w: u32,
    pub clip_h: u32,
}

const COMPOSITE_TARGET_CAP: usize = 32;

const MAX_TARGET_BYTES: usize = 128 * 1024 * 1024;

const MAX_TOTAL_TARGET_BYTES: usize = 2 * 1024 * 1024 * 1024;

impl TargetSet {
    pub fn new() -> Self {
        Self {
            screen: None,
            offscreen: BTreeMap::new(),
            composites: BTreeMap::new(),
            snapshots: BTreeMap::new(),
            snapshot_rev: 0,
            snapshot_contents: BTreeMap::new(),
            snapshot_surfaces: BTreeMap::new(),
            deferred: BTreeMap::new(),

            defer_enabled: false,
            scale: None,
        }
    }

    pub fn defer_enabled(&self) -> bool {
        self.defer_enabled
    }

    pub fn set_defer_enabled(&mut self, enabled: bool) {
        self.defer_enabled = enabled;
    }

    pub(crate) fn defer_snapshot(&mut self, id: CopyId, snapshot: DeferredSnapshot) {
        self.snapshot_rev = self.snapshot_rev.wrapping_add(1);
        self.snapshots.remove(&id);
        self.snapshot_contents.remove(&id);
        self.deferred.insert(id, snapshot);
    }

    pub(crate) fn take_deferred(&mut self, id: CopyId) -> Option<DeferredSnapshot> {
        self.deferred.remove(&id)
    }

    pub(crate) fn deferred_snapshot(&self, id: CopyId) -> Option<&DeferredSnapshot> {
        self.deferred.get(&id)
    }

    pub(crate) fn deferred_ids(&self) -> Vec<CopyId> {
        self.deferred.keys().copied().collect()
    }

    pub(crate) fn take_snapshot_surfaces(&mut self, id: CopyId) -> LayerSurfaces {
        self.snapshot_surfaces.remove(&id).unwrap_or_default()
    }

    pub(crate) fn put_snapshot_surfaces(&mut self, id: CopyId, surfaces: LayerSurfaces) {
        self.snapshot_surfaces.insert(id, surfaces);
    }

    pub fn screen(&self) -> Option<&RenderTarget> {
        self.screen.as_ref()
    }

    pub fn scale(&self) -> Option<&RenderTarget> {
        self.scale.as_ref()
    }

    pub fn offscreen(&self, id: &LayerId) -> Option<&RenderTarget> {
        self.offscreen.get(id)
    }

    pub fn snapshot(&self, id: CopyId) -> Option<&std::rc::Rc<TexRef>> {
        self.snapshots.get(&id)
    }

    pub fn snapshot_content(&self, id: CopyId) -> Option<&Content> {
        self.snapshot_contents.get(&id)
    }

    pub fn has_snapshot(&self, id: CopyId) -> bool {
        self.snapshots.contains_key(&id) || self.snapshot_contents.contains_key(&id) || self.deferred.contains_key(&id)
    }

    pub(crate) fn materialized_ids(&self) -> BTreeSet<CopyId> {
        self.snapshots
            .keys()
            .chain(self.snapshot_contents.keys())
            .chain(self.deferred.keys())
            .copied()
            .collect()
    }

    pub(crate) fn snapshot_rev(&self) -> u64 {
        self.snapshot_rev
    }

    pub(crate) fn snapshot_refs(&self) -> BTreeMap<CopyId, std::rc::Rc<TexRef>> {
        self.snapshots.clone()
    }

    pub fn set_snapshot(&mut self, id: CopyId, tex: std::rc::Rc<TexRef>) {
        self.snapshot_rev = self.snapshot_rev.wrapping_add(1);
        self.snapshots.insert(id, tex);
        self.snapshot_contents.remove(&id);
    }

    pub fn set_snapshot_content(&mut self, id: CopyId, content: Content) {
        self.snapshot_rev = self.snapshot_rev.wrapping_add(1);
        self.snapshot_contents.insert(id, content);
        self.snapshots.remove(&id);
    }

    pub fn offscreen_count(&self) -> usize {
        self.offscreen.len()
    }

    pub fn snapshot_count(&self) -> usize {
        self.snapshots.len() + self.deferred.len()
    }

    pub fn view_by_id(&self, id: u64) -> Option<&wgpu::TextureView> {
        if let Some(target) = &self.screen {
            if target.id == id {
                return Some(&target.view);
            }
        }
        for target in self.offscreen.values().chain(self.composites.values()) {
            if target.id == id {
                return Some(&target.view);
            }
        }
        for target in self.snapshots.values() {
            if target.id == id {
                return Some(&target.view);
            }
        }
        None
    }

    pub fn texture_by_id(&self, id: u64) -> Option<&wgpu::Texture> {
        if let Some(target) = &self.screen {
            if target.id == id {
                return Some(&target.texture);
            }
        }
        for target in self.offscreen.values().chain(self.composites.values()) {
            if target.id == id {
                return Some(&target.texture);
            }
        }
        for target in self.snapshots.values() {
            if target.id == id {
                return Some(&target.texture);
            }
        }
        None
    }

    pub fn prune_snapshots(
        &mut self,
        live: &std::collections::BTreeSet<CopyId>,
        pipelines: &mut crate::wgpu::pipelines::PipelineCache,
    ) {
        let stale: Vec<CopyId> = self
            .snapshots
            .keys()
            .chain(self.snapshot_contents.keys())
            .chain(self.deferred.keys())
            .filter(|id| !live.contains(id))
            .copied()
            .collect();
        for id in stale {
            if let Some(tex) = self.snapshots.remove(&id) {
                self.snapshot_rev = self.snapshot_rev.wrapping_add(1);

                pipelines.forget_texture(tex.id);
            }
            self.snapshot_contents.remove(&id);
            self.deferred.remove(&id);
        }
        self.snapshot_surfaces.retain(|id, _| live.contains(id));
    }

    pub fn clear_snapshots(&mut self, pipelines: &mut crate::wgpu::pipelines::PipelineCache) -> usize {
        self.snapshot_rev = self.snapshot_rev.wrapping_add(1);
        let removed = self.snapshots.len() + self.snapshot_contents.len() + self.deferred.len();
        for (_, target) in std::mem::take(&mut self.snapshots) {
            pipelines.forget_texture(target.id);
        }
        self.snapshot_contents.clear();
        self.snapshot_surfaces.clear();
        self.deferred.clear();
        removed
    }

    pub fn prune_offscreen(
        &mut self,
        live: &std::collections::BTreeSet<LayerId>,
        pipelines: &mut crate::wgpu::pipelines::PipelineCache,
    ) {
        let stale: Vec<LayerId> = self
            .offscreen
            .keys()
            .filter(|id| !live.contains(*id))
            .cloned()
            .collect();
        for id in stale {
            if let Some(target) = self.offscreen.remove(&id) {
                pipelines.forget_texture(target.id);
            }
        }
    }

    pub fn clear_offscreen(&mut self, pipelines: &mut crate::wgpu::pipelines::PipelineCache) -> usize {
        let mut removed = self.offscreen.len();
        for (_, target) in std::mem::take(&mut self.offscreen) {
            pipelines.forget_texture(target.id);
        }
        for (_, target) in std::mem::take(&mut self.composites) {
            pipelines.forget_texture(target.id);
            removed += 1;
        }
        removed
    }

    pub fn ensure_screen(
        &mut self,
        ctx: &GpuContext,
        width: u32,
        height: u32,
        pipelines: &mut crate::wgpu::pipelines::PipelineCache,
    ) -> Result<&RenderTarget, Diag> {
        let reusable = self
            .screen
            .as_ref()
            .is_some_and(|t| t.width == width && t.height == height);
        if !reusable {
            if let Some(old) = self.screen.take() {
                pipelines.forget_texture(old.id);
            }
            let target = create_target(ctx, width, height, "screen")?;
            self.screen = Some(target);
        }
        Ok(self.screen.as_ref().expect("screen target set above"))
    }

    pub fn ensure_scale(
        &mut self,
        ctx: &GpuContext,
        width: u32,
        height: u32,
        pipelines: &mut crate::wgpu::pipelines::PipelineCache,
    ) -> Result<&RenderTarget, Diag> {
        let reusable = self
            .scale
            .as_ref()
            .is_some_and(|t| t.width == width && t.height == height);
        if !reusable {
            if let Some(old) = self.scale.take() {
                pipelines.forget_texture(old.id);
            }
            let target = create_target(ctx, width, height, "display scale")?;
            self.scale = Some(target);
        }
        Ok(self.scale.as_ref().expect("scale target set above"))
    }

    pub fn ensure_offscreen(
        &mut self,
        ctx: &GpuContext,
        id: &LayerId,
        width: u32,
        height: u32,
        pipelines: &mut crate::wgpu::pipelines::PipelineCache,
    ) -> Result<&RenderTarget, Diag> {
        let reusable = self
            .offscreen
            .get(id)
            .is_some_and(|t| t.width == width && t.height == height);
        if !reusable {
            if !self.budget_ok(width, height) {
                return Err(Diag::fatal(code::TARGET, yu_log::Boundary::Platform)
                    .with_detail("group offscreen target over budget"));
            }
            if let Some(old) = self.offscreen.remove(id) {
                pipelines.forget_texture(old.id);
            }
            let target = create_target(ctx, width, height, "offscreen group")?;
            self.offscreen.insert(id.clone(), target);
        }
        Ok(self.offscreen.get(id).expect("offscreen target set above"))
    }

    pub fn ensure_composite(
        &mut self,
        ctx: &GpuContext,
        id: &LayerId,
        slot: u8,
        width: u32,
        height: u32,
        pipelines: &mut crate::wgpu::pipelines::PipelineCache,
    ) -> Result<&RenderTarget, Diag> {
        let key = (id.clone(), slot);
        let reusable = self
            .composites
            .get(&key)
            .is_some_and(|t| t.width == width && t.height == height);
        if !reusable {
            if !self.budget_ok(width, height) {
                return Err(Diag::fatal(code::TARGET, yu_log::Boundary::Platform)
                    .with_detail("layer composite target over budget"));
            }
            if let Some(old) = self.composites.remove(&key) {
                pipelines.forget_texture(old.id);
            }
            let target = create_target(ctx, width, height, "layer composite")?;
            self.composites.insert(key.clone(), target);
        }
        Ok(self.composites.get(&key).expect("composite target set above"))
    }

    pub fn resource_counts(&self) -> (usize, usize, usize) {
        (self.composites.len(), self.offscreen.len(), self.snapshots.len())
    }

    pub fn live_texture_ids(&self, out: &mut BTreeSet<u64>) {
        for target in self
            .screen
            .iter()
            .chain(self.offscreen.values())
            .chain(self.composites.values())
            .chain(self.scale.iter())
        {
            out.insert(target.id);
        }
        for tex in self.snapshots.values() {
            out.insert(tex.id);
        }
        for content in self.snapshot_contents.values() {
            out.insert(content.tex.id);
        }

        for snapshot in self.deferred.values() {
            out.insert(snapshot.source.tex.id);
        }
        for surfaces in self.snapshot_surfaces.values() {
            surfaces.live_texture_ids(out);
        }
    }

    pub fn composite_count(&self) -> usize {
        self.composites.len()
    }

    pub fn allocated_bytes(&self) -> usize {
        let mut total = 0usize;
        for target in self
            .screen
            .iter()
            .chain(self.offscreen.values())
            .chain(self.composites.values())
            .chain(self.scale.iter())
        {
            total += (target.width as usize) * (target.height as usize) * 4;
        }
        for target in self.snapshots.values() {
            total += target.bytes();
        }
        total
    }

    fn budget_ok(&self, width: u32, height: u32) -> bool {
        let bytes = (width as usize) * (height as usize) * 4;
        bytes <= MAX_TARGET_BYTES && self.allocated_bytes() + bytes <= MAX_TOTAL_TARGET_BYTES
    }

    pub fn prune_composites(
        &mut self,
        live: &rustc_hash::FxHashSet<&LayerId>,
        pipelines: &mut crate::wgpu::pipelines::PipelineCache,
    ) {
        let stale: Vec<(LayerId, u8)> = self
            .composites
            .keys()
            .filter(|(id, _)| !live.contains(id))
            .cloned()
            .collect();
        for key in stale {
            if let Some(target) = self.composites.remove(&key) {
                pipelines.forget_texture(target.id);
            }
        }
        if self.composites.len() > COMPOSITE_TARGET_CAP {
            for (_, target) in std::mem::take(&mut self.composites) {
                pipelines.forget_texture(target.id);
            }
        }
    }
}

impl Default for TargetSet {
    fn default() -> Self {
        Self::new()
    }
}

fn create_target(ctx: &GpuContext, width: u32, height: u32, what: &'static str) -> Result<RenderTarget, Diag> {
    ctx.check_dimensions(width, height, what)?;
    let descriptor = wgpu::TextureDescriptor {
        texture_binding_view_dimension: None,
        label: Some(what),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: TARGET_FORMAT,
        usage: TARGET_USAGE,
        view_formats: &[],
    };

    let texture = ctx.checked_oom(&format!("{what} {width}x{height}"), || {
        ctx.device.create_texture(&descriptor)
    })?;
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let id = allocate_texture_id();
    Ok(RenderTarget {
        id,
        width,
        height,
        texture,
        view,
    })
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, bytemuck::Zeroable)]
pub struct Vertex {
    pub position: [f32; 2],
    pub uv: [f32; 2],
    pub alpha: f32,
}

impl Vertex {
    pub const SIZE: u64 = std::mem::size_of::<Self>() as u64;
}
