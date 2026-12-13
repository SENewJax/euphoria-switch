use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::rc::Rc;
use std::sync::Arc;

use yu_gfx::LayerId;
use yu_log::Diag;

use crate::wgpu::device::GpuContext;
use crate::wgpu::surfaces::{LayerSurfaces, TexRef};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct GlyphAtlasKey {
    width: u32,
    height: u32,
    pixels: u64,
}

impl GlyphAtlasKey {
    fn of(image: &yu_font::GlyphImage) -> Self {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        fnv_mix(&mut hash, u64::from(image.width));
        fnv_mix(&mut hash, u64::from(image.height));
        for chunk in image.rgba.chunks_exact(4) {
            let word = u32::from(chunk[0])
                | (u32::from(chunk[1]) << 8)
                | (u32::from(chunk[2]) << 16)
                | (u32::from(chunk[3]) << 24);
            fnv_mix(&mut hash, u64::from(word));
        }
        Self {
            width: image.width,
            height: image.height,
            pixels: hash,
        }
    }
}

fn fnv_mix(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x100_0000_01b3);
}

struct GlyphKeyCache {
    by_ptr: HashMap<usize, GlyphAtlasKey>,
    unique: BTreeSet<GlyphAtlasKey>,
}

impl GlyphKeyCache {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            by_ptr: HashMap::with_capacity(capacity),
            unique: BTreeSet::new(),
        }
    }

    fn key_for(&mut self, image: &Arc<yu_font::GlyphImage>) -> GlyphAtlasKey {
        let ptr = Arc::as_ptr(image) as usize;
        if let Some(key) = self.by_ptr.get(&ptr) {
            return *key;
        }
        let key = GlyphAtlasKey::of(image);
        self.by_ptr.insert(ptr, key);
        self.unique.insert(key);
        key
    }

    fn unique_len(&self) -> usize {
        self.unique.len()
    }
}

const ATLAS_PAGE: u32 = 1024;
const ATLAS_BUDGET_BYTES: usize = 32 * 1024 * 1024;

const ATLAS_IDLE_FRAMES: u64 = 120;

struct AtlasPage {
    texture: wgpu::Texture,
    view: wgpu::TextureView,

    x: u32,
    y: u32,
    row_h: u32,

    generation: u64,
}

#[derive(Clone, Copy)]
struct AtlasEntry {
    page: usize,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

struct GlyphAtlas {
    pages: Vec<AtlasPage>,
    entries: BTreeMap<GlyphAtlasKey, AtlasEntry>,
    generation: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
}

impl GlyphAtlas {
    fn new() -> Self {
        Self {
            pages: Vec::new(),
            entries: BTreeMap::new(),
            generation: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
        }
    }

    fn begin_frame(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        loop {
            let victim = self
                .pages
                .iter()
                .enumerate()
                .filter(|(_, page)| page.generation.saturating_add(ATLAS_IDLE_FRAMES) < self.generation)
                .min_by_key(|(_, page)| page.generation)
                .map(|(index, _)| index);
            let Some(victim) = victim else {
                break;
            };
            self.evict_page(victim);
        }
        let budget_pages = ATLAS_BUDGET_BYTES / atlas_page_bytes();
        while self.pages.len() > budget_pages {
            let victim = self
                .pages
                .iter()
                .enumerate()
                .filter(|(_, page)| page.generation < self.generation.saturating_sub(1))
                .min_by_key(|(_, page)| page.generation)
                .map(|(index, _)| index);
            let Some(victim) = victim else {
                break;
            };
            self.evict_page(victim);
        }
    }

    fn evict_page(&mut self, index: usize) {
        self.pages.remove(index);
        self.entries.retain(|_, entry| entry.page != index);
        for entry in self.entries.values_mut() {
            if entry.page > index {
                entry.page -= 1;
            }
        }
        self.evictions += 1;
    }

    fn stats(&self) -> String {
        format!(
            "{}p/{}g/{}h/{}m/{}e",
            self.pages.len(),
            self.entries.len(),
            self.hits,
            self.misses,
            self.evictions
        )
    }

    fn ensure(
        &mut self,
        ctx: &GpuContext,
        key: GlyphAtlasKey,
        image: &yu_font::GlyphImage,
    ) -> Result<(usize, u32, u32, u32, u32), String> {
        debug_assert_eq!(
            (key.width, key.height),
            (image.width, image.height),
            "GlyphAtlasKey and GlyphImage sizes disagree"
        );
        if let Some(entry) = self.entries.get(&key) {
            self.pages[entry.page].generation = self.generation;
            self.hits += 1;
            return Ok((entry.page, entry.x, entry.y, entry.width, entry.height));
        }
        let (width, height) = (image.width, image.height);
        if width == 0 || height == 0 {
            return Err("text.gpu.atlas_empty_glyph".to_string());
        }
        if width > ATLAS_PAGE || height > ATLAS_PAGE {
            return Err("text.gpu.atlas_glyph_too_large".to_string());
        }
        let (page_index, x, y) = self.allocate(ctx, width, height)?;
        let page = &mut self.pages[page_index];
        ctx.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &page.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x, y, z: 0 },
                aspect: wgpu::TextureAspect::All,
            },
            &image.rgba,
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
        page.generation = self.generation;
        self.entries.insert(
            key,
            AtlasEntry {
                page: page_index,
                x,
                y,
                width,
                height,
            },
        );
        self.misses += 1;
        Ok((page_index, x, y, width, height))
    }

    fn allocate(&mut self, ctx: &GpuContext, width: u32, height: u32) -> Result<(usize, u32, u32), String> {
        for (index, page) in self.pages.iter_mut().enumerate() {
            if page.x + width > ATLAS_PAGE {
                page.y += page.row_h;
                page.x = 0;
                page.row_h = 0;
            }
            if page.y + height > ATLAS_PAGE {
                continue;
            }
            let (x, y) = (page.x, page.y);
            page.x += width;
            page.row_h = page.row_h.max(height);
            return Ok((index, x, y));
        }
        let budget_pages = ATLAS_BUDGET_BYTES / atlas_page_bytes();
        if self.pages.len() >= budget_pages {
            let victim = self
                .pages
                .iter()
                .enumerate()
                .filter(|(_, page)| page.generation < self.generation)
                .min_by_key(|(_, page)| page.generation)
                .map(|(index, _)| index);
            if let Some(victim) = victim {
                self.evict_page(victim);
            }
        }
        if self.pages.len() >= budget_pages {
            return Err("text.gpu.atlas_full".to_string());
        }
        let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
            texture_binding_view_dimension: None,
            label: Some("yu-backend-wgpu glyph atlas"),
            size: wgpu::Extent3d {
                width: ATLAS_PAGE,
                height: ATLAS_PAGE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let index = self.pages.len();
        self.pages.push(AtlasPage {
            texture,
            view,
            x: width,
            y: 0,
            row_h: height,
            generation: self.generation,
        });
        Ok((index, 0, 0))
    }
}

fn atlas_page_bytes() -> usize {
    (ATLAS_PAGE as usize) * (ATLAS_PAGE as usize) * 4
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuDraw {
    x: i32,
    y: i32,
    w: u32,
    h: u32,

    ax: u32,
    ay: u32,
    blend: u32,
    pad: u32,
}

pub(crate) struct TextGpuJob {
    pub base: Rc<TexRef>,
    pub target: Rc<TexRef>,
    bind_group: wgpu::BindGroup,
    pub draw_count: u32,
    pub glyphs: u32,
    pub copy_base: bool,
    workgroups: u32,
}

const TILE: u32 = 16;

// Each list is in the original paint order. All coordinates are clipped before
// conversion to unsigned, so glyphs crossing the top/left edges cannot wrap.
fn tile_draws(draws: &[GpuDraw], width: u32, height: u32) -> Result<(Vec<GpuDraw>, Vec<[u32; 4]>), String> {
    const MAX_REFS: usize = 131_072;
    let mut bins = BTreeMap::<(u32, u32), Vec<usize>>::new();
    let mut refs = 0;
    for (i, d) in draws.iter().enumerate() {
        let x0 = d.x.max(0) as u32;
        let y0 = d.y.max(0) as u32;
        let x1 = (i64::from(d.x) + i64::from(d.w)).clamp(0, i64::from(width)) as u32;
        let y1 = (i64::from(d.y) + i64::from(d.h)).clamp(0, i64::from(height)) as u32;
        if x0 >= x1 || y0 >= y1 {
            continue;
        }
        for y in y0 / TILE..y1.div_ceil(TILE) {
            for x in x0 / TILE..x1.div_ceil(TILE) {
                if refs == MAX_REFS {
                    return Err("text.gpu.tile_budget".into());
                }
                bins.entry((y, x)).or_default().push(i);
                refs += 1;
            }
        }
    }
    if bins.is_empty() || bins.len() > 65_535 {
        return Err("text.gpu.tile_count".into());
    }
    let mut tiles = Vec::with_capacity(bins.len());
    let mut ordered = Vec::with_capacity(refs);
    for ((y, x), indices) in bins {
        let first = ordered.len() as u32;
        ordered.extend(indices.into_iter().map(|i| draws[i]));
        tiles.push([x * TILE, y * TILE, first, ordered.len() as u32]);
    }
    Ok((ordered, tiles))
}

struct Entry {
    identity: u64,
    target: Rc<TexRef>,
    bytes: usize,
    last_use: u64,
}

pub(crate) struct TextGpuRenderer {
    tiled: bool,
    pipeline: wgpu::ComputePipeline,
    layout: wgpu::BindGroupLayout,
    cache: BTreeMap<LayerId, Entry>,
    atlas: GlyphAtlas,
    clock: u64,
    pub total_jobs: u64,
    pub total_glyphs: u64,
    pub total_draws: u64,
}

const TEXT_GPU_BUDGET_BYTES: usize = 128 * 1024 * 1024;
const TEXT_GPU_MAX_ENTRIES: usize = 32;

impl TextGpuRenderer {
    fn tiled_requested() -> bool {
        option_env!("YU_SWITCH_GPU_TEXT") == Some("1")
    }

    pub fn supported(ctx: &GpuContext) -> bool {
        if !Self::tiled_requested() {
            return ctx.text_storage;
        }
        let formats = ctx.adapter.get_texture_format_features(wgpu::TextureFormat::Rgba8Unorm);
        let limits = ctx.device.limits();
        formats
            .flags
            .contains(wgpu::TextureFormatFeatureFlags::STORAGE_WRITE_ONLY)
            && limits.max_compute_invocations_per_workgroup >= TILE * TILE
            && limits.max_compute_workgroup_size_x >= TILE
            && limits.max_compute_workgroup_size_y >= TILE
            && limits.max_storage_buffers_per_shader_stage >= 2
            && limits.max_storage_textures_per_shader_stage >= 1
    }

    pub fn new(ctx: &GpuContext) -> Result<Self, Diag> {
        Self::new_with_mode(ctx, Self::tiled_requested())
    }

    pub fn accepts_base(&self, is_static_asset: bool) -> bool {
        // Text is encoded before image passes. A generated background may still
        // need a write in this command buffer, unlike a resident asset.
        !self.tiled || is_static_asset
    }

    fn new_with_mode(ctx: &GpuContext, tiled: bool) -> Result<Self, Diag> {
        let error_scope = ctx.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let source = if tiled {
            include_str!("shaders/text_tiled.wgsl")
        } else {
            include_str!("shaders/text_glyph.wgsl")
        };
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("yu-backend-wgpu text glyph"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let mut entries = vec![
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: if tiled {
                        wgpu::StorageTextureAccess::WriteOnly
                    } else {
                        wgpu::StorageTextureAccess::ReadWrite
                    },
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Uint,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: if tiled {
                        wgpu::BufferBindingType::Storage { read_only: true }
                    } else {
                        wgpu::BufferBindingType::Uniform
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ];
        if tiled {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 4,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            });
        }
        let layout = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("yu-backend-wgpu text glyph layout"),
            entries: &entries,
        });
        let pipeline_layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("yu-backend-wgpu text glyph pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = ctx.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("yu-backend-wgpu text glyph pipeline"),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        if let Some(error) = pollster::block_on(error_scope.pop()) {
            return Err(
                Diag::fatal(crate::wgpu::device::code::TARGET, yu_log::Boundary::Platform)
                    .with_detail(format!("GPU text pipeline creation failed: {error}")),
            );
        }
        Ok(Self {
            tiled,
            pipeline,
            layout,
            cache: BTreeMap::new(),
            atlas: GlyphAtlas::new(),
            clock: 0,
            total_jobs: 0,
            total_glyphs: 0,
            total_draws: 0,
        })
    }

    pub fn begin_frame(&mut self) {
        self.atlas.begin_frame();
    }

    pub fn atlas_stats(&self) -> String {
        self.atlas.stats()
    }

    pub fn cached(&mut self, layer: &LayerId, identity: u64) -> Option<Rc<TexRef>> {
        let entry = self.cache.get_mut(layer)?;
        if entry.identity != identity {
            return None;
        }
        self.clock += 1;
        entry.last_use = self.clock;
        Some(Rc::clone(&entry.target))
    }

    pub fn clear(&mut self) {
        self.cache.clear();

        self.atlas = GlyphAtlas::new();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build(
        &mut self,
        ctx: &GpuContext,
        surfaces: &mut LayerSurfaces,
        layer: &LayerId,
        identity: u64,
        base: Rc<TexRef>,
        placements: &[crate::core::GlyphPlacement],
    ) -> Result<(Rc<TexRef>, Vec<TextGpuJob>), String> {
        if placements.is_empty() {
            return Err("text.gpu.no_glyphs".to_string());
        }
        let width = base.width;
        let height = base.height;

        let evictions = self.atlas.evictions;
        let mut by_page: BTreeMap<usize, Vec<GpuDraw>> = BTreeMap::new();
        let mut glyph_keys = GlyphKeyCache::with_capacity(placements.len());
        for placement in placements {
            if placement.image.width == 0 || placement.image.height == 0 {
                continue;
            }
            let key = glyph_keys.key_for(&placement.image);
            let (page, ax, ay, glyph_w, glyph_h) = self.atlas.ensure(ctx, key, &placement.image)?;
            by_page.entry(page).or_default().push(GpuDraw {
                x: placement.x,
                y: placement.y,
                w: glyph_w,
                h: glyph_h,
                ax,
                ay,
                blend: u32::from(placement.blend),
                pad: 0,
            });
        }
        // A page eviction renumbers the pages. The tiled pass samples one page
        // and must not reorder overlapping draws from different pages.
        if by_page.is_empty() || self.atlas.evictions != evictions || (self.tiled && by_page.len() != 1) {
            return Err("text.gpu.atlas_pages".into());
        }
        let mut tiles = Vec::new();
        let mut original_count = None;
        if self.tiled {
            let draws = by_page.values_mut().next().expect("one atlas page");
            original_count = Some(draws.len() as u32);
            (*draws, tiles) = tile_draws(draws, width, height)?;
        }
        let reused = self
            .cache
            .get(layer)
            .filter(|entry| entry.target.width == width && entry.target.height == height && entry.target.id != base.id)
            .map(|entry| Rc::clone(&entry.target));
        let target = match reused {
            Some(target) => target,
            None => surfaces.acquire(ctx, width, height, "text_gpu")?,
        };
        let mut jobs = Vec::with_capacity(by_page.len());
        let mut copy_base = true;
        let mut draw_bytes_total = 0usize;
        for (page, draws) in by_page {
            let draw_bytes = (draws.len() * std::mem::size_of::<GpuDraw>()).max(4) as u64;
            draw_bytes_total += draw_bytes as usize;
            let draw_buf = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("yu-backend-wgpu text draws"),
                size: draw_bytes,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&draw_buf, 0, bytemuck::cast_slice(&draws));
            let draw_count = original_count.unwrap_or(draws.len() as u32);
            let count_bytes = draw_count.to_le_bytes();
            let (data, usage) = if self.tiled {
                (bytemuck::cast_slice(&tiles), wgpu::BufferUsages::STORAGE)
            } else {
                (count_bytes.as_slice(), wgpu::BufferUsages::UNIFORM)
            };
            let params = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("yu-backend-wgpu text params"),
                size: data.len() as u64,
                usage: usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            ctx.queue.write_buffer(&params, 0, data);
            let mut entries = vec![
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&target.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.atlas.pages[page].view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: draw_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: params.as_entire_binding(),
                },
            ];
            if self.tiled {
                entries.push(wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&base.view),
                });
            }
            let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("yu-backend-wgpu text glyph bind group"),
                layout: &self.layout,
                entries: &entries,
            });
            jobs.push(TextGpuJob {
                base: Rc::clone(&base),
                target: Rc::clone(&target),
                bind_group,
                draw_count,
                glyphs: if copy_base { glyph_keys.unique_len() as u32 } else { 0 },
                copy_base,
                workgroups: (tiles.len() as u32).max(1),
            });
            copy_base = false;
        }
        let bytes = (width as usize) * (height as usize) * 4 + draw_bytes_total;
        self.clock += 1;
        self.cache.insert(
            layer.clone(),
            Entry {
                identity,
                target: Rc::clone(&target),
                bytes,
                last_use: self.clock,
            },
        );
        self.evict();
        self.total_jobs += jobs.len() as u64;
        self.total_glyphs += glyph_keys.unique_len() as u64;
        self.total_draws += placements.len() as u64;
        Ok((target, jobs))
    }

    fn evict(&mut self) {
        while self.cache.len() > TEXT_GPU_MAX_ENTRIES
            || self.cache.values().map(|e| e.bytes).sum::<usize>() > TEXT_GPU_BUDGET_BYTES
        {
            let victim = self
                .cache
                .iter()
                .min_by_key(|(_, entry)| entry.last_use)
                .map(|(id, _)| id.clone());
            let Some(victim) = victim else {
                break;
            };
            self.cache.remove(&victim);
        }
    }
}

impl TextGpuRenderer {
    pub fn encode(&self, jobs: &[TextGpuJob], encoder: &mut wgpu::CommandEncoder) {
        for job in jobs {
            if job.copy_base && job.base.id != job.target.id {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &job.base.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &job.target.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: job.base.width,
                        height: job.base.height,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        for job in jobs {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("yu-backend-wgpu text glyph pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &job.bind_group, &[]);
            pass.dispatch_workgroups(job.workgroups, 1, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glyph(rgba: [u8; 4]) -> Arc<yu_font::GlyphImage> {
        Arc::new(yu_font::GlyphImage {
            width: 1,
            height: 1,
            left: 0,
            top: 0,
            advance: 0,
            rgba: rgba.to_vec(),
        })
    }

    #[test]
    fn glyph_key_cache_dedups_by_arc_and_keeps_pixel_identity_count() {
        let first = glyph([0x11; 4]);
        let same_pixels = glyph([0x11; 4]);
        let other = glyph([0x22; 4]);
        let mut cache = GlyphKeyCache::with_capacity(4);

        let first_key = cache.key_for(&first);

        assert_eq!(cache.key_for(&first), first_key);

        assert_eq!(cache.key_for(&same_pixels), first_key);
        let other_key = cache.key_for(&other);
        assert_ne!(first_key, other_key);

        assert_eq!(cache.by_ptr.len(), 3);
        assert_eq!(cache.unique_len(), 2);
    }

    #[test]
    fn tiled_draws_clip_and_preserve_painter_order() {
        let draw = |x, y, ax| GpuDraw {
            x,
            y,
            w: 3,
            h: 3,
            ax,
            ay: 0,
            blend: 1,
            pad: 0,
        };
        let draws = [draw(-1, -1, 1), draw(15, 15, 2), draw(22, 20, 3), draw(0, 0, 4)];
        let (ordered, tiles) = tile_draws(&draws, 17, 17).unwrap();
        assert_eq!(tiles, [[0, 0, 0, 3], [16, 0, 3, 4], [0, 16, 4, 5], [16, 16, 5, 6]]);
        assert_eq!(ordered.iter().map(|d| d.ax).collect::<Vec<_>>(), [1, 2, 4, 2, 2, 2]);
        assert!(tile_draws(&[draw(i32::MAX, -1, 0)], 8, 8).is_err());
    }

    #[test]
    #[ignore = "requires a GPU adapter with write-only rgba8unorm storage"]
    fn tiled_text_matches_cpu_every_pixel() {
        use crate::core::GlyphPlacement;
        let ctx = GpuContext::new(&crate::wgpu::DeviceOptions {
            backends: Some(wgpu::Backends::all()),
            ..Default::default()
        })
        .expect("GPU adapter");
        eprintln!("testing tiled text on {:?}", ctx.adapter_info);
        let mut renderer = TextGpuRenderer::new_with_mode(&ctx, true).expect("portable pipeline");
        let mut surfaces = LayerSurfaces::new();
        let (width, height) = (71, 37);
        let base = surfaces.acquire(&ctx, width, height, "text test base").unwrap();
        let pixels: Vec<u8> = (0..width * height * 4).map(|i| (i * 71 + i / 5) as u8).collect();
        ctx.queue.write_texture(
            base.texture.as_image_copy(),
            &pixels,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            base.texture.size(),
        );
        let id = LayerId::new(b"text".to_vec());
        let image = |seed: u32| {
            Arc::new(yu_font::GlyphImage {
                width: 21,
                height: 19,
                left: 0,
                top: 0,
                advance: 0,
                rgba: (0..21 * 19 * 4).map(|i| (i * 33 + i / 3 + seed) as u8).collect(),
            })
        };
        let a = image(7);
        let b = image(179);
        let mut placements = vec![
            GlyphPlacement {
                x: -3,
                y: -5,
                image: a.clone(),
                blend: true,
            },
            GlyphPlacement {
                x: 9,
                y: 0,
                image: b.clone(),
                blend: false,
            },
            GlyphPlacement {
                x: 13,
                y: 8,
                image: a.clone(),
                blend: true,
            },
            GlyphPlacement {
                x: 63,
                y: 29,
                image: b.clone(),
                blend: true,
            },
            GlyphPlacement {
                x: 15,
                y: 8,
                image: b,
                blend: true,
            },
            GlyphPlacement {
                x: 15,
                y: 8,
                image: glyph([58, 87, 3, 0]),
                blend: false,
            },
        ];
        for revision in 1..=2 {
            renderer.begin_frame();
            let mut expected = pixels.clone();
            for d in &placements {
                d.image.draw_onto(&mut expected, width, height, d.x, d.y, d.blend);
            }
            let (target, jobs) = renderer
                .build(&ctx, &mut surfaces, &id, revision, Rc::clone(&base), &placements)
                .unwrap();
            assert_eq!(jobs.len(), 1);
            let mut encoder = ctx.device.create_command_encoder(&Default::default());
            renderer.encode(&jobs, &mut encoder);
            ctx.queue.submit([encoder.finish()]);
            let actual = crate::wgpu::readback::read_texture(&ctx, &target.texture, width, height).unwrap();
            assert_eq!(actual.rgba.len(), expected.len());
            for (i, (got, want)) in actual.rgba.chunks_exact(4).zip(expected.chunks_exact(4)).enumerate() {
                assert_eq!(got, want, "revision {revision} pixel {i}");
            }
            placements.reverse();
        }
    }
}
