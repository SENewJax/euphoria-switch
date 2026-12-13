use std::sync::mpsc;

use crate::core::Surface;
use yu_log::{Boundary, Diag};

use crate::wgpu::device::{code, GpuContext};

pub struct ReadbackCache {
    buffer: Option<wgpu::Buffer>,
    size: u64,

    layout: Option<(u32, u32, u64)>,

    receiver: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,

    last: Option<Surface>,
}

impl ReadbackCache {
    pub fn new() -> Self {
        Self {
            buffer: None,
            size: 0,
            layout: None,
            receiver: None,
            last: None,
        }
    }

    fn row_layout(width: u32, height: u32) -> Result<(u64, u64), Diag> {
        let unpadded_row = u64::from(width) * 4;
        let alignment = u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let padded_row = unpadded_row.div_ceil(alignment) * alignment;
        let size = padded_row.checked_mul(u64::from(height)).ok_or_else(|| {
            Diag::fatal(code::READBACK, Boundary::Platform)
                .with_detail(format!("readback buffer {width}x{height} size overflow"))
        })?;
        Ok((padded_row, size))
    }

    fn ensure_buffer(&mut self, ctx: &GpuContext, size: u64) -> Result<&wgpu::Buffer, Diag> {
        if self.size != size || self.buffer.is_none() {
            let buffer = ctx.checked_oom(&format!("readback buffer {size}B"), || {
                ctx.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("yu-backend-wgpu readback"),
                    size,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                })
            })?;
            self.buffer = Some(buffer);
            self.size = size;
        }
        Ok(self.buffer.as_ref().expect("buffer created above"))
    }

    fn record_copy(
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        buffer: &wgpu::Buffer,
        width: u32,
        height: u32,
        padded_row: u64,
    ) -> Result<(), Diag> {
        Self::record_copy_region(encoder, texture, buffer, 0, 0, width, height, padded_row, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_copy_region(
        encoder: &mut wgpu::CommandEncoder,
        texture: &wgpu::Texture,
        buffer: &wgpu::Buffer,
        origin_x: u32,
        origin_y: u32,
        width: u32,
        height: u32,
        padded_row: u64,
        offset: u64,
    ) -> Result<(), Diag> {
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture,
                mip_level: 0,
                origin: wgpu::Origin3d {
                    x: origin_x,
                    y: origin_y,
                    z: 0,
                },
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(u32::try_from(padded_row).map_err(|_| {
                        Diag::fatal(code::READBACK, Boundary::Platform).with_detail("readback row stride exceeds u32")
                    })?),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Ok(())
    }

    pub fn read_region_now(
        &mut self,
        ctx: &GpuContext,
        texture: &wgpu::Texture,
        origin: (u32, u32),
        width: u32,
        height: u32,
    ) -> Result<Surface, Diag> {
        if width == 0 || height == 0 {
            return Err(Diag::fatal(code::READBACK, Boundary::Platform)
                .with_detail(format!("region readback size is {width}x{height}")));
        }
        let region = Region {
            x: origin.0,
            y: origin.1,
            width,
            height,
        };
        let mut rgba = Vec::new();
        Self::read_regions(ctx, texture, &[region], |_, data, stride| {
            rgba.reserve(width as usize * 4 * height as usize);
            for line in data.chunks_exact(stride) {
                rgba.extend_from_slice(&line[..width as usize * 4]);
            }
        })?;
        Ok(Surface { width, height, rgba })
    }

    // Regions share one staging buffer and a single submit/map/wait. Padded
    // row sizes also keep all subsequent buffer offsets copy-aligned.
    fn read_regions(
        ctx: &GpuContext,
        texture: &wgpu::Texture,
        regions: &[Region],
        mut consume: impl FnMut(usize, &[u8], usize),
    ) -> Result<(), Diag> {
        let mut size = 0u64;
        let mut layouts = Vec::with_capacity(regions.len());
        for region in regions {
            let (row, len) = Self::row_layout(region.width, region.height)?;
            layouts.push((size, row, len));
            size = size.checked_add(len).ok_or_else(|| {
                Diag::fatal(code::READBACK, Boundary::Platform).with_detail("region batch size overflow")
            })?;
        }
        let buffer = ctx.checked_oom(&format!("region readback {size}B"), || {
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("yu-backend-wgpu region readback"),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        })?;
        let mut encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("yu-backend-wgpu region readback"),
        });
        for (region, &(offset, row, _)) in regions.iter().zip(&layouts) {
            Self::record_copy_region(
                &mut encoder,
                texture,
                &buffer,
                region.x,
                region.y,
                region.width,
                region.height,
                row,
                offset,
            )?;
        }
        ctx.queue.submit(std::iter::once(encoder.finish()));
        {
            let slice = buffer.slice(..);
            let (sender, receiver) = mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            ctx.device.poll(wgpu::PollType::wait_indefinitely()).map_err(|err| {
                Diag::fatal(code::READBACK, Boundary::Platform)
                    .with_detail(format!("waiting for region readback failed: {err}"))
            })?;
            receiver
                .recv()
                .map_err(|_| {
                    Diag::fatal(code::READBACK, Boundary::Platform).with_detail("region readback map callback lost")
                })?
                .map_err(|err| {
                    Diag::fatal(code::READBACK, Boundary::Platform)
                        .with_detail(format!("region readback buffer map failed: {err}"))
                })?;
        }
        {
            let slice = buffer.slice(..);
            let mapped = slice.get_mapped_range().map_err(|error| {
                Diag::fatal(code::TARGET, Boundary::Platform)
                    .with_detail(format!("readback buffer map failed: {error}"))
            })?;
            for (i, &(offset, stride, len)) in layouts.iter().enumerate() {
                consume(i, &mapped[offset as usize..(offset + len) as usize], stride as usize);
            }
        }
        buffer.unmap();
        Ok(())
    }

    pub fn read(
        &mut self,
        ctx: &GpuContext,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        mut encoder: wgpu::CommandEncoder,
    ) -> Result<Surface, Diag> {
        if width == 0 || height == 0 {
            return Err(Diag::fatal(code::READBACK, Boundary::Platform)
                .with_detail(format!("readback size is {width}x{height}")));
        }
        if self.receiver.is_some() {
            self.try_collect(ctx)?;
        }
        if self.receiver.is_some() {
            ctx.queue.submit(Some(encoder.finish()));
            return Ok(self.fallback(width, height));
        }
        let (padded_row, size) = Self::row_layout(width, height)?;
        {
            let buffer = self.ensure_buffer(ctx, size)?;
            Self::record_copy(&mut encoder, texture, buffer, width, height, padded_row)?;
        }
        self.layout = Some((width, height, padded_row));
        ctx.queue.submit(Some(encoder.finish()));
        if let Some(buffer) = self.buffer.as_ref() {
            let slice = buffer.slice(..);
            let (sender, receiver) = mpsc::channel();

            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = sender.send(result);
            });
            self.receiver = Some(receiver);
        }
        Ok(self.fallback(width, height))
    }

    pub fn read_now(
        &mut self,
        ctx: &GpuContext,
        texture: &wgpu::Texture,
        width: u32,
        height: u32,
        mut encoder: wgpu::CommandEncoder,
    ) -> Result<Surface, Diag> {
        if width == 0 || height == 0 {
            return Err(Diag::fatal(code::READBACK, Boundary::Platform)
                .with_detail(format!("readback size is {width}x{height}")));
        }

        if self.receiver.is_some() {
            self.collect_blocking(ctx)?;
        }
        let (padded_row, size) = Self::row_layout(width, height)?;
        let buffer = self.ensure_buffer(ctx, size)?;
        Self::record_copy(&mut encoder, texture, buffer, width, height, padded_row)?;
        self.layout = Some((width, height, padded_row));
        ctx.queue.submit(Some(encoder.finish()));
        self.collect_blocking(ctx)?.ok_or_else(|| {
            Diag::fatal(code::READBACK, Boundary::Platform).with_detail("exact readback missing the buffer layout")
        })
    }

    fn fallback(&self, width: u32, height: u32) -> Surface {
        self.last
            .clone()
            .unwrap_or_else(|| Surface::new(width, height, [0, 0, 0, 255]))
    }

    fn try_collect(&mut self, ctx: &GpuContext) -> Result<(), Diag> {
        if ctx.device.poll(wgpu::PollType::Poll).is_err() {
            return Ok(());
        }
        let Some(receiver) = self.receiver.as_ref() else {
            return Ok(());
        };
        match receiver.try_recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                self.receiver = None;
                return Err(Diag::fatal(code::READBACK, Boundary::Platform)
                    .with_detail(format!("readback buffer map failed: {err}")));
            }
            Err(mpsc::TryRecvError::Empty) => return Ok(()),
            Err(mpsc::TryRecvError::Disconnected) => {
                self.receiver = None;
                return Err(Diag::fatal(code::READBACK, Boundary::Platform).with_detail("readback map callback lost"));
            }
        }
        self.receiver = None;
        if let Some(surface) = self.take_mapped()? {
            self.last = Some(surface);
        }
        Ok(())
    }

    fn take_mapped(&mut self) -> Result<Option<Surface>, Diag> {
        let (Some(buffer), Some((width, height, padded_row))) = (self.buffer.as_ref(), self.layout) else {
            return Ok(None);
        };
        let surface = {
            let slice = buffer.slice(..);
            let mapped = slice.get_mapped_range().map_err(|error| {
                Diag::fatal(code::TARGET, yu_log::Boundary::Platform)
                    .with_detail(format!("readback buffer map failed: {error}"))
            })?;
            let unpadded_row = u64::from(width) * 4;
            let mut rgba = Vec::with_capacity((unpadded_row * u64::from(height)) as usize);
            for row in 0..height as usize {
                let start = row * padded_row as usize;
                let end = start + unpadded_row as usize;
                rgba.extend_from_slice(&mapped[start..end]);
            }
            drop(mapped);
            Surface { width, height, rgba }
        };
        buffer.unmap();
        Ok(Some(surface))
    }

    fn collect_blocking(&mut self, ctx: &GpuContext) -> Result<Option<Surface>, Diag> {
        if self.buffer.is_none() || self.layout.is_none() {
            return Ok(None);
        }

        if self.receiver.is_none() {
            if let Some(buffer) = self.buffer.as_ref() {
                let slice = buffer.slice(..);
                let (sender, receiver) = mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |result| {
                    let _ = sender.send(result);
                });
                self.receiver = Some(receiver);
            }
        }
        self.poll_wait(ctx)?;
        if let Some(receiver) = self.receiver.as_ref() {
            receiver
                .recv()
                .map_err(|_| Diag::fatal(code::READBACK, Boundary::Platform).with_detail("readback map callback lost"))?
                .map_err(|err| {
                    Diag::fatal(code::READBACK, Boundary::Platform)
                        .with_detail(format!("readback buffer map failed: {err}"))
                })?;
            self.receiver = None;
        }
        self.take_mapped()
    }

    fn poll_wait(&self, ctx: &GpuContext) -> Result<(), Diag> {
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map(|_| ())
            .map_err(|err| {
                Diag::fatal(code::READBACK, Boundary::Platform)
                    .with_detail(format!("waiting for GPU readback failed: {err}"))
            })
    }
}

pub fn read_region_now_cached(
    ctx: &GpuContext,
    texture: &wgpu::Texture,
    origin: (u32, u32),
    width: u32,
    height: u32,
) -> Result<Surface, Diag> {
    let mut cache = ReadbackCache::new();
    cache.read_region_now(ctx, texture, origin, width, height)
}

pub fn read_texture(ctx: &GpuContext, texture: &wgpu::Texture, width: u32, height: u32) -> Result<Surface, Diag> {
    let mut cache = ReadbackCache::new();
    let encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("yu-backend-wgpu read texture"),
    });
    cache.read_now(ctx, texture, width, height, encoder)
}

pub fn trim_bounds(
    ctx: &GpuContext,
    texture: &wgpu::Texture,
    width: u32,
    height: u32,
    mask: i64,
) -> Result<Option<(u32, u32, u32, u32)>, Diag> {
    trim_bounds_with(width, height, mask, |regions, edges| {
        let mut hits = [None; 4];
        // Use a single full read when even one band covers the entire texture.
        if let Some(all) = regions.iter().find(|r| r.width == width && r.height == height) {
            ReadbackCache::read_regions(ctx, texture, std::slice::from_ref(all), |_, data, stride| {
                for &edge in edges {
                    hits[edge] = all.find_alpha(edge, data, stride);
                }
            })?;
        } else {
            // Do not turn a very large transparent texture into a single
            // oversized staging allocation. Normal 720p batches fit at once.
            let mut from = 0;
            while from < regions.len() {
                let mut bytes = 0;
                let mut to = from;
                for r in &regions[from..] {
                    let size = ReadbackCache::row_layout(r.width, r.height)?.1;
                    if to != from && bytes + size > 16 * 1024 * 1024 {
                        break;
                    }
                    bytes += size;
                    to += 1;
                }
                ReadbackCache::read_regions(ctx, texture, &regions[from..to], |i, data, stride| {
                    let edge = edges[from + i];
                    hits[edge] = regions[from + i].find_alpha(edge, data, stride);
                })?;
                from = to;
            }
        }
        Ok(hits)
    })
}

#[derive(Clone, Copy, Default)]
struct Region {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

// Indices match the script mask: right, left, bottom, top.
const RIGHT: usize = 0;
const LEFT: usize = 1;
const BOTTOM: usize = 2;
const TOP: usize = 3;

impl Region {
    fn find_alpha(self, edge: usize, data: &[u8], stride: usize) -> Option<u32> {
        let row = |y: &u32| {
            let start = *y as usize * stride;
            data[start..start + self.width as usize * 4]
                .chunks_exact(4)
                .any(|p| p[3] != 0)
        };
        match edge {
            TOP => (0..self.height).find(row).map(|y| self.y + y),
            BOTTOM => (0..self.height).rfind(row).map(|y| self.y + y),
            LEFT | RIGHT => {
                // Walk mapped rows contiguously, narrowing the interval as
                // opaque pixels are found. CPU reads may be uncached on Switch.
                let mut lo = 0;
                let mut hi = self.width as usize;
                let mut found = None;
                for line in data.chunks_exact(stride) {
                    let mut pixels = line[lo * 4..hi * 4].chunks_exact(4);
                    if edge == LEFT {
                        if let Some(i) = pixels.position(|p| p[3] != 0) {
                            hi = i;
                            found = Some(self.x + i as u32);
                        }
                    } else if let Some(i) = pixels.rposition(|p| p[3] != 0) {
                        lo += i + 1;
                        found = Some(self.x + lo as u32 - 1);
                    }
                    if lo == hi {
                        break;
                    }
                }
                found
            }
            _ => unreachable!(),
        }
    }
}

const TRIM_BAND: u32 = 64;
const TRIM_BAND_MAX: u32 = 512;

fn trim_bounds_with(
    width: u32,
    height: u32,
    mask: i64,
    mut read: impl FnMut(&[Region], &[usize]) -> Result<[Option<u32>; 4], Diag>,
) -> Result<Option<(u32, u32, u32, u32)>, Diag> {
    if width == 0 || height == 0 {
        return Ok(None);
    }
    let mut pending = mask & 15;
    let mut bounds = [width - 1, 0, height - 1, 0];
    let mut band = TRIM_BAND;
    let mut offset = 0;
    while pending != 0 {
        let mut regions = [Region::default(); 4];
        let mut edges = [0; 4];
        let mut count = 0;
        for edge in 0..4 {
            if pending & (1 << edge) == 0 {
                continue;
            }
            // Entirely transparent rows never affect a column bound, and vice versa.
            // Probe all outstanding edges in parallel, skipping proven empty margins.
            let mut r = Region {
                x: bounds[LEFT],
                y: bounds[TOP],
                width: bounds[RIGHT] + 1 - bounds[LEFT],
                height: bounds[BOTTOM] + 1 - bounds[TOP],
            };
            let span = if edge < BOTTOM { width } else { height };
            if offset >= span {
                return Ok(None);
            }
            let size = (span - offset).min(band);
            let origin = if edge == TOP || edge == LEFT {
                offset
            } else {
                span - offset - size
            };
            if edge < BOTTOM {
                r.x = origin;
                r.width = size;
            } else {
                r.y = origin;
                r.height = size;
            }
            edges[count] = edge;
            regions[count] = r;
            count += 1;
        }
        let hits = read(&regions[..count], &edges[..count])?;
        for &edge in &edges[..count] {
            if let Some(at) = hits[edge] {
                bounds[edge] = at;
                pending &= !(1 << edge);
            }
        }
        offset += band;
        band = (band * 2).min(TRIM_BAND_MAX);
    }
    Ok(Some((bounds[LEFT], bounds[TOP], bounds[RIGHT], bounds[BOTTOM])))
}

pub fn dump_texture(ctx: &GpuContext, texture: &wgpu::Texture, width: u32, height: u32) -> Result<Vec<u8>, Diag> {
    let mut cache = ReadbackCache::new();
    let encoder = ctx.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("yu-backend-wgpu dump texture"),
    });
    let surface = cache.read_now(ctx, texture, width, height, encoder)?;
    Ok(surface.rgba)
}

impl Default for ReadbackCache {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_layout_pads_to_256() {
        let (padded, size) = ReadbackCache::row_layout(100, 10).expect("layout");
        assert_eq!(padded, 512);
        assert_eq!(size, 5120);
    }

    fn opaque_rect(width: u32, height: u32, rect: (u32, u32, u32, u32)) -> Vec<u8> {
        let mut rgba = vec![0u8; (width as usize) * (height as usize) * 4];
        let (x0, y0, x1, y1) = rect;
        for y in y0..=y1 {
            for x in x0..=x1 {
                rgba[((y as usize) * (width as usize) + x as usize) * 4 + 3] = 255;
            }
        }
        rgba
    }

    fn trim_of(width: u32, height: u32, rgba: &[u8], mask: i64) -> Option<(u32, u32, u32, u32)> {
        trim_bounds_with(width, height, mask, |regions, edges| {
            let mut hits = [None; 4];
            for (&region, &edge) in regions.iter().zip(edges) {
                let mut out = Vec::new();
                for row in region.y..region.y + region.height {
                    let start = ((row as usize) * (width as usize) + region.x as usize) * 4;
                    out.extend_from_slice(&rgba[start..start + region.width as usize * 4]);
                }
                hits[edge] = region.find_alpha(edge, &out, region.width as usize * 4);
            }
            Ok(hits)
        })
        .expect("trim")
    }

    #[test]
    fn banded_trim_matches_alpha_bounds() {
        let rgba = opaque_rect(10, 9, (3, 2, 6, 5));
        assert_eq!(trim_of(10, 9, &rgba, 15), Some((3, 2, 6, 5)));

        assert_eq!(trim_of(10, 9, &rgba, 8), Some((0, 2, 9, 8)));

        assert_eq!(trim_of(10, 9, &rgba, 1), Some((0, 0, 6, 8)));

        let empty = vec![0u8; 10 * 9 * 4];
        assert_eq!(trim_of(10, 9, &empty, 15), None);

        let full = opaque_rect(10, 9, (0, 0, 9, 8));
        assert_eq!(trim_of(10, 9, &full, 15), Some((0, 0, 9, 8)));
    }

    #[test]
    fn trim_batches_all_requested_edges_per_round() {
        let mut batches = 0;
        let bounds = trim_bounds_with(1024, 768, 15, |regions, edges| {
            assert_eq!(regions.len(), 4);
            assert_eq!(edges, &[RIGHT, LEFT, BOTTOM, TOP]);
            batches += 1;
            Ok(if batches == 1 {
                [None; 4]
            } else {
                [Some(867), Some(156), Some(611), Some(156)]
            })
        })
        .unwrap();
        assert_eq!(batches, 2);
        assert_eq!(bounds, Some((156, 156, 867, 611)));
    }

    #[test]
    fn trim_all_masks_match_cpu_for_sparse_and_transparent_textures() {
        use crate::core::{texture::trim_bounds_of, Texture};
        for (width, height) in [(1, 1), (17, 66), (261, 97), (1361, 65)] {
            let mut texture = Texture {
                width,
                height,
                rgba: vec![0; width as usize * height as usize * 4],
            };
            for point in [
                None,
                Some((width / 2, height / 2)),
                Some((0, height - 1)),
                Some((width - 1, 0)),
            ] {
                if let Some((x, y)) = point {
                    texture.rgba[((y * width + x) * 4 + 3) as usize] = 1;
                }
                for mask in 0..=15 {
                    assert_eq!(
                        trim_of(width, height, &texture.rgba, mask),
                        trim_bounds_of(&texture, mask)
                    );
                }
            }
        }
    }

    #[test]
    fn banded_trim_crosses_multiple_bands() {
        let rgba = opaque_rect(200, 200, (70, 80, 129, 139));
        assert_eq!(trim_of(200, 200, &rgba, 15), Some((70, 80, 129, 139)));
    }
}
