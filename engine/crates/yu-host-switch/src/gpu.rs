use std::ptr::NonNull;
use std::time::Instant;

use raw_window_handle::{
    AndroidDisplayHandle, AndroidNdkWindowHandle, DisplayHandle, HandleError, HasDisplayHandle, HasWindowHandle,
    RawDisplayHandle, RawWindowHandle, WindowHandle,
};
use yu_engine::engine::Engine;
use yu_render::wgpu::{DeviceOptions, GpuContext};

use crate::frame::{PresentGate, PresentStats, Presentation};
use crate::viewport::{fit_viewport, pointer_origin};

const SHADER: &str = include_str!("../../yu-render/src/wgpu/shaders/present.wgsl");

include!(concat!(env!("OUT_DIR"), "/pointer_meta.rs"));

const ARROW_PIXELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/arrow.rgba"));
const HAND_PIXELS: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/hand.rgba"));
const ARROW_BASE_HEIGHT: f32 = 26.0;
const HAND_BASE_HEIGHT: f32 = 30.0;

unsafe extern "C" {
    fn nwindowGetDefault() -> *mut core::ffi::c_void;
    fn nwindowGetDimensions(window: *mut core::ffi::c_void, width: *mut u32, height: *mut u32) -> i32;
}

struct NxWindow;

impl NxWindow {
    fn raw() -> Option<NonNull<core::ffi::c_void>> {
        NonNull::new(unsafe { nwindowGetDefault() })
    }

    fn size() -> (u32, u32) {
        let Some(window) = Self::raw() else {
            return (1280, 720);
        };
        let mut width = 1280;
        let mut height = 720;
        let result = unsafe { nwindowGetDimensions(window.as_ptr(), &mut width, &mut height) };
        if result == 0 {
            (width.max(1), height.max(1))
        } else {
            (1280, 720)
        }
    }
}

impl HasWindowHandle for NxWindow {
    fn window_handle(&self) -> Result<WindowHandle<'_>, HandleError> {
        let window = Self::raw().ok_or(HandleError::Unavailable)?;
        let handle = RawWindowHandle::AndroidNdk(AndroidNdkWindowHandle::new(window));
        Ok(unsafe { WindowHandle::borrow_raw(handle) })
    }
}

impl HasDisplayHandle for NxWindow {
    fn display_handle(&self) -> Result<DisplayHandle<'_>, HandleError> {
        let handle = RawDisplayHandle::Android(AndroidDisplayHandle::new());
        Ok(unsafe { DisplayHandle::borrow_raw(handle) })
    }
}

pub struct GpuPresenter {
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,
    screen_pipeline: wgpu::RenderPipeline,
    pointer_pipeline: wgpu::RenderPipeline,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    screen_view: Option<wgpu::TextureView>,
    screen_bind: Option<wgpu::BindGroup>,
    bound_screen: Option<u64>,
    gate: PresentGate,
    _arrow: wgpu::Texture,
    _arrow_view: wgpu::TextureView,
    arrow_bind: wgpu::BindGroup,
    _hand: wgpu::Texture,
    _hand_view: wgpu::TextureView,
    hand_bind: wgpu::BindGroup,
}

pub fn context() -> Result<GpuContext, String> {
    GpuContext::new(&DeviceOptions {
        backends: Some(wgpu::Backends::GL),
        ..Default::default()
    })
    .map_err(|error| format!("create wgpu context failed: {error}"))
}

impl GpuPresenter {
    pub fn new(ctx: &GpuContext) -> Result<Self, String> {
        let surface = ctx
            .instance
            .create_surface(NxWindow)
            .map_err(|error| format!("create Switch surface failed: {error}"))?;
        let capabilities = surface.get_capabilities(&ctx.adapter);
        let format = capabilities
            .formats
            .iter()
            .copied()
            .find(|format| {
                matches!(
                    format,
                    wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Bgra8Unorm
                )
            })
            .or_else(|| capabilities.formats.first().copied())
            .ok_or_else(|| "Switch surface has no supported formats".to_string())?;
        let present_mode = if capabilities.present_modes.contains(&wgpu::PresentMode::Fifo) {
            wgpu::PresentMode::Fifo
        } else if capabilities.present_modes.contains(&wgpu::PresentMode::AutoVsync) {
            wgpu::PresentMode::AutoVsync
        } else {
            capabilities
                .present_modes
                .first()
                .copied()
                .unwrap_or(wgpu::PresentMode::Fifo)
        };
        let (width, height) = NxWindow::size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width,
            height,
            present_mode,
            color_space: wgpu::SurfaceColorSpace::Auto,
            desired_maximum_frame_latency: 1,
            alpha_mode: capabilities
                .alpha_modes
                .iter()
                .copied()
                .find(|mode| *mode == wgpu::CompositeAlphaMode::Opaque)
                .or_else(|| capabilities.alpha_modes.first().copied())
                .unwrap_or(wgpu::CompositeAlphaMode::Opaque),
            view_formats: vec![],
        };
        surface.configure(&ctx.device, &config);
        let layout = ctx.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Switch present layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = ctx.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Switch present pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let shader = ctx.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Switch present shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });
        let screen_pipeline = present_pipeline(
            &ctx.device,
            &pipeline_layout,
            &shader,
            format,
            wgpu::BlendState::REPLACE,
            "Switch screen pipeline",
        );
        let pointer_pipeline = present_pipeline(
            &ctx.device,
            &pipeline_layout,
            &shader,
            format,
            wgpu::BlendState::ALPHA_BLENDING,
            "Switch pointer pipeline",
        );
        let sampler = ctx.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Switch present sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (arrow, arrow_view, arrow_bind) = pointer_texture(
            ctx,
            &layout,
            &sampler,
            "Switch arrow pointer",
            ARROW_PIXELS,
            (ARROW_SRC_W, ARROW_SRC_H),
            ARROW_ROW_BYTES,
        );
        let (hand, hand_view, hand_bind) = pointer_texture(
            ctx,
            &layout,
            &sampler,
            "Switch hand pointer",
            HAND_PIXELS,
            (HAND_SRC_W, HAND_SRC_H),
            HAND_ROW_BYTES,
        );
        Ok(Self {
            surface,
            device: ctx.device.clone(),
            queue: ctx.queue.clone(),
            config,
            screen_pipeline,
            pointer_pipeline,
            layout,
            sampler,
            screen_view: None,
            screen_bind: None,
            bound_screen: None,
            gate: PresentGate::default(),
            _arrow: arrow,
            _arrow_view: arrow_view,
            arrow_bind,
            _hand: hand,
            _hand_view: hand_view,
            hand_bind,
        })
    }

    pub fn fifo(&self) -> bool {
        self.config.present_mode == wgpu::PresentMode::Fifo
    }

    pub fn present(
        &mut self,
        engine: &Engine,
        batch: yu_render::wgpu::PresentationBatch,
        cursor: (i64, i64),
        hand: bool,
        refresh: bool,
        profile: bool,
    ) -> Result<PresentStats, String> {
        let renderer = engine
            .wgpu_renderer()
            .ok_or_else(|| "wgpu renderer is unavailable".to_string())?;
        let (screen_id, width, height, texture) = renderer
            .screen_target()
            .ok_or_else(|| "screen texture is unavailable".to_string())?;
        let size = NxWindow::size();
        let key = Presentation {
            screen_id,
            size,
            cursor,
            hand,
        };
        let mut stats = PresentStats::default();
        let now = Instant::now();
        if !self.gate.begin(key, refresh || engine.last_report().rendered, now) {
            return Ok(stats);
        }
        if size != (self.config.width, self.config.height) {
            self.config.width = size.0;
            self.config.height = size.1;
            self.surface.configure(&self.device, &self.config);
        }
        if self.bound_screen != Some(screen_id) || self.screen_bind.is_none() {
            let view = texture.create_view(&Default::default());
            self.screen_bind = Some(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Switch screen bind group"),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Sampler(&self.sampler),
                    },
                ],
            }));
            self.screen_view = Some(view);
            self.bound_screen = Some(screen_id);
        }
        use wgpu::CurrentSurfaceTexture;
        let acquire = profile.then(Instant::now);
        let frame = match self.surface.get_current_texture() {
            CurrentSurfaceTexture::Success(frame) | CurrentSurfaceTexture::Suboptimal(frame) => frame,
            CurrentSurfaceTexture::Outdated | CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.device, &self.config);
                match self.surface.get_current_texture() {
                    CurrentSurfaceTexture::Success(frame) | CurrentSurfaceTexture::Suboptimal(frame) => frame,
                    CurrentSurfaceTexture::Timeout => {
                        stats.timeout = true;
                        stats.acquire = acquire.map(|t| t.elapsed()).unwrap_or_default();
                        return Ok(stats);
                    }
                    other => return Err(format!("reacquire Switch frame failed: {other:?}")),
                }
            }
            CurrentSurfaceTexture::Timeout => {
                stats.timeout = true;
                stats.acquire = acquire.map(|t| t.elapsed()).unwrap_or_default();
                return Ok(stats);
            }
            other => return Err(format!("acquire Switch frame failed: {other:?}")),
        };
        stats.acquire = acquire.map(|t| t.elapsed()).unwrap_or_default();
        let target = frame.texture.create_view(&Default::default());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Switch present encoder"),
        });
        let viewport = fit_viewport(self.config.width, self.config.height, width.max(1), height.max(1));
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Switch present pass"),
                multiview_mask: None,
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.screen_pipeline);
            if let Some(screen) = &self.screen_bind {
                pass.set_bind_group(0, screen, &[]);
                pass.set_viewport(viewport.0, viewport.1, viewport.2, viewport.3, 0.0, 1.0);
                pass.draw(0..3, 0..1);
            }
            let (bind, src_w, src_h, base_height, hotspot) = if hand {
                (
                    &self.hand_bind,
                    HAND_SRC_W,
                    HAND_SRC_H,
                    HAND_BASE_HEIGHT,
                    (HAND_HOTSPOT_X, HAND_HOTSPOT_Y),
                )
            } else {
                (
                    &self.arrow_bind,
                    ARROW_SRC_W,
                    ARROW_SRC_H,
                    ARROW_BASE_HEIGHT,
                    (ARROW_HOTSPOT_X, ARROW_HOTSPOT_Y),
                )
            };
            let pointer_height = (self.config.height as f32 * base_height / 720.0).clamp(20.0, 34.0);
            let (x, y, pointer_width, pointer_height) = pointer_rect(
                self.config.width,
                self.config.height,
                width,
                height,
                cursor,
                src_w,
                src_h,
                pointer_height,
                hotspot,
            );
            pass.set_pipeline(&self.pointer_pipeline);
            pass.set_bind_group(0, bind, &[]);
            pass.set_viewport(x, y, pointer_width, pointer_height, 0.0, 1.0);
            pass.draw(0..3, 0..1);
        }
        let commands = encoder.finish();
        let submit = profile.then(Instant::now);
        batch.submit(commands);
        stats.submit = submit.map(|t| t.elapsed()).unwrap_or_default();
        let present = profile.then(Instant::now);
        self.queue.present(frame);
        stats.present = present.map(|t| t.elapsed()).unwrap_or_default();
        stats.submitted = true;
        self.gate.presented(key, now);
        Ok(stats)
    }
}

fn present_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    format: wgpu::TextureFormat,
    blend: wgpu::BlendState,
    label: &str,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend: Some(blend),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn pointer_texture(
    ctx: &GpuContext,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    label: &str,
    pixels: &[u8],
    size: (u32, u32),
    row_bytes: u32,
) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
    let texture = ctx.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        texture_binding_view_dimension: None,
        size: wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    ctx.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(row_bytes),
            rows_per_image: Some(size.1),
        },
        wgpu::Extent3d {
            width: size.0,
            height: size.1,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&Default::default());
    let bind = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    (texture, view, bind)
}

fn pointer_rect(
    output_w: u32,
    output_h: u32,
    game_w: u32,
    game_h: u32,
    cursor: (i64, i64),
    src_w: u32,
    src_h: u32,
    height: f32,
    hotspot: (f32, f32),
) -> (f32, f32, f32, f32) {
    let width = height * src_w as f32 / src_h as f32;
    let scale = height / src_h as f32;
    let (origin_x, origin_y) = pointer_origin(output_w, output_h, game_w, game_h, cursor);
    let x = (origin_x - hotspot.0 * scale).clamp(0.0, (output_w as f32 - width).max(0.0));
    let y = (origin_y - hotspot.1 * scale).clamp(0.0, (output_h as f32 - height).max(0.0));
    (x, y, width, height)
}

#[cfg(test)]
mod tests {
    use super::{
        pointer_rect, ARROW_HOTSPOT_X, ARROW_HOTSPOT_Y, ARROW_SRC_H, ARROW_SRC_W, HAND_HOTSPOT_X, HAND_HOTSPOT_Y,
        HAND_SRC_H, HAND_SRC_W,
    };
    use crate::viewport::pointer_origin;

    const SHAPES: [(u32, u32, f32, (f32, f32)); 2] = [
        (ARROW_SRC_W, ARROW_SRC_H, 26.0, (ARROW_HOTSPOT_X, ARROW_HOTSPOT_Y)),
        (HAND_SRC_W, HAND_SRC_H, 30.0, (HAND_HOTSPOT_X, HAND_HOTSPOT_Y)),
    ];

    #[test]
    fn pointer_hotspot_follows_the_game_cursor() {
        for (src_w, src_h, height, hotspot) in SHAPES {
            let (x, y, width, drawn_height) =
                pointer_rect(1280, 720, 1024, 768, (512, 384), src_w, src_h, height, hotspot);
            let (origin_x, origin_y) = pointer_origin(1280, 720, 1024, 768, (512, 384));
            let scale = height / src_h as f32;

            assert!((x + hotspot.0 * scale - origin_x).abs() < 0.001);
            assert!((y + hotspot.1 * scale - origin_y).abs() < 0.001);
            assert!((width - height * src_w as f32 / src_h as f32).abs() < 0.001);
            assert_eq!(drawn_height, height);
        }
    }

    #[test]
    fn pointer_stays_inside_the_output() {
        for (src_w, src_h, height, hotspot) in SHAPES {
            let (x, y, width, drawn_height) = pointer_rect(1280, 720, 1024, 768, (0, 0), src_w, src_h, height, hotspot);
            assert!(x >= 0.0 && y >= 0.0);
            assert!(x + width <= 1280.0);
            assert!(y + drawn_height <= 720.0);
        }
    }
}
