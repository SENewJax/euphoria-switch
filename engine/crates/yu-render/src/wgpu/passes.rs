use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::core::{AssetIssue, RenderReport, SkippedOp, TextPaintStats, TextureStore, SOLID_BLACK_PX};
use yu_gfx::{
    fixed_pipeline_alpha, shader_alpha, BlendMode, Clear, CompositorFrame, CopyId, Layer, LayerId, Op, OpStatus,
    TextureRef,
};
use yu_log::Diag;

use crate::wgpu::device::{code, GpuContext};
use crate::wgpu::pipelines::{FilterKind, PipelineCache};
use crate::wgpu::surfaces::{Contents, TexRef};
use crate::wgpu::textures::{TargetSet, TextureCache, Vertex};

fn op_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("YU_OP_TRACE").is_some())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PlannedTarget {
    Screen,
    Offscreen(LayerId),

    Surface(u64),

    Commands,
}

#[derive(Clone, Debug)]
pub(crate) enum DrawKind {
    Quad,

    GroupQuad,

    TransitionPsc {
        bind_index: u32,
    },

    #[allow(dead_code)]
    TransitionPsd {
        bind_index: u32,
    },

    Aux {
        bind_index: u32,
        pipeline: AuxPipeline,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuxPipeline {
    LayerMerge,

    Composite,

    Lerp,

    Transition,

    Transform,

    Resample,
}

#[derive(Clone, Debug)]
pub(crate) struct Draw {
    pub blend: BlendMode,
    pub texture_id: u64,
    pub filter: FilterKind,
    pub kind: DrawKind,
}

#[derive(Clone, Debug)]
pub(crate) struct PaintCmd {
    pub target_id: u64,

    pub alpha_only: bool,

    pub color: [u32; 4],

    pub first_vertex: u32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PlannedPass {
    pub target: Option<PlannedTarget>,
    pub clear: wgpu::Color,
    pub first_vertex: u32,
    pub draws: Vec<Draw>,

    pub blits: Vec<BlitCmd>,

    pub paints: Vec<PaintCmd>,

    pub clear_targets: Vec<u64>,

    pub clear_colors: Vec<(u64, [f32; 4])>,

    pub load: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct BlitCmd {
    pub label: &'static str,
    pub source_id: u64,
    pub dest_id: u64,
    pub src_origin: (u32, u32),
    pub dst_origin: (u32, u32),
    pub width: u32,
    pub height: u32,
}

#[derive(Default)]
pub(crate) struct FramePlan {
    pub passes: Vec<PlannedPass>,
    pub vertices: Vec<Vertex>,
    // Survives clear(), but never holds texture handles or layer allocations alive.
    pub sprites: SpriteCache,

    pub transition_bind_groups: Vec<wgpu::BindGroup>,

    #[allow(dead_code)]
    pub transition_buffers: Vec<wgpu::Buffer>,

    pub aux_bind_groups: Vec<wgpu::BindGroup>,

    pub views: std::collections::BTreeMap<u64, wgpu::TextureView>,

    pub textures: std::collections::BTreeMap<u64, wgpu::Texture>,

    pub text_jobs: Vec<crate::wgpu::text_gpu::TextGpuJob>,
}

#[derive(Default)]
pub(crate) struct SpriteCache {
    pub screen: SpritePass,
    pub groups: FxHashMap<LayerId, SpritePass>,
}

/// Only one normal pass may own a retained target. A group/screen copy can
/// already have rendered into that target during texture planning. Neither
/// case invalidates the cached pixels of an unrelated group.
pub(crate) fn reusable_groups<'a>(
    frame: &'a CompositorFrame,
    earlier: &[PlannedPass],
) -> rustc_hash::FxHashSet<&'a LayerId> {
    let mut unique = rustc_hash::FxHashSet::default();
    let mut repeated = rustc_hash::FxHashSet::default();
    for pass in &frame.passes {
        if let yu_gfx::PassTarget::Offscreen(id) = &pass.target {
            if !unique.insert(id) {
                repeated.insert(id);
            }
        }
    }
    for id in repeated {
        unique.remove(id);
    }
    for pass in earlier {
        if let Some(PlannedTarget::Offscreen(id)) = &pass.target {
            unique.remove(id);
        }
    }
    unique
}

struct Sprite {
    layer: std::sync::Weak<Layer>,
    generation: Option<u64>,
    vertices: [Vertex; 6],
    draw: Draw,
}

#[derive(Default)]
pub(crate) struct SpritePass {
    key: Option<(u64, yu_gfx::TextureFilter)>,
    clear: Option<wgpu::Color>,
    slots: Vec<Option<Sprite>>,
}

impl SpritePass {
    /// Reuse only direct asset and solid quads. Text, copied surfaces, masks,
    /// transitions and nested groups must still go through dependency resolution.
    pub fn plan(
        &mut self,
        planner: &mut Planner<'_>,
        ops: &[Op],
        out: &mut PlannedPass,
        target: u64,
    ) -> Result<bool, Diag> {
        let key = (target, planner.frame.filter);
        if self.key != Some(key) {
            self.key = Some(key);
            self.slots.clear();
        }
        // The clear affects retained pixels, not quad geometry or bindings.
        let same_clear = self.clear.replace(out.clear) == Some(out.clear);
        let mut unchanged = same_clear && !ops.is_empty() && ops.len() == self.slots.len();
        self.slots.resize_with(ops.len(), || None);
        out.draws.reserve(ops.len());
        let mut checked = None;
        for (op, slot) in ops.iter().zip(&mut self.slots) {
            let eligible = match op {
                Op::Layer(layer)
                    if !planner.trace_geometry
                        && !op_trace()
                        && matches!(layer.texture, TextureRef::Asset(_) | TextureRef::SolidBlack1x1)
                        && planner.contents.for_layer(&layer.id, &layer.texture).is_none() =>
                {
                    Some(layer)
                }
                _ => None,
            };
            if let (Some(layer), Some(hit)) = (eligible, slot.as_ref()) {
                let id = hit.draw.texture_id;
                if hit.layer.as_ptr() == std::sync::Arc::as_ptr(layer)
                    && (checked == Some((id, hit.draw.filter))
                        || (planner.gpu.get(id).is_some()
                            && planner.pipelines.bind_group(id, hit.draw.filter).is_some()))
                    && match &layer.texture {
                        TextureRef::Asset(k) => {
                            planner.gpu.asset_id(k) == Some(id)
                                && hit.generation.is_some()
                                && hit.generation == planner.textures.generation(k)
                        }
                        _ => true,
                    }
                {
                    checked = Some((id, hit.draw.filter));
                    planner.vertices.extend_from_slice(&hit.vertices);
                    out.draws.push(hit.draw.clone());
                    planner.acc.ops_total += 1;
                    planner.drawn();
                    continue;
                }
            }
            unchanged = false;
            checked = None;
            let start = planner.vertices.len();
            planner.plan_op(op, out)?;
            *slot = eligible.and_then(|layer| {
                let vertices = planner.vertices[start..].try_into().ok()?;
                let draw = out.draws.last()?.clone();
                let generation = match &layer.texture {
                    TextureRef::Asset(key) => planner.textures.generation(key),
                    _ => None,
                };
                Some(Sprite {
                    layer: std::sync::Arc::downgrade(layer),
                    generation,
                    vertices,
                    draw,
                })
            });
        }
        Ok(unchanged)
    }
}

fn outside(x: f64, y: f64, w: f64, h: f64, width: u32, height: u32) -> bool {
    // Signed scale mirrors around the origin. Keep partially visible and
    // fractional quads intact to preserve the rasterizer's sampling rules.
    (x <= 0.0 && x + w <= 0.0)
        || (x >= width as f64 && x + w >= width as f64)
        || (y <= 0.0 && y + h <= 0.0)
        || (y >= height as f64 && y + h >= height as f64)
}

#[test]
fn sprite_bounds_keep_partial_and_mirrored_quads() {
    assert!(!outside(-1.75, 1.0, 2.0, 1.0, 32, 32));
    assert!(!outside(33.0, 1.0, -2.0, 1.0, 32, 32));
    assert!(!outside(1.0, 33.0, 2.0, -2.0, 32, 32));
    assert!(outside(-2.0, 1.0, 2.0, 1.0, 32, 32));
    assert!(outside(36.0, 1.0, -4.0, 1.0, 32, 32));
    assert!(outside(1.0, -3.0, 2.0, -2.0, 32, 32));
    assert!(outside(1.0, 32.0, 2.0, 2.0, 32, 32));
}

impl FramePlan {
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.passes.clear();
        self.transition_bind_groups.clear();
        self.transition_buffers.clear();
        self.aux_bind_groups.clear();
        self.views.clear();
        self.textures.clear();
        self.text_jobs.clear();
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) struct Planner<'a> {
    pub(crate) ctx: &'a GpuContext,
    pub(crate) frame: &'a CompositorFrame,

    pub(crate) layers: &'a FxHashMap<&'a LayerId, &'a Layer>,
    pub(crate) textures: &'a mut TextureStore,
    pub(crate) gpu: &'a mut TextureCache,
    pub(crate) pipelines: &'a mut PipelineCache,
    pub(crate) targets: &'a mut TargetSet,
    pub(crate) vertices: &'a mut Vec<Vertex>,
    pub(crate) acc: &'a mut Accum,

    pub(crate) contents: &'a Contents,

    pub(crate) bases: &'a mut BTreeMap<(LayerId, u64), Rc<TexRef>>,

    pub(crate) views: &'a BTreeMap<u64, wgpu::TextureView>,
    pub(crate) transition_bind_groups: &'a mut Vec<wgpu::BindGroup>,
    pub(crate) transition_buffers: &'a mut Vec<wgpu::Buffer>,
    pub(crate) dst_width: u32,
    pub(crate) dst_height: u32,

    pub(crate) counted: bool,

    pub(crate) trace_geometry: bool,
}

impl Planner<'_> {
    pub(crate) fn skip(&mut self, op: &Op, reason: impl Into<String>) {
        if self.counted {
            self.acc.skip(op, reason);
        }
    }

    fn drawn(&mut self) {
        if self.counted {
            self.acc.ops_drawn += 1;
        }
    }

    fn trace_drawn(&self, op: &Op) {
        if !op_trace() {
            return;
        }
        let desc = match op {
            Op::Layer(l) => format!(
                "LY {} z={} a={} vis={} tex={} fill={:?} content={}",
                l.id.display(),
                l.z,
                l.alpha,
                u8::from(l.visible),
                match &l.texture {
                    yu_gfx::TextureRef::Asset(_) => "asset",
                    yu_gfx::TextureRef::Snapshot(_) => "snap",
                    yu_gfx::TextureRef::SolidBlack1x1 => "solid",
                    yu_gfx::TextureRef::Offscreen(_) => "offs",
                    yu_gfx::TextureRef::Movie { .. } => "movie",
                    yu_gfx::TextureRef::None => "none",
                },
                l.fill,
                self.contents
                    .get(&l.id)
                    .map(|c| format!("{}x{}@{:x}", c.width, c.height, c.tex.id))
                    .unwrap_or_else(|| "base".to_string()),
            ),
            Op::Group(g) => format!(
                "GR {} off={} z={} a={}",
                g.layer.id.display(),
                g.offscreen.display(),
                g.layer.z,
                g.layer.alpha
            ),
            Op::Transition(t) => format!(
                "TR {} z={} a={} t={} ta={} to={}",
                t.layer.id.display(),
                t.layer.z,
                t.layer.alpha,
                t.t,
                t.ta,
                t.to.is_some()
            ),
            Op::Copy(c) => format!("CP {}", c.dest.display()),
            Op::Image(i) => format!(
                "IM {}",
                i.target
                    .as_ref()
                    .map(|t| t.display())
                    .unwrap_or_else(|| i.source.display())
            ),
            Op::Mask(m) => format!("MK {} mask={}", m.layer.id.display(), m.mask.display()),
        };
        eprintln!(
            "[op] f={} dw={} h={} {}",
            self.frame.frame, self.dst_width, self.dst_height, desc
        );
    }

    pub(crate) fn plan_op(&mut self, op: &Op, out: &mut PlannedPass) -> Result<(), Diag> {
        if self.counted {
            self.acc.ops_total += 1;
        }

        let trace = op_trace();
        let draws_before = out.draws.len();
        let r = self.plan_op_inner(op, out);
        if trace && out.draws.len() > draws_before {
            self.trace_drawn(op);
        }
        r
    }

    fn plan_op_inner(&mut self, op: &Op, out: &mut PlannedPass) -> Result<(), Diag> {
        match op {
            Op::Layer(layer) => self.plan_layer(op, layer, out),
            Op::Group(group) => {
                if !group.layer.visible {
                    self.skip(op, "invisible");
                    return Ok(());
                }
                if let Some(why) = status_reason(op) {
                    self.skip(op, why);
                    return Ok(());
                }
                let Some(blend) = supported_blend(group.layer.blend) else {
                    self.skip(op, format!("blend.{}", group.layer.blend.name()));
                    return Ok(());
                };
                let Some(target) = self.targets.offscreen(&group.offscreen) else {
                    self.skip(op, "offscreen.missing");
                    return Ok(());
                };
                let (width, height) = (target.width, target.height);
                if width == 0 || height == 0 {
                    self.skip(op, "group.size.zero");
                    return Ok(());
                }
                let view = target.view.clone();
                let (x, y) = (group.layer.transform.x, group.layer.transform.y);
                let (scale_x, scale_y) = group.layer.affine_scale();
                let alpha = fixed_pipeline_alpha(group.layer.alpha) as f32;
                let filter = FilterKind::from_mode(self.frame.filter.mag);
                self.draw(
                    out,
                    blend,
                    target.id,
                    &view,
                    filter,
                    x,
                    y,
                    f64::from(width) * scale_x,
                    f64::from(height) * scale_y,
                    alpha,
                    DrawKind::GroupQuad,
                )
            }
            Op::Transition(transition) => self.plan_transition(op, transition, out),
            Op::Mask(_) => {
                let reason = status_reason(op).unwrap_or("mask.unsupported");
                self.skip(op, reason);
                Ok(())
            }
            Op::Copy(_) => {
                let reason = status_reason(op).unwrap_or("copy.unsupported");
                self.skip(op, reason);
                Ok(())
            }
            Op::Image(_) => {
                let reason = status_reason(op).unwrap_or("imageop.unsupported");
                self.skip(op, reason);
                Ok(())
            }
        }
    }

    fn plan_transition(
        &mut self,
        op: &Op,
        transition: &yu_gfx::TransitionDraw,
        out: &mut PlannedPass,
    ) -> Result<(), Diag> {
        let layer = &transition.layer;
        if !layer.visible {
            self.skip(op, "invisible");
            return Ok(());
        }
        if let Some(why) = status_reason(op) {
            self.skip(op, why);
            return Ok(());
        }
        let Some(blend) = supported_blend(layer.blend) else {
            self.skip(op, format!("blend.{}", layer.blend.name()));
            return Ok(());
        };

        let from = match self.transition_source(transition.from_layer.as_ref(), &transition.from) {
            Ok(value) => value,
            Err(reason) => {
                self.skip(op, reason);
                return Ok(());
            }
        };
        let mask = match &transition.to {
            Some(to) => {
                let resolved = match transition.to_base.as_ref() {
                    Some(base) => self.transition_source(None, base),
                    None => match transition.to_layer.as_ref() {
                        Some(id) => self.transition_source(Some(id), to),
                        None => self.transition_source(None, to),
                    },
                };
                match resolved {
                    Ok(value) => value,
                    Err(reason) => {
                        self.skip(op, reason);
                        return Ok(());
                    }
                }
            }
            None => {
                return self.plan_layer(op, layer, out);
            }
        };
        let (width, height) = match layer.image_size() {
            Some(size) => (size.width, size.height),
            None => (from.1, from.2),
        };
        let filter = pick_filter(self.frame, from.1, from.2, width, height);

        let ok = self.pipelines.ensure_psc_pipeline(self.ctx, blend)?;
        if !ok {
            self.skip(op, format!("blend.{}", layer.blend.name()));
            return Ok(());
        }
        let sa = shader_alpha(layer.alpha) as f32;

        let (draw_w, draw_h) = match self.contents.for_layer(&layer.id, &layer.texture) {
            Some(content) => match content.display {
                Some((w, h)) => (w, h),
                None => (f64::from(width), f64::from(height)),
            },
            None => (f64::from(width), f64::from(height)),
        };

        let (draw_uv, mask_uv) = (from.3, mask.3);
        let mask_flags = i32::from(transition.mask_transform.reverse)
            | (i32::from(transition.mask_transform.flip_h) << 1)
            | (i32::from(transition.mask_transform.flip_v) << 2);
        let uniform_values: Vec<f32> = vec![
            transition.fade as f32,
            f32::from(transition.ta),
            sa,
            mask_flags as f32,
            draw_uv[0],
            draw_uv[1],
            draw_uv[2],
            draw_uv[3],
            mask_uv[0],
            mask_uv[1],
            mask_uv[2],
            mask_uv[3],
        ];
        let uniform = wgpu::util::DeviceExt::create_buffer_init(
            &self.ctx.device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("yu-backend-wgpu transition fade"),
                contents: bytemuck::cast_slice(&uniform_values),
                usage: wgpu::BufferUsages::UNIFORM,
            },
        );
        let from_texture = from.4.clone();
        let mask_texture = mask.4.clone();
        let group =
            self.pipelines
                .create_transition_bind_group(self.ctx, &from_texture, &mask_texture, filter, &uniform)?;
        let bind_index = self.transition_bind_groups.len() as u32;
        self.transition_bind_groups.push(group);
        self.transition_buffers.push(uniform);
        let (x, y) = (layer.transform.x, layer.transform.y);
        let (scale_x, scale_y) = layer.affine_scale();
        let draw_w = draw_w * scale_x;
        let draw_h = draw_h * scale_y;
        if draw_w != 0.0 && draw_h != 0.0 {
            push_quad_uv(
                self.vertices,
                self.dst_width,
                self.dst_height,
                x,
                y,
                draw_w,
                draw_h,
                sa,
                draw_uv,
            );
            out.draws.push(Draw {
                blend,
                texture_id: from.0,
                filter,
                kind: DrawKind::TransitionPsc { bind_index },
            });
        }
        self.trace_drawn(op);
        self.drawn();
        Ok(())
    }

    fn plan_layer(&mut self, op: &Op, layer: &Layer, out: &mut PlannedPass) -> Result<(), Diag> {
        if !layer.visible {
            self.skip(op, "invisible");
            return Ok(());
        }
        if let Some(why) = status_reason(op) {
            self.skip(op, why);
            return Ok(());
        }
        if !layer.parts.is_empty() {
            self.skip(op, "gfx.parts.unsupported");
            return Ok(());
        }
        let Some(blend) = supported_blend(layer.blend) else {
            self.skip(op, format!("blend.{}", layer.blend.name()));
            return Ok(());
        };
        let explicit_size = layer.image_size();
        let (x, y) = (layer.transform.x, layer.transform.y);

        let (scale_x, scale_y) = layer.affine_scale();
        let alpha = fixed_pipeline_alpha(layer.alpha) as f32;
        if !self.trace_geometry
            && explicit_size.is_some_and(|size| {
                outside(
                    x,
                    y,
                    f64::from(size.width) * scale_x,
                    f64::from(size.height) * scale_y,
                    self.dst_width,
                    self.dst_height,
                )
            })
            && matches!(layer.texture, TextureRef::SolidBlack1x1 | TextureRef::Asset(_))
            && self.contents.for_layer(&layer.id, &layer.texture).is_none()
        {
            self.drawn();
            return Ok(());
        }
        if self.trace_geometry {
            log::trace!(
                target: "yu-render",
                "[geo] f={} layer={} xy=({:.4},{:.4}) explicit_size={:?} content={} alpha={}",
                self.frame.frame,
                layer.id.display(),
                x,
                y,
                explicit_size.map(|s| (s.width, s.height)),
                self.contents
                    .get(&layer.id)
                    .map(|c| format!(
                        "{}x{} uv=[{:.3},{:.3},{:.3},{:.3}] display={:?}",
                        c.width, c.height, c.uv[0], c.uv[1], c.uv[2], c.uv[3], c.display
                    ))
                    .unwrap_or_else(|| "base".to_string()),
                alpha,
            );
        }

        if let Some(content) = self.contents.for_layer(&layer.id, &layer.texture).cloned() {
            if content.width == 0 || content.height == 0 {
                self.skip(op, "layer.size.zero");
                return Ok(());
            }
            let (draw_w, draw_h) = match content.display {
                Some((w, h)) => (w, h),
                None => match explicit_size {
                    Some(size) => (f64::from(size.width), f64::from(size.height)),
                    None => (f64::from(content.width), f64::from(content.height)),
                },
            };
            let filter = if content.display.is_some() {
                if content.bilinear {
                    FilterKind::Linear
                } else {
                    FilterKind::Point
                }
            } else if !content.is_identity() {
                FilterKind::Point
            } else {
                pick_filter(
                    self.frame,
                    content.width,
                    content.height,
                    draw_w.round() as u32,
                    draw_h.round() as u32,
                )
            };
            let tex_id = content.tex.id;
            let view = content.tex.view.clone();
            return self.draw_uv(
                out,
                blend,
                tex_id,
                &view,
                filter,
                (x, y),
                (draw_w * scale_x, draw_h * scale_y),
                alpha,
                DrawKind::Quad,
                content.uv,
            );
        }

        match &layer.texture {
            TextureRef::Movie { asset, frame } => {
                let gpu = &mut *self.gpu;
                let textures = &mut *self.textures;
                let resolved = gpu.ensure_movie(self.ctx, textures, asset, *frame);
                match resolved {
                    Ok(texture_id) => {
                        let texture = gpu.get(texture_id).expect("uploaded movie frame exists");
                        let (natural_width, natural_height) = (texture.width, texture.height);
                        let view = texture.view.clone();
                        let width = explicit_size.map_or(natural_width, |size| size.width);
                        let height = explicit_size.map_or(natural_height, |size| size.height);
                        let filter = pick_filter(self.frame, natural_width, natural_height, width, height);
                        self.draw(
                            out,
                            blend,
                            texture_id,
                            &view,
                            filter,
                            x,
                            y,
                            f64::from(width) * scale_x,
                            f64::from(height) * scale_y,
                            alpha,
                            DrawKind::Quad,
                        )
                    }
                    Err(diag) if diag.code.starts_with("asset.") => {
                        self.skip(op, diag.code.to_string());
                        Ok(())
                    }
                    Err(diag) => Err(diag),
                }
            }
            TextureRef::Asset(key) => {
                let gpu = &mut *self.gpu;
                let textures = &mut *self.textures;
                match gpu.ensure_asset(self.ctx, textures, key) {
                    Ok(texture_id) => {
                        let texture = gpu.get(texture_id).expect("uploaded texture exists");
                        let (natural_width, natural_height) = (texture.width, texture.height);
                        let view = texture.view.clone();

                        let width = explicit_size.map_or(natural_width, |size| size.width);
                        let height = explicit_size.map_or(natural_height, |size| size.height);
                        let filter = pick_filter(self.frame, natural_width, natural_height, width, height);
                        self.draw(
                            out,
                            blend,
                            texture_id,
                            &view,
                            filter,
                            x,
                            y,
                            f64::from(width) * scale_x,
                            f64::from(height) * scale_y,
                            alpha,
                            DrawKind::Quad,
                        )
                    }
                    Err(diag) if diag.code.starts_with("asset.") => {
                        self.skip(op, diag.code.to_string());
                        Ok(())
                    }
                    Err(diag) => Err(diag),
                }
            }
            TextureRef::SolidBlack1x1 => {
                let texture_id = self
                    .gpu
                    .ensure_solid_color(self.ctx, layer.fill.unwrap_or(SOLID_BLACK_PX))?;
                let texture = self.gpu.get(texture_id).expect("solid texture exists");
                let (natural_width, natural_height) = (texture.width, texture.height);
                let view = texture.view.clone();
                let width = explicit_size.map_or(natural_width, |size| size.width);
                let height = explicit_size.map_or(natural_height, |size| size.height);
                let filter = pick_filter(self.frame, natural_width, natural_height, width, height);
                self.draw(
                    out,
                    blend,
                    texture_id,
                    &view,
                    filter,
                    x,
                    y,
                    f64::from(width) * scale_x,
                    f64::from(height) * scale_y,
                    alpha,
                    DrawKind::Quad,
                )
            }
            TextureRef::Offscreen(id) => {
                let Some(target) = self.targets.offscreen(id) else {
                    self.skip(op, "offscreen.missing");
                    return Ok(());
                };
                let (width, height) = (target.width, target.height);
                let view = target.view.clone();
                let filter = FilterKind::from_mode(self.frame.filter.mag);
                self.draw(
                    out,
                    blend,
                    target.id,
                    &view,
                    filter,
                    x,
                    y,
                    f64::from(width) * scale_x,
                    f64::from(height) * scale_y,
                    alpha,
                    DrawKind::Quad,
                )
            }
            TextureRef::Snapshot(copy_id) => {
                if let Some(content) = self.targets.snapshot_content(*copy_id).cloned() {
                    let (draw_w, draw_h) = match explicit_size {
                        Some(size) => (f64::from(size.width), f64::from(size.height)),
                        None => (f64::from(content.width), f64::from(content.height)),
                    };
                    let view = content.tex.view.clone();
                    return self.draw_uv(
                        out,
                        blend,
                        content.tex.id,
                        &view,
                        FilterKind::Point,
                        (x, y),
                        (draw_w * scale_x, draw_h * scale_y),
                        alpha,
                        DrawKind::Quad,
                        content.uv,
                    );
                }
                let Some(target) = self.targets.snapshot(*copy_id) else {
                    self.skip(op, "snapshot.unsupported");
                    return Ok(());
                };
                let (natural_width, natural_height) = (target.width, target.height);
                let (width, height) = match explicit_size {
                    Some(size) => (size.width, size.height),
                    None => (natural_width, natural_height),
                };
                let view = target.view.clone();
                let filter = pick_filter(self.frame, natural_width, natural_height, width, height);
                self.draw(
                    out,
                    blend,
                    target.id,
                    &view,
                    filter,
                    x,
                    y,
                    f64::from(width) * scale_x,
                    f64::from(height) * scale_y,
                    alpha,
                    DrawKind::Quad,
                )
            }
            TextureRef::None => {
                self.skip(op, "texture.none");
                Ok(())
            }
        }
    }

    fn view_of(&self, id: u64) -> Option<&wgpu::TextureView> {
        self.views.get(&id).or_else(|| view_by_id(self.gpu, self.targets, id))
    }

    fn transition_source(
        &mut self,
        id: Option<&LayerId>,
        fallback: &TextureRef,
    ) -> Result<(u64, u32, u32, [f32; 4], wgpu::TextureView), String> {
        if let Some(id) = id {
            if let Some(content) = self.contents.for_layer(id, fallback).cloned() {
                return Ok((
                    content.tex.id,
                    content.tex.width,
                    content.tex.height,
                    content.uv,
                    content.tex.view.clone(),
                ));
            }
            return match self.layer_image(id, Some(fallback)) {
                Ok((tex_id, width, height)) => {
                    let view = self
                        .view_of(tex_id)
                        .cloned()
                        .ok_or_else(|| "transition.source_missing".to_string())?;
                    Ok((tex_id, width, height, [0.0, 0.0, 1.0, 1.0], view))
                }
                Err(reason) => Err(reason),
            };
        }
        let (tex_id, width, height) = self.image_ref(fallback)?;
        let view = self
            .view_of(tex_id)
            .cloned()
            .ok_or_else(|| "transition.source_missing".to_string())?;
        Ok((tex_id, width, height, [0.0, 0.0, 1.0, 1.0], view))
    }

    fn group_image(&self, id: &LayerId) -> Result<(u64, u32, u32), String> {
        let target = self
            .targets
            .offscreen(id)
            .ok_or_else(|| "gfx.copy.source.offscreen_missing".to_string())?;
        Ok((target.id, target.width, target.height))
    }

    fn layer_image(&mut self, id: &LayerId, fallback: Option<&TextureRef>) -> Result<(u64, u32, u32), String> {
        let identity_ok = fallback.is_none_or(|base| self.contents.base_matches(id, Some(base)));
        if identity_ok {
            if let Some(content) = self.contents.get(id) {
                return Ok((content.tex.id, content.width, content.height));
            }
        }
        let layer = self.layers.get(id).copied();
        if layer.is_some_and(|layer| layer.is_group()) {
            return self.group_image(id);
        }

        let texture = match (identity_ok, layer) {
            (true, Some(layer)) => &layer.texture,
            _ => fallback.ok_or_else(|| "gfx.copy.source.gone".to_string())?,
        };
        if matches!(texture, TextureRef::None) {
            return Err("gfx.copy.source.texture_none".to_string());
        }
        let tex = crate::wgpu::plan::resolve_ref(
            self.ctx,
            self.textures,
            self.gpu,
            self.targets,
            id,
            texture,
            layer.and_then(|layer| layer.fill),
            SOLID_BLACK_PX,
            self.bases,
        )?;
        Ok((tex.id, tex.width, tex.height))
    }

    fn image_ref(&mut self, texture: &TextureRef) -> Result<(u64, u32, u32), String> {
        match texture {
            TextureRef::Movie { asset, frame } => {
                let gpu = &mut *self.gpu;
                let textures = &mut *self.textures;
                let id = gpu
                    .ensure_movie(self.ctx, textures, asset, *frame)
                    .map_err(|diag| diag.code.to_string())?;
                let t = gpu.get(id).expect("uploaded movie frame exists");
                Ok((id, t.width, t.height))
            }
            TextureRef::Asset(_) | TextureRef::SolidBlack1x1 => {
                let layer_like = TextureRef::SolidBlack1x1;
                let _ = layer_like;
                match texture {
                    TextureRef::Asset(key) => {
                        let gpu = &mut *self.gpu;
                        let textures = &mut *self.textures;
                        let id = gpu
                            .ensure_asset(self.ctx, textures, key)
                            .map_err(|diag| diag.code.to_string())?;
                        let t = gpu.get(id).expect("uploaded asset exists");
                        Ok((id, t.width, t.height))
                    }
                    _ => {
                        let id = self
                            .gpu
                            .ensure_solid_black(self.ctx)
                            .map_err(|diag| diag.code.to_string())?;
                        Ok((id, 1, 1))
                    }
                }
            }
            TextureRef::Offscreen(id) => self.group_image(id),
            TextureRef::Snapshot(copy_id) => {
                let target = self
                    .targets
                    .snapshot(*copy_id)
                    .ok_or_else(|| "snapshot.unsupported".to_string())?;
                Ok((target.id, target.width, target.height))
            }
            TextureRef::None => Err("texture.none".to_string()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn draw(
        &mut self,
        out: &mut PlannedPass,
        blend: BlendMode,
        texture_id: u64,
        view: &wgpu::TextureView,
        filter: FilterKind,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        alpha: f32,
        kind: DrawKind,
    ) -> Result<(), Diag> {
        self.draw_uv(
            out,
            blend,
            texture_id,
            view,
            filter,
            (x, y),
            (width, height),
            alpha,
            kind,
            [0.0, 0.0, 1.0, 1.0],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_uv(
        &mut self,
        out: &mut PlannedPass,
        blend: BlendMode,
        texture_id: u64,
        view: &wgpu::TextureView,
        filter: FilterKind,
        (x, y): (f64, f64),
        (width, height): (f64, f64),
        alpha: f32,
        kind: DrawKind,
        uv: [f32; 4],
    ) -> Result<(), Diag> {
        if outside(x, y, width, height, self.dst_width, self.dst_height) {
            self.drawn();
            return Ok(());
        }
        let opaque_tex = matches!(kind, DrawKind::GroupQuad);
        if !self.pipelines.ensure_pipeline(self.ctx, blend, opaque_tex)? {
            return Err(Diag::fatal(code::TARGET, yu_log::Boundary::Platform)
                .with_detail(format!("no pipeline built for blend {}", blend.name())));
        }
        self.pipelines.ensure_bind_group(self.ctx, texture_id, view, filter)?;
        if width != 0.0 && height != 0.0 {
            push_quad_uv(
                self.vertices,
                self.dst_width,
                self.dst_height,
                x,
                y,
                width,
                height,
                alpha,
                uv,
            );
            out.draws.push(Draw {
                blend,
                texture_id,
                filter,
                kind,
            });
        }
        self.drawn();
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn note_text_diag(acc: &mut Accum, why: String) {
    if !acc.text_diags.contains(&why) {
        acc.text_diags.push(why);
        acc.text_diags.sort();
    }
}

pub(crate) fn merge_text_stats(acc: &mut Accum, stats: TextPaintStats) {
    acc.text_draws += stats.draws;
    acc.text_glyphs += stats.glyphs;
    acc.text_missing += stats.missing;
    for why in stats.diags {
        note_text_diag(acc, why);
    }
}

pub(crate) fn group_surface_size(frame: &CompositorFrame, id: &LayerId) -> (u32, u32) {
    frame
        .layers
        .iter()
        .find(|layer| &layer.id == id)
        .and_then(|layer| layer.group_size())
        .map_or((frame.viewport.width, frame.viewport.height), |size| {
            (size.width, size.height)
        })
}

pub(crate) fn status_reason(op: &Op) -> Option<&'static str> {
    match op.status() {
        OpStatus::Executable => None,
        OpStatus::Unimplemented(why) => Some(why),
    }
}

pub(crate) fn supported_blend(mode: BlendMode) -> Option<BlendMode> {
    Some(mode.engine_effective())
}

pub(crate) fn pick_filter(
    frame: &CompositorFrame,
    source_width: u32,
    source_height: u32,
    dest_width: u32,
    dest_height: u32,
) -> FilterKind {
    let mode = if dest_width > source_width || dest_height > source_height {
        frame.filter.mag
    } else {
        frame.filter.min
    };
    FilterKind::from_mode(mode)
}

fn op_kind(op: &Op) -> &'static str {
    match op {
        Op::Layer(_) => "layer",
        Op::Group(_) => "group",
        Op::Transition(_) => "transition",
        Op::Mask(_) => "mask",
        Op::Copy(_) => "copy",
        Op::Image(_) => "image",
    }
}

fn op_target(op: &Op) -> String {
    match op {
        Op::Layer(layer) => layer.id.display(),
        Op::Group(group) => group.layer.id.display(),
        Op::Transition(transition) => transition.layer.id.display(),
        Op::Mask(mask) => mask.layer.id.display(),
        Op::Copy(copy) => copy.dest.display(),
        Op::Image(image) => image.target.as_ref().unwrap_or(&image.source).display(),
    }
}

fn texture_target_bytes(op: &Op) -> Option<&[u8]> {
    match op {
        Op::Copy(copy) => Some(copy.dest.as_bytes()),
        Op::Image(image) => Some(image.target.as_ref().unwrap_or(&image.source).as_bytes()),
        _ => None,
    }
}

pub(crate) struct Accum {
    pub(crate) frame: u64,
    pub(crate) viewport_width: u32,
    pub(crate) viewport_height: u32,
    pub(crate) layers: usize,
    pub(crate) active_layers: usize,
    pub(crate) visible_layers: usize,
    pub(crate) passes: usize,
    pub(crate) offscreen_passes: usize,
    pub(crate) ops_total: usize,
    pub(crate) ops_drawn: usize,
    pub(crate) skipped_ops_total: u32,
    pub(crate) skipped: BTreeMap<(&'static str, String, String), u32>,

    pub(crate) failed_targets: BTreeSet<Vec<u8>>,
    pub(crate) skipped_text: usize,
    pub(crate) text_draws: usize,
    pub(crate) text_glyphs: usize,
    pub(crate) text_missing: usize,
    pub(crate) text_diags: Vec<String>,
    pub(crate) filter_mag: &'static str,
    pub(crate) filter_min: &'static str,
    pub(crate) filter_mip: &'static str,
    pub(crate) filter_source: &'static str,
    pub(crate) color_space: &'static str,
}

impl Accum {
    pub(crate) fn new(frame: &CompositorFrame) -> Self {
        Self {
            frame: frame.frame,
            viewport_width: frame.viewport.width,
            viewport_height: frame.viewport.height,
            layers: frame.layers.len(),
            active_layers: frame.active_layers.as_ref().map_or(frame.layers.len(), Vec::len),
            visible_layers: frame.layers.iter().filter(|l| l.visible).count(),
            passes: 0,
            offscreen_passes: 0,
            ops_total: 0,
            ops_drawn: 0,
            skipped_ops_total: 0,
            skipped: BTreeMap::new(),
            failed_targets: BTreeSet::new(),
            skipped_text: frame.text.iter().filter(|t| t.flags.is_none()).count(),
            text_draws: 0,
            text_glyphs: 0,
            text_missing: 0,
            text_diags: Vec::new(),
            filter_mag: frame.filter.mag.as_str(),
            filter_min: frame.filter.min.as_str(),
            filter_mip: frame.filter.mip.as_str(),
            filter_source: frame.filter.source.as_str(),
            color_space: frame.color_space.as_str(),
        }
    }

    pub(crate) fn skip(&mut self, op: &Op, reason: impl Into<String>) {
        self.skipped_ops_total += 1;
        if let Some(target) = texture_target_bytes(op) {
            self.failed_targets.insert(target.to_vec());
        }
        let key = (op_kind(op), reason.into(), op_target(op));
        *self.skipped.entry(key).or_insert(0) += 1;
    }

    pub(crate) fn finish(self, missing_assets: Vec<AssetIssue>) -> RenderReport {
        debug_assert_eq!(
            self.ops_total,
            self.ops_drawn + self.skipped_ops_total as usize,
            "every op must be either drawn or skipped exactly once"
        );
        RenderReport {
            frame: self.frame,
            viewport_width: self.viewport_width,
            viewport_height: self.viewport_height,
            layers: self.layers,
            active_layers: self.active_layers,
            visible_layers: self.visible_layers,
            passes: self.passes,
            offscreen_passes: self.offscreen_passes,
            ops_total: self.ops_total,
            ops_drawn: self.ops_drawn,
            skipped_ops_total: self.skipped_ops_total,
            skipped: self
                .skipped
                .into_iter()
                .map(|((kind, reason, target), count)| SkippedOp {
                    kind,
                    reason,
                    target,
                    count,
                })
                .collect(),
            failed_targets: self.failed_targets.into_iter().collect(),
            missing_assets,
            skipped_text: self.skipped_text,
            text_draws: self.text_draws,
            text_glyphs: self.text_glyphs,
            text_missing: self.text_missing,
            text_diags: self.text_diags,
            filter_mag: self.filter_mag,
            filter_min: self.filter_min,
            filter_mip: self.filter_mip,
            filter_source: self.filter_source,
            color_space: self.color_space,
        }
    }
}

pub(crate) fn hash_rgba(width: u32, height: u32, rgba: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for value in [u64::from(width), u64::from(height)] {
        hash ^= value;
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    for byte in rgba {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

pub(crate) struct SurfaceWrites<'a> {
    pub(crate) passes: &'a mut Vec<PlannedPass>,
    pub(crate) vertices: &'a mut Vec<Vertex>,
    pub(crate) aux: &'a mut Vec<wgpu::BindGroup>,

    pub(crate) transition: &'a mut Vec<wgpu::BindGroup>,
    pub(crate) transition_buffers: &'a mut Vec<wgpu::Buffer>,
    pub(crate) views: &'a mut std::collections::BTreeMap<u64, wgpu::TextureView>,
    pub(crate) textures: &'a mut std::collections::BTreeMap<u64, wgpu::Texture>,
    pub(crate) keepalive: &'a mut std::collections::BTreeMap<u64, std::rc::Rc<TexRef>>,
}

impl SurfaceWrites<'_> {
    pub(crate) fn remember(&mut self, tex: &std::rc::Rc<TexRef>) {
        self.views.insert(tex.id, tex.view.clone());
        self.textures.insert(tex.id, tex.texture.clone());
        self.keepalive.insert(tex.id, tex.clone());
    }

    pub(crate) fn fullscreen(&mut self, target: &std::rc::Rc<TexRef>, bind: wgpu::BindGroup, pipeline: AuxPipeline) {
        self.remember(target);
        let index = self.aux.len() as u32;
        self.aux.push(bind);
        let mut pass = PlannedPass {
            target: Some(PlannedTarget::Surface(target.id)),
            load: true,
            ..PlannedPass::default()
        };
        pass.draws.push(Draw {
            blend: BlendMode::Normal,
            texture_id: target.id,
            filter: FilterKind::Point,
            kind: DrawKind::Aux {
                bind_index: index,
                pipeline,
            },
        });
        self.passes.push(pass);
    }
}

pub(crate) fn push_quad_uv(
    vertices: &mut Vec<Vertex>,
    dst_width: u32,
    dst_height: u32,
    x: f64,
    y: f64,
    width: f64,
    height: f64,
    alpha: f32,
    uv: [f32; 4],
) {
    let (x, width, uv) = if width < 0.0 {
        (x + width, -width, [uv[2], uv[1], uv[0], uv[3]])
    } else {
        (x, width, uv)
    };
    let (y, height, uv) = if height < 0.0 {
        (y + height, -height, [uv[0], uv[3], uv[2], uv[1]])
    } else {
        (y, height, uv)
    };
    if width == 0.0 || height == 0.0 {
        return;
    }
    let target_w = f64::from(dst_width);
    let target_h = f64::from(dst_height);
    let left = 2.0 * x / target_w - 1.0;
    let right = 2.0 * (x + width) / target_w - 1.0;
    let top = 1.0 - 2.0 * y / target_h;
    let bottom = 1.0 - 2.0 * (y + height) / target_h;
    let (left, right) = (left as f32, right as f32);
    let (top, bottom) = (top as f32, bottom as f32);
    let [u0, v0, u1, v1] = uv;

    let tl = Vertex {
        position: [left, top],
        uv: [u0, v0],
        alpha,
    };
    let tr = Vertex {
        position: [right, top],
        uv: [u1, v0],
        alpha,
    };
    let bl = Vertex {
        position: [left, bottom],
        uv: [u0, v1],
        alpha,
    };
    let br = Vertex {
        position: [right, bottom],
        uv: [u1, v1],
        alpha,
    };
    vertices.extend_from_slice(&[tl, tr, bl, tr, br, bl]);
}

pub(crate) fn view_by_id<'a>(gpu: &'a TextureCache, targets: &'a TargetSet, id: u64) -> Option<&'a wgpu::TextureView> {
    if let Some(texture) = gpu.get(id) {
        return Some(&texture.view);
    }
    targets.view_by_id(id)
}

pub(crate) fn push_quad(
    vertices: &mut Vec<Vertex>,
    dst_width: u32,
    dst_height: u32,
    x: f64,
    y: f64,
    width: u32,
    height: u32,
    alpha: f32,
) {
    let target_w = f64::from(dst_width);
    let target_h = f64::from(dst_height);
    let left = 2.0 * x / target_w - 1.0;
    let right = 2.0 * (x + f64::from(width)) / target_w - 1.0;
    let top = 1.0 - 2.0 * y / target_h;
    let bottom = 1.0 - 2.0 * (y + f64::from(height)) / target_h;
    let (left, right) = (left as f32, right as f32);
    let (top, bottom) = (top as f32, bottom as f32);

    let tl = Vertex {
        position: [left, top],
        uv: [0.0, 0.0],
        alpha,
    };
    let tr = Vertex {
        position: [right, top],
        uv: [1.0, 0.0],
        alpha,
    };
    let bl = Vertex {
        position: [left, bottom],
        uv: [0.0, 1.0],
        alpha,
    };
    let br = Vertex {
        position: [right, bottom],
        uv: [1.0, 1.0],
        alpha,
    };
    vertices.extend_from_slice(&[tl, tr, bl, tr, br, bl]);
}

pub(crate) fn clear_color(clear: Clear) -> wgpu::Color {
    wgpu::Color {
        r: f64::from(clear.rgba[0]) / 255.0,
        g: f64::from(clear.rgba[1]) / 255.0,
        b: f64::from(clear.rgba[2]) / 255.0,
        a: f64::from(clear.rgba[3]) / 255.0,
    }
}

pub(crate) fn live_snapshots(frame: &CompositorFrame, materialized: &BTreeSet<CopyId>) -> BTreeSet<CopyId> {
    let mut live = BTreeSet::new();
    for layer in &frame.layers {
        if let TextureRef::Snapshot(id) = &layer.texture {
            live.insert(*id);
        }
    }

    let mut copy_sources: rustc_hash::FxHashMap<CopyId, Vec<CopyId>> = rustc_hash::FxHashMap::default();
    for pass in &frame.passes {
        for op in &pass.ops {
            let Op::Copy(copy) = op else { continue };
            live.insert(copy.id);
            if let Some(TextureRef::Snapshot(id)) = &copy.source_texture {
                live.insert(*id);
                copy_sources.entry(copy.id).or_default().push(*id);
            }
        }
    }

    for id in frame.screen_snapshots.keys() {
        live.insert(*id);
    }
    let mut pending: Vec<CopyId> = live.iter().copied().collect();
    while let Some(id) = pending.pop() {
        if !materialized.contains(&id) {
            if let Some(snapshot) = frame.screen_snapshots.get(&id) {
                for texture in &snapshot.snapshot_textures {
                    if live.insert(*texture) {
                        pending.push(*texture);
                    }
                }
            }
        }

        if let Some(sources) = copy_sources.get(&id) {
            for src in sources {
                if live.insert(*src) {
                    pending.push(*src);
                }
            }
        }
    }
    live
}
