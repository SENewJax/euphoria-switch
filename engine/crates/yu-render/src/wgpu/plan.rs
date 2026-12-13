use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;

use crate::core::{
    RenderPhases, RenderReport, Surface, TextComposer, Texture, TextureStore, SOLID_BLACK_PX, SOLID_EMPTY,
};
use yu_gfx::{
    Clear, CompositorFrame, CopyId, CopyOp, CopySource, ImageAction, ImageOp, ImageTargetBase, Layer, LayerId, Op,
    OpStatus, Pass, PassTarget, ScreenSnapshot, TextureRef,
};
use yu_log::Diag;

use crate::wgpu::device::{code, GpuContext};
use crate::wgpu::passes::{
    clear_color, group_surface_size, hash_rgba, live_snapshots, merge_text_stats, note_text_diag, push_quad, Accum,
    AuxPipeline, BlitCmd, FramePlan, PaintCmd, PlannedPass, PlannedTarget, Planner, SurfaceWrites,
};
use crate::wgpu::pipelines::PipelineCache;
use crate::wgpu::surfaces::{Content, Contents, LayerSurfaces, TexRef};
use crate::wgpu::textures::{DeferredSnapshot, TargetSet, TextureCache};

fn pass_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("YU_PASS_TRACE").is_some())
}

const SLOW_OP_WARN_US: u64 = 20_000;

const SLOW_OP_TRACE_US: u64 = 5_000;

#[derive(Default)]
struct PlanReads {
    snapshots: BTreeSet<CopyId>,
    layers: BTreeSet<LayerId>,
}

#[derive(Default)]
struct MergePatches {
    eligible: BTreeSet<LayerId>,
    private: BTreeMap<LayerId, u64>,
    patches: BTreeMap<(u32, u32), Rc<TexRef>>,
}

impl MergePatches {
    fn for_frame(frame: &CompositorFrame) -> Self {
        let mut counts = BTreeMap::<LayerId, usize>::new();
        let mut blocked = BTreeSet::new();
        for pass in &frame.passes {
            if !matches!(pass.target, PassTarget::Texture(_)) {
                continue;
            }
            for op in &pass.ops {
                if op.status() != OpStatus::Executable {
                    continue;
                }
                match op {
                    Op::Copy(copy) => {
                        let CopySource::Layer(source) = &copy.source else {
                            return Self::default();
                        };
                        blocked.insert(source.clone());
                        blocked.insert(copy.dest.clone());
                    }
                    Op::Image(image) => {
                        let target = image.target.as_ref().unwrap_or(&image.source);
                        if image.action == ImageAction::Merge && target != &image.source {
                            *counts.entry(target.clone()).or_default() += 1;
                        }

                        if &image.source != target {
                            blocked.insert(image.source.clone());
                        } else if !matches!(image.action, ImageAction::RectPaint3) {
                            blocked.insert(target.clone());
                        }
                        blocked.extend(image.source2.iter().chain(&image.source3).cloned());
                    }
                    _ => {}
                }
            }
        }
        Self {
            eligible: counts
                .into_iter()
                .filter_map(|(id, count)| (count >= 2 && !blocked.contains(&id)).then_some(id))
                .collect(),
            ..Self::default()
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SnapshotDedupKey {
    source_tex: u64,
    source_hash: u64,
    x0: i64,
    y0: i64,
    x1: i64,
    y1: i64,
    out_w: u32,
    out_h: u32,
    full: bool,
}

fn plan_reads(frame: &CompositorFrame, layers: &FxHashMap<&LayerId, &Layer>) -> PlanReads {
    let mut reads = PlanReads {
        snapshots: BTreeSet::new(),
        layers: BTreeSet::new(),
    };
    for pass in &frame.passes {
        for op in &pass.ops {
            if op.status() != OpStatus::Executable {
                continue;
            }
            match op {
                Op::Layer(layer) => {
                    reads.layers.insert(layer.id.clone());
                    if let Some(mask) = &layer.mask {
                        reads.layers.insert(mask.clone());
                    }
                }
                Op::Group(group) => {
                    reads.layers.insert(group.layer.id.clone());
                    if let Some(mask) = &group.layer.mask {
                        reads.layers.insert(mask.clone());
                    }
                }
                Op::Transition(transition) => {
                    reads.layers.insert(transition.layer.id.clone());
                    if let Some(mask) = &transition.layer.mask {
                        reads.layers.insert(mask.clone());
                    }
                    for texture in std::iter::once(&transition.from).chain(transition.to.iter()) {
                        if let TextureRef::Snapshot(id) = texture {
                            reads.snapshots.insert(*id);
                        }
                    }
                }
                Op::Mask(mask) => {
                    reads.layers.insert(mask.layer.id.clone());
                    reads.layers.insert(mask.mask.clone());
                }
                Op::Copy(copy) => {
                    if let CopySource::Layer(id) = &copy.source {
                        reads.layers.insert(id.clone());
                    }
                    if let Some(TextureRef::Snapshot(id)) = &copy.source_texture {
                        reads.snapshots.insert(*id);
                    }
                }
                Op::Image(image) => {
                    reads.layers.insert(image.source.clone());
                    if let Some(source2) = &image.source2 {
                        reads.layers.insert(source2.clone());
                    }
                    if let Some(source3) = &image.source3 {
                        reads.layers.insert(source3.clone());
                    }
                    if let Some(target) = &image.target {
                        reads.layers.insert(target.clone());
                    }
                    if let Some(TextureRef::Snapshot(id)) = &image.source_texture {
                        reads.snapshots.insert(*id);
                    }
                }
            }
        }
    }
    for id in frame.text_revisions.keys() {
        reads.layers.insert(id.clone());
    }

    for (id, layer) in layers {
        if reads.layers.contains(*id) {
            if let TextureRef::Snapshot(snapshot) = &layer.texture {
                reads.snapshots.insert(*snapshot);
            }
        }
    }
    reads
}

fn image_full_overwrite(image: &ImageOp) -> bool {
    if matches!(&image.action, ImageAction::Other("transition")) {
        return image.source2.is_some() && image.x.is_none() && image.y.is_none();
    }

    if matches!(&image.action, ImageAction::Other("transition2")) {
        return false;
    }
    if image.region_from_fixed || image.x.is_some() || image.y.is_some() || image.x2.is_some() || image.y2.is_some() {
        return false;
    }
    matches!(image.action, ImageAction::RectPaint | ImageAction::RectPaint3)
}

fn image_target(image: &ImageOp) -> &LayerId {
    image.target.as_ref().unwrap_or(&image.source)
}

fn dead_full_writes(frame: &CompositorFrame) -> BTreeSet<(LayerId, u64)> {
    let mut flat: Vec<Option<&ImageOp>> = Vec::new();
    for pass in &frame.passes {
        let PassTarget::Texture(_) = &pass.target else {
            continue;
        };
        for op in &pass.ops {
            if op.status() != OpStatus::Executable {
                continue;
            }
            match op {
                Op::Image(image) => flat.push(Some(image)),

                _ => flat.push(None),
            }
        }
    }
    let mut dead = BTreeSet::new();
    for pair in flat.windows(2) {
        let (Some(current), Some(next)) = (pair[0], pair[1]) else {
            continue;
        };
        if !image_full_overwrite(current) || !image_full_overwrite(next) {
            continue;
        }
        let target = image_target(current);
        if target != image_target(next) {
            continue;
        }

        if matches!(&next.action, ImageAction::Other("transition"))
            && (next.source == *target || next.source2.as_ref() == Some(target))
        {
            continue;
        }
        dead.insert((target.clone(), current.seq));
    }
    dead
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn plan(
    ctx: &GpuContext,
    frame: &CompositorFrame,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    pipelines: &mut PipelineCache,
    targets: &mut TargetSet,
    surfaces: &mut LayerSurfaces,
    text_uploads: &mut TextUploads,
    backbuffer: Option<&Surface>,
    backbuffer_gpu: &mut Option<(u64, u64)>,
    screen_surface: Option<&TexRef>,
    text: &mut TextComposer,
    text_gpu: &mut Option<crate::wgpu::text_gpu::TextGpuRenderer>,
    force_bilinear_scale: bool,
    tuning: crate::core::RenderTuning,
    scratch: FramePlan,
) -> Result<(FramePlan, RenderReport, RenderPhases), Diag> {
    let started = std::time::Instant::now();
    surfaces.begin_frame(frame.frame);
    let materialized = targets.materialized_ids();
    targets.prune_snapshots(&live_snapshots(frame, &materialized), pipelines);

    let plan_layers: &[Arc<Layer>] = frame.active_layers.as_deref().unwrap_or(frame.layers.as_slice());

    let live_ids: rustc_hash::FxHashSet<&LayerId> = frame.layers.iter().map(|layer| &layer.id).collect();
    {
        targets.prune_composites(&live_ids, pipelines);
        let mut live_offscreen: BTreeSet<LayerId> = frame
            .passes
            .iter()
            .filter_map(|pass| match &pass.target {
                PassTarget::Offscreen(id) => Some(id.clone()),
                _ => None,
            })
            .collect();
        for layer in &frame.layers {
            if let TextureRef::Offscreen(id) = &layer.texture {
                live_offscreen.insert(id.clone());
            }
        }
        targets.prune_offscreen(&live_offscreen, pipelines);
    }
    for id in text_uploads.retain(&live_ids) {
        gpu.remove(id, pipelines);
    }
    let timing = tuning.render_timing;
    let trace_geometry = tuning.render_trace_geometry;

    let mut acc = Accum::new(frame);
    let FramePlan {
        mut vertices,
        mut passes,
        mut sprites,
        aux_bind_groups: mut aux,
        mut views,
        textures: mut textures_map,
        mut transition_bind_groups,
        mut transition_buffers,
        mut text_jobs,
    } = scratch;
    let mut keepalive: BTreeMap<u64, Rc<TexRef>> = BTreeMap::new();
    let mut bases: BTreeMap<(LayerId, u64), Rc<TexRef>> = BTreeMap::new();
    let mut contents: Contents = Contents::new();
    let mut chain_index: BTreeMap<LayerId, usize> = BTreeMap::new();

    for layer in plan_layers {
        let token = base_token_of(frame, targets, &layer.id, Some(layer), None);
        if surfaces.sync_base(&layer.id, token) {
            contents.remove(&layer.id);
            continue;
        }
        if let Some(raw) = surfaces.raw_content(&layer.id) {
            contents.insert(layer.id.clone(), raw);
            contents.set_base(&layer.id, layer.texture.clone());
        } else if let Some(content) = surfaces.content(&layer.id) {
            contents.insert(layer.id.clone(), content.clone());
            contents.set_base(&layer.id, layer.texture.clone());
        }
    }

    let mut first_read: BTreeMap<LayerId, u64> = BTreeMap::new();
    {
        let mut chain_seqs: BTreeMap<LayerId, Vec<u64>> = BTreeMap::new();
        for pass in &frame.passes {
            let PassTarget::Texture(_) = &pass.target else {
                continue;
            };
            for op in &pass.ops {
                if op.status() != OpStatus::Executable {
                    continue;
                }
                match op {
                    Op::Image(image) => {
                        let dest = image.target.as_ref().unwrap_or(&image.source);
                        chain_seqs.entry(dest.clone()).or_default().push(image.seq);

                        if surfaces.last_applied_seq(dest).is_some_and(|last| image.seq <= last) {
                            continue;
                        }
                        if &image.source != dest {
                            first_read.entry(image.source.clone()).or_insert(image.seq);
                        }
                        if let Some(source2) = &image.source2 {
                            if source2 != dest {
                                first_read.entry(source2.clone()).or_insert(image.seq);
                            }
                        }
                    }
                    Op::Copy(copy) => {
                        if let CopySource::Layer(id) = &copy.source {
                            if id != &copy.dest {
                                first_read.entry(id.clone()).or_insert(copy.seq);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for (layer, seqs) in chain_seqs {
            let applied = surfaces.applied_len(&layer);
            if applied == 0 {
                continue;
            }

            if let Some(&prefix) = frame.image_prefixes.get(&layer) {
                if seqs.first().is_some_and(|&seq| seq > prefix) {
                    if let Some((len, content)) = surfaces.prepare_image_suffix(&layer, prefix) {
                        contents.insert(layer.clone(), content);
                        chain_index.insert(layer, len);
                        continue;
                    }
                }
            }
            let mut common = 0usize;
            while common < applied
                && common < seqs.len()
                && surfaces.applied_at(&layer, common).map(|entry| entry.0) == Some(seqs[common])
            {
                common += 1;
            }
            if common < applied {
                surfaces.truncate_applied(&layer, 0);
                surfaces.clear_content(&layer);
                contents.remove(&layer);
            }
        }
    }
    let force_materialize: BTreeSet<LayerId> = first_read
        .into_iter()
        .filter(|(id, seq)| surfaces.last_applied_seq(id).is_some_and(|last| last >= *seq))
        .map(|(id, _)| id)
        .collect();

    let layer_index: FxHashMap<&LayerId, &Layer> =
        plan_layers.iter().map(|layer| (&layer.id, layer.as_ref())).collect();

    let reads = if targets.defer_enabled() {
        plan_reads(frame, &layer_index)
    } else {
        PlanReads::default()
    };
    if targets.defer_enabled() {
        let pending = targets.deferred_ids();
        for id in pending {
            let needed = reads.snapshots.contains(&id)
                || targets
                    .deferred_snapshot(id)
                    .is_some_and(|snap| reads.layers.contains(&snap.dest));
            if !needed {
                continue;
            }
            let Some(snapshot) = targets.take_deferred(id) else {
                continue;
            };
            let mut writes = SurfaceWrites {
                passes: &mut passes,
                vertices: &mut vertices,
                aux: &mut aux,
                transition: &mut transition_bind_groups,
                transition_buffers: &mut transition_buffers,
                views: &mut views,
                textures: &mut textures_map,
                keepalive: &mut keepalive,
            };
            let tex =
                materialize_snapshot_copy(ctx, pipelines, surfaces, &mut writes, &snapshot).map_err(|detail| {
                    Diag::fatal(code::TARGET, yu_log::Boundary::Platform)
                        .with_detail(format!("deferred snapshot {} failed to materialize: {detail}", id.0))
                })?;
            let content = snapshot_content(id, tex.clone());

            let dest_uses_snapshot = layer_index
                .get(&snapshot.dest)
                .is_some_and(|layer| matches!(&layer.texture, TextureRef::Snapshot(sid) if *sid == id));
            targets.set_snapshot(id, tex);
            if dest_uses_snapshot {
                surfaces.set_content(&snapshot.dest, content.clone());
                contents.insert(snapshot.dest.clone(), content);
            }
        }
    }

    let dead_writes = dead_full_writes(frame);

    let mut snapshot_dedup: BTreeMap<SnapshotDedupKey, Rc<TexRef>> = BTreeMap::new();
    let copy_index = std::cell::OnceCell::new();
    let mut merge_patches = MergePatches::for_frame(frame);

    let mark_ops = started.elapsed();
    for pass in &frame.passes {
        let PassTarget::Texture(pass_target) = &pass.target else {
            continue;
        };
        acc.passes += 1;
        for op in &pass.ops {
            if pass_trace() {
                match op {
                    Op::Image(i) => eprintln!(
                        "[texop] f={} seq={} IMG {} -> {} {:?}",
                        frame.frame,
                        i.seq,
                        i.source.display(),
                        i.target
                            .as_ref()
                            .map(|t| t.display())
                            .unwrap_or_else(|| i.source.display()),
                        i.action,
                    ),
                    Op::Copy(c) => eprintln!(
                        "[texop] f={} seq={} COPY {:?} -> {}",
                        frame.frame,
                        c.seq,
                        c.source,
                        c.dest.display(),
                    ),
                    _ => {}
                }
            }
            match op {
                Op::Image(image) if op.status() == OpStatus::Executable => {
                    acc.ops_total += 1;
                    let mut writes = SurfaceWrites {
                        passes: &mut passes,
                        vertices: &mut vertices,
                        aux: &mut aux,
                        transition: &mut transition_bind_groups,
                        transition_buffers: &mut transition_buffers,
                        views: &mut views,
                        textures: &mut textures_map,
                        keepalive: &mut keepalive,
                    };
                    let result = apply_image(
                        ctx,
                        frame,
                        &layer_index,
                        textures,
                        gpu,
                        pipelines,
                        targets,
                        surfaces,
                        &mut contents,
                        &mut bases,
                        &mut writes,
                        &mut merge_patches,
                        &mut chain_index,
                        pass_target,
                        force_materialize.contains(pass_target),
                        image,
                        &dead_writes,
                        force_bilinear_scale,
                        tuning,
                    );
                    match result {
                        Ok(()) => acc.ops_drawn += 1,
                        Err(reason) => acc.skip(op, reason),
                    }
                }
                Op::Copy(copy) if op.status() == OpStatus::Executable => {
                    acc.ops_total += 1;
                    let mut writes = SurfaceWrites {
                        passes: &mut passes,
                        vertices: &mut vertices,
                        aux: &mut aux,
                        transition: &mut transition_bind_groups,
                        transition_buffers: &mut transition_buffers,
                        views: &mut views,
                        textures: &mut textures_map,
                        keepalive: &mut keepalive,
                    };
                    let result = apply_copy(
                        ctx,
                        frame,
                        &copy_index,
                        &layer_index,
                        textures,
                        gpu,
                        pipelines,
                        targets,
                        surfaces,
                        &mut contents,
                        &mut bases,
                        &mut writes,
                        backbuffer,
                        backbuffer_gpu,
                        screen_surface,
                        text,
                        &mut acc,
                        pass_target,
                        copy,
                        &reads,
                        &mut snapshot_dedup,
                        tuning,
                    );
                    match result {
                        Ok(()) => acc.ops_drawn += 1,
                        Err(reason) => acc.skip(op, reason),
                    }
                }
                _ => {
                    acc.ops_total += 1;
                    let reason = match op.status() {
                        OpStatus::Unimplemented(why) => why.to_string(),
                        OpStatus::Executable => "texture_pass.not_executed".to_string(),
                    };
                    acc.skip(op, reason);
                }
            }
        }
    }
    let t_ops = started.elapsed() - mark_ops;

    let mark_text = started.elapsed();
    text.begin_frame_stats();
    if let Some(gpu_text) = text_gpu.as_mut() {
        gpu_text.begin_frame();
    }
    let (text_cpu_base_us, text_cpu_info, text_gpu_stats) = apply_text(
        ctx,
        frame,
        &layer_index,
        textures,
        gpu,
        pipelines,
        surfaces,
        &mut contents,
        &mut bases,
        text_uploads,
        text,
        &mut acc,
        targets,
        text_gpu,
        &mut text_jobs,
        tuning,
    );
    let text_stats = text.take_frame_stats();

    let mark_text_done = started.elapsed();

    let reusable = crate::wgpu::passes::reusable_groups(frame, &passes);
    sprites.groups.retain(|id, _| reusable.contains(id));
    for pass in &frame.passes {
        let PassTarget::Offscreen(id) = &pass.target else {
            continue;
        };
        acc.passes += 1;
        let (width, height) = group_surface_size(frame, id);
        if width == 0 || height == 0 {
            sprites.groups.remove(id);
            for op in &pass.ops {
                acc.ops_total += 1;
                acc.skip(op, "group.size.zero");
            }
            continue;
        }
        let target = targets.ensure_offscreen(ctx, id, width, height, pipelines)?.id;
        let mut planned = PlannedPass {
            target: Some(PlannedTarget::Offscreen(id.clone())),
            clear: clear_color(pass.clear.unwrap_or(Clear::explicit([0, 0, 0, 0]))),
            first_vertex: vertices.len() as u32,
            ..PlannedPass::default()
        };
        {
            let mut planner = Planner {
                ctx,
                frame,
                layers: &layer_index,
                textures,
                gpu,
                pipelines,
                targets,
                vertices: &mut vertices,
                acc: &mut acc,
                contents: &contents,
                bases: &mut bases,
                views: &views,
                transition_bind_groups: &mut transition_bind_groups,
                transition_buffers: &mut transition_buffers,
                dst_width: width,
                dst_height: height,
                counted: true,
                trace_geometry,
            };
            if reusable.contains(id) {
                let cache = sprites.groups.entry(id.clone()).or_default();
                let retained = cache.plan(&mut planner, &pass.ops, &mut planned, target)?;
                if retained {
                    vertices.truncate(planned.first_vertex as usize);
                    acc.offscreen_passes += 1;
                    continue;
                }
            } else {
                for op in &pass.ops {
                    planner.plan_op(op, &mut planned)?;
                }
            }
        }
        passes.push(planned);
        acc.offscreen_passes += 1;
    }

    let mut screen_planned = false;
    for pass in &frame.passes {
        if !matches!(pass.target, PassTarget::Screen) {
            continue;
        }
        acc.passes += 1;
        let (width, height) = (frame.viewport.width, frame.viewport.height);
        let target = targets.ensure_screen(ctx, width, height, pipelines)?.id;
        if let Some(screen) = targets.screen() {
            views.insert(screen.id, screen.view.clone());
        }
        let mut planned = PlannedPass {
            target: Some(PlannedTarget::Screen),
            clear: clear_color(frame.clear),
            first_vertex: vertices.len() as u32,
            ..PlannedPass::default()
        };
        {
            let mut planner = Planner {
                ctx,
                frame,
                layers: &layer_index,
                textures,
                gpu,
                pipelines,
                targets,
                vertices: &mut vertices,
                acc: &mut acc,
                contents: &contents,
                bases: &mut bases,
                views: &views,
                transition_bind_groups: &mut transition_bind_groups,
                transition_buffers: &mut transition_buffers,
                dst_width: width,
                dst_height: height,
                counted: true,
                trace_geometry,
            };
            if pass.ops.len() <= 1 {
                sprites.screen = Default::default();
                for op in &pass.ops {
                    planner.plan_op(op, &mut planned)?;
                }
            } else {
                sprites.screen.plan(&mut planner, &pass.ops, &mut planned, target)?;
            }
        }
        passes.push(planned);
        screen_planned = true;
    }
    if !screen_planned {
        sprites.screen = Default::default();
        let (width, height) = (frame.viewport.width, frame.viewport.height);
        targets.ensure_screen(ctx, width, height, pipelines)?;
        passes.push(PlannedPass {
            target: Some(PlannedTarget::Screen),
            clear: clear_color(frame.clear),
            first_vertex: vertices.len() as u32,
            ..PlannedPass::default()
        });
    }

    let t_text = mark_text_done - mark_text;

    surfaces.retain_failed_image_prefixes(&acc.failed_targets);
    drop(merge_patches);
    surfaces.end_frame(&live_ids);

    let mut live_ids: BTreeSet<u64> = BTreeSet::new();
    for layer in &frame.layers {
        if let Some(content) = surfaces.content(&layer.id) {
            live_ids.insert(content.tex.id);
        }
    }
    for id in &live_ids {
        let _ = id;
    }
    for (_, tex) in std::mem::take(&mut keepalive) {
        if !live_ids.contains(&tex.id) {
            surfaces.release(tex);
        }
    }

    let missing_assets = textures.issues();
    let total = started.elapsed();
    let stats = surfaces.stats();
    let phases = RenderPhases {
        plan_us: total.as_micros() as u64,
        image_us: t_ops.as_micros() as u64,
        text_us: t_text.as_micros() as u64,
        snap_us: 0,
        copy_text_us: 0,
        rest_us: total.as_micros().saturating_sub(t_ops.as_micros() + t_text.as_micros()) as u64,
        text_bake_us: (text_stats.bake_ms * 1e3) as u64,
        text_hash_us: (text_stats.hash_ms * 1e3) as u64,
        text_paint_us: (text_stats.paint_ms * 1e3) as u64,
        text_base_us: (text_stats.base_ms * 1e3) as u64,
        text_cpu_base_us,
        text_cpu_readback_us: text_cpu_info.readback_us,
        text_cpu_readbacks: text_cpu_info.readbacks,
        text_cpu_asset_us: text_cpu_info.asset_us,
        text_cpu_asset_bytes: text_cpu_info.asset_bytes,
        text_cpu_cached: u64::from(text_stats.base_cache_hits),
        text_cpu_stores: u64::from(text_stats.base_cache_stores),
        text_gpu_layers: text_gpu_stats.layers,
        text_gpu_glyphs: text_gpu_stats.glyphs,
        text_gpu_draws: text_gpu_stats.draws,
        text_gpu_cached: text_gpu_stats.cached,
        text_gpu_fallback: text_gpu_stats.fallback,
        decode_us: textures.decode_stats().0,
        decode_bytes: textures.decode_stats().1,
        surface_passes: stats.surface_passes,
        blits: stats.blits,
        alias_hits: stats.alias_hits,
        reused_layers: stats.reused_layers,
        materialized: stats.materialized,
        cpu_fallbacks: stats.cpu_fallbacks,
        ..RenderPhases::default()
    };
    if timing {
        log::trace!(
            target: "yu-render",
            "[rt] frame={} plan={:.2}ms ops={:.2}ms text={:.2}ms layers={} passes={} ops={}/{} surfaces={} bytes={}MB",
            frame.frame,
            total.as_secs_f64() * 1e3,
            t_ops.as_secs_f64() * 1e3,
            t_text.as_secs_f64() * 1e3,
            frame.layers.len(),
            acc.passes,
            acc.ops_drawn,
            acc.ops_total,
            stats.live_surfaces,
            stats.live_bytes / (1024 * 1024),
        );
    }

    if pass_trace() {
        for (i, p) in passes.iter().enumerate() {
            let tgt = match &p.target {
                Some(PlannedTarget::Screen) => {
                    let id = targets.screen().map(|t| t.id).unwrap_or(0);
                    format!("SCREEN({id})")
                }
                Some(PlannedTarget::Offscreen(id)) => {
                    let tex = targets.offscreen(id).map(|t| t.id).unwrap_or(0);
                    format!("OFF:{}#{tex}", id.display())
                }
                Some(PlannedTarget::Surface(id)) => format!("SURF:{id}"),
                Some(PlannedTarget::Commands) => "CMDS".to_string(),
                None => "NONE".to_string(),
            };
            let draws: Vec<String> = p
                .draws
                .iter()
                .take(16)
                .map(|d| {
                    let sz = gpu
                        .get(d.texture_id)
                        .map(|t| format!("{}x{}", t.width, t.height))
                        .unwrap_or_else(|| "?".to_string());
                    format!("{:?}/tex={}({})/b={:?}", d.kind, d.texture_id, sz, d.blend)
                })
                .collect();
            eprintln!(
                "[pass] f={} i={} tgt={} clear=({:.2},{:.2},{:.2},{:.2}) draws={} [{}] blits={} clrT={} clrC={} load={}",
                frame.frame,
                i,
                tgt,
                p.clear.r,
                p.clear.g,
                p.clear.b,
                p.clear.a,
                p.draws.len(),
                draws.join(","),
                p.blits.len(),
                p.clear_targets.len(),
                p.clear_colors.len(),
                p.load,
            );
        }
    }
    Ok((
        FramePlan {
            passes,
            sprites,
            vertices,
            transition_bind_groups,
            transition_buffers,
            aux_bind_groups: aux,
            views,
            textures: textures_map,
            text_jobs,
        },
        acc.finish(missing_assets),
        phases,
    ))
}

#[allow(clippy::too_many_arguments)]
fn apply_image(
    ctx: &GpuContext,
    frame: &CompositorFrame,
    layers: &FxHashMap<&LayerId, &Layer>,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    pipelines: &mut PipelineCache,
    targets: &mut TargetSet,
    surfaces: &mut LayerSurfaces,
    contents: &mut Contents,
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
    writes: &mut SurfaceWrites<'_>,
    merge_patches: &mut MergePatches,
    chain_index: &mut BTreeMap<LayerId, usize>,
    pass_target: &LayerId,
    force_materialize: bool,
    image: &ImageOp,
    dead_writes: &BTreeSet<(LayerId, u64)>,
    force_bilinear_scale: bool,
    tuning: crate::core::RenderTuning,
) -> Result<(), String> {
    let target = image.target.as_ref().unwrap_or(&image.source);
    if target != pass_target {
        return Err("gfx.imageop.target.mismatch".to_string());
    }

    let target_fallback = if target == &image.source {
        image.source_texture.as_ref()
    } else if layers.contains_key(target) {
        None
    } else {
        image.target_base.as_ref().map(|base| &base.texture)
    };
    let token = base_token(frame, targets, layers, target, target_fallback);
    if surfaces.sync_base(target, token) {
        contents.remove(target);
        chain_index.insert(target.clone(), 0);
    }

    {
        let mut sync = |id: &LayerId, fallback: Option<&TextureRef>| {
            let token = base_token(frame, targets, layers, id, fallback);
            if surfaces.sync_base(id, token) {
                contents.remove(id);
                chain_index.insert(id.clone(), 0);
            }
        };
        sync(&image.source, image.source_texture.as_ref());
        if let Some(source2) = &image.source2 {
            sync(source2, None);
        }
        if let Some(source3) = &image.source3 {
            sync(source3, None);
        }
    }
    let resolve_started = std::time::Instant::now();
    let source = resolve_source(
        ctx,
        frame,
        layers,
        textures,
        gpu,
        targets,
        surfaces,
        contents,
        bases,
        &image.source,
        image.source_texture.as_ref(),
        image.seq,
        if image.action.is_scale() {
            "gfx.copy.source.missing"
        } else {
            "gfx.copy.source.gone"
        },
    )?;
    let source2 = match &image.source2 {
        Some(id) => Some(resolve_source(
            ctx,
            frame,
            layers,
            textures,
            gpu,
            targets,
            surfaces,
            contents,
            bases,
            id,
            None,
            image.seq,
            "gfx.copy.source.gone",
        )?),
        None => None,
    };
    let source3 = match &image.source3 {
        Some(id) => Some(resolve_source(
            ctx,
            frame,
            layers,
            textures,
            gpu,
            targets,
            surfaces,
            contents,
            bases,
            id,
            None,
            image.seq,
            "gfx.copy.source.gone",
        )?),
        None => None,
    };
    let resolve_us = resolve_started.elapsed().as_micros() as u64;

    let source_hash = if &image.source == target { token } else { source.hash };
    let source2_hash = match &image.source2 {
        Some(id) if id == target => token,
        _ => source2.as_ref().map_or(0, |content| content.hash),
    };
    let source3_hash = match &image.source3 {
        Some(id) if id == target => token,
        _ => source3.as_ref().map_or(0, |content| content.hash),
    };
    let signature = image_signature(image, source_hash, source2_hash, source3_hash);
    let index = *chain_index.entry(target.clone()).or_insert(0);

    if !force_materialize
        && surfaces
            .applied_at(target, index)
            .is_some_and(|(seq, sig)| seq == image.seq && sig == signature)
    {
        *chain_index.get_mut(target).expect("inserted above") += 1;
        surfaces.note_reused_layer();
        return Ok(());
    }

    if !force_materialize && dead_writes.contains(&(target.clone(), image.seq)) {
        if surfaces.applied_len(target) > index {
            surfaces.truncate_applied(target, index);
        }
        surfaces.push_applied(target, (image.seq, signature));
        *chain_index.get_mut(target).expect("inserted above") += 1;
        surfaces.stats_mut().dead_writes += 1;
        return Ok(());
    }
    if surfaces.applied_len(target) > index {
        surfaces.truncate_applied(target, 0);
        surfaces.clear_content(target);
        contents.remove(target);
        *chain_index.get_mut(target).expect("inserted above") = 0;
    }
    let source_dims = (source.width, source.height, source.tex.id);
    let cpu_before = surfaces.stats().cpu_fallbacks;
    let op_started = std::time::Instant::now();
    apply_image_pixels(
        ctx,
        frame,
        layers,
        textures,
        gpu,
        pipelines,
        targets,
        surfaces,
        contents,
        bases,
        writes,
        merge_patches,
        target,
        image,
        source,
        source2,
        source3,
        force_bilinear_scale,
        tuning,
    )?;
    let op_us = op_started.elapsed().as_micros() as u64;

    if op_us >= SLOW_OP_WARN_US || resolve_us >= SLOW_OP_WARN_US || (op_us >= SLOW_OP_TRACE_US && tuning.tick_split) {
        log::warn!(
            target: "yu-kernel",
            "[slowop] action={} target={} src={}x{} tex={} resolve={}us cpu_fb={} total={}us",
            image.action.name(),
            target.display(),
            source_dims.0,
            source_dims.1,
            source_dims.2,
            resolve_us,
            surfaces.stats().cpu_fallbacks.saturating_sub(cpu_before),
            op_us
        );
    }
    surfaces.push_applied(target, (image.seq, signature));
    *chain_index.get_mut(target).expect("inserted above") += 1;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn resolve_target_base(
    ctx: &GpuContext,
    frame: &CompositorFrame,
    layers: &FxHashMap<&LayerId, &Layer>,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    targets: &TargetSet,
    id: &LayerId,
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
    fallback: Option<&TextureRef>,
    recorded: Option<&ImageTargetBase>,
    solid_size: Option<(u32, u32)>,
) -> Result<Content, String> {
    let layer = layers.get(id).copied().or_else(|| {
        frame
            .screen_snapshots
            .values()
            .rev()
            .find_map(|snapshot| snapshot.layers.iter().find(|layer| &layer.id == id))
            .map(AsRef::as_ref)
    });
    if let Some(layer) = layer {
        if layer.is_group() {
            return Err("gfx.imageop.target.group".to_string());
        }
    }

    let recorded_texture = if layer.is_none() {
        recorded.map(|base| &base.texture)
    } else {
        None
    };
    let live = layer
        .map(|layer| &layer.texture)
        .filter(|texture| !matches!(texture, TextureRef::None));
    let texture = if let Some(recorded_texture) = recorded_texture {
        recorded_texture
    } else {
        match (live, fallback) {
            (Some(live), Some(fallback)) if *live != *fallback => fallback,
            (Some(live), _) => live,
            (None, Some(fallback)) => fallback,
            (None, None) => {
                return Err(if layer.is_some() {
                    "gfx.imageop.texture.none"
                } else {
                    "gfx.imageop.target.unsupported"
                }
                .to_string())
            }
        }
    };
    let fill = if layer.is_some() {
        layer.and_then(|layer| layer.fill)
    } else {
        recorded.and_then(|base| base.fill)
    };
    let explicit_size = solid_size.or_else(|| {
        if layer.is_some() {
            layer
                .and_then(|layer| layer.image_size())
                .map(|size| (size.width, size.height))
        } else {
            recorded
                .and_then(|base| base.size)
                .map(|size| (size.width, size.height))
        }
    });
    match texture {
        TextureRef::Snapshot(copy_id) if targets.snapshot(*copy_id).is_none() => {
            if let Some(content) = targets.snapshot_content(*copy_id) {
                return Ok(content.clone());
            }
            Err("gfx.imageop.copy_source.unsupported".to_string())
        }
        texture => {
            let tex = resolve_ref(ctx, textures, gpu, targets, id, texture, fill, SOLID_EMPTY, bases)?;

            let (width, height) = match texture {
                TextureRef::SolidBlack1x1 => explicit_size.unwrap_or((tex.width, tex.height)),
                _ => (tex.width, tex.height),
            };
            let mut hash = 0xcbf2_9ce4_8422_2325u64;
            fnv_bytes(&mut hash, id.as_bytes());
            fnv_mix(&mut hash, tex.id);
            fnv_mix(&mut hash, u64::from(width) << 32 | u64::from(height));
            Ok(Content {
                tex,
                uv: [0.0, 0.0, 1.0, 1.0],
                width,
                height,
                bilinear: false,
                display: None,
                hash,
            })
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_source(
    ctx: &GpuContext,
    frame: &CompositorFrame,
    layers: &FxHashMap<&LayerId, &Layer>,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    targets: &TargetSet,
    surfaces: &LayerSurfaces,
    contents: &Contents,
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
    id: &LayerId,
    fallback: Option<&TextureRef>,
    consumer_seq: u64,
    missing: &'static str,
) -> Result<Content, String> {
    let layer = layers.get(id).copied();

    let replaced = match (layer, fallback) {
        (Some(layer), Some(fallback)) => layer.texture != *fallback,
        _ => false,
    };

    let replayed_snapshot = matches!(fallback, Some(TextureRef::Snapshot(_)));
    if (!replaced || replayed_snapshot) && contents.base_matches(id, fallback) {
        if let Some(content) = contents.get(id) {
            return Ok(content.clone());
        }

        let base = base_token(frame, targets, layers, id, fallback);
        if let Some(content) = surfaces.applied_content_before(id, base, consumer_seq) {
            return Ok(content.clone());
        }
    }
    let texture = match (layer, fallback) {
        (Some(layer), Some(fallback)) if !layer.is_group() && layer.texture != *fallback => fallback,
        (Some(layer), _) if !layer.is_group() => &layer.texture,
        (Some(_), _) => return Err("gfx.copy.source.group_unsupported".to_string()),
        (None, Some(fallback)) => fallback,
        (None, None) => return Err(missing.to_string()),
    };
    if let TextureRef::Snapshot(copy_id) = texture {
        if let Some(content) = targets.snapshot_content(*copy_id) {
            return Ok(content.clone());
        }
    }
    let tex = resolve_ref(
        ctx,
        textures,
        gpu,
        targets,
        id,
        texture,
        layer.and_then(|layer| layer.fill),
        SOLID_EMPTY,
        bases,
    )?;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    fnv_bytes(&mut hash, id.as_bytes());
    fnv_mix(&mut hash, tex.id);

    let (width, height) = match texture {
        TextureRef::SolidBlack1x1 => layer
            .and_then(|layer| layer.image_size())
            .map(|size| (size.width, size.height))
            .unwrap_or((tex.width, tex.height)),
        _ => (tex.width, tex.height),
    };
    Ok(Content {
        tex,
        uv: [0.0, 0.0, 1.0, 1.0],
        width,
        height,
        bilinear: false,
        display: None,
        hash,
    })
}

pub(crate) fn resolve_ref(
    ctx: &GpuContext,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    targets: &TargetSet,
    id: &LayerId,
    texture: &TextureRef,
    fill: Option<[u8; 4]>,

    blank: [u8; 4],
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
) -> Result<Rc<TexRef>, String> {
    let key = (
        id.clone(),
        texref_token(texture) ^ fill_token(fill) ^ fill_token(Some(blank)).rotate_left(17),
    );
    if let Some(hit) = bases.get(&key) {
        return Ok(hit.clone());
    }
    let tex: Rc<TexRef> = match texture {
        TextureRef::Movie { asset, frame } => {
            let gpu_id = gpu
                .ensure_movie(ctx, textures, asset, *frame)
                .map_err(|diag| diag.code.to_string())?;
            let uploaded = gpu.get(gpu_id).ok_or_else(|| "gpu.asset_missing".to_string())?;
            Rc::new(TexRef {
                id: uploaded.id,
                width: uploaded.width,
                height: uploaded.height,
                texture: uploaded.texture.clone(),
                view: uploaded.view.clone(),
            })
        }
        TextureRef::Asset(key) => {
            let gpu_id = gpu
                .ensure_asset(ctx, textures, key)
                .map_err(|diag| diag.code.to_string())?;
            let uploaded = gpu.get(gpu_id).ok_or_else(|| "gpu.asset_missing".to_string())?;
            Rc::new(TexRef {
                id: uploaded.id,
                width: uploaded.width,
                height: uploaded.height,
                texture: uploaded.texture.clone(),
                view: uploaded.view.clone(),
            })
        }
        TextureRef::SolidBlack1x1 => {
            let gpu_id = gpu
                .ensure_solid_color(ctx, fill.unwrap_or(blank))
                .map_err(|diag| diag.code.to_string())?;
            let uploaded = gpu.get(gpu_id).ok_or_else(|| "gpu.solid_missing".to_string())?;
            Rc::new(TexRef {
                id: uploaded.id,
                width: uploaded.width,
                height: uploaded.height,
                texture: uploaded.texture.clone(),
                view: uploaded.view.clone(),
            })
        }
        TextureRef::Snapshot(copy_id) => targets
            .snapshot(*copy_id)
            .cloned()
            .ok_or_else(|| "gfx.copy.source.snapshot_missing".to_string())?,
        TextureRef::Offscreen(group) => targets
            .offscreen(group)
            .map(TexRef::from_target)
            .map(Rc::new)
            .ok_or_else(|| "gfx.copy.source.offscreen_missing".to_string())?,
        TextureRef::None => return Err("gfx.copy.source.texture_none".to_string()),
    };
    bases.insert(key, tex.clone());
    Ok(tex)
}

fn fill_token(fill: Option<[u8; 4]>) -> u64 {
    let Some(px) = fill else { return 0 };
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in px {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

fn texref_token(texture: &TextureRef) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    match texture {
        TextureRef::Movie { asset, frame } => {
            fnv_mix(&mut hash, 6);
            fnv_bytes(&mut hash, asset);
            fnv_mix(&mut hash, u64::from(*frame));
        }
        TextureRef::Asset(key) => {
            fnv_mix(&mut hash, 1);
            fnv_bytes(&mut hash, key);
        }
        TextureRef::SolidBlack1x1 => fnv_mix(&mut hash, 2),
        TextureRef::Snapshot(id) => {
            fnv_mix(&mut hash, 3);
            fnv_mix(&mut hash, id.0);
        }
        TextureRef::Offscreen(id) => {
            fnv_mix(&mut hash, 4);
            fnv_bytes(&mut hash, id.as_bytes());
        }
        TextureRef::None => fnv_mix(&mut hash, 5),
    }
    hash
}

fn materialize(
    ctx: &GpuContext,
    pipelines: &mut PipelineCache,
    surfaces: &mut LayerSurfaces,
    writes: &mut SurfaceWrites<'_>,
    content: &Content,
    what: &'static str,
) -> Result<Content, String> {
    if content.is_identity() {
        return Ok(content.clone());
    }
    let (x0, y0, x1, y1) = content_region(content);
    let target = surfaces.acquire(ctx, content.width, content.height, what)?;
    pipelines
        .ensure_resample_pipeline(ctx)
        .map_err(|d| d.code.to_string())?;
    let bind = pipelines
        .create_resample_bind_group(
            ctx,
            &content.tex.view,
            (x0, y0, x1, y1),
            (content.width, content.height),
            content.bilinear,
        )
        .map_err(|diag| diag.code.to_string())?;
    writes.fullscreen(&target, bind, AuxPipeline::Resample);
    surfaces.stats_mut().materialized += 1;
    let hash = surfaces.bump_hash();
    Ok(Content {
        tex: target,
        uv: [0.0, 0.0, 1.0, 1.0],
        width: content.width,
        height: content.height,
        bilinear: false,
        display: content.display,
        hash,
    })
}

// Advance the MSVC LCG once per pass to its starting block. Per-pixel work in
// the fragment shader now depends only on the local block index.
fn diffusion_seed(mut blocks: u32) -> u32 {
    let (mut mul, mut add) = (0x343fd_u32, 0x269ec3_u32);
    let mut seed = 1_u32;
    while blocks != 0 {
        if blocks & 1 != 0 {
            seed = seed.wrapping_mul(mul).wrapping_add(add);
        }
        add = add.wrapping_mul(mul.wrapping_add(1));
        mul = mul.wrapping_mul(mul);
        blocks >>= 1;
    }
    seed
}

#[allow(clippy::too_many_arguments)]
fn apply_image_pixels(
    ctx: &GpuContext,
    frame: &CompositorFrame,
    layers: &FxHashMap<&LayerId, &Layer>,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    pipelines: &mut PipelineCache,
    targets: &mut TargetSet,
    surfaces: &mut LayerSurfaces,
    contents: &mut Contents,
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
    writes: &mut SurfaceWrites<'_>,
    merge_patches: &mut MergePatches,
    target: &LayerId,
    image: &ImageOp,
    source: Content,
    source2: Option<Content>,
    source3: Option<Content>,
    force_bilinear_scale: bool,
    tuning: crate::core::RenderTuning,
) -> Result<(), String> {
    let target_fallback = if target == &image.source {
        image.source_texture.as_ref()
    } else {
        None
    };

    let live_texture = layers.get(target).map(|layer| &layer.texture);

    let replayed_snapshot = target_fallback.filter(|t| matches!(t, TextureRef::Snapshot(_)));
    if let Some(base) = replayed_snapshot.or(live_texture) {
        if !contents.base_matches(target, Some(base)) {
            contents.remove(target);
        }
        contents.set_base(target, base.clone());
    } else {
        let command_base = image.target_base.as_ref().map(|base| base.texture.clone()).or_else(|| {
            if target == &image.source {
                image.source_texture.clone()
            } else {
                None
            }
        });
        if let Some(base) = command_base {
            if !contents.base_matches(target, Some(&base)) {
                contents.remove(target);
            }
            contents.set_base(target, base);
        }
    }
    let uses_region = image.action.is_scale()
        || image.action.is_resize()
        || matches!(
            image.action,
            ImageAction::RectPaint | ImageAction::RectPaint2 | ImageAction::RectPaint3
        );
    let region = if uses_region {
        match (image.x, image.y, image.x2, image.y2) {
            (Some(x), Some(y), Some(x2), Some(y2)) => Some((x, y, x2, y2)),
            (None, None, None, None) => None,
            _ => return Err("gfx.imageop.region.partial".to_string()),
        }
    } else {
        None
    };
    let int_region =
        region.map(|(x, y, x2, y2)| (x.round() as i64, y.round() as i64, x2.round() as i64, y2.round() as i64));

    if image.action.is_scale() {
        let (Some(dw), Some(dh)) = (image.sx, image.sy) else {
            return Err("gfx.imageop.size.missing".to_string());
        };
        if dw <= 0.0 || dh <= 0.0 || dw < 1.0 || dh < 1.0 {
            return Ok(());
        }
        let uv = match region {
            Some((x0, y0, x1, y1)) => {
                let sw = source.width.max(1) as f64;
                let sh = source.height.max(1) as f64;
                let outer = [
                    (x0 / sw) as f32,
                    (y0 / sh) as f32,
                    ((x1 + 1.0) / sw) as f32,
                    ((y1 + 1.0) / sh) as f32,
                ];
                LayerSurfaces::compose_uv(source.uv, outer)
            }
            None => source.uv,
        };
        let hash = surfaces.bump_hash();
        let content = Content {
            tex: source.tex,
            uv,
            width: dw.round() as u32,
            height: dh.round() as u32,
            bilinear: image.action.is_bilinear_scale() || force_bilinear_scale,
            display: Some((dw, dh)),
            hash,
        };

        contents.remove(target);
        surfaces.set_sampled(target, content.clone());
        contents.insert(target.clone(), content);
        surfaces.stats_mut().surface_passes += 0;
        return Ok(());
    }

    if matches!(image.action, ImageAction::Horizontal | ImageAction::Vertical) {
        let mut uv = source.uv;
        match image.action {
            ImageAction::Horizontal => uv.swap(0, 2),
            _ => uv.swap(1, 3),
        }
        let hash = surfaces.bump_hash();
        let content = Content {
            tex: source.tex,
            uv,
            width: source.width,
            height: source.height,
            bilinear: false,
            display: source.display,
            hash,
        };
        contents.remove(target);
        surfaces.set_sampled(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }

    let is_t2 = matches!(&image.action, ImageAction::Other("transition2"));
    let anchored = is_t2
        || (matches!(&image.action, ImageAction::Other("transition")) && (image.x.is_some() || image.y.is_some()));
    if anchored {
        let Some(to) = source2.as_ref() else {
            return Err("gfx.imageop.source.missing".to_string());
        };

        let base_content = match contents.get(target).cloned() {
            Some(content) => content,
            None => resolve_target_base(
                ctx,
                frame,
                layers,
                textures,
                gpu,
                targets,
                target,
                bases,
                target_fallback,
                image.target_base.as_ref(),
                None,
            )?,
        };
        let base = materialize(ctx, pipelines, surfaces, writes, &base_content, "transition base")?;
        if base.width == 0 || base.height == 0 {
            return Ok(());
        }
        let from = materialize(ctx, pipelines, surfaces, writes, &source, "transition from")?;
        let to_m = materialize(ctx, pipelines, surfaces, writes, to, "transition to")?;
        let mask = if is_t2 {
            let Some(mask) = source3.as_ref() else {
                return Err("gfx.imageop.source.missing".to_string());
            };
            materialize(ctx, pipelines, surfaces, writes, mask, "transition mask")?
        } else {
            to_m.clone()
        };
        let dx = image.x.map_or(0, |v| v.round() as i32);
        let dy = image.y.map_or(0, |v| v.round() as i32);
        let set = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0).clamp(0, 256) as i32;
        let set2 = image.set2.as_ref().and_then(|v| v.as_int()).unwrap_or(0).clamp(0, 256) as i32;
        let out = surfaces.acquire(ctx, base.width, base.height, "transition anchored surface")?;
        pipelines
            .ensure_anchor_transition_pipeline(ctx)
            .map_err(|d| d.code.to_string())?;
        let bind = pipelines
            .create_anchor_transition_bind_group(
                ctx,
                &base.tex.view,
                &from.tex.view,
                &to_m.tex.view,
                &mask.tex.view,
                u32::from(is_t2),
                dx,
                dy,
                set,
                set2,
            )
            .map_err(|diag| diag.code.to_string())?;
        writes.fullscreen(&out, bind, AuxPipeline::Transition);
        surfaces.stats_mut().surface_passes += 1;
        let content = finish_content(surfaces, out, base.width, base.height, base_content.display, None);
        surfaces.set_content(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }

    if matches!(&image.action, ImageAction::Other("transition")) {
        let Some(to) = source2 else {
            return Err("gfx.imageop.source.missing".to_string());
        };
        let blend = image.set.as_ref().and_then(|value| value.as_int()).unwrap_or(0);

        let f = (blend.clamp(0, 255) as u32) + 1;
        if to.width == 0 || to.height == 0 {
            return Ok(());
        }

        if to.is_identity() && (f >= 256 || source.tex.id == to.tex.id) {
            let content = finish_content(surfaces, to.tex.clone(), to.width, to.height, None, None);
            surfaces.set_content(target, content.clone());
            contents.insert(target.clone(), content);
            surfaces.stats_mut().transitions_elided += 1;
            return Ok(());
        }
        let out = surfaces.acquire(ctx, to.width, to.height, "transition surface")?;

        if tuning.trans_debug {
            log::warn!(
                target: "yu-render",
                "[trans] id={} from={}x{} h={} to={}x{} h={} set={} k={}",
                target.display(),
                source.width,
                source.height,
                source.hash,
                to.width,
                to.height,
                to.hash,
                blend,
                f
            );
        }
        pipelines.ensure_lerp_pipeline(ctx).map_err(|d| d.code.to_string())?;
        let bind = pipelines
            .create_lerp_bind_group(ctx, &source.tex.view, &to.tex.view, f)
            .map_err(|diag| diag.code.to_string())?;
        writes.fullscreen(&out, bind, AuxPipeline::Lerp);
        surfaces.stats_mut().surface_passes += 1;
        let content = finish_content(surfaces, out, to.width, to.height, None, None);
        surfaces.set_content(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }

    if image.action.is_layer_composite() {
        let dx = image.x.map_or(0, |v| v.round() as i32);
        let dy = image.y.map_or(0, |v| v.round() as i32);

        let lower_content = match contents.get(target).cloned() {
            Some(content) => content,
            None => resolve_target_base(
                ctx,
                frame,
                layers,
                textures,
                gpu,
                targets,
                target,
                bases,
                target_fallback,
                image.target_base.as_ref(),
                None,
            )?,
        };
        let upper_content = materialize(ctx, pipelines, surfaces, writes, &source, "merge upper")?;
        let lower = materialize(ctx, pipelines, surfaces, writes, &lower_content, "merge lower")?;
        let (width, height) = (lower.width, lower.height);
        if width == 0 || height == 0 {
            return Ok(());
        }

        if image.action == ImageAction::Other("mask_alpha")
            && (lower.tex.width != upper_content.tex.width || lower.tex.height != upper_content.tex.height)
        {
            return Err("gfx.mask.size.mismatch".to_string());
        }

        let src_la = u32::try_from(image.source_alpha.clamp(0, 256)).unwrap_or(256);
        if image.action == ImageAction::Merge && merge_patches.eligible.contains(target) {
            if let Some((origin, extent)) =
                merge_patch_rect((width, height), (upper_content.width, upper_content.height), (dx, dy))
            {
                let reuse = merge_patches.private.get(target) == Some(&lower.tex.id);
                let out = if reuse {
                    lower.tex.clone()
                } else {
                    surfaces.acquire(ctx, width, height, "merge private surface")?
                };
                let patch = match merge_patches.patches.get(&extent) {
                    Some(hit) => hit.clone(),
                    None => {
                        let tex = surfaces.acquire(ctx, extent.0, extent.1, "merge patch")?;
                        merge_patches.patches.insert(extent, tex.clone());
                        tex
                    }
                };
                pipelines
                    .ensure_layer_merge_pipeline(ctx)
                    .map_err(|d| d.code.to_string())?;
                let bind = pipelines
                    .create_layer_merge_bind_group(ctx, &out.view, &upper_content.tex.view, src_la, 256, origin, dx, dy)
                    .map_err(|d| d.code.to_string())?;
                if !reuse {
                    push_blit(
                        writes,
                        "merge private base",
                        &lower.tex,
                        &out,
                        (0, 0),
                        (0, 0),
                        width,
                        height,
                    )?;
                    surfaces.stats_mut().blits += 1;
                }
                writes.fullscreen(&patch, bind, AuxPipeline::LayerMerge);
                push_blit(writes, "merge patch", &patch, &out, (0, 0), origin, extent.0, extent.1)?;
                let stats = surfaces.stats_mut();
                stats.surface_passes += 1;
                stats.blits += 1;
                stats.merge_patch_draws += 1;
                stats.merge_pixels += u64::from(extent.0) * u64::from(extent.1);
                merge_patches.private.insert(target.clone(), out.id);
                let content = finish_content(surfaces, out, width, height, lower.display, None);
                surfaces.set_content(target, content.clone());
                contents.insert(target.clone(), content);
                return Ok(());
            }
        }
        let out = surfaces.acquire(ctx, width, height, "merge surface")?;

        let dst_la = u32::try_from(image.target_alpha.clamp(0, 256)).unwrap_or(256);

        let (bind, pipeline) = if image.action == ImageAction::Merge {
            pipelines
                .ensure_layer_merge_pipeline(ctx)
                .map_err(|d| d.code.to_string())?;
            (
                pipelines
                    .create_layer_merge_bind_group(
                        ctx,
                        &lower.tex.view,
                        &upper_content.tex.view,
                        src_la,
                        256,
                        (0, 0),
                        dx,
                        dy,
                    )
                    .map_err(|diag| diag.code.to_string())?,
                AuxPipeline::LayerMerge,
            )
        } else {
            let mode = match image.action {
                ImageAction::Merge2 => 0,
                ImageAction::Other("xor") => 1,

                ImageAction::Other("mask_alpha") => 3,
                _ => 2,
            };
            pipelines
                .ensure_composite_pipeline(ctx)
                .map_err(|d| d.code.to_string())?;
            let bg = pipelines
                .create_composite_bind_group(
                    ctx,
                    &lower.tex.view,
                    &upper_content.tex.view,
                    mode,
                    src_la,
                    dst_la,
                    dx,
                    dy,
                )
                .map_err(|diag| diag.code.to_string())?;
            (bg, AuxPipeline::Composite)
        };
        writes.fullscreen(&out, bind, pipeline);
        let stats = surfaces.stats_mut();
        stats.surface_passes += 1;
        if image.action == ImageAction::Merge {
            stats.merge_pixels += u64::from(width) * u64::from(height);
        }
        let content = finish_content(surfaces, out, width, height, lower.display, None);
        surfaces.set_content(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }

    if matches!(
        image.action,
        ImageAction::RectPaint | ImageAction::RectPaint2 | ImageAction::RectPaint3
    ) {
        let Some(set) = image.set.as_ref().and_then(|value| value.as_int()) else {
            return Err("gfx.imageop.set.missing".to_string());
        };
        let current = match contents.get(target).cloned() {
            Some(content) => content,
            None => resolve_target_base(
                ctx,
                frame,
                layers,
                textures,
                gpu,
                targets,
                target,
                bases,
                target_fallback,
                image.target_base.as_ref(),
                None,
            )?,
        };
        let alpha_only = matches!(image.action, ImageAction::RectPaint2);
        let replaces = int_region.is_none() && !alpha_only;
        let display = current.display;

        let base = if replaces {
            None
        } else {
            Some(materialize(ctx, pipelines, surfaces, writes, &current, "paint base")?)
        };
        let (width, height) = base
            .as_ref()
            .map(|base| (base.width, base.height))
            .unwrap_or((current.width, current.height));
        let out = surfaces.acquire(ctx, width, height, "paint surface")?;
        writes.remember(&out);
        if !replaces {
            let base = base.as_ref().expect("a partial-layer replace must have a base surface");
            let mut pass = PlannedPass {
                target: Some(PlannedTarget::Commands),
                ..PlannedPass::default()
            };
            pass.clear_targets.push(out.id);
            writes.passes.push(pass);
            push_blit(writes, "paint", &base.tex, &out, (0, 0), (0, 0), width, height)?;
        }
        let (x0, y0, x1, y1) = match int_region {
            Some(region) => region,
            None => (0, 0, i64::from(width) - 1, i64::from(height) - 1),
        };
        let x0 = x0.max(0) as u32;
        let y0 = y0.max(0) as u32;
        let x1 = x1.min(i64::from(width) - 1);
        let y1 = y1.min(i64::from(height) - 1);
        if x1 >= i64::from(x0) && y1 >= i64::from(y0) {
            let (x1, y1) = (x1 as u32, y1 as u32);
            let set = set as u32;
            let color: [f32; 4] = match image.action {
                ImageAction::RectPaint => [
                    ((set >> 16) & 0xFF) as f32 / 255.0,
                    ((set >> 8) & 0xFF) as f32 / 255.0,
                    (set & 0xFF) as f32 / 255.0,
                    1.0,
                ],
                ImageAction::RectPaint2 => [0.0, 0.0, 0.0, (set & 0xFF) as f32 / 255.0],
                _ => [
                    ((set >> 16) & 0xFF) as f32 / 255.0,
                    ((set >> 8) & 0xFF) as f32 / 255.0,
                    (set & 0xFF) as f32 / 255.0,
                    ((set >> 24) & 0xFF) as f32 / 255.0,
                ],
            };
            if replaces {
                let mut pass = PlannedPass {
                    target: Some(PlannedTarget::Commands),
                    ..PlannedPass::default()
                };
                pass.clear_colors.push((out.id, color));
                writes.passes.push(pass);
                surfaces.stats_mut().surface_passes += 1;
            } else {
                pipelines
                    .ensure_paint_pipeline(ctx, alpha_only)
                    .map_err(|d| d.code.to_string())?;
                pipelines
                    .ensure_paint_bind_group(ctx, alpha_only, color)
                    .map_err(|diag| diag.code.to_string())?;
                let first_vertex = writes.vertices.len() as u32;
                push_quad(
                    writes.vertices,
                    width,
                    height,
                    f64::from(x0),
                    f64::from(y0),
                    x1 - x0 + 1,
                    y1 - y0 + 1,
                    1.0,
                );
                let mut pass = PlannedPass {
                    target: Some(PlannedTarget::Commands),
                    first_vertex,
                    ..PlannedPass::default()
                };
                pass.paints.push(PaintCmd {
                    target_id: out.id,
                    alpha_only,
                    color: color.map(f32::to_bits),
                    first_vertex,
                });
                writes.passes.push(pass);
                surfaces.stats_mut().surface_passes += 1;
            }
        } else {
            surfaces.stats_mut().surface_passes += 0;
        }
        let content = finish_content(surfaces, out, width, height, display, None);
        surfaces.set_content(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }

    let filter_from_source =
        image.target.as_ref().is_some_and(|t| t != &image.source) && image.action.is_in_place_filter();
    let current = if filter_from_source {
        match contents.get(&image.source).cloned() {
            Some(content) => content,
            None => resolve_target_base(
                ctx,
                frame,
                layers,
                textures,
                gpu,
                targets,
                &image.source,
                bases,
                image.source_texture.as_ref(),
                None,
                image.resize_base,
            )?,
        }
    } else {
        match contents.get(target).cloned() {
            Some(content) => content,
            None => resolve_target_base(
                ctx,
                frame,
                layers,
                textures,
                gpu,
                targets,
                target,
                bases,
                target_fallback,
                image.target_base.as_ref(),
                image.resize_base,
            )?,
        }
    };

    if image.action.name() == "diffusion" && image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0) / 2 <= 0 {
        return Ok(());
    }
    let base = materialize(ctx, pipelines, surfaces, writes, &current, "image base")?;
    let mode = match &image.action {
        ImageAction::Reverse => Some(0i32),
        ImageAction::Vertical => Some(2),
        ImageAction::Other("meido") => Some(3),
        ImageAction::Other("saido") => Some(4),
        ImageAction::Other("akarusa") => Some(5),
        ImageAction::Other("mono") => Some(6),
        ImageAction::Other("sepia") => Some(7),
        ImageAction::Other("mosaic") => Some(8),
        ImageAction::Rotation | ImageAction::Other("rotation2") => Some(9),

        ImageAction::Other("raster") => Some(16),
        ImageAction::Other("raster2") => Some(17),
        ImageAction::Other("raster3") => Some(18),
        ImageAction::Other("whirlpool") => Some(19),
        _ => None,
    };

    if image.action.name() == "diffusion" {
        let (width, height) = (base.width, base.height);
        let passes = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0) / 2;
        if passes <= 0 || width < 2 || height < 2 {
            return Ok(());
        }
        let (x1, y1) = (i64::from(width) - 1, i64::from(height) - 1);
        let rows = (y1 + 1) / 2;
        pipelines
            .ensure_transform_pipeline(ctx)
            .map_err(|d| format!("{}: {}", d.code, d.detail))?;
        // Each pass overwrites the entire image and the next pass is its sole
        // reader. Keep both destinations distinct from the original texture.
        let pair = [
            surfaces.acquire(ctx, width, height, "diffusion forward")?,
            surfaces.acquire(ctx, width, height, "diffusion reverse")?,
        ];
        let mut current = &base.tex;
        for it in 0..passes {
            let nx = (x1 - it + 1) / 2;
            if nx <= 0 {
                break;
            }
            for (dir, out) in pair.iter().enumerate() {
                let seed = diffusion_seed(surfaces.diffusion_blocks());
                let bind = pipelines
                    .create_transform_bind_group_n(
                        ctx,
                        &current.view,
                        [20, 0, 0, 0],
                        [0.0; 4],
                        [dir as u32, it as u32, seed, nx as u32],
                    )
                    .map_err(|diag| format!("{}: {}", diag.code, diag.detail))?;
                writes.fullscreen(out, bind, AuxPipeline::Transform);
                surfaces.stats_mut().surface_passes += 1;
                surfaces.advance_diffusion_blocks((rows * nx) as u32);
                current = out;
            }
        }
        let content = finish_content(surfaces, Rc::clone(current), width, height, base.display, None);
        surfaces.set_content(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }

    let blur = matches!(
        &image.action,
        ImageAction::Other("blur" | "blur2" | "blur3" | "blur4" | "blur5" | "blur6")
    );
    if blur {
        let (width, height) = (base.width, base.height);
        if width == 0 || height == 0 {
            return Ok(());
        }
        let radius = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0).max(1) as i32;
        pipelines
            .ensure_transform_pipeline(ctx)
            .map_err(|d| format!("{}: {}", d.code, d.detail))?;
        let mut current = Rc::clone(&base.tex);
        for (mode, extent, label) in [(10, width, "blur horizontal"), (11, height, "blur vertical")] {
            if extent == 1 && (mode == 10 || width > 1) {
                continue;
            }
            let out = surfaces.acquire(ctx, width, height, label)?;
            let bind = pipelines
                .create_transform_bind_group(ctx, &current.view, [mode, radius, 0, 0], [0.0; 4])
                .map_err(|diag| format!("{}: {}", diag.code, diag.detail))?;
            writes.fullscreen(&out, bind, AuxPipeline::Transform);
            current = out;
            surfaces.stats_mut().surface_passes += 1;
        }
        let content = finish_content(surfaces, current, width, height, base.display, None);
        surfaces.set_content(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }
    if let Some(mode) = mode {
        let (width, height) = (base.width, base.height);
        if width == 0 || height == 0 {
            return Ok(());
        }
        let set = image.set.as_ref().and_then(|v| v.as_int()).unwrap_or(0) as i32;
        let set2 = image.set2.as_ref().and_then(|v| v.as_int()).unwrap_or(0) as i32;
        let out = surfaces.acquire(ctx, width, height, "filter surface")?;
        pipelines
            .ensure_transform_pipeline(ctx)
            .map_err(|d| format!("{}: {}", d.code, d.detail))?;

        let n = if mode == 19 {
            let hyp = (f64::from(width)).powi(2) + (f64::from(height)).powi(2);
            let maxr = ((hyp.sqrt() + 1.0) * 0.5 + 1.0).max(1.0) as u32;
            [maxr, 0, 0, 0]
        } else {
            [0; 4]
        };
        let m = if mode == 9 {
            let deg = f64::from(set).rem_euclid(360.0);
            let (sin, cos) = deg.to_radians().sin_cos();
            let cx = (f64::from(width) - 1.0) / 2.0;
            let cy = (f64::from(height) - 1.0) / 2.0;
            [sin as f32, cos as f32, cx as f32, cy as f32]
        } else {
            [0.0, 0.0, 0.0, 0.0]
        };
        let bind = pipelines
            .create_transform_bind_group_n(ctx, &base.tex.view, [mode, set, set2, 0], m, n)
            .map_err(|diag| format!("{}: {}", diag.code, diag.detail))?;
        writes.fullscreen(&out, bind, AuxPipeline::Transform);
        surfaces.stats_mut().surface_passes += 1;
        let content = finish_content(surfaces, out, width, height, base.display, None);
        surfaces.set_content(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }
    if image.action.is_resize() {
        let (x, y, x2, y2) = (
            image.x.unwrap_or(0.0).round() as i64,
            image.y.unwrap_or(0.0).round() as i64,
            image.x2.unwrap_or(0.0).round() as i64,
            image.y2.unwrap_or(0.0).round() as i64,
        );
        let new_w = i64::from(base.width) + x + x2;
        let new_h = i64::from(base.height) + y + y2;
        if new_w < 1 || new_h < 1 {
            return Err("gfx.imageop.resize.invalid".to_string());
        }
        if new_w > 0x2000 {
            return Err("gfx.imageop.resize.too_large".to_string());
        }
        let (new_w, new_h) = (new_w as u32, new_h as u32);
        let out = surfaces.acquire(ctx, new_w, new_h, "resize surface")?;
        writes.remember(&out);
        let mut pass = PlannedPass {
            target: Some(PlannedTarget::Commands),
            ..PlannedPass::default()
        };
        pass.clear_targets.push(out.id);
        writes.passes.push(pass);
        let (sx0, sy0) = ((-x).max(0), (-y).max(0));
        let (dx0, dy0) = (x.max(0), y.max(0));
        let copy_w = (i64::from(base.width) - sx0).min(i64::from(new_w) - dx0);
        let copy_h = (i64::from(base.height) - sy0).min(i64::from(new_h) - dy0);
        if copy_w > 0 && copy_h > 0 {
            push_blit(
                writes,
                "resize",
                &base.tex,
                &out,
                (sx0 as u32, sy0 as u32),
                (dx0 as u32, dy0 as u32),
                copy_w as u32,
                copy_h as u32,
            )?;
        }
        surfaces.stats_mut().blits += 1;
        let content = finish_content(surfaces, out, new_w, new_h, base.display, None);
        surfaces.set_content(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }
    if image.action.is_trim() {
        let set = image.set.as_ref().and_then(|value| value.as_int()).unwrap_or(0);
        let (width, height) = (base.width, base.height);

        let asset_key = source_asset_key(frame, target).or_else(|| {
            let key = gpu.asset_key_for_id(base.tex.id)?;
            textures.resident(key).then_some(key)
        });
        let bounds = match asset_key {
            Some(key) => match textures.trim_bounds(key, set) {
                Some(b) => (i64::from(b.0), i64::from(b.1), i64::from(b.2), i64::from(b.3)),

                None => return Ok(()),
            },
            None => {
                let key = (base.tex.id, base.hash, set);
                if let Some(hit) = surfaces.content_trim_bounds(key) {
                    let Some(b) = hit else {
                        return Ok(());
                    };
                    b
                } else {
                    let bounds = crate::wgpu::readback::trim_bounds(ctx, &base.tex.texture, width, height, set)
                        .map_err(|diag| diag.code.to_string())?;
                    surfaces.stats_mut().cpu_fallbacks += 1;
                    surfaces.set_content_trim_bounds(
                        key,
                        bounds.map(|(x0, y0, x1, y1)| (i64::from(x0), i64::from(y0), i64::from(x1), i64::from(y1))),
                    );
                    let Some(b) = bounds else {
                        return Ok(());
                    };
                    (i64::from(b.0), i64::from(b.1), i64::from(b.2), i64::from(b.3))
                }
            }
        };
        let (x0, y0, x1, y1) = bounds;
        let (new_w, new_h) = ((x1 - x0 + 1) as u32, (y1 - y0 + 1) as u32);
        let out = surfaces.acquire(ctx, new_w, new_h, "trim surface")?;
        writes.remember(&out);
        let mut pass = PlannedPass {
            target: Some(PlannedTarget::Commands),
            ..PlannedPass::default()
        };
        pass.clear_targets.push(out.id);
        writes.passes.push(pass);
        push_blit(
            writes,
            "trim",
            &base.tex,
            &out,
            (x0 as u32, y0 as u32),
            (0, 0),
            new_w,
            new_h,
        )?;
        surfaces.stats_mut().blits += 1;
        let content = finish_content(surfaces, out, new_w, new_h, None, None);
        surfaces.set_content(target, content.clone());
        contents.insert(target.clone(), content);
        return Ok(());
    }
    Err("gfx.imageop.unsupported".to_string())
}

fn merge_patch_rect(lower: (u32, u32), upper: (u32, u32), at: (i32, i32)) -> Option<((u32, u32), (u32, u32))> {
    let (x, y) = (i64::from(at.0), i64::from(at.1));
    let (x0, y0) = (x.max(0), y.max(0));
    let x1 = (x + i64::from(upper.0)).min(i64::from(lower.0));
    let y1 = (y + i64::from(upper.1)).min(i64::from(lower.1));
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (w, h) = ((x1 - x0) as u32, (y1 - y0) as u32);
    let area = u64::from(lower.0) * u64::from(lower.1);
    (u64::from(w) * u64::from(h) <= area / 8).then_some(((x0 as u32, y0 as u32), (w, h)))
}

#[allow(clippy::too_many_arguments)]
fn push_blit(
    writes: &mut SurfaceWrites<'_>,
    label: &'static str,
    src: &Rc<TexRef>,
    dst: &Rc<TexRef>,
    src_origin: (u32, u32),
    dst_origin: (u32, u32),
    width: u32,
    height: u32,
) -> Result<(), String> {
    if width == 0 || height == 0 {
        return Ok(());
    }
    if src_origin.0 + width > src.width
        || src_origin.1 + height > src.height
        || dst_origin.0 + width > dst.width
        || dst_origin.1 + height > dst.height
    {
        return Err(format!(
            "gpu.blit.oob {label}: src {}x{} origin {:?} extent {}x{} -> dst {}x{} origin {:?}",
            src.width, src.height, src_origin, width, height, dst.width, dst.height, dst_origin
        ));
    }
    writes.remember(src);
    writes.remember(dst);
    let mut pass = PlannedPass {
        target: Some(PlannedTarget::Commands),
        ..PlannedPass::default()
    };
    pass.blits.push(BlitCmd {
        label,
        source_id: src.id,
        dest_id: dst.id,
        src_origin,
        dst_origin,
        width,
        height,
    });
    writes.passes.push(pass);
    Ok(())
}

fn finish_content(
    surfaces: &mut LayerSurfaces,
    tex: Rc<TexRef>,
    width: u32,
    height: u32,
    display: Option<(f64, f64)>,
    bilinear: Option<bool>,
) -> Content {
    let hash = surfaces.bump_hash();
    Content {
        tex,
        uv: [0.0, 0.0, 1.0, 1.0],
        width,
        height,
        bilinear: bilinear.unwrap_or(false),
        display,
        hash,
    }
}

// Group replay uses all layers, including ones not needed by the final
// screen. Build its lookup once on demand and keep the first pass per ID.
struct CopyIndex<'a> {
    layers: FxHashMap<&'a LayerId, &'a Layer>,
    groups: FxHashMap<&'a LayerId, &'a Pass>,
}

impl<'a> CopyIndex<'a> {
    fn new(frame: &'a CompositorFrame) -> Self {
        let layers = frame.layers.iter().map(|layer| (&layer.id, layer.as_ref())).collect();
        let mut groups = FxHashMap::default();
        for pass in &frame.passes {
            if let PassTarget::Offscreen(id) = &pass.target {
                groups.entry(id).or_insert(pass);
            }
        }
        Self { layers, groups }
    }
}

#[test]
fn replay_index_keeps_the_first_matching_offscreen_pass() {
    let mut frame = CompositorFrame::new(1, yu_gfx::Viewport::new(16, 16));
    let group = LayerId::new(b"Group");
    frame.passes.push(Pass::new(PassTarget::Screen));
    frame.passes.push(Pass::new(PassTarget::Offscreen(group.clone())));
    frame.passes.push(Pass::new(PassTarget::Offscreen(group.clone())));
    let index = CopyIndex::new(&frame);
    assert_eq!(index.groups.len(), 1);
    assert!(std::ptr::eq(index.groups[&group], &frame.passes[1]));
}

#[allow(clippy::too_many_arguments)]
fn apply_copy<'a>(
    ctx: &GpuContext,
    frame: &'a CompositorFrame,
    copy_index: &std::cell::OnceCell<CopyIndex<'a>>,
    layers: &FxHashMap<&LayerId, &Layer>,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    pipelines: &mut PipelineCache,
    targets: &mut TargetSet,
    surfaces: &mut LayerSurfaces,
    contents: &mut Contents,
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
    writes: &mut SurfaceWrites<'_>,
    backbuffer: Option<&Surface>,
    backbuffer_gpu: &mut Option<(u64, u64)>,
    screen_surface: Option<&TexRef>,
    text: &mut TextComposer,
    acc: &mut Accum,
    pass_target: &LayerId,
    copy: &CopyOp,
    reads: &PlanReads,
    dedup: &mut BTreeMap<SnapshotDedupKey, Rc<TexRef>>,
    tuning: crate::core::RenderTuning,
) -> Result<(), String> {
    if &copy.dest != pass_target {
        return Err("gfx.copy.target.mismatch".to_string());
    }
    if targets.has_snapshot(copy.id) {
        return Ok(());
    }
    let layer_source = match &copy.source {
        CopySource::Layer(id) if !copy.has_frozen_empty_source() => Some(id),
        _ => None,
    };
    if let Some(id) = layer_source {
        let current_content = contents.contains_key(id) && contents.base_matches(id, copy.source_texture.as_ref());
        if layers.contains_key(id) || !current_content {
            let token = base_token(frame, targets, layers, id, copy.source_texture.as_ref());
            if surfaces.sync_base(id, token) {
                contents.remove(id);
            }
        }
    }

    let screen_source = copy.source.is_screen();
    let source = match &copy.source {
        CopySource::Layer(id) if copy.has_frozen_empty_source() => {
            let tex = resolve_ref(
                ctx,
                textures,
                gpu,
                targets,
                id,
                &TextureRef::SolidBlack1x1,
                None,
                SOLID_EMPTY,
                bases,
            )?;
            Content::identity(tex, 0)
        }
        CopySource::Layer(id) => {
            let content = match resolve_source(
                ctx,
                frame,
                layers,
                textures,
                gpu,
                targets,
                surfaces,
                contents,
                bases,
                id,
                copy.source_texture.as_ref(),
                copy.seq,
                "gfx.copy.source.gone",
            ) {
                Err(reason)
                    if copy.blank_if_source_missing
                        && copy.texts.is_empty()
                        && matches!(copy.source_texture, Some(TextureRef::Asset(_)))
                        && reason == crate::core::texture::code::MISSING =>
                {
                    let tex = resolve_ref(
                        ctx,
                        textures,
                        gpu,
                        targets,
                        id,
                        &TextureRef::SolidBlack1x1,
                        None,
                        SOLID_EMPTY,
                        bases,
                    )?;
                    Content::identity(tex, 0)
                }
                result => result?,
            };
            if copy.texts.is_empty() {
                content
            } else {
                let raw = surfaces.raw_content(id).unwrap_or_else(|| content.clone());
                let (cpu, _info) = content_cpu(ctx, layers, textures, contents, id, &raw)?;
                let refs: Vec<&yu_gfx::TextDraw> = copy.texts.iter().collect();
                let images = text_images_for_draws(textures, &refs);
                let (composed, stats) = text.compose_layer_assets(&cpu, &copy.texts, None, &images);
                merge_text_stats(acc, stats);
                match composed {
                    Some(composed) => {
                        let id_upload = gpu
                            .upload(ctx, composed.width, composed.height, &composed.rgba, "copy text source")
                            .map_err(|diag| diag.code.to_string())?;
                        let uploaded = gpu.get(id_upload).ok_or_else(|| "gpu.upload_missing".to_string())?;
                        let tex = Rc::new(TexRef {
                            id: id_upload,
                            width: uploaded.width,
                            height: uploaded.height,
                            texture: uploaded.texture.clone(),
                            view: uploaded.view.clone(),
                        });

                        gpu.remove(id_upload, pipelines);
                        Content {
                            tex,
                            uv: [0.0, 0.0, 1.0, 1.0],
                            width: composed.width,
                            height: composed.height,
                            bilinear: false,
                            display: None,
                            hash: 0,
                        }
                    }
                    None => raw,
                }
            }
        }

        CopySource::Screen(_) => {
            if pass_trace() {
                let snap = frame.screen_snapshots.get(&copy.id);
                eprintln!(
                    "[copy] f={} id={} src=Screen screen_snapshot={} snap_layers={} snap_passes={}",
                    frame.frame,
                    copy.id.0,
                    snap.is_some(),
                    snap.map(|s| s.layer_ids.len()).unwrap_or(0),
                    snap.map(|s| s.passes.len()).unwrap_or(0),
                );
            }
            if let Some(snapshot) = frame.screen_snapshots.get(&copy.id) {
                Content::identity(
                    screen_snapshot_content(
                        ctx, frame, layers, snapshot, textures, gpu, pipelines, targets, surfaces, contents, bases,
                        writes, text, copy.id, tuning,
                    )?,
                    0,
                )
            } else if let Some(screen) = screen_surface {
                Content::identity(Rc::new(screen.clone()), 0)
            } else {
                backbuffer_content(ctx, frame, gpu, pipelines, backbuffer, backbuffer_gpu, writes)?
            }
        }
        CopySource::Group(group) => {
            let index = copy_index.get_or_init(|| CopyIndex::new(frame));
            let pass = index
                .groups
                .get(group)
                .ok_or_else(|| "gfx.copy.source.offscreen_missing".to_string())?;
            let tex = compose_group_content(
                ctx,
                frame,
                textures,
                gpu,
                pipelines,
                targets,
                contents,
                bases,
                writes,
                group,
                &index.layers,
                pass,
            )?;
            Content::identity(tex, 0)
        }
    };
    let (sw, sh) = (source.width, source.height);
    let (x0, y0, x1, y1) = copy.region.resolve(sw, sh);
    let mut width = (x1 - x0 + 1).max(0) as u32;
    let mut height = (y1 - y0 + 1).max(0) as u32;
    if width == 0 || height == 0 {
        width = sw;
        height = sh;
    }
    let full = x0 == 0 && y0 == 0 && x1 == i64::from(sw) - 1 && y1 == i64::from(sh) - 1;

    let clip_x0 = x0.max(0);
    let clip_y0 = y0.max(0);
    let clip_x1 = x1.min(i64::from(sw) - 1);
    let clip_y1 = y1.min(i64::from(sh) - 1);
    let clip_w = (clip_x1 - clip_x0 + 1).max(0) as u32;
    let clip_h = (clip_y1 - clip_y0 + 1).max(0) as u32;

    let layer_source = matches!(copy.source, CopySource::Layer(_));
    let (out_w, out_h) = if layer_source { (sw, sh) } else { (width, height) };
    let snapshot = DeferredSnapshot {
        dest: copy.dest.clone(),
        source: source.clone(),
        full,
        x0,
        y0,
        x1,
        y1,
        out_w,
        out_h,
        clip_x0,
        clip_y0,
        clip_w,
        clip_h,
    };

    let dedup_key = (copy.texts.is_empty() && !screen_source).then(|| SnapshotDedupKey {
        source_tex: source.tex.id,
        source_hash: source.hash,
        x0,
        y0,
        x1,
        y1,
        out_w,
        out_h,
        full,
    });

    let may_defer = copy.texts.is_empty()
        && !screen_source
        && !reads.snapshots.contains(&copy.id)
        && !reads.layers.contains(&copy.dest);
    let tex = if !screen_source && full && source.is_identity() && out_w == sw && out_h == sh {
        surfaces.note_alias_hit();
        source.tex.clone()
    } else if let Some(hit) = dedup_key.as_ref().and_then(|key| dedup.get(key).cloned()) {
        surfaces.note_alias_hit();
        surfaces.stats_mut().snapshot_deduped += 1;
        hit
    } else if targets.defer_enabled() && may_defer {
        targets.defer_snapshot(copy.id, snapshot);
        surfaces.stats_mut().snapshots_deferred += 1;
        return Ok(());
    } else {
        let tex = materialize_snapshot_copy(ctx, pipelines, surfaces, writes, &snapshot)?;
        if let Some(key) = dedup_key {
            dedup.insert(key, tex.clone());
        }
        tex
    };
    targets.set_snapshot(copy.id, tex.clone());
    let content = snapshot_content(copy.id, tex);

    let dest_holds = layers
        .get(&copy.dest)
        .is_none_or(|layer| matches!(&layer.texture, TextureRef::Snapshot(sid) if *sid == copy.id));
    if dest_holds {
        contents.insert(copy.dest.clone(), content.clone());
        contents.set_base(&copy.dest, TextureRef::Snapshot(copy.id));
        surfaces.set_content(&copy.dest, content);
    }
    Ok(())
}

fn snapshot_content(id: CopyId, tex: Rc<TexRef>) -> Content {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    fnv_mix(&mut hash, id.0);
    fnv_mix(&mut hash, tex.id);
    Content::identity(tex, hash)
}

fn materialize_snapshot_copy(
    ctx: &GpuContext,
    pipelines: &mut PipelineCache,
    surfaces: &mut LayerSurfaces,
    writes: &mut SurfaceWrites<'_>,
    snapshot: &DeferredSnapshot,
) -> Result<Rc<TexRef>, String> {
    let materialized = materialize(ctx, pipelines, surfaces, writes, &snapshot.source, "copy source")?;
    let out = surfaces.acquire(ctx, snapshot.out_w, snapshot.out_h, "copy snapshot")?;
    writes.remember(&out);

    if snapshot.clip_w < snapshot.out_w || snapshot.clip_h < snapshot.out_h {
        let mut pass = PlannedPass {
            target: Some(PlannedTarget::Commands),
            ..PlannedPass::default()
        };
        pass.clear_targets.push(out.id);
        writes.passes.push(pass);
    }
    let (sx, sy) = if snapshot.full {
        (0, 0)
    } else {
        (snapshot.clip_x0 as u32, snapshot.clip_y0 as u32)
    };
    let width = (snapshot.x1 - snapshot.x0 + 1).max(0) as u32;
    let height = (snapshot.y1 - snapshot.y0 + 1).max(0) as u32;
    push_blit(
        writes,
        "copy",
        &materialized.tex,
        &out,
        (sx, sy),
        (0, 0),
        if snapshot.full { width } else { snapshot.clip_w },
        if snapshot.full { height } else { snapshot.clip_h },
    )?;
    surfaces.stats_mut().blits += 1;
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn backbuffer_content(
    ctx: &GpuContext,
    frame: &CompositorFrame,
    gpu: &mut TextureCache,
    pipelines: &mut PipelineCache,
    backbuffer: Option<&Surface>,
    backbuffer_gpu: &mut Option<(u64, u64)>,
    writes: &mut SurfaceWrites<'_>,
) -> Result<Content, String> {
    let Some(buffer) = backbuffer else {
        let (width, height) = (frame.viewport.width, frame.viewport.height);
        let rgba = frame
            .clear
            .rgba
            .iter()
            .copied()
            .cycle()
            .take(width as usize * height as usize * 4)
            .collect::<Vec<u8>>();
        let id = gpu
            .upload(ctx, width, height, &rgba, "backbuffer initial clear")
            .map_err(|diag| diag.code.to_string())?;
        let uploaded = gpu.get(id).ok_or_else(|| "gpu.upload_missing".to_string())?;
        let tex = Rc::new(TexRef {
            id,
            width: uploaded.width,
            height: uploaded.height,
            texture: uploaded.texture.clone(),
            view: uploaded.view.clone(),
        });

        gpu.remove(id, pipelines);
        writes.remember(&tex);
        return Ok(Content::identity(tex, 0));
    };
    let hash = hash_rgba(buffer.width, buffer.height, &buffer.rgba);
    if let Some((cached, id)) = *backbuffer_gpu {
        if cached == hash {
            if let Some(uploaded) = gpu.get(id) {
                let tex = Rc::new(TexRef {
                    id,
                    width: uploaded.width,
                    height: uploaded.height,
                    texture: uploaded.texture.clone(),
                    view: uploaded.view.clone(),
                });
                writes.remember(&tex);
                return Ok(Content::identity(tex, hash));
            }
        }
    }
    let id = gpu
        .upload(ctx, buffer.width, buffer.height, &buffer.rgba, "backbuffer")
        .map_err(|diag| diag.code.to_string())?;

    if let Some((_, old_id)) = *backbuffer_gpu {
        gpu.remove(old_id, pipelines);
    }
    *backbuffer_gpu = Some((hash, id));
    let uploaded = gpu.get(id).ok_or_else(|| "gpu.upload_missing".to_string())?;
    let tex = Rc::new(TexRef {
        id,
        width: uploaded.width,
        height: uploaded.height,
        texture: uploaded.texture.clone(),
        view: uploaded.view.clone(),
    });
    writes.remember(&tex);
    Ok(Content::identity(tex, hash))
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn screen_snapshot_content(
    ctx: &GpuContext,
    frame: &CompositorFrame,
    layers: &FxHashMap<&LayerId, &Layer>,
    snapshot: &ScreenSnapshot,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    pipelines: &mut PipelineCache,
    targets: &mut TargetSet,
    surfaces: &mut LayerSurfaces,
    contents: &mut Contents,
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
    writes: &mut SurfaceWrites<'_>,
    text: &mut TextComposer,
    copy_id: yu_gfx::CopyId,
    tuning: crate::core::RenderTuning,
) -> Result<Rc<TexRef>, String> {
    let mut snap_frame = CompositorFrame::new(frame.frame, frame.viewport);
    snap_frame.dx_mode = frame.dx_mode;
    snap_frame.clear = frame.clear;
    snap_frame.color_space = frame.color_space;
    snap_frame.filter = frame.filter;
    snap_frame.image_probe_order = frame.image_probe_order.clone();
    snap_frame.layers = snapshot.layers.clone();
    snap_frame.text_draws = snapshot.text_draws.clone();
    snap_frame.text_revisions = snapshot.text_revisions.clone();
    snap_frame.text_layout = snapshot.text_layout.clone();
    let screen_pass = snapshot
        .passes
        .iter()
        .find(|pass| matches!(pass.target, PassTarget::Screen))
        .ok_or_else(|| "gfx.copy.screen_snapshot.pass_missing".to_string())?;

    let mut synth_name = format!("__screen_snapshot_{}", copy_id.0);
    while snapshot.layer_ids.contains(synth_name.as_bytes())
        || frame
            .layers
            .iter()
            .any(|layer| layer.id.as_bytes() == synth_name.as_bytes())
    {
        synth_name.push('_');
    }
    let synth = LayerId::new(synth_name.into_bytes());
    let mut snap_contents = contents.clone();
    let mut snap_layers = FxHashMap::default();
    snap_layers.reserve(snapshot.layers.len());
    for snap_layer in &snapshot.layers {
        snap_layers.insert(&snap_layer.id, snap_layer.as_ref());
        if let Some(live) = layers.get(&snap_layer.id).copied() {
            if live.texture != snap_layer.texture {
                snap_contents.remove(&snap_layer.id);
            }
        }
    }
    let mut snap_bases = bases.clone();

    for id in &snapshot.layer_ids {
        if snap_contents.contains_key(id) {
            continue;
        }

        let Some(snap_layer) = snap_layers.get(id) else {
            continue;
        };
        if layers.get(id).is_some_and(|live| live.texture != snap_layer.texture) {
            continue;
        }
        if let Some(raw) = surfaces.raw_content(id) {
            snap_contents.insert(id.clone(), raw);
        } else if let Some(content) = surfaces.content(id) {
            snap_contents.insert(id.clone(), content.clone());
        }
        snap_contents.set_base(id, snap_layer.texture.clone());
    }

    let mut snap_surfaces = targets.take_snapshot_surfaces(copy_id);
    if !snap_frame.text_draws.is_empty() || snap_frame.text_layout.is_some() {
        let mut local = Accum::new(&snap_frame);
        let mut uploads = TextUploads::default();
        let mut no_gpu: Option<crate::wgpu::text_gpu::TextGpuRenderer> = None;
        let mut jobs = Vec::new();

        apply_text(
            ctx,
            &snap_frame,
            &snap_layers,
            textures,
            gpu,
            pipelines,
            &mut snap_surfaces,
            &mut snap_contents,
            &mut snap_bases,
            &mut uploads,
            text,
            &mut local,
            targets,
            &mut no_gpu,
            &mut jobs,
            tuning,
        );

        for id in uploads.clear() {
            gpu.remove(id, pipelines);
        }
    }
    let result = compose_group_content(
        ctx,
        &snap_frame,
        textures,
        gpu,
        pipelines,
        targets,
        &mut snap_contents,
        &mut snap_bases,
        writes,
        &synth,
        &snap_layers,
        screen_pass,
    );
    targets.put_snapshot_surfaces(copy_id, snap_surfaces);
    result
}

fn compose_group_content(
    ctx: &GpuContext,
    frame: &CompositorFrame,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    pipelines: &mut PipelineCache,
    targets: &mut TargetSet,
    contents: &mut Contents,
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
    writes: &mut SurfaceWrites<'_>,
    group: &LayerId,
    group_layers: &FxHashMap<&LayerId, &Layer>,
    pass: &Pass,
) -> Result<Rc<TexRef>, String> {
    let (width, height) = group_layers
        .get(group)
        .and_then(|layer| layer.group_size())
        .map_or((frame.viewport.width, frame.viewport.height), |size| {
            (size.width, size.height)
        });
    if width == 0 || height == 0 {
        return Err("group.size.zero".to_string());
    }
    let clear = if matches!(pass.target, PassTarget::Screen) {
        frame.clear
    } else {
        pass.clear.unwrap_or(Clear::explicit([0, 0, 0, 0]))
    };
    let target = targets
        .ensure_offscreen(ctx, group, width, height, pipelines)
        .map_err(|diag| diag.code.to_string())?;
    let target_id = target.id;
    writes.views.insert(target_id, target.view.clone());
    let mut planned = PlannedPass {
        target: Some(PlannedTarget::Offscreen(group.clone())),
        clear: clear_color(clear),
        first_vertex: writes.vertices.len() as u32,
        ..PlannedPass::default()
    };
    {
        let mut local = Accum::new(frame);

        let mut planner = Planner {
            ctx,
            frame,
            layers: group_layers,
            textures,
            gpu,
            pipelines,
            targets,
            vertices: writes.vertices,
            acc: &mut local,
            contents,
            bases,
            views: writes.views,
            transition_bind_groups: writes.transition,
            transition_buffers: writes.transition_buffers,
            dst_width: width,
            dst_height: height,
            counted: false,
            trace_geometry: false,
        };
        for op in &pass.ops {
            planner
                .plan_op(op, &mut planned)
                .map_err(|diag| diag.code.to_string())?;
        }
    }
    writes.passes.push(planned);
    Ok(Rc::new(TexRef::from_target(
        targets.offscreen(group).expect("offscreen just ensured"),
    )))
}

#[derive(Default)]
pub(crate) struct TextUploads {
    layers: BTreeMap<LayerId, (u64, Rc<TexRef>)>,
    groups: TextGroups,
}

impl TextUploads {
    pub fn clear(&mut self) -> Vec<u64> {
        let mut removed = Vec::new();
        removed.extend(self.layers.values().map(|(_, tex)| tex.id));
        self.layers.clear();
        self.groups = TextGroups::default();
        removed
    }

    pub fn retain(&mut self, live: &rustc_hash::FxHashSet<&LayerId>) -> Vec<u64> {
        let mut removed = Vec::new();
        self.layers.retain(|id, (_, tex)| {
            if live.contains(id) {
                true
            } else {
                removed.push(tex.id);
                false
            }
        });
        removed
    }

    pub fn live_texture_ids(&self, out: &mut BTreeSet<u64>) {
        out.extend(self.layers.values().map(|(_, tex)| tex.id));
    }
}

fn text_gpu_identity(revision: u64, signature: u64, raw_hash: u64, base_key: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    fnv_mix(&mut hash, revision);
    fnv_mix(&mut hash, signature);
    fnv_mix(&mut hash, raw_hash);
    fnv_mix(&mut hash, base_key);
    hash
}

#[derive(Default)]
struct TextGroup {
    indices: Vec<usize>,
    draws_hash: u64,
}

impl TextGroup {
    fn signature(&self, dims: (u32, u32), layout_hash: Option<u64>) -> u64 {
        let mut hash = self.draws_hash;
        fnv_mix(&mut hash, self.indices.len() as u64);
        fnv_mix(&mut hash, u64::from(dims.0) << 32 | u64::from(dims.1));
        if let Some(layout_hash) = layout_hash {
            fnv_mix(&mut hash, layout_hash);
        }
        hash
    }
}

#[derive(Default)]
struct TextGroups {
    source: Option<Arc<[yu_gfx::TextDraw]>>,
    layout_target: Option<LayerId>,
    targets: BTreeMap<LayerId, TextGroup>,
}

impl TextGroups {
    fn prepare(&mut self, frame: &CompositorFrame) -> Option<u64> {
        let target = frame.text_layout.as_ref().and_then(|layout| layout.target.as_ref());
        // Retain the immutable slice, never a bare address or a script-controlled revision.
        if self.layout_target.as_ref() != target
            || !self
                .source
                .as_ref()
                .is_some_and(|old| Arc::ptr_eq(old, &frame.text_draws))
        {
            self.source = Some(Arc::clone(&frame.text_draws));
            self.layout_target = target.cloned();
            self.targets.clear();
            for (i, draw) in frame.text_draws.iter().enumerate() {
                let group = self.targets.entry(draw.target.clone()).or_default();
                group.indices.push(i);
                fnv_mix(&mut group.draws_hash, draw.fingerprint());
            }
            if let Some(id) = target {
                self.targets.entry(id.clone()).or_default();
            }
        }
        let layout = frame.text_layout.as_ref()?;
        let mut hash = crate::core::text::layout_header(layout);
        fnv_mix(&mut hash, layout.chars as u64);
        fnv_mix(&mut hash, layout.glyphs.len() as u64);
        fnv_mix(&mut hash, layout.glyphs.prefix_hash(layout.glyphs.len()));
        Some(hash)
    }
}

fn asset_identity_base(
    ctx: &GpuContext,
    layers: &FxHashMap<&LayerId, &Layer>,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    targets: &TargetSet,
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
    id: &LayerId,
    raw: &Content,
) -> Option<Rc<Texture>> {
    let layer = layers.get(id).copied()?;
    let TextureRef::Asset(key) = &layer.texture else {
        return None;
    };
    let tex = resolve_ref(
        ctx,
        textures,
        gpu,
        targets,
        id,
        &layer.texture,
        None,
        SOLID_BLACK_PX,
        bases,
    )
    .ok()?;
    if raw.tex.id != tex.id {
        return None;
    }
    let asset = textures.resolve_shared(key).ok()?;
    if raw.is_identity() {
        return Some(asset);
    }
    let region = content_region(raw);
    Some(Rc::new(crate::core::scale_region(
        &asset,
        raw.width,
        raw.height,
        Some(region),
        raw.bilinear,
    )))
}

#[derive(Default, Clone, Copy)]
struct TextGpuStats {
    layers: u64,
    glyphs: u64,
    draws: u64,
    cached: u64,
    fallback: u64,
}

#[derive(Default, Clone, Copy)]
struct CpuBaseInfo {
    readback_us: u64,
    readbacks: u64,
    asset_us: u64,
    asset_bytes: u64,
}

fn content_cpu(
    ctx: &GpuContext,
    layers: &FxHashMap<&LayerId, &Layer>,
    textures: &mut TextureStore,
    contents: &Contents,
    id: &LayerId,
    content: &Content,
) -> Result<(Texture, CpuBaseInfo), String> {
    let mut info = CpuBaseInfo::default();
    let mut texture = if !contents.contains_key(id) {
        let layer = layers.get(id).copied();
        match layer.map(|layer| &layer.texture) {
            Some(TextureRef::Asset(key)) => {
                let t = std::time::Instant::now();
                let texture = textures.resolve(key).cloned().map_err(|diag| diag.code.to_string())?;
                info.asset_us = u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX);
                info.asset_bytes = texture.rgba.len() as u64;
                texture
            }
            Some(TextureRef::Movie { asset, frame }) => {
                let t = std::time::Instant::now();
                let texture = textures
                    .resolve_movie(asset, *frame)
                    .cloned()
                    .map_err(|diag| diag.code.to_string())?;
                info.asset_us = u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX);
                info.asset_bytes = texture.rgba.len() as u64;
                texture
            }
            Some(TextureRef::SolidBlack1x1) => Texture::solid_black_1x1(),
            _ => {
                let t = std::time::Instant::now();
                let texture = read_back(ctx, content)?;
                info.readback_us = u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX);
                info.readbacks = 1;
                texture
            }
        }
    } else {
        let t = std::time::Instant::now();
        let texture = read_back(ctx, content)?;
        info.readback_us = u64::try_from(t.elapsed().as_micros()).unwrap_or(u64::MAX);
        info.readbacks = 1;
        texture
    };
    if !content.is_identity() {
        let (x0, y0, x1, y1) = content_region(content);
        texture = crate::core::scale_region(
            &texture,
            content.width,
            content.height,
            Some((x0, y0, x1, y1)),
            content.bilinear,
        );
    } else if texture.width != content.width || texture.height != content.height {
        texture = crate::core::scale_region(&texture, content.width, content.height, None, false);
    }
    Ok((texture, info))
}

fn read_back(ctx: &GpuContext, content: &Content) -> Result<Texture, String> {
    let surface = crate::wgpu::readback::read_texture(ctx, &content.tex.texture, content.tex.width, content.tex.height)
        .map_err(|diag| diag.code.to_string())?;
    Ok(Texture {
        width: surface.width,
        height: surface.height,
        rgba: surface.rgba,
    })
}

fn text_images_for_draws(textures: &mut TextureStore, draws: &[&yu_gfx::TextDraw]) -> BTreeMap<Vec<u8>, Rc<Texture>> {
    let mut images = BTreeMap::new();
    for draw in draws {
        let Some(image) = &draw.image else {
            continue;
        };
        if images.contains_key(&image.asset) {
            continue;
        }

        if let Ok(texture) = textures.resolve_shared(&image.asset) {
            images.insert(image.asset.clone(), texture);
        }
    }
    images
}

#[allow(clippy::too_many_arguments)]
fn apply_text(
    ctx: &GpuContext,
    frame: &CompositorFrame,
    layers: &FxHashMap<&LayerId, &Layer>,
    textures: &mut TextureStore,
    gpu: &mut TextureCache,
    pipelines: &mut PipelineCache,
    surfaces: &mut LayerSurfaces,
    contents: &mut Contents,
    bases: &mut BTreeMap<(LayerId, u64), Rc<TexRef>>,
    text_uploads: &mut TextUploads,
    text: &mut TextComposer,
    acc: &mut Accum,
    targets: &TargetSet,
    text_gpu: &mut Option<crate::wgpu::text_gpu::TextGpuRenderer>,
    text_jobs: &mut Vec<crate::wgpu::text_gpu::TextGpuJob>,
    tuning: crate::core::RenderTuning,
) -> (u64, CpuBaseInfo, TextGpuStats) {
    let mut cpu_base_us = 0u64;
    let mut cpu_info = CpuBaseInfo::default();
    let mut gpu_stats = TextGpuStats::default();
    let layout_hash = text_uploads.groups.prepare(frame);
    for (id, group) in &text_uploads.groups.targets {
        let id = id.clone();
        let Some(layer) = layers.get(&id).copied() else {
            note_text_diag(acc, format!("text.layer_missing: {}", id.display()));
            continue;
        };
        if !layer.visible {
            continue;
        }
        let layout = frame.text_layout.as_ref().filter(|l| l.target.as_ref() == Some(&id));
        let revision = frame.text_revisions.get(&id).copied().unwrap_or(0);
        let mut raw = match surfaces
            .raw_content(&id)
            .or_else(|| contents.for_layer(&id, &layer.texture).cloned())
        {
            Some(content) => content,
            None => match resolve_source(
                ctx,
                frame,
                layers,
                textures,
                gpu,
                targets,
                surfaces,
                contents,
                bases,
                &id,
                None,
                u64::MAX,
                "gfx.copy.source.gone",
            ) {
                Ok(content) => content,
                Err(reason) => {
                    note_text_diag(acc, format!("text.layer_base: {reason}"));
                    continue;
                }
            },
        };

        if matches!(layer.texture, yu_gfx::TextureRef::SolidBlack1x1) {
            if let Some(size) = layer.image_size() {
                if size.width > 0 && size.height > 0 && (raw.width != size.width || raw.height != size.height) {
                    raw.width = size.width;
                    raw.height = size.height;
                    raw.bilinear = false;
                }
            }
        }
        if raw.width == 0 || raw.height == 0 {
            note_text_diag(acc, "text.layer_base: text.layer_size_unknown".to_string());
            continue;
        }
        let dims = (raw.width, raw.height);
        let signature = group.signature(dims, layout.and(layout_hash));
        let (cached_rev, cached_sig, cached_raw) = surfaces.text_state(&id);
        if cached_sig == signature && cached_rev == revision && cached_raw == raw.hash {
            if let Some(content) = surfaces.content(&id) {
                contents.insert(id, content.clone());
            }
            continue;
        }

        let draw_refs: Vec<_> = group.indices.iter().map(|&i| &frame.text_draws[i]).collect();
        let draws = draw_refs.as_slice();
        let base_key = surfaces.raw_identity(&id).unwrap_or(raw.hash);

        let has_image_glyph = draws.iter().any(|draw| draw.image.is_some());
        if let Some(gpu_text) = text_gpu.as_mut() {
            let base_ready = gpu_text.accepts_base(
                matches!(&layer.texture, TextureRef::Asset(key) if gpu.asset_id(key) == Some(raw.tex.id)),
            );
            if base_ready && !has_image_glyph && layout.is_none() && raw.is_identity() && !draws.is_empty() {
                let mut placements: Vec<crate::core::GlyphPlacement> = Vec::new();
                let mut collected = true;
                let mut gpu_glyphs = 0u32;
                let mut gpu_missing = 0usize;
                for draw in draws {
                    match text.collect_glyphs_skipping_missing(draw) {
                        Ok((mut items, missing)) => {
                            gpu_missing = gpu_missing.saturating_add(missing);
                            let passes = draw.composite_passes().max(1) as usize;
                            gpu_glyphs = gpu_glyphs.saturating_add((items.len() / passes) as u32);
                            placements.append(&mut items);
                        }
                        Err(reason) => {
                            if tuning.text_gpu_debug {
                                log::warn!(
                                    target: "yu-render",
                                    "[text-gpu] collect failed layer={} err={reason} \
                                     bytes={} set={:?} bno={:?} font_no={:?}",
                                    id.display(),
                                    String::from_utf8_lossy(&draw.bytes),
                                    draw.set,
                                    draw.bno,
                                    draw.style.font_no
                                );
                            }
                            collected = false;
                            break;
                        }
                    }
                }
                if gpu_missing > 0 {
                    merge_text_stats(
                        acc,
                        crate::core::TextPaintStats {
                            missing: gpu_missing,
                            ..crate::core::TextPaintStats::default()
                        },
                    );
                }
                if collected && !placements.is_empty() {
                    let identity = text_gpu_identity(revision, signature, raw.hash, base_key);
                    if let Some(target) = gpu_text.cached(&id, identity) {
                        merge_text_stats(
                            acc,
                            crate::core::TextPaintStats {
                                draws: draws.len(),
                                glyphs: gpu_glyphs as usize,
                                ..crate::core::TextPaintStats::default()
                            },
                        );
                        gpu_stats.cached += 1;
                        let content = finish_content(surfaces, target, dims.0, dims.1, raw.display, Some(raw.bilinear));
                        surfaces.set_text_content(&id, content.clone(), raw.clone());
                        surfaces.note_text_baked(&id, revision, signature, raw.hash);
                        contents.insert(id.clone(), content);
                        continue;
                    }
                    match gpu_text.build(ctx, surfaces, &id, identity, Rc::clone(&raw.tex), &placements) {
                        Ok((target, jobs)) => {
                            merge_text_stats(
                                acc,
                                crate::core::TextPaintStats {
                                    draws: draws.len(),
                                    glyphs: gpu_glyphs as usize,
                                    ..crate::core::TextPaintStats::default()
                                },
                            );
                            gpu_stats.layers += 1;
                            for job in jobs {
                                gpu_stats.glyphs += u64::from(job.glyphs);
                                gpu_stats.draws += u64::from(job.draw_count);
                                text_jobs.push(job);
                            }
                            let content =
                                finish_content(surfaces, target, dims.0, dims.1, raw.display, Some(raw.bilinear));
                            surfaces.set_text_content(&id, content.clone(), raw.clone());
                            surfaces.note_text_baked(&id, revision, signature, raw.hash);
                            contents.insert(id.clone(), content);
                            continue;
                        }
                        Err(reason) => {
                            if tuning.text_gpu_debug {
                                log::warn!(
                                    target: "yu-render",
                                    "[text-gpu] fallback layer={} reason={reason} \
                                     draws={} glyphs={} raw={}x{}",
                                    id.display(),
                                    draws.len(),
                                    gpu_glyphs,
                                    raw.width,
                                    raw.height
                                );
                            }
                            gpu_stats.fallback += 1;
                        }
                    }
                } else {
                    if tuning.text_gpu_debug {
                        let why = if !base_ready {
                            "generated_base"
                        } else if has_image_glyph {
                            "image_glyph"
                        } else if layout.is_some() {
                            "layout"
                        } else if !raw.is_identity() {
                            "raw_not_identity"
                        } else if draws.is_empty() {
                            "no_draws"
                        } else if !collected {
                            "collect_failed"
                        } else {
                            "no_placements"
                        };
                        log::warn!(
                            target: "yu-render",
                            "[text-gpu] skip layer={} reason={why} \
                             draws={} glyphs={} raw={}x{}",
                            id.display(),
                            draws.len(),
                            gpu_glyphs,
                            raw.width,
                            raw.height
                        );
                    }
                    gpu_stats.fallback += 1;
                }
            }
        }
        let images = text_images_for_draws(textures, draws);

        let image_missing = draws.iter().any(|draw| {
            draw.image
                .as_ref()
                .is_some_and(|image| !images.contains_key(&image.asset))
        });
        let image_draws = draws.iter().filter(|draw| draw.image.is_some()).count();
        if image_draws > 0 {
            log::debug!(
                target: "yu-render",
                "[text-image] layer={} draws={} image_draws={} assets={}",
                id.display(),
                draws.len(),
                image_draws,
                images.len()
            );
        }
        // Skip even the base cache lookup on a hit or a valid append. Resolving a
        // transformed base can otherwise force a synchronous GPU readback.
        let resolve_base = |text: &mut TextComposer| {
            let cpu_started = std::time::Instant::now();
            let result = if let Some(hit) = text.cached_base(&id, base_key) {
                Ok(hit)
            } else if let Some(asset) = asset_identity_base(ctx, layers, textures, gpu, targets, bases, &id, &raw) {
                text.store_base(&id, base_key, Rc::clone(&asset));
                Ok(asset)
            } else {
                content_cpu(ctx, layers, textures, contents, &id, &raw).map(|(texture, info)| {
                    if info.readbacks > 0 {
                        log::debug!(
                            target: "yu-render",
                            "[text-base] layer={} raw={}x{} base_key={:#x} raw_hash={:#x} readback={}us",
                            id.display(),
                            raw.width,
                            raw.height,
                            base_key,
                            raw.hash,
                            info.readback_us
                        );
                    }
                    cpu_info.readback_us = cpu_info.readback_us.saturating_add(info.readback_us);
                    cpu_info.readbacks = cpu_info.readbacks.saturating_add(info.readbacks);
                    cpu_info.asset_us = cpu_info.asset_us.saturating_add(info.asset_us);
                    cpu_info.asset_bytes = cpu_info.asset_bytes.saturating_add(info.asset_bytes);
                    let texture = Rc::new(texture);
                    text.store_base(&id, base_key, Rc::clone(&texture));
                    texture
                })
            };
            cpu_base_us =
                cpu_base_us.saturating_add(u64::try_from(cpu_started.elapsed().as_micros()).unwrap_or(u64::MAX));
            result
        };
        let composed =
            text.compose_layer_with_base(&id, revision, raw.hash, dims, draws, layout, &images, resolve_base);
        let (composed, stats) = match composed {
            Ok(value) => value,
            Err(reason) => {
                note_text_diag(acc, format!("text.layer_base: {reason}"));
                continue;
            }
        };
        if image_draws > 0 {
            log::debug!(
                target: "yu-render",
                "[text-image] composed={} draws={} glyphs={} missing={} diags={:?}",
                composed.is_some(),
                stats.draws,
                stats.glyphs,
                stats.missing,
                stats.diags
            );
        }
        merge_text_stats(acc, stats);
        let Some(composed) = composed else {
            if !image_missing {
                surfaces.note_text_baked(&id, revision, signature, raw.hash);
            }
            continue;
        };

        let existing = text_uploads.layers.get(&id).map(|(hash, tex)| (*hash, Rc::clone(tex)));
        let old_upload = existing.as_ref().map(|(_, tex)| tex.id);

        let (tex, cache_hash): (Rc<TexRef>, Option<u64>) = match existing {
            Some((hash, tex))
                if hash == composed.hash
                    && tex.width == composed.texture.width
                    && tex.height == composed.texture.height =>
            {
                (tex, None)
            }
            Some((hash, tex))
                if composed.dirty.is_some()
                    && composed.prev_hash == Some(hash)
                    && tex.width == composed.texture.width
                    && tex.height == composed.texture.height =>
            {
                let rect = composed.dirty.expect("dirty checked above");
                let stride = composed.texture.width as usize * 4;
                let offset = rect.y0 as usize * stride + rect.x0 as usize * 4;
                let width = rect.x1 - rect.x0;
                let height = rect.y1 - rect.y0;
                ctx.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &tex.texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d {
                            x: rect.x0,
                            y: rect.y0,
                            z: 0,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    &composed.texture.rgba[offset..],
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(stride as u32),
                        rows_per_image: Some(height),
                    },
                    wgpu::Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                (tex, Some(composed.hash))
            }
            _ => {
                let id_upload = match gpu.upload(
                    ctx,
                    composed.texture.width,
                    composed.texture.height,
                    &composed.texture.rgba,
                    "text layer",
                ) {
                    Ok(id) => id,
                    Err(diag) => {
                        note_text_diag(acc, format!("text.layer_base: {} {}", diag.code, diag.detail));
                        continue;
                    }
                };
                let uploaded = gpu.get(id_upload).expect("uploaded text texture exists");
                let tex = Rc::new(TexRef {
                    id: id_upload,
                    width: uploaded.width,
                    height: uploaded.height,
                    texture: uploaded.texture.clone(),
                    view: uploaded.view.clone(),
                });

                if let Some(old_id) = old_upload {
                    gpu.remove(old_id, pipelines);
                }
                (tex, Some(composed.hash))
            }
        };
        if let Some(hash) = cache_hash {
            text_uploads.layers.insert(id.clone(), (hash, Rc::clone(&tex)));
        }
        let content = finish_content(surfaces, tex, dims.0, dims.1, raw.display, None);
        surfaces.set_text_content(&id, content.clone(), raw.clone());
        if !image_missing {
            surfaces.note_text_baked(&id, revision, signature, raw.hash);
        }
        contents.insert(id, content);
    }
    (cpu_base_us, cpu_info, gpu_stats)
}

fn image_signature(image: &ImageOp, source: u64, source2: u64, source3: u64) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    fnv_bytes(&mut hash, image.action.name().as_bytes());
    for value in [image.x, image.y, image.x2, image.y2, image.sx, image.sy] {
        fnv_mix(&mut hash, value.map_or(u64::MAX, f64::to_bits));
    }
    for value in [&image.set, &image.set2] {
        fnv_mix(
            &mut hash,
            value
                .as_ref()
                .and_then(|value| value.as_int())
                .map_or(u64::MAX, |value| value as u64),
        );
    }
    fnv_mix(&mut hash, source);
    fnv_mix(&mut hash, source2);
    fnv_mix(&mut hash, source3);
    fnv_mix(&mut hash, u64::from(image.region_from_fixed));

    fnv_mix(&mut hash, image.source_alpha as u16 as u64);
    fnv_mix(&mut hash, image.target_alpha as u16 as u64);
    hash
}

fn content_region(content: &Content) -> (i64, i64, i64, i64) {
    let w = content.tex.width as f32;
    let h = content.tex.height as f32;
    let x0 = (content.uv[0] * w).round() as i64;
    let y0 = (content.uv[1] * h).round() as i64;
    let x1 = ((content.uv[2] * w).round() as i64 - 1).max(x0);
    let y1 = ((content.uv[3] * h).round() as i64 - 1).max(y0);
    (x0, y0, x1, y1)
}

fn source_asset_key<'a>(frame: &'a CompositorFrame, id: &LayerId) -> Option<&'a [u8]> {
    let layer = frame.layers.iter().find(|layer| &layer.id == id)?;
    match &layer.texture {
        TextureRef::Asset(key) if !key.is_empty() => Some(key.as_slice()),
        _ => None,
    }
}

fn fnv_mix(hash: &mut u64, value: u64) {
    *hash ^= value;
    *hash = hash.wrapping_mul(0x100_0000_01b3);
}

fn fnv_bytes(hash: &mut u64, bytes: &[u8]) {
    for byte in bytes {
        fnv_mix(hash, u64::from(*byte));
    }
}

fn base_token(
    frame: &CompositorFrame,
    targets: &TargetSet,
    layers: &FxHashMap<&LayerId, &Layer>,
    id: &LayerId,
    fallback: Option<&TextureRef>,
) -> u64 {
    base_token_of(frame, targets, id, layers.get(id).copied(), fallback)
}

fn base_token_of(
    frame: &CompositorFrame,
    targets: &TargetSet,
    id: &LayerId,
    layer: Option<&yu_gfx::Layer>,
    fallback: Option<&TextureRef>,
) -> u64 {
    let _ = frame;
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    fnv_bytes(&mut hash, id.as_bytes());

    fnv_mix(&mut hash, layer.map_or(256, |layer| layer.alpha as u16 as u64));

    let live = layer
        .map(|layer| &layer.texture)
        .filter(|texture| !matches!(texture, TextureRef::None));
    let texture = match (live, fallback) {
        (Some(live), Some(fallback)) if *live != *fallback => Some(fallback),
        (Some(live), _) => Some(live),
        (None, fallback) => fallback,
    };
    match texture {
        Some(TextureRef::Movie { asset, frame }) => {
            fnv_mix(&mut hash, 6);
            fnv_bytes(&mut hash, asset);
            fnv_mix(&mut hash, u64::from(*frame));
        }
        Some(TextureRef::Asset(key)) => {
            fnv_mix(&mut hash, 1);
            fnv_bytes(&mut hash, key);
        }
        Some(TextureRef::SolidBlack1x1) => {
            fnv_mix(&mut hash, 2);
            if let Some(px) = layer.and_then(|layer| layer.fill) {
                fnv_mix(&mut hash, 7);
                for b in px {
                    fnv_mix(&mut hash, u64::from(b));
                }
            }
        }
        Some(TextureRef::Snapshot(copy_id)) => {
            fnv_mix(&mut hash, 3);
            fnv_mix(&mut hash, copy_id.0);

            let snapshot_tex = targets
                .snapshot(*copy_id)
                .map(|target| target.id)
                .or_else(|| targets.snapshot_content(*copy_id).map(|content| content.tex.id));
            fnv_mix(&mut hash, snapshot_tex.unwrap_or(0));
        }
        Some(TextureRef::Offscreen(group)) => {
            fnv_mix(&mut hash, 4);
            fnv_bytes(&mut hash, group.as_bytes());
            fnv_mix(&mut hash, targets.offscreen(group).map_or(0, |target| target.id));
        }
        Some(TextureRef::None) | None => fnv_mix(&mut hash, 5),
    }
    hash
}

#[cfg(test)]
mod effect_tests {
    use super::*;

    #[test]
    fn diffusion_seed_matches_msvc_stream() {
        let mut seed = 1_u32;
        for n in 0..=65536 {
            assert_eq!(diffusion_seed(n), seed);
            seed = seed.wrapping_mul(0x343fd).wrapping_add(0x269ec3);
        }
        for n in [1 << 25, 1 << 31, u32::MAX] {
            let next = diffusion_seed(n).wrapping_mul(0x343fd).wrapping_add(0x269ec3);
            assert_eq!(next, diffusion_seed(n.wrapping_add(1)));
        }
    }

    #[cfg(feature = "backend-soft")]
    #[test]
    #[ignore = "requires a GPU adapter"]
    fn transform_matches_cpu_every_pixel() {
        use crate::soft::imagefilters::{apply_blur, apply_diffusion};
        let ctx = GpuContext::new(&crate::wgpu::DeviceOptions {
            backends: Some(wgpu::Backends::all()),
            ..Default::default()
        })
        .expect("GPU adapter");
        let mut surfaces = LayerSurfaces::new();
        let mut pipelines = PipelineCache::new(&ctx).unwrap();
        pipelines.ensure_transform_pipeline(&ctx).unwrap();
        for (w, h) in [(17, 13), (20, 18), (1, 9), (8, 1), (1, 1)] {
            let mut expected = Texture {
                width: w,
                height: h,
                rgba: (0..w * h * 4).map(|i| (i * 73 + i / 3) as u8).collect(),
            };
            let base = surfaces.acquire(&ctx, w, h, "source").unwrap();
            ctx.queue.write_texture(
                base.texture.as_image_copy(),
                &expected.rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 4),
                    rows_per_image: Some(h),
                },
                base.texture.size(),
            );
            let pair = [
                surfaces.acquire(&ctx, w, h, "front").unwrap(),
                surfaces.acquire(&ctx, w, h, "back").unwrap(),
            ];
            let mut current = Rc::clone(&base);
            let mut index = 0;
            for kind in ["diffusion", "blur"] {
                let mut encoder = ctx.device.create_command_encoder(&Default::default());
                let mut pass = |mode, radius, params| {
                    let bind = pipelines
                        .create_transform_bind_group_n(&ctx, &current.view, [mode, radius, 0, 0], [0.0; 4], params)
                        .unwrap();
                    let dest = &pair[index];
                    let mut render = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &dest.view,
                            depth_slice: None,
                            resolve_target: None,
                            ops: wgpu::Operations::default(),
                        })],
                        ..Default::default()
                    });
                    render.set_pipeline(pipelines.transform_pipeline().unwrap());
                    render.set_bind_group(0, &bind, &[]);
                    render.draw(0..3, 0..1);
                    current = Rc::clone(dest);
                    index ^= 1;
                };
                if kind == "diffusion" {
                    let mut blocks = 421;
                    let mut seed = diffusion_seed(blocks);
                    apply_diffusion(&mut expected, 8, &mut seed);
                    if w > 1 && h > 1 {
                        for it in 0..4 {
                            let nx = (w - it) / 2;
                            for dir in 0..2 {
                                pass(20, 0, [dir, it, diffusion_seed(blocks), nx]);
                                blocks += nx * (h / 2);
                            }
                        }
                    }
                    assert_eq!(seed, diffusion_seed(blocks));
                } else {
                    apply_blur(&mut expected, 3, false);
                    if w > 1 {
                        pass(10, 3, [0; 4]);
                    }
                    if h > 1 || w == 1 {
                        pass(11, 3, [0; 4]);
                    }
                }
                ctx.queue.submit([encoder.finish()]);
                let actual = crate::wgpu::readback::read_texture(&ctx, &current.texture, w, h).unwrap();
                assert_eq!(actual.rgba.len(), expected.rgba.len());
                for (i, (a, b)) in actual
                    .rgba
                    .chunks_exact(4)
                    .zip(expected.rgba.chunks_exact(4))
                    .enumerate()
                {
                    assert_eq!(a, b, "{kind} {w}x{h} at pixel {i}");
                }
            }
        }
    }
}

#[cfg(test)]
mod text_group_tests {
    use super::*;
    use yu_format::Codec;
    use yu_gfx::{TextDraw, TextFlagsSource, TextGlyph, TextLayoutFrame, TextStyle, Viewport};

    fn frame_with_draws(id: &LayerId, count: usize) -> CompositorFrame {
        let mut frame = CompositorFrame::new(0, Viewport::new(1024, 768));
        frame.text_draws = (0..count)
            .map(|i| TextDraw {
                target: id.clone(),
                bytes: b"draw".to_vec(),
                codec: Codec::Cp932,
                x: i as i64,
                y: 0,
                style: TextStyle::default(),
                set: 0,
                bno: None,
                image: None,
            })
            .collect();
        frame
    }

    #[test]
    fn text_group_signature_tracks_arc_layout_and_dimensions() {
        let id = LayerId::new(b"T".to_vec());
        let mut frame = frame_with_draws(&id, 3);
        let mut groups = TextGroups::default();
        let signature = |groups: &mut TextGroups, frame: &CompositorFrame| {
            let layout = groups.prepare(frame);
            groups.targets[&id].signature((32, 16), layout)
        };
        let before = signature(&mut groups, &frame);
        assert_eq!(signature(&mut groups, &frame), before);
        assert_ne!(groups.targets[&id].signature((32, 17), None), before);
        Arc::make_mut(&mut frame.text_draws)[0].codec = Codec::Gbk;
        let changed = signature(&mut groups, &frame);
        assert_ne!(changed, before);
        let other = LayerId::new(b"U".to_vec());
        Arc::make_mut(&mut frame.text_draws)[1].target = other.clone();
        let split = signature(&mut groups, &frame);
        assert_ne!(split, changed);
        assert_eq!(groups.targets[&id].indices, [0, 2]);
        assert_eq!(groups.targets[&other].indices, [1]);

        let glyph = TextGlyph {
            bytes: b"A".as_slice().into(),
            codec: Codec::Cp932,
            full: false,
            x: 0,
            y: 0,
            width: 8,
            height: 16,
            style: Default::default(),
            draw_mode: 0,
            bno: 0,
        };
        frame.text_layout = Some(TextLayoutFrame {
            target: Some(id.clone()),
            origin: (0, 0),
            style: TextStyle::default(),
            glyphs: vec![glyph.clone()].into(),
            line_height: 16,
            chars: 1,
            flags_source: TextFlagsSource::TextFlag,
        });
        let single = signature(&mut groups, &frame);
        assert_ne!(single, split);
        frame.text_layout.as_mut().unwrap().glyphs.push(glyph);
        let pair = signature(&mut groups, &frame);
        assert_ne!(pair, single);
        assert_eq!(pair, signature(&mut TextGroups::default(), &frame));
        let layout = frame.text_layout.as_mut().unwrap();
        let mut edited: Vec<_> = layout.glyphs.iter().cloned().collect();
        edited[0].x += 1;
        layout.glyphs = edited.into();
        let moved = signature(&mut groups, &frame);
        assert_ne!(moved, pair);
        assert_eq!(moved, signature(&mut TextGroups::default(), &frame));
        frame.text_layout.as_mut().unwrap().style.rotation += 1;
        assert_ne!(signature(&mut groups, &frame), moved);
        frame.text_layout = None;
        assert_eq!(signature(&mut groups, &frame), split);
    }

    #[test]
    #[ignore = "CPU microbenchmark for repeated immutable draw lists, no GPU required"]
    fn text_group_cost() {
        use std::hint::black_box;
        let id = LayerId::new(b"T".to_vec());
        let frame = frame_with_draws(&id, 256);
        for reuse in [false, true] {
            let mut groups = TextGroups::default();
            groups.prepare(&frame);
            let start = std::time::Instant::now();
            for _ in 0..2_000 {
                if !reuse {
                    groups.source = None;
                }
                let layout = groups.prepare(black_box(&frame));
                black_box(groups.targets[&id].signature((1024, 768), layout));
            }
            eprintln!(
                "text draw groups, 256 draws × 2000, reuse={reuse}: {:?}",
                start.elapsed()
            );
        }
    }
}
