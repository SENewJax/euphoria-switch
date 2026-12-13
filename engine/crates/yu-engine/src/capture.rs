use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;
use std::sync::Arc;

use yu_gfx::{CompositorFrame, CopyId, CopySource, GfxState, Layer, LayerCapture, Op, SizeU32, TextureRef};
use yu_log::Diag;
use yu_render::soft::{png, scale_region, SoftRenderer, Surface, Texture, TextureStore};
use yu_rt::event::CapturedImage;
use yu_vfs::SharedMem;

pub struct GfxCapture {
    soft: SoftRenderer,

    last_screen: Option<Arc<Surface>>,

    overlay: SharedMem,

    seen: BTreeSet<CopyId>,

    pixels: BTreeMap<CopyId, Rc<Texture>>,

    wanted: BTreeSet<CopyId>,

    source: Option<Box<dyn yu_render::core::SnapshotSource>>,

    eager: bool,

    pub missing_pixels: u64,

    pub snapshot_replays: u64,
}

impl GfxCapture {
    pub fn new(textures: TextureStore, overlay: SharedMem) -> Self {
        Self {
            soft: SoftRenderer::new(textures),
            last_screen: None,
            overlay,
            seen: BTreeSet::new(),
            pixels: BTreeMap::new(),
            wanted: BTreeSet::new(),
            source: None,

            eager: true,
            missing_pixels: 0,
            snapshot_replays: 0,
        }
    }

    pub fn observe(&mut self, frame: &CompositorFrame) -> Vec<CopyId> {
        self.retain_live(frame);
        if !self.eager {
            self.wanted.retain(|id| !self.pixels.contains_key(id));
            return self.wanted.iter().copied().collect();
        }

        let mut fresh = Vec::new();
        for pass in &frame.passes {
            for op in &pass.ops {
                let Op::Copy(copy) = op else { continue };
                if copy.status != yu_gfx::OpStatus::Executable {
                    continue;
                }
                if self.seen.insert(copy.id) {
                    fresh.push(copy.id);
                }
            }
        }
        if fresh.is_empty() && self.wanted.is_empty() {
            return Vec::new();
        }
        self.pixels.retain(|id, _| self.seen.contains(id));
        self.wanted.retain(|id| !self.pixels.contains_key(id));
        for id in &self.wanted {
            if !fresh.contains(id) {
                fresh.push(*id);
            }
        }
        fresh
    }

    fn retain_live(&mut self, frame: &CompositorFrame) {
        let live: BTreeSet<CopyId> = frame
            .passes
            .iter()
            .flat_map(|pass| pass.ops.iter())
            .filter_map(|op| match op {
                Op::Copy(copy) => Some(copy.id),
                _ => None,
            })
            .chain(frame.layers.iter().filter_map(|layer| match &layer.texture {
                TextureRef::Snapshot(id) => Some(*id),
                _ => None,
            }))
            .collect();
        self.seen.retain(|id| live.contains(id));
        self.pixels.retain(|id, _| live.contains(id));
        self.wanted.retain(|id| live.contains(id));
    }

    pub fn insert_mirror(&mut self, id: CopyId, width: u32, height: u32, rgba: Vec<u8>) {
        self.wanted.remove(&id);
        self.pixels.insert(id, Rc::new(Texture { width, height, rgba }));
    }
}

impl GfxCapture {
    pub fn set_source(&mut self, source: Box<dyn yu_render::core::SnapshotSource>) {
        self.source = Some(source);
    }

    pub fn set_eager(&mut self, eager: bool) {
        self.eager = eager;
    }

    pub fn set_last_screen(&mut self, screen: Option<Arc<Surface>>) {
        self.last_screen = screen;
    }

    fn screen_pixels(&mut self) -> Option<Arc<Surface>> {
        self.source
            .as_mut()
            .and_then(|source| source.read_screen())
            .map(Arc::new)
            .or_else(|| self.last_screen.clone())
    }

    fn screen_frame_for(&mut self, id: CopyId, state: &GfxState) -> Option<Rc<Texture>> {
        let mut current = id;
        for _ in 0..8 {
            let copy = state
                .copies()
                .iter()
                .rev()
                .find(|copy| copy.id == current && copy.status == yu_gfx::OpStatus::Executable)?;
            match &copy.source {
                CopySource::Screen(_) => {
                    let screen = self.screen_pixels()?;
                    return Some(Rc::new(Texture {
                        width: screen.width,
                        height: screen.height,
                        rgba: screen.rgba.clone(),
                    }));
                }
                CopySource::Layer(_) => {
                    current = match copy.source_texture.as_ref()? {
                        TextureRef::Snapshot(prev) => *prev,
                        _ => return None,
                    };
                }
                _ => return None,
            }
        }
        None
    }

    fn snapshot_pixels(&mut self, id: CopyId) -> Option<Rc<Texture>> {
        if let Some(mirror) = self.pixels.get(&id) {
            return Some(Rc::clone(mirror));
        }
        let surface = self.source.as_mut()?.read(id)?;
        let mirror = Rc::new(Texture {
            width: surface.width,
            height: surface.height,
            rgba: surface.rgba,
        });
        self.pixels.insert(id, Rc::clone(&mirror));
        Some(mirror)
    }

    fn chain_snapshot(&mut self, id: CopyId, state: &GfxState) -> Option<Rc<Texture>> {
        const MAX_DEPTH: usize = 8;
        let mut chain: Vec<&yu_gfx::CopyOp> = Vec::new();
        let mut current = id;
        let mut base: Option<Rc<Texture>> = None;
        for _ in 0..MAX_DEPTH {
            let copy = state
                .copies()
                .iter()
                .rev()
                .find(|copy| copy.id == current && copy.status == yu_gfx::OpStatus::Executable)?;

            if !copy.texts.is_empty() {
                return None;
            }
            let source = copy.source_texture.as_ref()?;
            chain.push(copy);
            match source {
                TextureRef::Snapshot(prev) => {
                    if let Some(pixels) = self.snapshot_pixels(*prev) {
                        base = Some(pixels);
                        break;
                    }

                    if let Some(pixels) = self.screen_frame_for(*prev, state) {
                        base = Some(pixels);
                        break;
                    }
                    current = *prev;
                }
                TextureRef::Asset(key) => {
                    base = Some(self.soft.textures_mut().resolve_shared(key).ok()?);
                    break;
                }
                TextureRef::Movie { asset, frame } => {
                    base = Some(self.soft.textures_mut().resolve_movie_shared(asset, *frame).ok()?);
                    break;
                }
                TextureRef::SolidBlack1x1 => {
                    base = Some(Rc::new(Texture::solid_black_1x1()));
                    break;
                }
                TextureRef::None | TextureRef::Offscreen(_) => return None,
            }
        }
        let mut base = base?;
        for copy in chain.into_iter().rev() {
            let (x0, y0, x1, y1) = copy.region.resolve(base.width, base.height);
            let cx0 = x0.max(0);
            let cy0 = y0.max(0);
            let cx1 = x1.min(i64::from(base.width) - 1);
            let cy1 = y1.min(i64::from(base.height) - 1);
            let width = (cx1 - cx0 + 1).max(0) as u32;
            let height = (cy1 - cy0 + 1).max(0) as u32;
            if width == 0 || height == 0 || width > base.width || height > base.height {
                return None;
            }
            base = Rc::new(crop_texture(&base, cx0 as u32, cy0 as u32, width, height));
        }
        self.pixels.insert(id, Rc::clone(&base));
        Some(base)
    }

    fn screen_for_replay(&mut self, frame: &CompositorFrame) -> Option<Arc<Surface>> {
        // The software replay only consults last_screen for screen copies with
        // no frozen scene. A group copy instead renders its own offscreen pass.
        if frame.passes.iter().flat_map(|pass| &pass.ops).any(|op| {
            matches!(op, Op::Copy(copy) if copy.source.is_screen()
                && copy.status == yu_gfx::OpStatus::Executable
                && !frame.screen_snapshots.contains_key(&copy.id))
        }) {
            self.screen_pixels()
        } else {
            None
        }
    }

    fn replay_snapshot(&mut self, id: CopyId, state: &GfxState) -> Option<Rc<Texture>> {
        let frame = state.frame();
        let screen = self.screen_for_replay(&frame);
        self.soft.set_last_screen(screen);
        self.soft.render_frame(&frame);
        let Some(surface) = self.soft.snapshot_surface(id) else {
            log::warn!(
                target: "yu-engine",
                "[caption] soft replay did not materialize snapshot {}",
                id.0
            );
            return None;
        };
        let mirror = Rc::new(Texture {
            width: surface.width,
            height: surface.height,
            rgba: surface.rgba.clone(),
        });
        self.pixels.insert(id, Rc::clone(&mirror));
        self.snapshot_replays += 1;
        Some(mirror)
    }
}

impl LayerCapture for GfxCapture {
    fn capture(&mut self, state: &GfxState, id: &[u8]) -> Result<Option<CapturedImage>, Diag> {
        self.soft.textures_mut().begin_frame();
        let parsed = yu_gfx::path::normalize(id, None, false);
        let Some(layer) = state.layer(&parsed.path) else {
            return Ok(None);
        };
        let texture = layer.texture.clone();

        if matches!(texture, TextureRef::None | TextureRef::Offscreen(_)) {
            return Ok(None);
        }

        let size = intended_size(state, layer);
        let surface = match &texture {
            TextureRef::Snapshot(copy_id) => {
                let mirror = self
                    .snapshot_pixels(*copy_id)
                    .or_else(|| self.chain_snapshot(*copy_id, state))
                    .or_else(|| self.screen_frame_for(*copy_id, state))
                    .or_else(|| self.replay_snapshot(*copy_id, state));
                if mirror.is_none() {
                    self.wanted.insert(*copy_id);
                    self.missing_pixels += 1;
                    log::warn!(
                        target: "yu-engine",
                        "[caption] snapshot {} pixels not materialized (readback + replay failed); deferred",
                        copy_id.0
                    );
                }
                mirror.map(|mirror| Surface {
                    width: mirror.width,
                    height: mirror.height,
                    rgba: mirror.rgba.clone(),
                })
            }
            TextureRef::Asset(key) => self.soft.textures_mut().resolve(key).ok().map(|texture| Surface {
                width: texture.width,
                height: texture.height,
                rgba: texture.rgba.clone(),
            }),
            TextureRef::Movie { asset, frame } => {
                self.soft
                    .textures_mut()
                    .resolve_movie(asset, *frame)
                    .ok()
                    .map(|texture| Surface {
                        width: texture.width,
                        height: texture.height,
                        rgba: texture.rgba.clone(),
                    })
            }
            TextureRef::SolidBlack1x1 => {
                let traces: Vec<String> = state
                    .copies()
                    .iter()
                    .filter(|copy| {
                        copy.dest == parsed.path || copy.source.layer().is_some_and(|source| *source == parsed.path)
                    })
                    .map(|copy| {
                        format!(
                            "id={} kind={:?} status={:?} source={:?} src_tex={:?} region={:?}",
                            copy.id.0, copy.kind, copy.status, copy.source, copy.source_texture, copy.region
                        )
                    })
                    .collect();
                log::warn!(
                    target: "yu-engine",
                    "[caption] SAVE[ID] target {} is the 1x1 black placeholder \
                     (COPY missing?) layer_texture={:?} copies[{}]={:?}",
                    parsed.path.display(),
                    texture,
                    traces.len(),
                    traces
                );
                Some(Surface::new(1, 1, [0, 0, 0, 255]))
            }
            TextureRef::None | TextureRef::Offscreen(_) => None,
        };
        let surface = surface.map(|surface| match size {
            Some((width, height))
                if width > 1 && height > 1 && (width != surface.width || height != surface.height) =>
            {
                let src = Texture {
                    width: surface.width,
                    height: surface.height,
                    rgba: surface.rgba,
                };
                let region = (0, 0, i64::from(src.width) - 1, i64::from(src.height) - 1);
                let scaled = scale_region(&src, width, height, Some(region), true);
                Surface {
                    width: scaled.width,
                    height: scaled.height,
                    rgba: scaled.rgba,
                }
            }
            _ => surface,
        });
        Ok(surface.map(|surface| CapturedImage {
            width: surface.width,
            height: surface.height,
            rgba: surface.rgba,
        }))
    }

    fn restore(&mut self, state: &mut GfxState, id: &[u8], image: &CapturedImage) -> Result<bool, Diag> {
        if image.rgba.len() != image.len_bytes() || image.len_bytes() == 0 {
            return Ok(false);
        }
        let surface = Surface {
            width: image.width,
            height: image.height,
            rgba: image.rgba.clone(),
        };
        let png = png::png_bytes(&surface).map_err(|e| {
            yu_gfx::error::recoverable(
                yu_gfx::error::code::INFO_UNSUPPORTED,
                format!("LOAD[ID] thumbnail PNG encode failed: {e}"),
            )
        })?;
        let key = synthetic_key(&png);
        self.overlay.insert(&key, png).map_err(|d| {
            yu_gfx::error::recoverable(
                yu_gfx::error::code::INFO_UNSUPPORTED,
                format!("LOAD[ID] thumbnail write to the composite asset overlay failed: {d}"),
            )
        })?;
        let parsed = yu_gfx::path::normalize(id, None, false);
        Ok(state.set_layer_asset(
            &parsed.path,
            key,
            SizeU32 {
                width: image.width,
                height: image.height,
            },
        ))
    }
}

#[derive(Clone)]
pub struct SharedCapture(pub Rc<std::cell::RefCell<GfxCapture>>);

impl SharedCapture {
    pub fn set_source(&mut self, source: Box<dyn yu_render::core::SnapshotSource>) {
        self.0.borrow_mut().set_source(source);
    }

    pub fn set_eager(&mut self, eager: bool) {
        self.0.borrow_mut().set_eager(eager);
    }

    pub fn set_last_screen(&self, screen: Option<Arc<Surface>>) {
        self.0.borrow_mut().set_last_screen(screen);
    }
}

impl LayerCapture for SharedCapture {
    fn capture(&mut self, state: &GfxState, id: &[u8]) -> Result<Option<CapturedImage>, Diag> {
        self.0.borrow_mut().capture(state, id)
    }

    fn restore(&mut self, state: &mut GfxState, id: &[u8], image: &CapturedImage) -> Result<bool, Diag> {
        self.0.borrow_mut().restore(state, id, image)
    }
}

fn crop_texture(src: &Texture, x: u32, y: u32, width: u32, height: u32) -> Texture {
    if x == 0 && y == 0 && width == src.width && height == src.height {
        return Texture {
            width,
            height,
            rgba: src.rgba.clone(),
        };
    }
    let stride = src.width as usize * 4;
    let row = width as usize * 4;
    let mut rgba = Vec::with_capacity(row * height as usize);
    for row_index in 0..height {
        let start = (y + row_index) as usize * stride + x as usize * 4;
        rgba.extend_from_slice(&src.rgba[start..start + row]);
    }
    Texture { width, height, rgba }
}

fn synthetic_key(png: &[u8]) -> Vec<u8> {
    use sha2::{Digest, Sha256};
    let digest = Sha256::digest(png);
    let mut key = b"__synth/thumb-".to_vec();
    for byte in &digest[..8] {
        key.extend_from_slice(format!("{byte:02x}").as_bytes());
    }
    key.extend_from_slice(b".png");
    key
}

fn intended_size(state: &GfxState, layer: &Layer) -> Option<(u32, u32)> {
    fn usable(size: SizeU32) -> Option<(u32, u32)> {
        (size.width > 1 || size.height > 1).then_some((size.width, size.height))
    }
    if let Some(size) = layer.image_size().and_then(usable) {
        return Some(size);
    }
    let mut texture = layer.texture.clone();
    for _ in 0..8 {
        let TextureRef::Snapshot(copy_id) = texture else {
            break;
        };
        let Some(copy) = state.copies().iter().rev().find(|copy| copy.id == copy_id) else {
            break;
        };
        let CopySource::Layer(source) = &copy.source else {
            break;
        };
        let Some(source_layer) = state.layer(source) else {
            break;
        };
        if let Some(size) = source_layer.image_size().and_then(usable) {
            return Some(size);
        }
        texture = source_layer.texture.clone();
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;
    use yu_format::yscm::{Arg as FmtArg, Command as FmtCommand, CommandTable};
    use yu_gfx::{GfxConfig, ParamTable, Viewport};
    use yu_rt::event::{ArgValue, Domain, VmEvent};
    use yu_rt::tables::YscmTable;
    use yu_rt::value::Value;
    use yu_vfs::{Codec, MemSource};

    struct FakeSource {
        calls: Rc<RefCell<u32>>,
    }

    impl yu_render::core::SnapshotSource for FakeSource {
        fn read(&mut self, id: CopyId) -> Option<Surface> {
            *self.calls.borrow_mut() += 1;
            (id.0 == 7).then(|| Surface::new(2, 2, [1, 2, 3, 255]))
        }
    }

    struct ScreenSource {
        surface: Option<Surface>,
        calls: Rc<RefCell<u32>>,
    }

    impl yu_render::core::SnapshotSource for ScreenSource {
        fn read(&mut self, _id: CopyId) -> Option<Surface> {
            None
        }

        fn read_screen(&mut self) -> Option<Surface> {
            *self.calls.borrow_mut() += 1;
            self.surface.clone()
        }
    }

    fn command(name: &str, params: &[&str]) -> FmtCommand {
        FmtCommand {
            name: name.into(),
            argc: params.len() as u8,
            args: params
                .iter()
                .map(|p| FmtArg {
                    name: (*p).into(),
                    flag: u8::from(matches!(*p, "ID" | "ID2" | "FILE")),
                    kind: 0,
                })
                .collect(),
        }
    }

    fn screen_copy_table() -> ParamTable {
        let fmt = CommandTable {
            version: 495,
            commands: vec![
                command("CG", &["ID", "IDNO", "FILE", "Z", "A", "SX", "SY"]),
                command("CGACT", &["ID", "ID2", "COPY", "COPY2"]),
            ],
            messages: Vec::new(),
            key_table: Box::new([0u8; yu_format::yscm::KEY_TABLE_BYTES]),
        };
        ParamTable::new(YscmTable::from_format(fmt).expect("synthetic yscm"))
    }

    fn slot(table: &ParamTable, cmd: &str, name: &str) -> u8 {
        table
            .params(cmd)
            .expect("command")
            .iter()
            .position(|p| p.name == name)
            .map(|i| u8::try_from(i).expect("slot"))
            .expect("param")
    }

    fn arg(table: &ParamTable, cmd: &str, name: &str, value: Value) -> ArgValue {
        ArgValue::new(slot(table, cmd, name), value)
    }

    fn call(frame: u64, name: &str, args: Vec<ArgValue>) -> VmEvent {
        VmEvent::DomainCall {
            frame,
            domain: Domain::Graphics,
            name: name.into(),
            args,
            script: None,
            pc: None,
        }
    }

    fn screen_copy_state() -> GfxState {
        let table = screen_copy_table();
        let mut config = GfxConfig::new(Viewport::new(800, 600));
        config.image_probe_order = vec![yu_gfx::ImageFormat::Png];
        let mut gfx = GfxState::new(table.clone(), config);
        gfx.consume_events(&[
            VmEvent::FrameStart { frame: 1 },
            call(
                1,
                "CG",
                vec![
                    arg(&table, "CG", "ID", Value::Str(b"THUMB".to_vec())),
                    arg(&table, "CG", "FILE", Value::Str(Vec::new())),
                ],
            ),
            call(
                1,
                "CGACT",
                vec![
                    arg(&table, "CGACT", "ID", Value::Str(b":/W0/".to_vec())),
                    arg(&table, "CGACT", "ID2", Value::Str(b"THUMB".to_vec())),
                    arg(&table, "CGACT", "COPY2", Value::Int(1)),
                ],
            ),
            VmEvent::FrameEnd { frame: 1 },
        ]);
        gfx
    }

    #[test]
    fn screen_copy_prefers_backend_screen_surface() {
        let store = TextureStore::new(Box::new(MemSource::new(Codec::Cp932)), Codec::Cp932, Vec::new());
        let mut capture = GfxCapture::new(store, SharedMem::new(Codec::Cp932));
        capture.set_last_screen(Some(Arc::new(Surface::new(4, 4, [9, 8, 7, 255]))));
        let calls = Rc::new(RefCell::new(0));
        capture.set_source(Box::new(ScreenSource {
            surface: Some(Surface::new(4, 4, [200, 100, 50, 255])),
            calls: Rc::clone(&calls),
        }));
        capture.set_eager(false);

        let gfx = screen_copy_state();
        let image = capture
            .capture(&gfx, b"THUMB")
            .expect("capture")
            .expect("screen source must produce a snapshot");
        assert_eq!((image.width, image.height), (4, 4));
        assert_eq!(&image.rgba[..4], [200, 100, 50, 255]);
        assert_eq!(*calls.borrow(), 1);
    }

    #[test]
    #[ignore = "requires a graphics adapter"]
    fn static_sprite_group_reuses_pixels_until_the_asset_changes() {
        use yu_render::wgpu::WgpuRenderer;
        let mut state = GfxState::new(screen_copy_table(), GfxConfig::new(Viewport::new(16, 16)));
        let id = yu_gfx::LayerId::new(b":/W0/Group/Sprite");
        state.set_layer_asset(&id, b"sprite".to_vec(), SizeU32 { width: 4, height: 4 });
        let mut frame = state.frame();
        assert!(frame
            .passes
            .iter()
            .any(|pass| matches!(pass.target, yu_gfx::PassTarget::Offscreen(_))));
        let store = TextureStore::new(Box::new(MemSource::new(Codec::Cp932)), Codec::Cp932, Vec::new());
        let mut gpu = WgpuRenderer::new(store).unwrap();
        let mut prior = None;
        for rgba in [[255, 1, 2, 255], [5, 240, 9, 255]] {
            gpu.textures_mut().insert_rgba(b"sprite", 4, 4, rgba.repeat(16));
            let first = gpu.render_frame(&frame).unwrap();
            frame.frame += 1;
            let cached = gpu.render_frame(&frame).unwrap();
            assert!(first.stats.draw_calls > cached.stats.draw_calls);
            assert_eq!(first.surface, cached.surface);
            assert_ne!(prior.as_ref(), Some(&first.surface));
            prior = Some(first.surface);
        }
        gpu.reset();
        let restored = gpu.render_frame(&frame).unwrap();
        assert_eq!(prior.as_ref(), Some(&restored.surface));
    }

    #[test]
    fn streaming_screen_replay_reads_only_missing_screen_pixels() {
        let store = TextureStore::new(Box::new(MemSource::new(Codec::Cp932)), Codec::Cp932, Vec::new());
        let mut capture = GfxCapture::new(store, SharedMem::new(Codec::Cp932));
        let mut frame = screen_copy_state().frame();
        frame.screen_snapshots.clear();
        let fallback = Arc::new(Surface::new(4, 4, [9, 8, 7, 255]));
        capture.set_last_screen(Some(Arc::clone(&fallback)));
        assert!(Arc::ptr_eq(&capture.screen_for_replay(&frame).unwrap(), &fallback));
        let calls = Rc::new(RefCell::new(0));
        let exact = Surface::new(4, 4, [200, 100, 50, 255]);
        capture.set_source(Box::new(ScreenSource {
            surface: Some(exact.clone()),
            calls: Rc::clone(&calls),
        }));
        assert_eq!(*capture.screen_for_replay(&frame).unwrap(), exact);
        for op in frame.passes.iter_mut().flat_map(|pass| &mut pass.ops) {
            if let Op::Copy(copy) = op {
                copy.source = CopySource::Group(yu_gfx::LayerId::new(b":/W0/G/"));
            }
        }
        assert!(capture.screen_for_replay(&frame).is_none());
        assert_eq!(*calls.borrow(), 1);
    }

    #[test]
    fn snapshot_source_reads_on_demand_and_caches() {
        let store = TextureStore::new(Box::new(MemSource::new(Codec::Cp932)), Codec::Cp932, Vec::new());
        let mut capture = GfxCapture::new(store, SharedMem::new(Codec::Cp932));
        let calls = Rc::new(RefCell::new(0));
        capture.set_source(Box::new(FakeSource {
            calls: Rc::clone(&calls),
        }));
        capture.set_eager(false);

        let first = capture.snapshot_pixels(CopyId(7)).expect("source read");
        assert_eq!((first.width, first.height), (2, 2));
        assert_eq!(first.rgba, Surface::new(2, 2, [1, 2, 3, 255]).rgba);
        assert_eq!(*calls.borrow(), 1, "first read is on demand");

        let second = capture.snapshot_pixels(CopyId(7)).expect("cached");
        assert_eq!(Rc::ptr_eq(&first, &second), true);
        assert_eq!(*calls.borrow(), 1, "the second read must hit the cache");

        assert!(capture.snapshot_pixels(CopyId(8)).is_none());
        assert_eq!(*calls.borrow(), 2, "an unknown snapshot queries the port only once");
    }
}
