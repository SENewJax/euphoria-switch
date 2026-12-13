//! wotlk-nx: a wgpu-hal backend on deko3d, the Switch's native GPU API (docs/SWITCH-RENDER.md).
//!
//! On `target_os = "horizon"` this module is compiled as `gles` (see `lib.rs`), so wgpu-core and wgpu see the GL
//! backend and nothing above wgpu-hal changes. The map from WebGPU to deko3d follows nx-mod/dawn-nx's deko3d backend
//! (branch `switch-deko3d`, `src/dawn/native/deko3d`).
//!
//! What works: device, queue, fences, buffers, textures and views, the swapchain, render passes, copies, and
//! (untested on the console yet) shaders through naga and uam, pipelines, bind groups, samplers and draws.
//! Queries and acceleration structures are stubs.
#![cfg(not(test))]
#![allow(unused_variables)]

use wgpu_hal as hal;
use wgpu_types as wgt;

macro_rules! impl_dyn_resource {
    ($($type:ty),*) => {
        $(
            impl wgpu_hal::DynResource for $type {
                fn as_any(&self) -> &dyn core::any::Any {
                    self
                }
                fn as_any_mut(&mut self) -> &mut dyn core::any::Any {
                    self
                }
            }
        )*
    };
}
use core::{ffi::c_void, ops::Range, ptr, time::Duration};
use std::boxed::Box;
use std::string::String;
use std::sync::Arc;
use std::vec::Vec;

use parking_lot::Mutex;

use hal::TlasInstance;

mod buffer;
mod command;
mod conv;
#[allow(
    dead_code,
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unsafe_op_in_unsafe_fn,
    unused_qualifications,
    clippy::all
)]
mod ffi;
mod pipeline;

pub use buffer::Buffer;
pub use command::{CommandBuffer, CommandEncoder};
use ffi::*;
pub use pipeline::{
    BindGroup, BindGroupLayout, ComputePipeline, PipelineLayout, RenderPipeline, Sampler, ShaderModule,
};

#[link(name = "nx")]
unsafe extern "C" {
    fn nwindowGetDefault() -> *mut c_void;
}

/// Size of the zero-filled block buffer clears copy from.
const ZEROS_SIZE: u32 = 64 * 1024;
/// Command memory added to an encoder at a time.
const COMMAND_MEMORY_SIZE: u32 = 256 * 1024;
/// Shader code memory.
const CODE_MEMORY_SIZE: u32 = 32 << 20;
/// Descriptor set sizes: one image descriptor per sampled or storage view, one sampler descriptor per sampler.
const MAX_IMAGES: u32 = 8192;
const MAX_SAMPLERS: u32 = 2048;
/// The driver's own uniform buffer: the first instance at 0, push constants at 256 (pipeline.rs).
const DRIVER_UBO_SIZE: u32 = 256;

/// Live objects that own memory blocks, for finding what keeps the device alive at exit ([`live_objects`]).
pub(crate) mod live {
    use core::sync::atomic::AtomicIsize;
    pub static BUFFERS: AtomicIsize = AtomicIsize::new(0);
    pub static TEXTURES: AtomicIsize = AtomicIsize::new(0);
    pub static ENCODERS: AtomicIsize = AtomicIsize::new(0);
    pub static SWAPCHAINS: AtomicIsize = AtomicIsize::new(0);
    pub static DEVICES: AtomicIsize = AtomicIsize::new(0);
}

/// What a stretch of frames cost, logged every `stats::FRAMES` presents: whether the CPU or the GPU holds the frame
/// rate back (time blocked acquiring an image is time the GPU was behind), and what the backend did meanwhile.
pub(crate) mod stats {
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub static BLOCKS: AtomicU64 = AtomicU64::new(0);
    pub static RING_WAITS: AtomicU64 = AtomicU64::new(0);
    pub static SUBMITS: AtomicU64 = AtomicU64::new(0);
    pub static SUBMIT_TICKS: AtomicU64 = AtomicU64::new(0);
    pub static ACQUIRE_TICKS: AtomicU64 = AtomicU64::new(0);
    pub static FRAME_WAIT_TICKS: AtomicU64 = AtomicU64::new(0);
    static PIPELINES: AtomicU64 = AtomicU64::new(0);
    static PIPELINE_TICKS: AtomicU64 = AtomicU64::new(0);
    static PRESENTS: AtomicU64 = AtomicU64::new(0);
    static STARTED: AtomicU64 = AtomicU64::new(0);
    pub const FRAMES: u64 = 300;

    /// The system counter, 19.2 MHz.
    pub fn ticks() -> u64 {
        let t: u64;
        unsafe { core::arch::asm!("mrs {}, cntpct_el0", out(reg) t) };
        t
    }

    pub fn ms(ticks: u64) -> f64 {
        ticks as f64 / 19_200.0
    }

    pub fn pipeline(started: u64) {
        PIPELINES.fetch_add(1, Relaxed);
        PIPELINE_TICKS.fetch_add(ticks() - started, Relaxed);
    }

    static HUD_FPS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
    static HUD_GPU: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
    static HUD_STARTED: AtomicU64 = AtomicU64::new(0);
    const HUD_FRAMES: u64 = 15;

    pub fn frame_rate() -> (f32, f32) {
        (
            f32::from_bits(HUD_FPS.load(Relaxed)),
            f32::from_bits(HUD_GPU.load(Relaxed)),
        )
    }

    pub fn present(shared: &super::Shared) {
        let now = ticks();
        let n = PRESENTS.fetch_add(1, Relaxed) + 1;
        let timing_on = super::PASS_TIMING.load(Relaxed);
        if n % HUD_FRAMES == 0 {
            let span = now - HUD_STARTED.swap(now, Relaxed);
            if n > HUD_FRAMES {
                let gpu = if timing_on {
                    shared.timing.lock().take_hud_ticks() as f32 * 625.0 / 384.0 / 1e6 / HUD_FRAMES as f32
                } else {
                    0.0
                };
                HUD_FPS.store(((HUD_FRAMES as f64 * 1000.0 / ms(span)) as f32).to_bits(), Relaxed);
                HUD_GPU.store(gpu.to_bits(), Relaxed);
            }
        }
        if n == 1 {
            STARTED.store(now, Relaxed);
            if timing_on {
                shared.timing.lock().summary(1.0);
            }
            log::info!(
                "deko3d: first present: {} pipelines made in {:.0} ms, {} blocks made",
                PIPELINES.swap(0, Relaxed),
                ms(PIPELINE_TICKS.swap(0, Relaxed)),
                BLOCKS.swap(0, Relaxed),
            );
            return;
        }
        if n % FRAMES != 1 {
            return;
        }
        let span = now - STARTED.swap(now, Relaxed);
        let frames = FRAMES as f64;
        log::info!(
            "deko3d: {:.1} fps ({:.1} ms a frame): {:.1} ms acquiring, {:.1} ms waiting for the frame before, {:.1} ms submitting ({:.1} submits) a frame; {} blocks made, {} ring waits, {} pipelines made in {:.0} ms",
            frames * 1000.0 / ms(span),
            ms(span) / frames,
            ms(ACQUIRE_TICKS.swap(0, Relaxed)) / frames,
            ms(FRAME_WAIT_TICKS.swap(0, Relaxed)) / frames,
            ms(SUBMIT_TICKS.swap(0, Relaxed)) / frames,
            SUBMITS.swap(0, Relaxed) as f64 / frames,
            BLOCKS.swap(0, Relaxed),
            RING_WAITS.swap(0, Relaxed),
            PIPELINES.swap(0, Relaxed),
            ms(PIPELINE_TICKS.swap(0, Relaxed)),
        );
        if timing_on {
            log::info!("deko3d: {}", shared.timing.lock().summary(frames));
        }
    }
}

/// What still owns deko3d memory: buffers, textures, encoders, swapchains, devices.
pub fn live_objects() -> String {
    use core::sync::atomic::Ordering::Relaxed;
    format!(
        "buffers {} textures {} encoders {} swapchains {} devices {}",
        live::BUFFERS.load(Relaxed),
        live::TEXTURES.load(Relaxed),
        live::ENCODERS.load(Relaxed),
        live::SWAPCHAINS.load(Relaxed),
        live::DEVICES.load(Relaxed)
    )
}

/// Counts one live object of a kind while it lives.
#[derive(Debug)]
pub(crate) struct Counted(&'static core::sync::atomic::AtomicIsize);

impl Counted {
    pub(crate) fn new(c: &'static core::sync::atomic::AtomicIsize) -> Self {
        c.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        Counted(c)
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.0.fetch_sub(1, core::sync::atomic::Ordering::Relaxed);
    }
}

pub(crate) fn align_up(value: u64, alignment: u64) -> u64 {
    (value + alignment - 1) & !(alignment - 1)
}

/// A memory block of `size` bytes (a multiple of `DK_MEMBLOCK_ALIGNMENT`).
pub(crate) unsafe fn mem_block(device: DkDevice, size: u32, flags: u32) -> Option<DkMemBlock> {
    let mut maker = unsafe { core::mem::zeroed::<DkMemBlockMaker>() };
    unsafe { dkMemBlockMakerDefaults(&mut maker, device, size) };
    maker.flags = flags;
    stats::BLOCKS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
    let mem_block = unsafe { dkMemBlockCreate(&maker) };
    (!mem_block.is_null()).then_some(mem_block)
}

unsafe extern "C" fn debug_callback(
    _user: *mut c_void,
    context: *const core::ffi::c_char,
    result: DkResult,
    message: *const core::ffi::c_char,
) {
    let text = |p: *const core::ffi::c_char| {
        if p.is_null() {
            String::new()
        } else {
            unsafe { core::ffi::CStr::from_ptr(p) }.to_string_lossy().into_owned()
        }
    };
    log::error!("deko3d {}: {:?} {}", text(context), result, text(message));
}

#[derive(Clone, Debug)]
pub struct Api;

#[derive(Debug)]
pub struct Instance;

#[cfg(target_os = "horizon")]
pub fn into_wgpu_instance(instance: Instance) -> wgpu::Instance {
    unsafe { wgpu::Instance::from_hal::<Api>(instance) }
}
#[derive(Debug)]
pub struct Adapter;

/// Shader code memory, filled from the start. Code is never freed.
// TODO(wotlk-nx): recycle the code of destroyed pipelines.
#[derive(Debug)]
struct CodeMemory {
    mem_block: DkMemBlock,
    used: u32,
}

impl CodeMemory {
    /// Loads a one-program DKSH file: the control section stays on the CPU, the code goes to code memory.
    fn load(&mut self, dksh: &[u8]) -> Option<Box<DkShader>> {
        let word = |i: usize| -> Option<u32> { Some(u32::from_le_bytes(dksh.get(i * 4..i * 4 + 4)?.try_into().ok()?)) };
        let [magic, _, control, code, _, programs] = [word(0)?, word(1)?, word(2)?, word(3)?, word(4)?, word(5)?];
        if magic != 0x4853_4B44 || programs != 1 || control as usize + code as usize > dksh.len() {
            log::error!("deko3d: not a one-program DKSH ({} bytes)", dksh.len());
            return None;
        }
        let offset = align_up(self.used as u64, DK_SHADER_CODE_ALIGNMENT as u64) as u32;
        if offset as u64 + code as u64 > (CODE_MEMORY_SIZE - DK_SHADER_CODE_UNUSABLE_SIZE) as u64 {
            log::error!("deko3d: shader code memory full");
            return None;
        }
        unsafe {
            let dst = dkMemBlockGetCpuAddr(self.mem_block).cast::<u8>().add(offset as usize);
            ptr::copy_nonoverlapping(dksh.as_ptr().add(control as usize), dst, code as usize);
        }
        self.used = offset + code;
        let mut maker = unsafe { core::mem::zeroed::<DkShaderMaker>() };
        unsafe { dkShaderMakerDefaults(&mut maker, self.mem_block, offset) };
        maker.control = dksh.as_ptr().cast();
        maker.programId = 0;
        let mut shader = Box::new(unsafe { core::mem::zeroed::<DkShader>() });
        unsafe { dkShaderInitialize(&mut *shader, &maker) };
        Some(shader)
    }
}

/// The image and sampler descriptor sets every command buffer binds, with free lists.
#[derive(Debug)]
struct Descriptors {
    images: DkMemBlock,
    samplers: DkMemBlock,
    free_images: Vec<u32>,
    free_samplers: Vec<u32>,
}

impl Descriptors {
    fn new_image(&mut self, view: &DkImageView, load_store: bool) -> Option<u32> {
        let i = self.free_images.pop()?;
        unsafe {
            let d = dkMemBlockGetCpuAddr(self.images)
                .cast::<DkImageDescriptor>()
                .add(i as usize);
            dkImageDescriptorInitialize(d, view, load_store, false);
        }
        Some(i)
    }
    fn new_sampler(&mut self, m: &DkSampler) -> Option<u32> {
        let i = self.free_samplers.pop()?;
        unsafe {
            let d = dkMemBlockGetCpuAddr(self.samplers)
                .cast::<DkSamplerDescriptor>()
                .add(i as usize);
            dkSamplerDescriptorInitialize(d, m);
        }
        Some(i)
    }
}

/// What the device and its queue share: deko3d's device, the one queue, a block of zeros for clears, shader code
/// memory, the descriptor sets and the driver's uniform buffer.
#[derive(Debug)]
pub(crate) struct Shared {
    pub(crate) device: DkDevice,
    queue: DkQueue,
    /// A deko3d queue is not thread-safe, and wgpu calls acquire, submit and present from whichever thread asks. It
    /// holds the GPFIFO entries submitted since the GPU was last idle (`Queue::submit`).
    queue_lock: Mutex<QueueState>,
    zeros: DkMemBlock,
    code: Mutex<CodeMemory>,
    descriptors: Mutex<Descriptors>,
    ubo: DkMemBlock,
    /// Small buffers' memory (buffer.rs).
    buffers: Mutex<buffer::Pool>,
    /// The passes' GPU timestamps (`Timing`).
    timing: Mutex<Timing>,
    _counted: Counted,
}

unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

impl Shared {
    /// The queue for this thread alone; says so once if another thread had it.
    fn lock_queue(&self) -> parking_lot::MutexGuard<'_, QueueState> {
        static TOLD: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);
        self.queue_lock.try_lock().unwrap_or_else(|| {
            if !TOLD.swap(true, core::sync::atomic::Ordering::Relaxed) {
                log::warn!("deko3d: two threads used the queue at once");
            }
            self.queue_lock.lock()
        })
    }
}

/// Everything that owns a memory block (the swapchain, encoders, buffers, textures) holds the shared state, so the
/// device goes last: deko3d refuses to destroy a device with blocks alive, and hbl cannot hand the console back to
/// the menu while a block stays mapped.
impl Drop for Shared {
    fn drop(&mut self) {
        unsafe {
            dkQueueWaitIdle(self.queue);
            dkQueueDestroy(self.queue);
            self.buffers.get_mut().destroy();
            dkMemBlockDestroy(self.timing.get_mut().memory);
            dkMemBlockDestroy(self.zeros);
            dkMemBlockDestroy(self.code.get_mut().mem_block);
            let d = self.descriptors.get_mut();
            dkMemBlockDestroy(d.images);
            dkMemBlockDestroy(d.samplers);
            dkMemBlockDestroy(self.ubo);
            dkDeviceDestroy(self.device);
        }
        log::warn!("deko3d: device destroyed");
    }
}

#[derive(Debug)]
pub struct Device {
    shared: Arc<Shared>,
}
#[derive(Debug)]
pub struct Queue {
    shared: Arc<Shared>,
}

/// The window's swapchain, made by `Surface::configure`.
#[derive(Debug)]
struct Swapchain {
    dk: DkSwapchain,
    memory: DkMemBlock,
    _shared: Arc<Shared>,
    _counted: Counted,
    images: Vec<DkImage>,
    queue: DkQueue,
    format: wgt::TextureFormat,
    size: wgt::Extent3d,
    last_frame: Option<Box<DkFence>>,
}

#[derive(Debug)]
pub struct Surface {
    window: *mut c_void,
    swapchain: Mutex<Option<Swapchain>>,
}

unsafe impl Send for Surface {}
unsafe impl Sync for Surface {}

/// A deko3d image. Views point at `image`, which is boxed so it keeps its address when the texture moves.
#[derive(Debug)]
pub struct Texture {
    image: Box<DkImage>,
    /// `None` for swapchain images, whose memory belongs to the swapchain.
    mem_block: Option<DkMemBlock>,
    _shared: Option<Arc<Shared>>,
    _counted: Option<Counted>,
    format: wgt::TextureFormat,
    samples: u32,
    /// Width and height of mip 0.
    size: (u32, u32),
    is_3d: bool,
    /// Array layers (1 for a 3D texture or one without layers).
    layers: u32,
    /// The swapchain slot of an acquired surface texture.
    slot: Option<i32>,
}

impl Texture {
    fn is_3d(&self) -> bool {
        self.is_3d
    }
}

unsafe impl Send for Texture {}
unsafe impl Sync for Texture {}

#[derive(Debug)]
pub struct TextureView {
    view: DkImageView,
    /// Index in the image descriptor set, for views that are sampled or stored to.
    descriptor: Option<u32>,
    format: wgt::TextureFormat,
    /// Size of the viewed mip level, for render passes.
    size: (u32, u32),
}

unsafe impl Send for TextureView {}
unsafe impl Sync for TextureView {}

#[derive(Debug)]
pub struct Resource;

/// One render or compute pass's GPU time: the slots of its start and end timestamps in the timing ring.
#[derive(Debug)]
pub(crate) struct PassTime {
    pub(crate) label: String,
    pub(crate) start: u32,
    pub(crate) end: u32,
}

/// The screen, held by whoever must keep frames off it: the system keyboard (a library applet) takes the display, and
/// a frame queued meanwhile is refused ("failed to enqueue buffer", which deko3d raises as a break). Acquire and
/// present wait on it, so the render thread stops at a frame boundary while the app holds it.
static SCREEN: Mutex<()> = parking_lot::const_mutex(());

pub fn screen_shown() -> bool {
    true
}

pub fn frame_rate() -> (f32, f32) {
    stats::frame_rate()
}

pub fn hold_screen() -> parking_lot::MutexGuard<'static, ()> {
    SCREEN.lock()
}

pub(crate) const PIPELINE_MARK: &str = "@";

pub(crate) static PASS_TIMING: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

pub(crate) static PIPELINE_TIMING: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

fn env_flag(name: &core::ffi::CStr) -> bool {
    unsafe extern "C" {
        fn getenv(name: *const core::ffi::c_char) -> *const core::ffi::c_char;
    }
    let value = unsafe { getenv(name.as_ptr()) };
    !value.is_null() && unsafe { core::ffi::CStr::from_ptr(value) }.to_bytes() == b"1"
}

fn pass_timing_asked() -> bool {
    env_flag(c"WOTLKNX_GPU_TIMING") || pipeline_timing_asked()
}

fn pipeline_timing_asked() -> bool {
    env_flag(c"WOTLKNX_GPU_PIPELINES")
}

/// Report slots: a frame's passes take two each, and they are read a frame or two later.
const TIMING_SLOTS: u32 = 16384;
/// deko3d's four-word report: the counter, then the GPU timestamp (dk_variable.cpp, dkCmdBufReportCounter).
const TIMING_REPORT: u32 = 16;

/// Where the passes of each frame went on the GPU: their timestamps in a CPU-readable ring, the submissions not yet
/// run (each with a fence), and per-label totals that the frame statistics print and reset.
#[derive(Debug)]
struct Timing {
    memory: DkMemBlock,
    next: u32,
    pending: Vec<(Box<DkFence>, Vec<PassTime>)>,
    totals: Vec<(String, u64)>,
    /// The passes' ticks since the overlay last read them.
    hud_ticks: u64,
}

unsafe impl Send for Timing {}

impl Timing {
    fn new(memory: DkMemBlock) -> Self {
        Timing {
            memory,
            next: 0,
            pending: Vec::new(),
            totals: Vec::new(),
            hud_ticks: 0,
        }
    }

    /// The next report slot and its GPU address.
    fn slot(&mut self) -> (u32, DkGpuAddr) {
        let slot = self.next;
        self.next = (self.next + 1) % TIMING_SLOTS;
        (
            slot,
            unsafe { dkMemBlockGetGpuAddr(self.memory) } + (slot * TIMING_REPORT) as u64,
        )
    }

    fn timestamp(&self, slot: u32) -> u64 {
        // The second word of the report; the block is CPU-uncached.
        unsafe {
            dkMemBlockGetCpuAddr(self.memory)
                .cast::<u64>()
                .add(slot as usize * 2 + 1)
                .read_volatile()
        }
    }

    /// Adds up the passes of every submission the GPU has finished.
    fn collect(&mut self) {
        let mut i = 0;
        while i < self.pending.len() {
            if unsafe { dkFenceWait(&mut *self.pending[i].0, 0) } != DkResult::DkResult_Success {
                i += 1;
                continue;
            }
            let (_, passes) = self.pending.swap_remove(i);
            for p in passes {
                let ticks = self.timestamp(p.end).saturating_sub(self.timestamp(p.start));
                if !p.label.starts_with(PIPELINE_MARK) {
                    self.hud_ticks += ticks;
                }
                match self.totals.iter_mut().find(|(l, _)| *l == p.label) {
                    Some((_, t)) => *t += ticks,
                    None => self.totals.push((p.label, ticks)),
                }
            }
        }
        // A ring slot is reused after TIMING_SLOTS reports: submissions that old are not read.
        if self.pending.len() > 16 {
            self.pending.drain(..self.pending.len() - 16);
        }
    }

    fn take_hud_ticks(&mut self) -> u64 {
        core::mem::take(&mut self.hud_ticks)
    }

    /// The costliest passes, in GPU ms a frame, and the sum of all; the totals start again.
    fn summary(&mut self, frames: f64) -> String {
        let ms = |ticks: u64| ticks as f64 * 625.0 / 384.0 / 1e6 / frames;
        let mut totals = core::mem::take(&mut self.totals);
        totals.sort_by(|a, b| b.1.cmp(&a.1));
        let (pipelines, passes): (Vec<_>, Vec<_>) = totals.iter().partition(|(l, _)| l.starts_with(PIPELINE_MARK));
        let sum: u64 = passes.iter().map(|(_, t)| t).sum();
        let mut out = format!("GPU {:.2} ms a frame in passes:", ms(sum));
        for (label, ticks) in passes.iter().take(10) {
            out += &format!(" {label} {:.2}", ms(*ticks));
        }
        out += "; pipelines:";
        for (label, ticks) in pipelines.iter().take(12) {
            out += &format!(" {} {:.2}", &label[PIPELINE_MARK.len()..], ms(*ticks));
        }
        out
    }
}

/// The GPFIFO entries in the GPU's ring, as far as the CPU knows: added at each submission, acquire and present,
/// and given back as the fences after them pass. Counting only up until a wait for idle stalled the CPU every few
/// frames (the ring budget filled with work long done).
#[derive(Debug, Default)]
struct QueueState {
    in_flight: u32,
    /// Added since the last fence.
    unfenced: u32,
    fenced: std::collections::VecDeque<(Box<DkFence>, u32)>,
}

unsafe impl Send for QueueState {}

impl QueueState {
    fn add(&mut self, entries: u32) {
        self.in_flight += entries;
        self.unfenced += entries;
    }

    /// A fence signalled after everything added so far.
    fn fenced(&mut self, fence: Box<DkFence>) {
        self.fenced.push_back((fence, core::mem::take(&mut self.unfenced)));
    }

    /// Gives back the entries of every fence the GPU has passed.
    fn reclaim(&mut self) {
        while let Some((fence, entries)) = self.fenced.front_mut() {
            if unsafe { dkFenceWait(&mut **fence, 0) } != DkResult::DkResult_Success {
                break;
            }
            self.in_flight = self.in_flight.saturating_sub(*entries);
            self.fenced.pop_front();
        }
    }

    /// The GPU is idle: nothing is in its ring.
    fn idle(&mut self) {
        self.in_flight = 0;
        self.unfenced = 0;
        self.fenced.clear();
    }
}

/// GPFIFO entries the GPU's ring holds (libnx's GPFIFO_QUEUE_SIZE) less a margin, and what deko3d adds to a flush
/// besides the lists (its cache invalidation and a processing barrier, gpu_base.cpp).
const RING_BUDGET: u32 = 1536;
const FLUSH_ENTRIES: u32 = 4;

/// Fence values, each signalled by a deko3d fence after a submission.
#[derive(Debug, Default)]
struct Pending {
    completed: hal::FenceValue,
    in_flight: std::collections::VecDeque<(hal::FenceValue, Box<DkFence>)>,
}

#[derive(Debug)]
pub struct Fence {
    state: Mutex<Pending>,
}

unsafe impl Send for Fence {}
unsafe impl Sync for Fence {}

impl Fence {
    /// Retires every fence that has signalled, in order, and returns the last value reached.
    fn poll(&self) -> hal::FenceValue {
        let mut state = self.state.lock();
        while let Some((value, fence)) = state.in_flight.front_mut() {
            if unsafe { dkFenceWait(&mut **fence, 0) } != DkResult::DkResult_Success {
                break;
            }
            let value = *value;
            state.completed = state.completed.max(value);
            state.in_flight.pop_front();
        }
        state.completed
    }
}

type DeviceResult<T> = Result<T, hal::DeviceError>;

impl hal::Api for Api {
    const VARIANT: wgt::Backend = wgt::Backend::Gl;

    type Instance = Instance;
    type Surface = Surface;
    type Adapter = Adapter;
    type Device = Device;

    type Queue = Queue;
    type CommandEncoder = CommandEncoder;
    type CommandBuffer = CommandBuffer;

    type Buffer = Buffer;
    type Texture = Texture;
    type SurfaceTexture = Texture;
    type TextureView = TextureView;
    type Sampler = Sampler;
    type QuerySet = Resource;
    type Fence = Fence;
    type AccelerationStructure = Resource;
    type PipelineCache = Resource;
    type RayTracingPipeline = Resource;

    type BindGroupLayout = BindGroupLayout;
    type BindGroup = BindGroup;
    type PipelineLayout = PipelineLayout;
    type ShaderModule = ShaderModule;
    type RenderPipeline = RenderPipeline;
    type ComputePipeline = ComputePipeline;
}

impl_dyn_resource!(
    Adapter,
    BindGroup,
    BindGroupLayout,
    ComputePipeline,
    PipelineLayout,
    RenderPipeline,
    Sampler,
    ShaderModule,
    Buffer,
    CommandBuffer,
    CommandEncoder,
    Device,
    Fence,
    Instance,
    Queue,
    Resource,
    Surface,
    Texture,
    TextureView
);

impl hal::DynAccelerationStructure for Resource {}
impl hal::DynRayTracingPipeline for Resource {}
impl hal::DynBindGroup for BindGroup {}
impl hal::DynBindGroupLayout for BindGroupLayout {}
impl hal::DynBuffer for Buffer {}
impl hal::DynCommandBuffer for CommandBuffer {}
impl hal::DynFence for Fence {}
impl hal::DynPipelineCache for Resource {}
impl hal::DynPipelineLayout for PipelineLayout {}
impl hal::DynQuerySet for Resource {}
impl hal::DynRenderPipeline for RenderPipeline {}
impl hal::DynSampler for Sampler {}
impl hal::DynShaderModule for ShaderModule {}
impl hal::DynSurfaceTexture for Texture {}
impl hal::DynTexture for Texture {}
impl hal::DynTextureView for TextureView {}

impl core::borrow::Borrow<dyn hal::DynTexture> for Texture {
    fn borrow(&self) -> &dyn hal::DynTexture {
        self
    }
}

impl hal::Instance for Instance {
    type A = Api;

    unsafe fn init(desc: &hal::InstanceDescriptor) -> Result<Self, hal::InstanceError> {
        Ok(Instance)
    }
    /// The Switch has one window, libnx's default `NWindow`; an Android NDK handle can name another.
    unsafe fn create_surface(
        &self,
        _display_handle: raw_window_handle::RawDisplayHandle,
        window_handle: raw_window_handle::RawWindowHandle,
    ) -> Result<Surface, hal::InstanceError> {
        let window = match window_handle {
            raw_window_handle::RawWindowHandle::AndroidNdk(h) => h.a_native_window.as_ptr(),
            _ => unsafe { nwindowGetDefault() },
        };
        Ok(Surface {
            window,
            swapchain: Mutex::new(None),
        })
    }
    unsafe fn enumerate_adapters(&self, _surface_hint: Option<&Surface>) -> Vec<hal::ExposedAdapter<Api>> {
        vec![hal::ExposedAdapter {
            adapter: Adapter,
            info: adapter_info(),
            features: FEATURES,
            capabilities: capabilities(),
        }]
    }
}

pub fn adapter_info() -> wgt::AdapterInfo {
    wgt::AdapterInfo {
        name: String::from("NVIDIA Tegra X1 (deko3d)"),
        vendor: 0x10de,
        device: 0,
        device_type: wgt::DeviceType::IntegratedGpu,
        driver: String::from("deko3d"),
        driver_info: String::from("yu-backend-deko3d"),
        backend: wgt::Backend::Gl,
        device_pci_bus_id: String::new(),
        subgroup_min_size: 1,
        subgroup_max_size: 1,
        transient_saves_memory: None,
        limit_bucket: None,
    }
}

// No INDIRECT_FIRST_INSTANCE: the first instance reaches shaders through the driver's uniform buffer, which an
// indirect draw does not update.
// TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES: Bevy requires it on the GL backend; texture_format_capabilities reports
// what each format does. The rest are what Maxwell and this backend do.
const FEATURES: wgt::Features = wgt::Features::TEXTURE_COMPRESSION_BC
    .union(wgt::Features::DEPTH32FLOAT_STENCIL8)
    .union(wgt::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    .union(wgt::Features::FLOAT32_FILTERABLE)
    .union(wgt::Features::RG11B10UFLOAT_RENDERABLE)
    .union(wgt::Features::DEPTH_CLIP_CONTROL);

/// Maxwell's limits as deko3d exposes them, within WebGPU's defaults where those are lower.
fn capabilities() -> hal::Capabilities {
    let limits = wgt::Limits {
        max_texture_dimension_1d: 16384,
        max_texture_dimension_2d: 16384,
        max_texture_dimension_3d: 2048,
        max_texture_array_layers: 2048,
        // deko3d: 16 uniform buffers, 32 textures and 16 storage buffers per stage.
        max_uniform_buffers_per_shader_stage: 14,
        max_storage_buffers_per_shader_stage: 16,
        max_sampled_textures_per_shader_stage: 32,
        max_samplers_per_shader_stage: 32,
        max_storage_textures_per_shader_stage: 8,
        max_vertex_buffers: 16,
        max_vertex_attributes: 32,
        max_uniform_buffer_binding_size: 64 * 1024,
        max_buffer_size: 1 << 30,
        max_storage_buffer_binding_size: 1 << 30,
        min_uniform_buffer_offset_alignment: 256,
        min_storage_buffer_offset_alignment: 32,
        ..wgt::Limits::default()
    };
    let mut downlevel = wgt::DownlevelCapabilities::default();
    downlevel.flags.remove(wgt::DownlevelFlags::INDIRECT_EXECUTION);
    hal::Capabilities {
        limits,
        alignments: hal::Alignments {
            buffer_copy_offset: wgt::BufferSize::new(4).unwrap(),
            buffer_copy_pitch: wgt::BufferSize::new(4).unwrap(),
            uniform_bounds_check_alignment: wgt::BufferSize::new(16).unwrap(),
            raw_tlas_instance_size: 0,
            ray_tracing_scratch_buffer_alignment: 1,
            ray_tracing_pipeline_data_offset_alignment: 1,
            ray_tracing_pipeline_group_data_alignment: 1,
            ray_tracing_pipeline_group_data_size: 0,
        },
        downlevel,
        cooperative_matrix_properties: Vec::new(),
        ray_tracing_invocation_reorder_mode: wgt::RayTracingInvocationReorderMode::None,
    }
}

/// Formats the swapchain can present.
const SURFACE_FORMATS: [wgt::TextureFormat; 2] = [wgt::TextureFormat::Rgba8UnormSrgb, wgt::TextureFormat::Rgba8Unorm];

impl Surface {
    unsafe fn release(&self) {
        if let Some(c) = self.swapchain.lock().take() {
            let mut q = c._shared.lock_queue();
            q.idle();
            unsafe {
                dkQueueWaitIdle(c.queue);
                dkSwapchainDestroy(c.dk);
                dkMemBlockDestroy(c.memory);
            }
        }
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        unsafe { self.release() };
    }
}

/// Records commands into a one-off list, runs it and waits for the GPU: for the start's few frames and set-up, never
/// a frame's work.
unsafe fn run_once(shared: &Shared, record: impl FnOnce(DkCmdBuf)) {
    const SIZE: u32 = DK_MEMBLOCK_ALIGNMENT;
    let Some(memory) = (unsafe {
        mem_block(
            shared.device,
            SIZE,
            DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached,
        )
    }) else {
        return;
    };
    let mut maker = unsafe { core::mem::zeroed::<DkCmdBufMaker>() };
    unsafe { dkCmdBufMakerDefaults(&mut maker, shared.device) };
    let cmd = unsafe { dkCmdBufCreate(&maker) };
    if !cmd.is_null() {
        unsafe {
            dkCmdBufAddMemory(cmd, memory, 0, SIZE);
            record(cmd);
            let list = dkCmdBufFinishList(cmd);
            let mut q = shared.lock_queue();
            dkQueueSubmitCommands(shared.queue, list);
            dkQueueWaitIdle(shared.queue);
            q.idle();
            dkCmdBufDestroy(cmd);
        }
    }
    unsafe { dkMemBlockDestroy(memory) };
}

unsafe fn fill_start(shared: &Shared, images: &[DkImage], extent: wgt::Extent3d) {
    unsafe {
        run_once(shared, |cmd| {
            let (width, height) = (extent.width, extent.height);
            let mut write_all = core::mem::zeroed::<DkColorWriteState>();
            dkColorWriteStateDefaults(&mut write_all);
            dkCmdBufBindColorWriteState(cmd, &write_all);
            dkCmdBufSetScissors(
                cmd,
                0,
                &DkScissor {
                    x: 0,
                    y: 0,
                    width,
                    height,
                },
                1,
            );
            for image in images {
                let mut view = core::mem::zeroed::<DkImageView>();
                dkImageViewDefaults(&mut view, image);
                dkCmdBufBindRenderTarget(cmd, &view, ptr::null());
                dkCmdBufClearColorFloat(cmd, 0, DkColorMask_RGBA, 0.0, 0.0, 0.0, 1.0);
            }
        })
    }
}

impl hal::Surface for Surface {
    type A = Api;

    unsafe fn configure(&self, device: &Device, config: &hal::SurfaceConfiguration) -> Result<(), hal::SurfaceError> {
        unsafe { self.release() };
        let dk = device.shared.device;
        let format = conv::dk_format(config.format).ok_or(hal::SurfaceError::Other("format"))?;

        let mut maker = unsafe { core::mem::zeroed::<DkImageLayoutMaker>() };
        unsafe { dkImageLayoutMakerDefaults(&mut maker, dk) };
        maker.flags = DkImageFlags_UsageRender | DkImageFlags_UsagePresent | DkImageFlags_HwCompression;
        maker.format = format;
        maker.dimensions = [config.extent.width, config.extent.height, 1];
        let mut layout = unsafe { core::mem::zeroed::<DkImageLayout>() };
        unsafe { dkImageLayoutInitialize(&mut layout, &maker) };
        let alignment = unsafe { dkImageLayoutGetAlignment(&layout) } as u64;
        let size = align_up(unsafe { dkImageLayoutGetSize(&layout) }, alignment.max(1));

        let count = (config.maximum_frame_latency + 1).clamp(2, 3);
        let total = align_up(size * count as u64, DK_MEMBLOCK_ALIGNMENT as u64);
        let total = u32::try_from(total).map_err(|_| hal::SurfaceError::Outdated)?;
        let memory = unsafe { mem_block(dk, total, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image) }
            .ok_or(hal::SurfaceError::Device(hal::DeviceError::OutOfMemory))?;

        let mut images = vec![unsafe { core::mem::zeroed::<DkImage>() }; count as usize];
        for (i, image) in images.iter_mut().enumerate() {
            unsafe { dkImageInitialize(image, &layout, memory, (i as u64 * size) as u32) };
        }
        unsafe { fill_start(&device.shared, &images, config.extent) };
        unsafe extern "C" {
            fn wotlknx_release_start_screen();
        }
        unsafe { wotlknx_release_start_screen() };
        let pointers: Vec<*const DkImage> = images.iter().map(ptr::from_ref).collect();
        let mut sm = unsafe { core::mem::zeroed::<DkSwapchainMaker>() };
        unsafe { dkSwapchainMakerDefaults(&mut sm, dk, self.window, pointers.as_ptr(), count) };
        let swapchain = unsafe { dkSwapchainCreate(&sm) };
        if swapchain.is_null() {
            unsafe { dkMemBlockDestroy(memory) };
            return Err(hal::SurfaceError::Other("dkSwapchainCreate"));
        }
        let interval = if config.present_mode == wgt::PresentMode::Immediate {
            0
        } else {
            1
        };
        unsafe { dkSwapchainSetSwapInterval(swapchain, interval) };
        *self.swapchain.lock() = Some(Swapchain {
            dk: swapchain,
            memory,
            _shared: device.shared.clone(),
            _counted: Counted::new(&live::SWAPCHAINS),
            images,
            queue: device.shared.queue,
            format: config.format,
            size: config.extent,
            last_frame: None,
        });
        Ok(())
    }

    unsafe fn unconfigure(&self, device: &Device) {
        unsafe { self.release() };
    }

    unsafe fn acquire_texture(
        &self,
        timeout: Option<Duration>,
        fence: &Fence,
    ) -> Result<hal::AcquiredSurfaceTexture<Api>, hal::SurfaceError> {
        let guard = self.swapchain.lock();
        let c = guard.as_ref().ok_or(hal::SurfaceError::Outdated)?;
        let _screen = SCREEN.lock();
        let slot = {
            let mut q = c._shared.lock_queue();
            q.add(FLUSH_ENTRIES);
            let started = stats::ticks();
            let slot = unsafe { dkQueueAcquireImage(c.queue, c.dk) };
            stats::ACQUIRE_TICKS.fetch_add(stats::ticks() - started, core::sync::atomic::Ordering::Relaxed);
            slot
        };
        if slot < 0 {
            return Err(hal::SurfaceError::Lost);
        }
        Ok(hal::AcquiredSurfaceTexture {
            texture: Texture {
                image: Box::new(c.images[slot as usize]),
                mem_block: None,
                _shared: None,
                _counted: None,
                format: c.format,
                samples: 1,
                size: (c.size.width, c.size.height),
                is_3d: false,
                layers: 1,
                slot: Some(slot),
            },
            suboptimal: false,
        })
    }
    // deko3d cannot hand an acquired image back; the next present of that slot reuses it.
    unsafe fn discard_texture(&self, texture: Texture) {}
}

impl hal::Adapter for Adapter {
    fn get_ordered_buffer_usages(&self) -> wgt::BufferUses {
        wgt::BufferUses::empty()
    }

    fn get_ordered_texture_usages(&self) -> wgt::TextureUses {
        wgt::TextureUses::empty()
    }

    type A = Api;

    unsafe fn open(
        &self,
        features: wgt::Features,
        _limits: &wgt::Limits,
        _memory_hints: &wgt::MemoryHints,
    ) -> DeviceResult<hal::OpenDevice<Api>> {
        PASS_TIMING.store(pass_timing_asked(), core::sync::atomic::Ordering::Relaxed);
        PIPELINE_TIMING.store(pipeline_timing_asked(), core::sync::atomic::Ordering::Relaxed);
        let mut dm = unsafe { core::mem::zeroed::<DkDeviceMaker>() };
        // Depth [0, 1] and an upper-left origin: WebGPU's conventions.
        unsafe { dkDeviceMakerDefaults(&mut dm) };
        dm.cbDebug = Some(debug_callback);
        let device = unsafe { dkDeviceCreate(&dm) };
        if device.is_null() {
            return Err(hal::DeviceError::Lost);
        }
        let mut qm = unsafe { core::mem::zeroed::<DkQueueMaker>() };
        unsafe { dkQueueMakerDefaults(&mut qm, device) };
        qm.flags = DkQueueFlags_Graphics | DkQueueFlags_Compute | DkQueueFlags_HighPrio;
        let queue = unsafe { dkQueueCreate(&qm) };
        let zeros = unsafe {
            mem_block(
                device,
                ZEROS_SIZE,
                DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached | DkMemBlockFlags_ZeroFillInit,
            )
        };
        let plain = DkMemBlockFlags_CpuUncached | DkMemBlockFlags_GpuCached;
        let code = unsafe { mem_block(device, CODE_MEMORY_SIZE, plain | DkMemBlockFlags_Code) };
        let size_of_set = |n: u32, t: usize| align_up(n as u64 * t as u64, DK_MEMBLOCK_ALIGNMENT as u64) as u32;
        let images = unsafe {
            mem_block(
                device,
                size_of_set(MAX_IMAGES, core::mem::size_of::<DkImageDescriptor>()),
                plain,
            )
        };
        let samplers = unsafe {
            mem_block(
                device,
                size_of_set(MAX_SAMPLERS, core::mem::size_of::<DkSamplerDescriptor>()),
                plain,
            )
        };
        let ubo = unsafe { mem_block(device, DK_MEMBLOCK_ALIGNMENT, plain) };
        let timing = unsafe { mem_block(device, TIMING_SLOTS * TIMING_REPORT, plain) };
        let (false, Some(zeros), Some(code), Some(images), Some(samplers), Some(ubo), Some(timing)) =
            (queue.is_null(), zeros, code, images, samplers, ubo, timing)
        else {
            unsafe { dkDeviceDestroy(device) };
            return Err(hal::DeviceError::OutOfMemory);
        };
        let shared = Arc::new(Shared {
            device,
            queue,
            queue_lock: Mutex::new(QueueState::default()),
            zeros,
            code: Mutex::new(CodeMemory {
                mem_block: code,
                used: 0,
            }),
            descriptors: Mutex::new(Descriptors {
                images,
                samplers,
                free_images: (0..MAX_IMAGES).rev().collect(),
                free_samplers: (0..MAX_SAMPLERS).rev().collect(),
            }),
            ubo,
            buffers: Mutex::new(buffer::Pool::default()),
            timing: Mutex::new(Timing::new(timing)),
            _counted: Counted::new(&live::DEVICES),
        });
        Ok(hal::OpenDevice {
            device: Device { shared: shared.clone() },
            queue: Queue { shared },
        })
    }

    unsafe fn texture_format_capabilities(&self, format: wgt::TextureFormat) -> hal::TextureFormatCapabilities {
        use hal::TextureFormatCapabilities as C;
        if conv::dk_format(format).is_none() {
            return C::empty();
        }
        // What WebGPU guarantees for the format, and no more: every format Maxwell renders, stores or filters covers
        // it, and claiming more makes deko3d refuse the image (dk_image.cpp's format traits).
        use wgt::{TextureFormatFeatureFlags as F, TextureUsages as U};
        let g = format.guaranteed_format_features(FEATURES);
        let (u, f) = (g.allowed_usages, g.flags);
        let mut caps = C::empty();
        caps.set(C::SAMPLED, u.contains(U::TEXTURE_BINDING));
        caps.set(C::COPY_SRC, u.contains(U::COPY_SRC));
        caps.set(C::COPY_DST, u.contains(U::COPY_DST));
        if u.contains(U::RENDER_ATTACHMENT) {
            caps |= if format.is_depth_stencil_format() {
                C::DEPTH_STENCIL_ATTACHMENT
            } else {
                C::COLOR_ATTACHMENT
            };
        }
        caps.set(C::COLOR_ATTACHMENT_BLEND, f.contains(F::BLENDABLE));
        caps.set(C::SAMPLED_LINEAR, f.contains(F::FILTERABLE));
        caps.set(C::MULTISAMPLE_X2, f.contains(F::MULTISAMPLE_X2));
        caps.set(C::MULTISAMPLE_X4, f.contains(F::MULTISAMPLE_X4));
        caps.set(C::MULTISAMPLE_X8, f.contains(F::MULTISAMPLE_X8));
        caps.set(C::MULTISAMPLE_RESOLVE, f.contains(F::MULTISAMPLE_RESOLVE));
        caps.set(C::STORAGE_READ_ONLY, f.contains(F::STORAGE_READ_ONLY));
        caps.set(
            C::STORAGE_WRITE_ONLY,
            f.contains(F::STORAGE_WRITE_ONLY) || u.contains(U::STORAGE_BINDING),
        );
        caps.set(C::STORAGE_READ_WRITE, f.contains(F::STORAGE_READ_WRITE));
        caps
    }

    unsafe fn surface_capabilities(&self, surface: &Surface) -> Option<hal::SurfaceCapabilities> {
        Some(hal::SurfaceCapabilities {
            formats: SURFACE_FORMATS
                .iter()
                .map(|format| wgt::SurfaceFormatCapabilities {
                    format: *format,
                    color_spaces: wgt::SurfaceColorSpaces::SRGB,
                })
                .collect(),
            maximum_frame_latency: 1..=2,
            current_extent: None,
            usage: wgt::TextureUses::COLOR_TARGET | wgt::TextureUses::COPY_SRC | wgt::TextureUses::COPY_DST,
            present_modes: vec![wgt::PresentMode::Fifo, wgt::PresentMode::Immediate],
            composite_alpha_modes: vec![wgt::CompositeAlphaMode::Opaque],
        })
    }

    unsafe fn get_presentation_timestamp(&self) -> wgt::PresentationTimestamp {
        wgt::PresentationTimestamp::INVALID_TIMESTAMP
    }
}

impl hal::Queue for Queue {
    type A = Api;

    unsafe fn submit(
        &self,
        command_buffers: &[&CommandBuffer],
        surface_textures: &[&Texture],
        (fence, fence_value): (&Fence, hal::FenceValue),
    ) -> DeviceResult<()> {
        let queue = self.shared.queue;
        let mut q = self.shared.lock_queue();
        let started = stats::ticks();
        // Ring accounting is conservative until polled. Batch small submissions
        // to avoid probing an unfinished fence at every submit, even on idle menus.
        if q.fenced.len() >= 8 {
            q.reclaim();
        }
        // The GPU's ring holds 2048 GPFIFO entries, libnx's channel as many between kickoffs, and a kickoff that does
        // not fit times out (LibnxNvidiaError_Timeout, "gpu channel kickoff failed"): before a list could overrun
        // them, the GPU is let finish what it has (the wait flushes). Otherwise the submission is one flush, below:
        // each flush is a kernel call, and deko3d flushes L2 and drops the image, shader and descriptor caches at
        // every one (gpu_base.cpp).
        for cb in command_buffers {
            for &(list, entries) in &cb.lists {
                let required = entries + FLUSH_ENTRIES;
                if q.in_flight + required > RING_BUDGET {
                    // Earlier submissions may have finished while we were issuing lists.
                    q.reclaim();
                    if q.in_flight + required > RING_BUDGET {
                        unsafe { dkQueueWaitIdle(queue) };
                        q.idle();
                        stats::RING_WAITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
                    }
                }
                q.add(entries);
                unsafe { dkQueueSubmitCommands(queue, list) };
            }
        }
        q.add(FLUSH_ENTRIES);
        // The entries so far leave the GPU's ring when this fence passes (QueueState::reclaim).
        let mut through = Box::new(unsafe { core::mem::zeroed::<DkFence>() });
        unsafe { dkQueueSignalFence(queue, &mut *through, false) };
        q.fenced(through);
        let passes: Vec<PassTime> = command_buffers
            .iter()
            .flat_map(|cb| cb.passes.iter())
            .map(|p| PassTime {
                label: p.label.clone(),
                start: p.start,
                end: p.end,
            })
            .collect();
        if !passes.is_empty() {
            let mut done = Box::new(unsafe { core::mem::zeroed::<DkFence>() });
            unsafe { dkQueueSignalFence(queue, &mut *done, false) };
            self.shared.timing.lock().pending.push((done, passes));
        }
        let mut dk = Box::new(unsafe { core::mem::zeroed::<DkFence>() });
        unsafe {
            dkQueueSignalFence(queue, &mut *dk, true);
            dkQueueFlush(queue);
        }
        #[cfg(deko3d_debug)]
        {
            static SUBMISSIONS: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);
            let n = SUBMISSIONS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
            unsafe { dkQueueWaitIdle(queue) };
            q.idle();
            if unsafe { dkQueueIsInErrorState(queue) } {
                log::error!(
                    "deko3d: the GPU faulted in submission {n} ({} command buffers)",
                    command_buffers.len()
                );
                // What it ran: each buffer's passes and, with WOTLKNX_GPU_PIPELINES=1, the pipelines inside them.
                for (i, cb) in command_buffers.iter().enumerate() {
                    let labels: Vec<&str> = cb.passes.iter().map(|p| p.label.as_str()).collect();
                    log::error!(
                        "deko3d:   command buffer {i}: {} lists, spans {labels:?}",
                        cb.lists.len()
                    );
                }
            }
        }
        fence.state.lock().in_flight.push_back((fence_value, dk));
        stats::SUBMITS.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        stats::SUBMIT_TICKS.fetch_add(stats::ticks() - started, core::sync::atomic::Ordering::Relaxed);
        Ok(())
    }
    unsafe fn wait_for_idle(&self) -> DeviceResult<()> {
        let mut q = self.shared.lock_queue();
        q.idle();
        unsafe { dkQueueWaitIdle(self.shared.queue) };
        Ok(())
    }

    unsafe fn present(
        &self,
        surface: &Surface,
        texture: Texture,
        _damage_rects: &[wgt::Rect<u32>],
    ) -> Result<(), hal::SurfaceError> {
        let mut guard = surface.swapchain.lock();
        let c = guard.as_mut().ok_or(hal::SurfaceError::Outdated)?;
        let slot = texture.slot.ok_or(hal::SurfaceError::Other("not a surface texture"))?;
        let screen = SCREEN.lock();
        let mut q = c._shared.lock_queue();
        q.add(FLUSH_ENTRIES);
        unsafe { dkQueuePresentImage(c.queue, c.dk, slot) };
        q.add(FLUSH_ENTRIES);
        let mut done = Box::new(unsafe { core::mem::zeroed::<DkFence>() });
        unsafe { dkQueueSignalFence(c.queue, &mut *done, true) };
        let before = c.last_frame.replace(done);
        drop(screen);
        drop(q);
        if let Some(mut before) = before {
            let started = stats::ticks();
            unsafe { dkFenceWait(&mut *before, -1) };
            stats::FRAME_WAIT_TICKS.fetch_add(stats::ticks() - started, core::sync::atomic::Ordering::Relaxed);
        }
        if PASS_TIMING.load(core::sync::atomic::Ordering::Relaxed) {
            c._shared.timing.lock().collect();
        }
        stats::present(&c._shared);
        Ok(())
    }

    unsafe fn get_timestamp_period(&self) -> f32 {
        // A GPU report's timestamp ticks every 625/384 ns (deko3d's dkTimestampToNs).
        625.0 / 384.0
    }
}

impl hal::Device for Device {
    type A = Api;

    unsafe fn create_buffer(&self, desc: &hal::BufferDescriptor) -> DeviceResult<(Buffer, wgt::BufferAddress)> {
        let buffer = unsafe { Buffer::new(&self.shared, desc) }?;
        Ok((buffer, desc.size))
    }

    unsafe fn destroy_buffer(&self, buffer: Buffer) {
        unsafe { buffer.free() };
    }
    unsafe fn add_raw_buffer(&self, _buffer: &Buffer) {}

    unsafe fn map_buffer(&self, buffer: &Buffer, range: hal::MemoryRange) -> DeviceResult<hal::BufferMapping> {
        Ok(hal::BufferMapping {
            ptr: ptr::NonNull::new(buffer.ptr(&range)).unwrap(),
            is_coherent: true,
        })
    }
    unsafe fn unmap_buffer(&self, buffer: &Buffer) {}
    unsafe fn flush_mapped_ranges<I>(&self, buffer: &Buffer, ranges: I) {}
    unsafe fn invalidate_mapped_ranges<I>(&self, buffer: &Buffer, ranges: I) {}

    unsafe fn create_texture(&self, desc: &hal::TextureDescriptor) -> DeviceResult<Texture> {
        let dk = self.shared.device;
        let format = conv::dk_format(desc.format).ok_or(hal::DeviceError::Unexpected)?;
        let mut maker = unsafe { core::mem::zeroed::<DkImageLayoutMaker>() };
        unsafe { dkImageLayoutMakerDefaults(&mut maker, dk) };
        maker.type_ = conv::image_type(desc);
        maker.format = format;
        maker.msMode = conv::ms_mode(desc.sample_count);
        maker.mipLevels = desc.mip_level_count;
        maker.dimensions = [
            desc.size.width,
            if desc.dimension == wgt::TextureDimension::D1 {
                1
            } else {
                desc.size.height
            },
            desc.size.depth_or_array_layers,
        ];
        let render_usage =
            wgt::TextureUses::COLOR_TARGET | wgt::TextureUses::DEPTH_READ | wgt::TextureUses::DEPTH_WRITE;
        // Render usage only where the texture is drawn to: deko3d refuses it on a format it cannot render.
        if desc.usage.intersects(render_usage) {
            maker.flags |= DkImageFlags_UsageRender;
        }
        if desc.usage.intersects(
            wgt::TextureUses::STORAGE_READ_ONLY
                | wgt::TextureUses::STORAGE_WRITE_ONLY
                | wgt::TextureUses::STORAGE_READ_WRITE,
        ) {
            maker.flags |= DkImageFlags_UsageLoadStore;
        }
        // A multisample resolve (dkCmdBufResolveImage) runs on the 2D engine, which wants the flag on both images; it
        // takes no depth, compressed or 3D image (dk_image.cpp).
        if desc.usage.contains(wgt::TextureUses::COLOR_TARGET)
            && !desc.format.is_depth_stencil_format()
            && !desc.format.is_compressed()
            && desc.dimension != wgt::TextureDimension::D3
        {
            maker.flags |= DkImageFlags_Usage2DEngine;
        }
        // A sampled 2D image's tile height is the smallest that covers it. deko3d's own choice is 1.5 times its height,
        // so an image 6 to 8 rows tall gets tiles two GOBs (16 rows) tall; the copy engine that fills it and the
        // texture unit that reads it did not agree on such a tile, and every other GOB column read empty: the status
        // bars (UI-StatusBar.blp, 64x8) drew green, dark, green, dark across their four GOBs.
        if !desc.usage.intersects(render_usage) && desc.dimension == wgt::TextureDimension::D2 && desc.sample_count == 1
        {
            let (_, block_height) = desc.format.block_dimensions();
            let gobs = desc.size.height.div_ceil(block_height).div_ceil(8);
            maker.flags |= DkImageFlags_CustomTileSize;
            maker.__bindgen_anon_1.tileSize = match gobs {
                0..=1 => DkTileSize::DkTileSize_OneGob,
                2 => DkTileSize::DkTileSize_TwoGobs,
                3..=4 => DkTileSize::DkTileSize_FourGobs,
                5..=8 => DkTileSize::DkTileSize_EightGobs,
                _ => DkTileSize::DkTileSize_SixteenGobs,
            };
        }
        // Hardware compression only where the GPU renders: a render target's writes go through the compressing raster
        // path, but a sampled texture is filled by copy-engine transfers, and with the flag on one drew with chunks
        // missing (status bars, a squeezed texture sampled from its lower mips).
        if desc.usage.intersects(render_usage) {
            maker.flags |= DkImageFlags_HwCompression;
        }

        let mut layout = unsafe { core::mem::zeroed::<DkImageLayout>() };
        unsafe { dkImageLayoutInitialize(&mut layout, &maker) };
        let alignment = (unsafe { dkImageLayoutGetAlignment(&layout) } as u64).max(DK_MEMBLOCK_ALIGNMENT as u64);
        let size = align_up(unsafe { dkImageLayoutGetSize(&layout) }, alignment);
        let size = u32::try_from(size).map_err(|_| hal::DeviceError::OutOfMemory)?;
        let memory = unsafe { mem_block(dk, size, DkMemBlockFlags_GpuCached | DkMemBlockFlags_Image) }
            .ok_or(hal::DeviceError::OutOfMemory)?;
        let mut image = Box::new(unsafe { core::mem::zeroed::<DkImage>() });
        unsafe { dkImageInitialize(&mut *image, &layout, memory, 0) };
        Ok(Texture {
            image,
            mem_block: Some(memory),
            _shared: Some(self.shared.clone()),
            _counted: Some(Counted::new(&live::TEXTURES)),
            format: desc.format,
            samples: desc.sample_count,
            size: (desc.size.width, desc.size.height),
            is_3d: desc.dimension == wgt::TextureDimension::D3,
            layers: if desc.dimension == wgt::TextureDimension::D3 {
                1
            } else {
                desc.size.depth_or_array_layers
            },
            slot: None,
        })
    }
    unsafe fn destroy_texture(&self, texture: Texture) {
        if let Some(b) = texture.mem_block {
            unsafe { dkMemBlockDestroy(b) };
        }
    }
    unsafe fn add_raw_texture(&self, _texture: &Texture) {}

    unsafe fn create_texture_view(
        &self,
        texture: &Texture,
        desc: &hal::TextureViewDescriptor,
    ) -> DeviceResult<TextureView> {
        let mut view = unsafe { core::mem::zeroed::<DkImageView>() };
        unsafe { dkImageViewDefaults(&mut view, &*texture.image) };
        view.type_ = conv::view_type(desc.dimension, texture.samples > 1);
        if desc.format != texture.format {
            view.format = conv::dk_format(desc.format).ok_or(hal::DeviceError::Unexpected)?;
        }
        if desc.range.aspect == wgt::TextureAspect::StencilOnly {
            view.dsSource = DkDsSource::DkDsSource_Stencil;
        }
        let mip = desc.range.base_mip_level;
        view.mipLevelOffset = mip as u8;
        view.mipLevelCount = desc.range.mip_level_count.unwrap_or(0) as u8;
        // A layer range only on an array image (deko3d reads one on a single-layer image as an overridden type).
        if texture.layers > 1 {
            view.layerOffset = desc.range.base_array_layer as u16;
            view.layerCount = desc.range.array_layer_count.unwrap_or(0) as u16;
        }
        let (width, height) = texture.size;
        let storage = wgt::TextureUses::STORAGE_READ_ONLY
            | wgt::TextureUses::STORAGE_WRITE_ONLY
            | wgt::TextureUses::STORAGE_READ_WRITE;
        let descriptor = if desc.usage.intersects(wgt::TextureUses::RESOURCE | storage) {
            let d = self
                .shared
                .descriptors
                .lock()
                .new_image(&view, desc.usage.intersects(storage));
            Some(d.ok_or(hal::DeviceError::OutOfMemory)?)
        } else {
            None
        };
        Ok(TextureView {
            view,
            descriptor,
            format: desc.format,
            size: ((width >> mip).max(1), (height >> mip).max(1)),
        })
    }
    unsafe fn destroy_texture_view(&self, view: TextureView) {
        if let Some(d) = view.descriptor {
            self.shared.descriptors.lock().free_images.push(d);
        }
    }
    unsafe fn create_sampler(&self, desc: &hal::SamplerDescriptor) -> DeviceResult<Sampler> {
        self.new_sampler(desc)
    }
    unsafe fn destroy_sampler(&self, sampler: Sampler) {
        self.shared.descriptors.lock().free_samplers.push(sampler.descriptor);
    }

    unsafe fn create_command_encoder(
        &self,
        desc: &hal::CommandEncoderDescriptor<Queue>,
    ) -> DeviceResult<CommandEncoder> {
        let c = &self.shared;
        let d = c.descriptors.lock();
        unsafe {
            CommandEncoder::new(
                c.clone(),
                command::DeviceAddrs {
                    zeros: (dkMemBlockGetGpuAddr(c.zeros), ZEROS_SIZE),
                    images: (dkMemBlockGetGpuAddr(d.images), MAX_IMAGES),
                    samplers: (dkMemBlockGetGpuAddr(d.samplers), MAX_SAMPLERS),
                    ubo: (dkMemBlockGetGpuAddr(c.ubo), DRIVER_UBO_SIZE),
                },
            )
        }
    }

    unsafe fn create_bind_group_layout(&self, desc: &hal::BindGroupLayoutDescriptor) -> DeviceResult<BindGroupLayout> {
        Ok(self.new_bind_group_layout(desc))
    }
    unsafe fn destroy_bind_group_layout(&self, bg_layout: BindGroupLayout) {}
    unsafe fn create_pipeline_layout(
        &self,
        desc: &hal::PipelineLayoutDescriptor<BindGroupLayout>,
    ) -> DeviceResult<PipelineLayout> {
        Ok(self.new_pipeline_layout(desc))
    }
    unsafe fn destroy_pipeline_layout(&self, pipeline_layout: PipelineLayout) {}
    unsafe fn create_bind_group(
        &self,
        desc: &hal::BindGroupDescriptor<BindGroupLayout, Buffer, Sampler, TextureView, Resource>,
    ) -> DeviceResult<BindGroup> {
        Ok(self.new_bind_group(desc))
    }
    unsafe fn destroy_bind_group(&self, group: BindGroup) {}

    unsafe fn create_shader_module(
        &self,
        desc: &hal::ShaderModuleDescriptor,
        shader: hal::ShaderInput,
    ) -> Result<ShaderModule, hal::ShaderError> {
        match shader {
            hal::ShaderInput::Naga(naga) => Ok(ShaderModule { naga }),
            _ => Err(hal::ShaderError::Compilation(String::from(
                "deko3d takes naga modules only",
            ))),
        }
    }
    unsafe fn destroy_shader_module(&self, module: ShaderModule) {}
    unsafe fn create_render_pipeline(
        &self,
        desc: &hal::RenderPipelineDescriptor<PipelineLayout, ShaderModule, Resource>,
    ) -> Result<RenderPipeline, hal::PipelineError> {
        let started = stats::ticks();
        let pipeline = self.new_render_pipeline(desc);
        stats::pipeline(started);
        pipeline
    }
    unsafe fn destroy_render_pipeline(&self, pipeline: RenderPipeline) {}
    unsafe fn create_compute_pipeline(
        &self,
        desc: &hal::ComputePipelineDescriptor<PipelineLayout, ShaderModule, Resource>,
    ) -> Result<ComputePipeline, hal::PipelineError> {
        let started = stats::ticks();
        let pipeline = self.new_compute_pipeline(desc);
        stats::pipeline(started);
        pipeline
    }
    unsafe fn destroy_compute_pipeline(&self, pipeline: ComputePipeline) {}
    unsafe fn create_pipeline_cache(
        &self,
        desc: &hal::PipelineCacheDescriptor<'_>,
    ) -> Result<Resource, hal::PipelineCacheError> {
        Ok(Resource)
    }
    unsafe fn destroy_pipeline_cache(&self, cache: Resource) {}

    unsafe fn create_query_set(&self, desc: &wgt::QuerySetDescriptor<hal::Label>) -> DeviceResult<Resource> {
        Ok(Resource)
    }
    unsafe fn destroy_query_set(&self, set: Resource) {}
    unsafe fn create_fence(&self) -> DeviceResult<Fence> {
        Ok(Fence {
            state: Mutex::new(Pending::default()),
        })
    }
    unsafe fn destroy_fence(&self, fence: Fence) {}
    unsafe fn get_fence_value(&self, fence: &Fence) -> DeviceResult<hal::FenceValue> {
        Ok(fence.poll())
    }
    unsafe fn wait(&self, fence: &Fence, value: hal::FenceValue, timeout: Option<Duration>) -> DeviceResult<bool> {
        if fence.poll() >= value {
            return Ok(true);
        }
        let ns = timeout.map_or(-1, |t| i64::try_from(t.as_nanos()).unwrap_or(i64::MAX));
        {
            let mut state = fence.state.lock();
            if state.completed >= value {
                return Ok(true);
            }
            let Some((_, dk)) = state.in_flight.iter_mut().find(|(v, _)| *v >= value) else {
                // Not submitted yet: nothing to wait on.
                return Ok(false);
            };
            if unsafe { dkFenceWait(&mut **dk, ns) } != DkResult::DkResult_Success {
                return Ok(false);
            }
        }
        Ok(fence.poll() >= value)
    }

    unsafe fn start_graphics_debugger_capture(&self) -> bool {
        false
    }
    unsafe fn stop_graphics_debugger_capture(&self) {}
    unsafe fn create_acceleration_structure(
        &self,
        desc: &hal::AccelerationStructureDescriptor,
    ) -> DeviceResult<Resource> {
        Err(hal::DeviceError::Unexpected)
    }
    unsafe fn get_acceleration_structure_build_sizes<'a>(
        &self,
        _desc: &hal::GetAccelerationStructureBuildSizesDescriptor<'a, Buffer>,
    ) -> hal::AccelerationStructureBuildSizes {
        Default::default()
    }
    unsafe fn get_acceleration_structure_device_address(
        &self,
        _acceleration_structure: &Resource,
    ) -> wgt::BufferAddress {
        Default::default()
    }
    unsafe fn destroy_acceleration_structure(&self, _acceleration_structure: Resource) {}

    unsafe fn create_ray_tracing_pipeline(
        &self,
        _desc: &hal::RayTracingPipelineDescriptor<PipelineLayout, ShaderModule, Resource>,
    ) -> Result<Resource, hal::PipelineError> {
        Err(hal::PipelineError::Linkage(
            wgt::ShaderStages::empty(),
            String::from("deko3d has no ray tracing"),
        ))
    }

    unsafe fn destroy_ray_tracing_pipeline(&self, _pipeline: Resource) {}

    unsafe fn get_raytracing_pipeline_group_data(
        &self,
        _pipeline: &Resource,
        _groups: Range<u32>,
    ) -> DeviceResult<Vec<u8>> {
        Err(hal::DeviceError::Unexpected)
    }

    fn tlas_instance_to_bytes(&self, instance: TlasInstance, to_extend: &mut Vec<u8>) {
        to_extend.extend_from_slice(&[]);
    }

    fn get_internal_counters(&self) -> wgt::HalCounters {
        Default::default()
    }

    fn check_if_oom(&self) -> DeviceResult<()> {
        Ok(())
    }
}
