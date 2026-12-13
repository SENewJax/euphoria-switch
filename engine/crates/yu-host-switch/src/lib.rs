use std::path::Path;

use yu_engine::engine::{Backend, Engine, EngineOptions, FontChoice};
use yu_engine::project::Project;

#[cfg(target_os = "horizon")]
mod audio;
#[cfg(any(target_os = "horizon", test))]
mod audio_ring;
#[cfg(any(target_os = "horizon", test))]
mod cursor;
#[cfg(any(target_os = "horizon", test))]
mod frame;
#[cfg(target_os = "horizon")]
mod gpu;
#[cfg(any(target_os = "horizon", test))]
mod input;
#[cfg(target_os = "horizon")]
mod sdl;
#[cfg(any(target_os = "horizon", test))]
mod timing;
#[cfg(any(target_os = "horizon", test))]
mod viewport;

pub const SWITCH_DATA_ROOT: &str = "sdmc:/switch/euphoria/game";
pub const SWITCH_ROMFS_DATA_ROOT: &str = "romfs:/game";
pub const SWITCH_SAVE_ROOT: &str = "save:/";
#[cfg(target_os = "horizon")]
const SWITCH_LEGACY_SAVE_ROOT: &str = "sdmc:/switch/euphoria/save";

static FONT_MISANS: &[u8] = include_bytes!("../../../../switch/assets/fonts/MiSans.ttf");
static FONT_OPPOSANS: &[u8] = include_bytes!("../../../../switch/assets/fonts/OPPOSans.ttf");
static FONT_OPPOSERIF: &[u8] = include_bytes!("../../../../switch/assets/fonts/OPPOSerif.ttf");

#[cfg(target_os = "horizon")]
struct RomFs(bool);

#[cfg(target_os = "horizon")]
impl RomFs {
    fn mount() -> Self {
        unsafe extern "C" {
            fn yu_romfs_init() -> i32;
        }
        Self(unsafe { yu_romfs_init() } == 0)
    }
}

#[cfg(target_os = "horizon")]
impl Drop for RomFs {
    fn drop(&mut self) {
        if self.0 {
            unsafe extern "C" {
                fn yu_romfs_exit();
            }
            unsafe { yu_romfs_exit() };
        }
    }
}

#[cfg(target_os = "horizon")]
struct SystemSave;

#[cfg(target_os = "horizon")]
impl SystemSave {
    fn mount() -> Result<Self, String> {
        unsafe extern "C" {
            fn yu_save_mount() -> i32;
        }
        let result = unsafe { yu_save_mount() };
        if result == 0 {
            Ok(Self)
        } else {
            Err(format!("failed to mount the system save data: 0x{result:08x}"))
        }
    }

    fn migrate_legacy(&self) {
        let system_has_saves = std::fs::read_dir(SWITCH_SAVE_ROOT)
            .map(|entries| {
                entries
                    .flatten()
                    .any(|entry| entry.path().extension().is_some_and(|ext| ext == "sd"))
            })
            .unwrap_or(false);
        if system_has_saves {
            return;
        }
        let Ok(entries) = std::fs::read_dir(SWITCH_LEGACY_SAVE_ROOT) else {
            return;
        };
        let mut copied = false;
        for entry in entries.flatten() {
            let path = entry.path();
            if !entry.file_type().is_ok_and(|kind| kind.is_file()) || path.extension().is_none_or(|ext| ext != "sd") {
                continue;
            }
            let destination = Path::new(SWITCH_SAVE_ROOT).join(entry.file_name());
            copied |= std::fs::copy(path, destination).is_ok();
        }
        if copied {
            unsafe extern "C" {
                fn yu_save_commit() -> i32;
            }
            let _ = unsafe { yu_save_commit() };
        }
    }
}

#[cfg(target_os = "horizon")]
impl Drop for SystemSave {
    fn drop(&mut self) {
        unsafe extern "C" {
            fn yu_save_unmount();
        }
        unsafe { yu_save_unmount() };
    }
}

pub fn create_engine(data_root: &Path, save_root: &Path) -> Result<Engine, String> {
    create_engine_with_gpu(data_root, save_root, None, false)
}

pub fn create_engine_with_gpu(
    data_root: &Path,
    save_root: &Path,
    gpu_context: Option<yu_render::wgpu::GpuContext>,
    true_names: bool,
) -> Result<Engine, String> {
    create_engine_with_gpu_and_patch(data_root, save_root, None, gpu_context, true_names)
}

pub fn create_engine_with_gpu_and_patch(
    data_root: &Path,
    save_root: &Path,
    patch_root: Option<&Path>,
    gpu_context: Option<yu_render::wgpu::GpuContext>,
    true_names: bool,
) -> Result<Engine, String> {
    std::fs::create_dir_all(save_root)
        .map_err(|error| format!("failed to create the save directory {}: {error}", save_root.display()))?;
    let mut project = Project::discover(data_root, None).map_err(|error| error.to_string())?;
    if let Some(patch_root) = patch_root {
        project.set_patch_root(Some(patch_root.to_path_buf()));
    }
    let localized_scripts = data_root.join("ysbin").is_dir();
    let local_translation = data_root.join("translate.json");
    let translation = if local_translation.is_file() {
        Some(local_translation)
    } else {
        patch_root
            .map(|root| root.join("translate.json"))
            .filter(|path| path.is_file())
    };
    let patch = yu_engine::patch::PatchSelection::parse(if localized_scripts {
        "gbk"
    } else if translation.is_some() {
        "tunnel"
    } else {
        "original"
    })?;
    let mut tuning = yu_render::core::RenderTuning::default();
    tuning.prefetch = true;
    tuning.prefetch_mb = 192;
    tuning.asset_cache_mb = 384;
    tuning.snapshot_defer = true;
    tuning.bilinear_scale = true;
    #[cfg(target_os = "horizon")]
    {
        tuning.png_backend = yu_render::core::PngBackend::Libpng;
    }
    let options = EngineOptions {
        backend: if cfg!(target_os = "horizon") || gpu_context.is_some() {
            Backend::Wgpu
        } else {
            Backend::Soft
        },
        gpu_backend: yu_render::wgpu::GpuBackend::Gl,
        gpu_context,
        font_bytes: vec![FONT_MISANS.to_vec(), FONT_OPPOSANS.to_vec(), FONT_OPPOSERIF.to_vec()],
        font: FontChoice::HostFont(0),
        font_lock: false,
        warm_text: true,
        save_root: Some(save_root.to_path_buf()),
        path_overrides: yu_engine::host_paths::HostPathOverrides {
            system_path: Some(data_root.to_path_buf()),
            appdata_path: Some(save_root.to_path_buf()),
            personal_path: Some(data_root.to_path_buf()),
            ..Default::default()
        },
        math3d_position_scale: Some(1.28),
        movie_backend: yu_rt::event::MovieBackend::Builtin,
        patch,
        script_key: Some([0x78, 0x1b, 0x73, 0x30]),
        translate: translation,
        true_names,
        tuning,
        local_time: yu_engine::host_clock::local_now(),
        ..EngineOptions::default()
    };
    Engine::new(project, options).map_err(|error| error.to_string())
}

#[cfg(target_os = "horizon")]
pub fn run() -> Result<(), String> {
    let system_save = SystemSave::mount()?;
    system_save.migrate_legacy();
    let _system_save = system_save;
    let romfs = RomFs::mount();
    let (data_root, patch_root) = if romfs.0 && Path::new(SWITCH_ROMFS_DATA_ROOT).join("pac").is_dir() {
        (SWITCH_ROMFS_DATA_ROOT, None)
    } else {
        (SWITCH_DATA_ROOT, romfs.0.then_some(Path::new(SWITCH_ROMFS_DATA_ROOT)))
    };
    let mut display = sdl::Display::new(1024, 768)?;
    let context = gpu::context()?;
    let mut presenter = gpu::GpuPresenter::new(&context)?;

    let true_names = std::fs::read_to_string("sdmc:/switch/euphoria/true_names.txt")
        .map(|text| matches!(text.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
        .unwrap_or(false);
    let engine_result = create_engine_with_gpu_and_patch(
        Path::new(data_root),
        Path::new(SWITCH_SAVE_ROOT),
        patch_root,
        Some(context),
        true_names,
    );
    let mut engine = engine_result?;
    if true_names {
        log::info!(target: "yu-host-switch", "true_names: on (replay shows true names)");
    }

    if let Ok(text) = std::fs::read_to_string("sdmc:/switch/euphoria/pump_cap.txt") {
        if let Ok(cap) = text.trim().parse::<usize>() {
            if cap > 0 {
                engine.set_pump_cap(Some(cap));
            }
        }
    }

    let audio = audio::Audio::new()?;
    engine.attach_audio(Box::new(audio.clone()));
    let mut timings = timing::open();
    let mut pacer = frame::FramePacer::default();
    let mut previous = std::time::Instant::now();
    while !display.quit_requested() && !engine.lifecycle().is_terminal() {
        let start = std::time::Instant::now();
        let profile = timings.is_some();
        let refresh = display.poll_events(&mut engine) || previous.elapsed() > std::time::Duration::from_millis(100);
        previous = start;
        let input = if profile {
            start.elapsed()
        } else {
            std::time::Duration::ZERO
        };
        let batch = engine
            .wgpu_renderer()
            .ok_or_else(|| "wgpu renderer is unavailable".to_string())?
            .begin_presentation();
        let frame = engine.tick_realtime().map_err(|error| error.to_string())?;
        let after_engine = if profile {
            start.elapsed()
        } else {
            std::time::Duration::ZERO
        };
        let cursor = display.cursor_position();
        let hand = cursor::pointer_is_hand(engine.last_frame(), cursor);
        let gpu = presenter.present(&engine, batch, cursor, hand, refresh, profile)?;
        let end = std::time::Instant::now();
        let delay = pacer.delay(start, end, presenter.fifo(), gpu.submitted);
        if delay.is_zero() {
            std::thread::yield_now();
        } else {
            std::thread::sleep(delay);
        }
        if let Some(log) = &mut timings {
            let work = end.saturating_duration_since(start);
            let sample = timing::Sample {
                input,
                engine: after_engine.saturating_sub(input),
                report: &frame.report,
                build_ms: engine.frame_build_ms(),
                present_path: work.saturating_sub(after_engine),
                gpu: &gpu,
                work,
                total: start.elapsed(),
            };
            if let Err(err) = log.record(sample) {
                log::warn!("frame timing disabled: {err}");
                timings = None;
            }
        }
    }
    Ok(())
}

#[cfg(not(target_os = "horizon"))]
pub fn run() -> Result<(), String> {
    Err("euphoria-switch must run on the Horizon/Switch target; use euphoria-smoke for desktop verification".into())
}

#[cfg(target_os = "horizon")]
pub fn report_error(error: &str) {
    eprintln!("euphoria-switch: {error}");
    let _ = std::fs::create_dir_all("sdmc:/switch/euphoria");
    let _ = std::fs::write("sdmc:/switch/euphoria/error.txt", error);
}

#[cfg(not(target_os = "horizon"))]
pub fn report_error(error: &str) {
    eprintln!("euphoria-switch: {error}");
}
