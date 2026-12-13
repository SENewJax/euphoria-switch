use std::cell::{RefCell, RefMut};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use yu_log::Diag;
use yu_rt::value::Value;

use crate::decode::{decode, Codec, Pcm};
use crate::error::{self, code};
use crate::loader::SoundLoader;
use crate::meta;
use crate::stream::{Stream, StreamCounters, LEAD_MS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileType {
    None,
    Ogg = 1,
    Wav = 2,
}

impl FileType {
    pub const fn value(self) -> i64 {
        self as i64
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlayState {
    Stopped = 0,
    Loaded = 1,
    Playing = 2,
    Steady = 3,
    FadingOut = 4,
}

impl PlayState {
    pub const fn audible(self) -> bool {
        matches!(self, PlayState::Playing | PlayState::Steady | PlayState::FadingOut)
    }
}

#[derive(Clone, Debug)]
struct Fade {
    active: bool,
    start_ms: i64,
    duration_ms: i64,
    from: i64,
    to: i64,
}

impl Fade {
    const fn none() -> Self {
        Self {
            active: false,
            start_ms: 0,
            duration_ms: 0,
            from: 0,
            to: 0,
        }
    }
}

#[derive(Clone, Debug)]
struct SoundMeta {
    file_type: FileType,
    codec: Codec,
    channels: u16,
    bits: u16,
    sample_rate: u32,
}

#[derive(Debug)]
pub struct Layer {
    container: bool,

    file_arg: Vec<u8>,

    resolved: Vec<u8>,

    meta: Option<SoundMeta>,
    enabled: bool,
    state: PlayState,
    paused: bool,
    loop_setting: i64,
    loop_count: i64,
    fade_ms: i64,
    start_ms: i64,
    restart_ms: i64,
    end_ms: i64,
    pan: i64,
    pitch: i64,

    volume_current: i64,

    volume_target: i64,

    stream: RefCell<Option<Box<Stream>>>,
    position_ms: i64,

    playhead_ms: f64,
    total_ms: i64,
    fade: Fade,

    delay_ms: f64,
}

impl Layer {
    fn new() -> Self {
        Self {
            container: false,
            file_arg: Vec::new(),
            resolved: Vec::new(),
            meta: None,
            enabled: true,
            state: PlayState::Stopped,
            paused: false,
            loop_setting: 0,
            loop_count: 0,
            fade_ms: 0,
            start_ms: 0,
            restart_ms: 0,
            end_ms: 0,

            pan: 256,
            pitch: 256,
            volume_current: 256,
            volume_target: 256,
            stream: RefCell::new(None),
            position_ms: 0,
            playhead_ms: 0.0,
            total_ms: 0,
            fade: Fade::none(),
            delay_ms: 0.0,
        }
    }

    fn container() -> Self {
        let mut layer = Self::new();
        layer.container = true;
        layer
    }

    pub fn is_container(&self) -> bool {
        self.container
    }

    pub fn file_type(&self) -> FileType {
        self.meta.as_ref().map(|m| m.file_type).unwrap_or(FileType::None)
    }

    pub fn state(&self) -> PlayState {
        self.state
    }

    pub fn loop_count(&self) -> i64 {
        self.loop_count
    }

    pub fn position_ms(&self) -> i64 {
        self.position_ms
    }

    pub(crate) fn playhead_ms(&self) -> f64 {
        self.playhead_ms
    }

    fn set_position(&mut self, ms: i64) {
        self.position_ms = ms;
        self.playhead_ms = ms as f64;

        if let Some(stream) = self.stream.get_mut() {
            stream.request_seek_ms(ms);
        }
    }

    pub fn total_ms(&self) -> i64 {
        self.total_ms
    }

    pub fn loop_setting(&self) -> i64 {
        self.loop_setting
    }

    pub(crate) fn stream_mut(&self) -> RefMut<'_, Option<Box<Stream>>> {
        self.stream.borrow_mut()
    }

    pub(crate) fn has_stream(&self) -> bool {
        self.stream.borrow().is_some()
    }

    pub(crate) fn paused(&self) -> bool {
        self.paused
    }

    pub(crate) fn pan(&self) -> i64 {
        self.pan
    }

    pub(crate) fn pitch(&self) -> i64 {
        self.pitch
    }

    pub(crate) fn end_ms(&self) -> i64 {
        self.end_ms
    }

    pub(crate) fn restart_ms(&self) -> i64 {
        self.restart_ms
    }

    pub(crate) fn delay_ms(&self) -> f64 {
        self.delay_ms
    }

    pub fn audible_volume(&self) -> i64 {
        if self.enabled {
            self.volume_current.clamp(0, 256)
        } else {
            0
        }
    }
}

#[derive(Clone, Debug)]
pub struct SoundSnapshot {
    pub id: Vec<u8>,
    pub file: Vec<u8>,
    pub state: PlayState,
    pub time_ms: i64,
    pub total_ms: i64,
    pub loop_setting: i64,
    pub loop_count: i64,
    pub volume: i64,

    pub effective_volume: i64,
    pub pan: i64,
    pub pitch: i64,
    pub enabled: bool,
    pub paused: bool,
    pub container: bool,
}

#[derive(Clone, Debug, Default)]
pub struct SoundCommand {
    pub id: Vec<u8>,

    pub file: Option<Vec<u8>>,

    pub file_present: bool,
    pub e: Option<i64>,
    pub play: Option<i64>,
    pub pause: Option<i64>,
    pub fade: Option<i64>,
    pub start: Option<i64>,
    pub restart: Option<i64>,
    pub end: Option<i64>,
    pub loop_: Option<i64>,
    pub volume: Option<i64>,
    pub pan: Option<i64>,
    pub pitch: Option<i64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueryField {
    Exist,
    E,
    Play,
    Pause,
    Volume,
    Pan,
    Pitch,
    FileType,
    File,
    Start,
    Restart,
    End,
    Loop,
    LoopCount,
    Time,
    TotalTime,
    Channel,
    Bit,
    Sampling,
    DataLeft,
    DataRight,
    Codec,
}

impl QueryField {
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "EXIST" => Self::Exist,
            "E" => Self::E,
            "PLAY" => Self::Play,
            "PAUSE" => Self::Pause,
            "VOLUME" => Self::Volume,
            "PAN" => Self::Pan,
            "PITCH" => Self::Pitch,
            "FILETYPE" => Self::FileType,
            "FILE" => Self::File,
            "START" => Self::Start,
            "RESTART" => Self::Restart,
            "END" => Self::End,
            "LOOP" => Self::Loop,
            "LOOPCOUNT" => Self::LoopCount,
            "TIME" => Self::Time,
            "TOTALTIME" => Self::TotalTime,
            "CHANNEL" => Self::Channel,
            "BIT" => Self::Bit,
            "SAMPLE" | "SAMPLING" => Self::Sampling,
            "DATALEFT" => Self::DataLeft,
            "DATARIGHT" => Self::DataRight,
            "CODEC" => Self::Codec,
            _ => return None,
        })
    }

    pub const fn order(self) -> u8 {
        match self {
            Self::Exist => 0,
            Self::E => 1,
            Self::Play => 2,
            Self::Pause => 3,
            Self::Volume => 4,
            Self::Pan => 5,
            Self::Pitch => 6,
            Self::FileType => 7,
            Self::File => 8,
            Self::Start => 9,
            Self::Restart => 10,
            Self::End => 11,
            Self::Loop => 12,
            Self::LoopCount => 13,
            Self::Time => 14,
            Self::TotalTime => 15,
            Self::Channel => 16,
            Self::Bit => 17,
            Self::Sampling => 18,
            Self::DataLeft => 19,
            Self::DataRight => 20,
            Self::Codec => 21,
        }
    }
}

const QUERY_FIELDS_IN_ORDER: [QueryField; 22] = [
    QueryField::Exist,
    QueryField::E,
    QueryField::Play,
    QueryField::Pause,
    QueryField::Volume,
    QueryField::Pan,
    QueryField::Pitch,
    QueryField::FileType,
    QueryField::File,
    QueryField::Start,
    QueryField::Restart,
    QueryField::End,
    QueryField::Loop,
    QueryField::LoopCount,
    QueryField::Time,
    QueryField::TotalTime,
    QueryField::Channel,
    QueryField::Bit,
    QueryField::Sampling,
    QueryField::DataLeft,
    QueryField::DataRight,
    QueryField::Codec,
];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DecodeStats {
    pub full_decodes: u64,

    pub decode_us: u64,

    pub tick_decode_us: u64,

    pub decoded_frames: u64,

    pub seeks: u64,
    pub seek_us: u64,

    pub slow_seeks: u64,

    pub underruns: u64,

    pub decode_errors: u64,
}

struct SoundAssets {
    loader: Box<dyn SoundLoader>,

    pcm_cache: BTreeMap<Vec<u8>, std::sync::Arc<Pcm>>,
    pcm_cache_bytes: usize,

    resolve_cache: BTreeMap<Vec<u8>, Option<Vec<u8>>>,

    resolve_cache_hits: u64,

    pcm_cache_hits: u64,
}

#[derive(Default)]
struct PreparedSound {
    stream: Option<(Vec<u8>, Result<Box<Stream>, Diag>)>,
    diags: Vec<Diag>,
    full_decode: bool,
    decode_us: u64,
}

pub struct SoundState {
    layers: BTreeMap<Vec<u8>, Layer>,
    assets: Arc<Mutex<SoundAssets>>,
    clock_ms: i64,

    external_clock: bool,
    async_decode: bool,
    diags: Vec<Diag>,
    frame: u64,

    stream_counters: Arc<StreamCounters>,

    pub(crate) clipped_samples: std::sync::atomic::AtomicU64,

    pub(crate) rt_silence_samples: std::sync::atomic::AtomicU64,

    pub(crate) rt_miss_samples: std::sync::atomic::AtomicU64,

    pub(crate) movie: std::cell::RefCell<crate::movie::MovieAudio>,

    pub(crate) debug_capture: std::sync::Mutex<Option<Vec<f32>>>,

    pub(crate) capture_active: std::sync::atomic::AtomicBool,

    full_decodes: u64,

    tick_decode_us: u64,

    probe_opus: bool,
}

const DIAG_CAP: usize = 4096;

const PCM_CACHE_CAP: usize = 96 * 1024 * 1024;

const RESOLVE_CACHE_CAP: usize = 4096;

impl SoundState {
    pub fn new(loader: Box<dyn SoundLoader>) -> Self {
        let mut layers = BTreeMap::new();
        layers.insert(crate::path::SOUND_ROOT.to_vec(), Layer::container());
        Self {
            layers,
            assets: Arc::new(Mutex::new(SoundAssets {
                loader,
                pcm_cache: BTreeMap::new(),
                pcm_cache_bytes: 0,
                resolve_cache: BTreeMap::new(),
                resolve_cache_hits: 0,
                pcm_cache_hits: 0,
            })),
            clock_ms: 0,
            external_clock: false,
            async_decode: false,
            diags: Vec::new(),
            frame: 0,
            stream_counters: Arc::new(StreamCounters::default()),
            debug_capture: std::sync::Mutex::new(None),
            capture_active: std::sync::atomic::AtomicBool::new(false),
            clipped_samples: std::sync::atomic::AtomicU64::new(0),
            rt_silence_samples: std::sync::atomic::AtomicU64::new(0),
            rt_miss_samples: std::sync::atomic::AtomicU64::new(0),
            movie: std::cell::RefCell::new(crate::movie::MovieAudio::new()),
            full_decodes: 0,
            tick_decode_us: 0,
            probe_opus: false,
        }
    }

    pub fn set_probe_opus(&mut self, on: bool) {
        self.probe_opus = on;
        if !on {
            self.assets.lock().unwrap().resolve_cache.clear();
        }
    }

    pub fn movie_audio_push(&mut self, info: yu_rt::event::MovieAudioInfo, samples: &[i16]) {
        self.movie.get_mut().push(info.sample_rate, info.channels, samples);
    }

    pub fn movie_audio_push_with_pts(
        &mut self,
        info: yu_rt::event::MovieAudioInfo,
        samples: &[i16],
        end_pts: Option<f64>,
    ) {
        self.movie
            .get_mut()
            .push_with_pts(info.sample_rate, info.channels, samples, end_pts);
    }

    pub fn movie_audio_set_volume(&mut self, volume: i64) {
        self.movie.get_mut().set_volume(volume);
    }

    pub fn movie_audio_set_playing(&mut self, playing: bool) {
        self.movie.get_mut().set_playing(playing);
    }

    pub fn movie_audio_clear(&mut self) {
        self.movie.get_mut().clear();
    }

    #[must_use]
    pub fn movie_audio_stats(&self) -> crate::movie::MovieAudioStats {
        self.movie.borrow().stats()
    }

    #[must_use]
    pub fn movie_audio_queued_frames(&self) -> usize {
        self.movie.borrow().queued_frames()
    }

    #[must_use]
    pub fn movie_audio_free_frames(&self) -> usize {
        self.movie.borrow().free_frames()
    }

    #[must_use]
    pub fn movie_audio_audible_pts(&self) -> Option<f64> {
        self.movie.borrow().audible_pts()
    }

    #[must_use]
    pub fn movie_audio_rates(&self) -> (u32, u32) {
        let movie = self.movie.borrow();
        (movie.rate(), movie.out_rate())
    }

    pub fn take_decode_stats(&mut self) -> DecodeStats {
        let (decode_us, decoded_frames, seeks, seek_us, slow_seeks, underruns, decode_errors) =
            self.stream_counters.take();
        let stats = DecodeStats {
            full_decodes: self.full_decodes,
            decode_us,
            tick_decode_us: self.tick_decode_us,
            decoded_frames,
            seeks,
            seek_us,
            slow_seeks,
            underruns,
            decode_errors,
        };
        self.full_decodes = 0;
        self.tick_decode_us = 0;
        stats
    }

    pub fn pcm_cache_hits(&self) -> u64 {
        self.assets.lock().unwrap().pcm_cache_hits
    }

    pub fn set_frame(&mut self, frame: u64) {
        self.frame = frame;
    }

    pub fn layers_len(&self) -> usize {
        self.layers.len()
    }

    pub fn layer(&self, id: &[u8]) -> Option<&Layer> {
        let key = crate::path::normalize(id)?.key;
        self.layers.get(&key)
    }

    pub(crate) fn layers_iter(&self) -> impl Iterator<Item = (&Vec<u8>, &Layer)> {
        self.layers.iter()
    }

    pub fn snapshot(&self) -> Vec<SoundSnapshot> {
        self.layers
            .iter()
            .map(|(id, l)| SoundSnapshot {
                id: id.clone(),
                file: l.file_arg.clone(),
                state: l.state,
                time_ms: l.position_ms,
                total_ms: l.total_ms,
                loop_setting: l.loop_setting,
                loop_count: l.loop_count,
                volume: l.volume_current,
                effective_volume: self.effective_for_key(id),
                pan: l.pan,
                pitch: l.pitch,
                enabled: l.enabled,
                paused: l.paused,
                container: l.container,
            })
            .collect()
    }

    pub fn effective_for_key(&self, key: &[u8]) -> i64 {
        let mut acc: Option<i64> = None;
        let mut start = 0usize;
        loop {
            let next = key[start..].iter().position(|&b| b == b'/').map(|p| start + p);
            let end = next.unwrap_or(key.len());
            if let Some(layer) = self.layers.get(&key[..end]) {
                let own = if layer.enabled {
                    layer.volume_current.clamp(0, 256)
                } else {
                    0
                };
                acc = Some(match acc {
                    None => own,
                    Some(parent) => (own * parent) >> 8,
                });
            }
            match next {
                Some(pos) => start = pos + 1,
                None => break,
            }
        }
        acc.unwrap_or(0)
    }

    pub fn effective_volume(&self, id: &[u8]) -> i64 {
        match crate::path::normalize(id) {
            Some(n) => self.effective_for_key(&n.key),
            None => 0,
        }
    }

    pub fn apply_soundend(&mut self, id: &[u8]) -> bool {
        let Some(norm) = crate::path::normalize(id) else {
            self.report(error::recoverable(
                code::LAYER_INVALID_ID,
                "SOUNDEND[ID] contains spaces and path characters: official normalization returns -1; the command is not applied".to_string(),
            ));
            return false;
        };

        if !self.layers.contains_key(&norm.key) {
            return false;
        }
        if norm.trailing_slash {
            let mut prefix = norm.key.clone();
            prefix.push(b'/');
            let mut leaves: Vec<Vec<u8>> = self
                .layers
                .iter()
                .filter(|(k, l)| !l.container && k.starts_with(&prefix))
                .map(|(k, _)| k.clone())
                .collect();
            leaves.push(norm.key.clone());
            for key in leaves {
                release_layer(&mut self.layers, &key);
            }
        } else {
            release_layer(&mut self.layers, &norm.key);
        }
        true
    }

    fn parent_exists(&self, key: &[u8]) -> bool {
        match key.iter().rposition(|&b| b == b'/') {
            Some(pos) => self.layers.contains_key(&key[..pos]),
            None => true,
        }
    }

    pub fn report_unimplemented(&mut self, command: &str) {
        self.report(error::unimplemented(
            code::COMMAND_UNIMPLEMENTED,
            format!("{command}: sound-domain command not evidenced/implemented (unknown command; the MIDI family/CDDA align with official empty stubs and bypass this path)"),
        ));
    }

    pub fn report_arg_type(&mut self, name: &str, value: &Value) {
        self.report(error::recoverable(
            code::ARG_TYPE,
            format!("SOUND argument {name} type mismatch: {value:?}"),
        ));
    }

    pub fn take_diags(&mut self) -> Vec<Diag> {
        std::mem::take(&mut self.diags)
    }

    pub fn diags(&self) -> &[Diag] {
        &self.diags
    }

    fn report(&mut self, d: Diag) {
        if self.diags.len() >= DIAG_CAP {
            let batch = (DIAG_CAP / 4).max(1);
            self.diags.drain(..batch);
            self.diags.push(error::info(
                code::LOG_TRUNCATED,
                format!("sound diagnostics exceed {DIAG_CAP}; dropped the oldest {batch}"),
            ));
        }
        self.diags.push(error::at_command(d, self.frame, "SOUND"));
    }

    pub fn advance(&mut self, now_ms: u32) {
        let now = i64::from(now_ms);
        if now < self.clock_ms {
            self.clock_ms = now;
            return;
        }
        let delta = now - self.clock_ms;
        self.clock_ms = now;
        if self.external_clock {
            if !self.async_decode {
                self.prefetch_layers();
            }
            self.drain_stream_errors();
            return;
        }
        self.advance_delta(delta);
        if !self.async_decode {
            self.prefetch_layers();
        }
        self.drain_stream_errors();
    }

    pub fn advance_samples(&mut self, frames: usize, out_rate: u32) {
        if frames == 0 || out_rate == 0 {
            return;
        }
        let delta_ms = frames as f64 * 1000.0 / f64::from(out_rate);
        for layer in self.layers.values_mut() {
            advance_layer(layer, delta_ms);
        }
    }

    pub fn render_and_advance(&mut self, out: &mut [f32], out_rate: u32, channels: usize) {
        self.render_with(out, out_rate, channels, self.async_decode);
        if channels > 0 {
            self.advance_samples(out.len() / channels, out_rate);
        }
    }

    pub fn set_external_clock(&mut self, on: bool) {
        self.external_clock = on;
    }

    pub fn external_clock(&self) -> bool {
        self.external_clock
    }

    pub fn set_async_decode(&mut self, on: bool) {
        self.async_decode = on;
    }

    pub fn async_decode(&self) -> bool {
        self.async_decode
    }

    pub fn advance_ms(&mut self, delta_ms: u32) {
        self.clock_ms = self.clock_ms.saturating_add(i64::from(delta_ms));
        self.advance_delta(i64::from(delta_ms));
        self.prefetch_layers();
        self.drain_stream_errors();
    }

    fn advance_delta(&mut self, delta: i64) {
        if delta <= 0 {
            return;
        }
        for layer in self.layers.values_mut() {
            advance_layer(layer, delta as f64);
        }
    }

    // The VM remains the sole command producer. The mixer can keep advancing
    // the existing streams while the next sound is read, probed and decoded.
    pub(crate) fn apply_shared(state: &Mutex<Self>, cmd: &SoundCommand) {
        let mut guard = state.lock().unwrap();
        let Some(file) = cmd.file.as_deref().filter(|_| guard.async_decode) else {
            return guard.apply_sound(cmd);
        };
        let needs_load = crate::path::normalize(&cmd.id).is_some_and(|id| match guard.layers.get(&id.key) {
            Some(layer) => !can_reuse_stream(layer, file),
            None => !id.trailing_slash && guard.parent_exists(&id.key),
        });
        if !needs_load {
            return guard.apply_sound(cmd);
        }
        let assets = Arc::clone(&guard.assets);
        let counters = Arc::clone(&guard.stream_counters);
        let opus = guard.probe_opus;
        drop(guard);
        // Release the assets lock before acquiring the mixer lock again.
        let prepared = assets.lock().unwrap().prepare(file, opus, &counters);
        state.lock().unwrap().apply_prepared(cmd, Some(prepared));
    }

    pub fn apply_sound(&mut self, cmd: &SoundCommand) {
        self.apply_prepared(cmd, None);
    }

    fn apply_prepared(&mut self, cmd: &SoundCommand, prepared: Option<PreparedSound>) {
        let Some(norm) = crate::path::normalize(&cmd.id) else {
            self.report(error::recoverable(
                code::LAYER_INVALID_ID,
                format!(
                    "SOUND[ID] contains spaces and path characters: official normalization returns -1; the whole command is not applied ({})",
                    display(&cmd.id)
                ),
            ));
            return;
        };
        let key = norm.key;

        let file_present = cmd.file_present || cmd.file.is_some();

        let mut layer = match self.layers.remove(&key) {
            Some(layer) => layer,
            None => {
                let create = match (file_present, norm.trailing_slash) {
                    (true, false) => Some(false),
                    (false, true) => Some(true),
                    (true, true) => {
                        self.report(error::recoverable(
                            code::LAYER_INVALID_ID,
                            format!(
                                "SOUND[ID] ends with `/` and carries FILE: official returns an error (0x18bac); the command is not applied ({})",
                                display(&cmd.id)
                            ),
                        ));
                        return;
                    }
                    (false, false) => None,
                };
                let Some(container) = create else {
                    return;
                };
                if !self.parent_exists(&key) {
                    self.report(error::recoverable(
                        code::LAYER_MISSING,
                        format!(
                            "SOUND[ID]'s parent layer does not exist: official does not create intermediate nodes (0x18786); the command is not applied ({})",
                            display(&cmd.id)
                        ),
                    ));
                    return;
                }
                if container {
                    Layer::container()
                } else {
                    Layer::new()
                }
            }
        };

        if let Some(file) = &cmd.file {
            if can_reuse_stream(&layer, file) {
                reset_for_load(&mut layer);
            } else {
                let prepared = prepared.unwrap_or_else(|| {
                    self.assets
                        .lock()
                        .unwrap()
                        .prepare(file, self.probe_opus, &self.stream_counters)
                });
                for diag in prepared.diags {
                    self.report(diag);
                }
                let Some((resolved, stream)) = prepared.stream else {
                    if layer.state != PlayState::Stopped {
                        layer.file_arg.clear();
                        layer.resolved.clear();
                        layer.stream.replace(None);
                        layer.start_ms = 0;
                        layer.restart_ms = 0;
                        layer.fade = Fade::none();
                        layer.state = PlayState::Stopped;
                    }
                    self.layers.insert(key, layer);
                    return;
                };
                self.tick_decode_us = self.tick_decode_us.saturating_add(prepared.decode_us);
                self.full_decodes = self.full_decodes.saturating_add(u64::from(prepared.full_decode));
                let prev = (layer.meta.clone(), layer.total_ms);
                reset_for_load(&mut layer);
                layer.stream.replace(None);
                layer.file_arg = resolved.clone();
                layer.resolved = resolved;
                match stream {
                    Ok(stream) => install_stream(&mut layer, stream),
                    Err(diag) => {
                        fail_load(&mut layer, prev);
                        self.report(diag);
                    }
                }
            }
        }

        if let Some(e) = cmd.e {
            layer.enabled = e != 0;
        }

        if let Some(v) = cmd.volume {
            if !(0..=256).contains(&v) {
                self.report(error::recoverable(
                    code::ARG_RANGE,
                    format!("SOUND[VOLUME={v}] out of range (0..256); clamped per engine semantics"),
                ));
            }
            let target = v.clamp(0, 256);
            layer.volume_target = target;
            if cmd.play.is_some() {
                layer.fade_ms = cmd.fade.unwrap_or(0).max(0);
            } else {
                layer.volume_current = target;
                if layer.state == PlayState::Playing {
                    layer.state = PlayState::Steady;
                    layer.fade = Fade::none();
                } else if layer.state != PlayState::FadingOut {
                    layer.fade = Fade::none();
                }
            }
        }

        if let Some(p) = cmd.pan {
            if !(0..=512).contains(&p) {
                self.report(error::recoverable(
                    code::ARG_RANGE,
                    format!("SOUND[PAN={p}] out of range (0..512); the engine restores the default 256"),
                ));
                layer.pan = 256;
            } else {
                layer.pan = p;
            }
        }
        if let Some(p) = cmd.pitch {
            if !(0..=512).contains(&p) {
                self.report(error::recoverable(
                    code::ARG_RANGE,
                    format!("SOUND[PITCH={p}] out of range (0..512); the engine restores the default 256"),
                ));
                layer.pitch = 256;
            } else {
                layer.pitch = p;
            }
        }

        if let Some(l) = cmd.loop_ {
            if l < 0 {
                self.report(error::recoverable(
                    code::ARG_RANGE,
                    format!("SOUND[LOOP={l}] < 0; not evidenced; treated as 0 (infinite)"),
                ));
                layer.loop_setting = 0;
            } else {
                layer.loop_setting = l;
            }
            layer.loop_count = 0;
        }

        if let Some(s) = cmd.start {
            layer.start_ms = normalize_start(s, layer.total_ms);
        }
        if let Some(r) = cmd.restart {
            layer.restart_ms = normalize_start(r, layer.total_ms);
        }
        if let Some(e) = cmd.end {
            layer.end_ms = if e > layer.total_ms { layer.total_ms } else { e };
        }

        if let Some(play) = cmd.play {
            let fade = cmd.fade.unwrap_or(0).max(0);
            layer.fade_ms = fade;
            if play != 0 {
                start_play(&mut layer, fade);
            } else {
                stop_play(&mut layer, fade);
            }
        }

        if let Some(p) = cmd.pause {
            layer.paused = p != 0;
        }

        if cmd.file.is_some() && cmd.play.is_none() && layer.stream.borrow().is_some() {
            layer.state = PlayState::Loaded;
        }
        let should_prefetch = layer.state.audible() && !layer.paused;
        let position = layer.position_ms;

        if should_prefetch && !self.async_decode {
            self.tick_decode_us = self.tick_decode_us.saturating_add(prefetch_stream(&layer, position));
        }
        self.layers.insert(key, layer);
    }

    #[must_use]

    pub fn start_debug_capture(&self, samples: usize) {
        if let Ok(mut slot) = self.debug_capture.lock() {
            *slot = Some(Vec::with_capacity(samples.min(1 << 22)));

            self.capture_active.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[must_use]
    pub fn take_debug_capture(&self) -> Option<Vec<f32>> {
        let taken = match self.debug_capture.lock() {
            Ok(mut slot) => slot.take(),
            Err(_) => None,
        };

        self.capture_active.store(false, std::sync::atomic::Ordering::Relaxed);
        taken
    }

    pub fn clipped_samples(&self) -> u64 {
        self.clipped_samples.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn rt_silence_samples(&self) -> u64 {
        self.rt_silence_samples.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn rt_miss_samples(&self) -> u64 {
        self.rt_miss_samples.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn prefetch_now(&mut self) {
        self.prefetch_layers();
    }

    fn prefetch_layers(&mut self) {
        let started = std::time::Instant::now();
        for layer in self.layers.values() {
            if !layer.state.audible() || layer.paused {
                continue;
            }
            if let Some(stream) = layer.stream.borrow_mut().as_mut() {
                stream.prefetch(layer.position_ms, LEAD_MS);
            }
        }
        let us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.tick_decode_us = self.tick_decode_us.saturating_add(us);
    }

    fn drain_stream_errors(&mut self) {
        let mut errors = Vec::new();
        for layer in self.layers.values_mut() {
            let mut note = None;
            let error = match layer.stream.get_mut().as_mut() {
                Some(stream) => {
                    note = stream.take_underrun_note();
                    stream.take_error()
                }
                None => None,
            };
            if let Some(note) = note {
                errors.push(error::info(
                    code::STREAM_UNDERRUN,
                    format!("sound window underrun (on-demand decoding did not cover the play cursor): {note}"),
                ));
            }
            if let Some(diag) = error {
                layer.stream.replace(None);
                layer.end_ms = 0;
                layer.set_position(0);
                layer.state = PlayState::Stopped;
                errors.push(diag);
            }
        }
        for diag in errors {
            self.report(diag);
        }
    }

    pub fn query(&mut self, id: &[u8], fields: &[QueryField]) -> Result<Value, Diag> {
        if fields.is_empty() {
            return Err(error::recoverable(
                code::ARG_MISSING,
                "SOUNDINFO missing the query field",
            ));
        }

        let mut requested = [false; QUERY_FIELDS_IN_ORDER.len()];
        for field in fields {
            requested[usize::from(field.order())] = true;
        }

        let mut effective = [false; QUERY_FIELDS_IN_ORDER.len()];
        let effective_count;
        if let Some(first) = (0..=6).find(|&index| requested[index]) {
            effective[first] = true;
            effective_count = 1;
        } else {
            effective = requested;
            effective_count = requested.iter().filter(|&&on| on).count();
        }
        if effective_count > 1 {
            self.report(error::info(
                code::QUERY_MULTI,
                "SOUNDINFO with several fields at once (no short-circuit field): LET is written per field in engine check order; the last one wins",
            ));
        }
        let has_file = requested[usize::from(QueryField::File.order())];

        let Some(norm) = crate::path::normalize(id) else {
            self.report(error::recoverable(
                code::LAYER_INVALID_ID,
                format!(
                    "SOUNDINFO[ID] contains spaces and path characters: official normalization returns -1 ({})",
                    display(id)
                ),
            ));
            return Ok(if has_file {
                Value::Str(Vec::new())
            } else {
                Value::Int(0)
            });
        };
        let Some(layer) = self.layers.get(&norm.key) else {
            return Ok(if has_file {
                Value::Str(Vec::new())
            } else {
                Value::Int(0)
            });
        };
        let mut value: Option<Value> = None;

        let mut query_decode_us = 0u64;
        for (index, &on) in effective.iter().enumerate() {
            if !on {
                continue;
            }
            let field = QUERY_FIELDS_IN_ORDER[index];
            value = Some(match field {
                QueryField::Exist => Value::Int(i64::from(layer.file_type() != FileType::None)),
                QueryField::E => Value::Int(i64::from(layer.enabled)),
                QueryField::Play => Value::Int(i64::from(layer.state.audible())),
                QueryField::Pause => Value::Int(i64::from(layer.paused)),
                QueryField::Volume => Value::Int(layer.volume_current),
                QueryField::Pan => Value::Int(layer.pan),
                QueryField::Pitch => Value::Int(layer.pitch),
                QueryField::FileType => Value::Int(layer.file_type().value()),
                QueryField::File => Value::Str(layer.file_arg.clone()),
                QueryField::Start => Value::Int(layer.start_ms),
                QueryField::Restart => Value::Int(layer.restart_ms),
                QueryField::End => Value::Int(layer.end_ms),
                QueryField::Loop => Value::Int(layer.loop_setting),
                QueryField::LoopCount => Value::Int(layer.loop_count),
                QueryField::Time => Value::Int(layer.position_ms),
                QueryField::TotalTime => Value::Int(layer.total_ms),
                QueryField::Channel => Value::Int(layer.meta.as_ref().map(|m| i64::from(m.channels)).unwrap_or(0)),
                QueryField::Bit => Value::Int(layer.meta.as_ref().map(|m| i64::from(m.bits)).unwrap_or(0)),
                QueryField::Sampling => Value::Int(layer.meta.as_ref().map(|m| i64::from(m.sample_rate)).unwrap_or(0)),
                QueryField::DataLeft | QueryField::DataRight => {
                    let (v, us) = pcm_data_sample(layer, field == QueryField::DataRight);
                    query_decode_us = query_decode_us.saturating_add(us);
                    Value::Int(v)
                }
                QueryField::Codec => Value::Int(layer.meta.as_ref().map(|m| m.codec.value()).unwrap_or(0)),
            });
        }
        self.tick_decode_us = self.tick_decode_us.saturating_add(query_decode_us);
        match value {
            Some(v) => Ok(v),
            None => Ok(Value::Int(0)),
        }
    }
}

fn can_reuse_stream(layer: &Layer, file: &[u8]) -> bool {
    layer.file_arg == file && !layer.resolved.is_empty() && layer.meta.is_some() && layer.stream.borrow().is_some()
}

impl SoundAssets {
    fn prepare(&mut self, file: &[u8], opus: bool, counters: &Arc<StreamCounters>) -> PreparedSound {
        let mut out = PreparedSound::default();
        let cached = self.resolve_cache.get(file).cloned();
        let mut found: Option<(Vec<u8>, Vec<u8>)> = None;
        let mut probed: Option<Vec<Vec<u8>>> = None;
        let mut probe = false;
        match cached {
            Some(Some(name)) => {
                self.resolve_cache_hits = self.resolve_cache_hits.saturating_add(1);
                if let Some(hit) = self.pcm_cache.get(&name).filter(|_| self.loader.can_reuse_pcm(&name)) {
                    self.pcm_cache_hits = self.pcm_cache_hits.saturating_add(1);
                    let stream = Stream::pcm(name.clone(), Arc::clone(hit), Arc::clone(counters));
                    out.stream = Some((name, Ok(Box::new(stream))));
                    return out;
                }
                match self.loader.load(&name) {
                    Ok(Some(bytes)) => found = Some((name, bytes)),
                    _ => {
                        self.resolve_cache.remove(file);
                        probe = true;
                    }
                }
            }
            Some(None) => {
                self.resolve_cache_hits = self.resolve_cache_hits.saturating_add(1);
            }
            None => probe = true,
        }
        if probe {
            let candidates = load_candidates(file, opus);
            for name in &candidates {
                match self.loader.load(name) {
                    Ok(Some(bytes)) => {
                        found = Some((name.clone(), bytes));
                        break;
                    }
                    Ok(None) => {}
                    Err(d) => {
                        out.diags.push(d);
                    }
                }
            }

            if self.resolve_cache.len() >= RESOLVE_CACHE_CAP {
                self.resolve_cache.clear();
            }
            self.resolve_cache
                .insert(file.to_vec(), found.as_ref().map(|(name, _)| name.clone()));
            probed = Some(candidates);
        }
        let Some((resolved, bytes)) = found else {
            let candidates = probed.unwrap_or_else(|| load_candidates(file, opus));

            let tried = candidates
                .iter()
                .map(|candidate| display(candidate))
                .collect::<Vec<_>>()
                .join(", ");
            out.diags.push(error::verbose(
                code::FILE_MISSING,
                format!("SOUND file not found: {} (tried: {tried})", display(file)),
            ));
            return out;
        };
        let started = std::time::Instant::now();
        let stream = match meta::probe(&resolved, &bytes) {
            Ok(header) if header.codec == Codec::Ogg && header.is_exact() => {
                Stream::ogg(resolved.clone(), bytes, &header, Arc::clone(counters))
            }
            Ok(_) => {
                if let Some(hit) = self.pcm_cache.get(&resolved) {
                    self.pcm_cache_hits = self.pcm_cache_hits.saturating_add(1);
                    Ok(Stream::pcm(resolved.clone(), Arc::clone(hit), Arc::clone(counters)))
                } else {
                    let start = std::time::Instant::now();
                    let result = decode(&resolved, &bytes);
                    counters.add_us_direct(u64::try_from(start.elapsed().as_micros()).unwrap_or(u64::MAX));
                    out.full_decode = true;
                    result.map(|pcm| {
                        let pcm = Arc::new(pcm);
                        self.cache_put(resolved.clone(), Arc::clone(&pcm));
                        Stream::pcm(resolved.clone(), pcm, Arc::clone(counters))
                    })
                }
            }
            Err(diag) => Err(diag),
        };
        out.decode_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        out.stream = Some((resolved, stream.map(Box::new)));
        out
    }

    fn cache_put(&mut self, key: Vec<u8>, pcm: Arc<Pcm>) {
        let bytes_len = pcm.samples.len() * std::mem::size_of::<i16>();
        if let Some(old) = self.pcm_cache.remove(&key) {
            self.pcm_cache_bytes = self
                .pcm_cache_bytes
                .saturating_sub(old.samples.len() * std::mem::size_of::<i16>());
        }
        if bytes_len > PCM_CACHE_CAP {
            return;
        }
        while self.pcm_cache_bytes + bytes_len > PCM_CACHE_CAP {
            let Some((_, old)) = self.pcm_cache.pop_first() else {
                break;
            };
            self.pcm_cache_bytes = self
                .pcm_cache_bytes
                .saturating_sub(old.samples.len() * std::mem::size_of::<i16>());
        }
        self.pcm_cache_bytes += bytes_len;
        self.pcm_cache.insert(key, pcm);
    }
}

fn release_layer(layers: &mut BTreeMap<Vec<u8>, Layer>, key: &[u8]) {
    let Some(layer) = layers.get_mut(key) else {
        return;
    };
    if layer.state == PlayState::Stopped {
        return;
    }
    layer.file_arg.clear();
    layer.resolved.clear();
    layer.stream.replace(None);
    layer.start_ms = 0;
    layer.restart_ms = 0;
    layer.fade = Fade::none();
    layer.state = PlayState::Stopped;
}

fn reset_for_load(layer: &mut Layer) {
    layer.pan = 256;
    layer.pitch = 256;
    layer.start_ms = 0;
    layer.restart_ms = 0;
    layer.end_ms = 0;
    layer.set_position(0);
    layer.delay_ms = 0.0;
    layer.fade = Fade::none();
}

fn install_stream(layer: &mut Layer, stream: Box<Stream>) {
    layer.meta = Some(SoundMeta {
        file_type: match stream.codec() {
            Codec::Ogg => FileType::Ogg,
            Codec::Wav | Codec::Acm => FileType::Wav,
        },
        codec: stream.codec(),
        channels: stream.channels(),
        bits: stream.bits(),
        sample_rate: stream.sample_rate(),
    });
    layer.total_ms = stream.total_ms();
    layer.end_ms = layer.total_ms;
    layer.set_position(0);
    layer.state = PlayState::Loaded;
    layer.stream.replace(Some(stream));
}

fn fail_load(layer: &mut Layer, prev: (Option<SoundMeta>, i64)) {
    layer.meta = prev.0;
    layer.total_ms = prev.1;
    layer.stream.replace(None);
    layer.end_ms = 0;
    layer.set_position(0);
    layer.state = PlayState::Stopped;
}

fn start_play(layer: &mut Layer, fade_ms: i64) {
    if layer.stream.borrow().is_none() {
        return;
    }
    match layer.state {
        PlayState::Stopped | PlayState::Loaded => {
            if layer.end_ms <= layer.start_ms {
                layer.start_ms = 0;
            }

            layer.delay_ms = if layer.start_ms < 0 {
                -layer.start_ms as f64
            } else {
                0.0
            };
            layer.set_position(layer.start_ms.max(0).min(layer.total_ms.max(0)));

            layer.state = PlayState::Playing;
            if fade_ms > 0 {
                layer.volume_current = 0;
                layer.fade = Fade {
                    active: true,
                    start_ms: 0,
                    duration_ms: fade_ms,
                    from: 0,
                    to: layer.volume_target,
                };
            } else {
                layer.volume_current = layer.volume_target;
                layer.fade = Fade::none();
            }
        }
        PlayState::Playing | PlayState::Steady => {
            if fade_ms > 0 {
                layer.fade = Fade {
                    active: true,
                    start_ms: 0,
                    duration_ms: fade_ms,
                    from: layer.volume_current,
                    to: layer.volume_target,
                };
            } else {
                layer.volume_current = layer.volume_target;
            }
        }
        PlayState::FadingOut => {
            layer.fade = Fade::none();
            layer.state = PlayState::Stopped;
        }
    }
}

fn stop_play(layer: &mut Layer, fade_ms: i64) {
    if !layer.state.audible() {
        return;
    }
    if fade_ms > 0 {
        layer.state = PlayState::FadingOut;
        layer.fade = Fade {
            active: true,
            start_ms: 0,
            duration_ms: fade_ms,
            from: layer.volume_current,
            to: 0,
        };
    } else {
        layer.state = PlayState::Stopped;
        layer.fade = Fade::none();
        layer.delay_ms = 0.0;

        layer.volume_current = 256;
        layer.volume_target = 256;
    }
}

fn advance_layer(layer: &mut Layer, delta_ms: f64) {
    if !layer.state.audible() || layer.paused {
        return;
    }

    if layer.fade.active {
        layer.fade.start_ms += delta_ms.round() as i64;
        if layer.fade.start_ms >= layer.fade.duration_ms {
            layer.volume_current = layer.fade.to;
            layer.fade.active = false;
            if layer.state == PlayState::Playing {
                layer.state = PlayState::Steady;
            } else if layer.state == PlayState::FadingOut {
                layer.state = PlayState::Stopped;
                layer.volume_current = 256;
                layer.volume_target = 256;
                layer.fade = Fade::none();
                layer.delay_ms = 0.0;
                return;
            }
        } else {
            let num = (layer.fade.to - layer.fade.from) * layer.fade.start_ms;
            layer.volume_current = layer.fade.from + div_round(num, layer.fade.duration_ms.max(1));
        }
    }

    if layer.delay_ms > 0.0 {
        let take = delta_ms.min(layer.delay_ms);
        layer.delay_ms -= take;
        return;
    }

    let speed = layer.pitch.clamp(0, 512);
    let advance = delta_ms * (speed + 256) as f64 / 512.0;
    layer.playhead_ms += advance;
    layer.position_ms = layer.playhead_ms.round() as i64;

    if layer.position_ms >= layer.end_ms {
        let next = layer.loop_count.saturating_add(1);

        if layer.loop_setting != 0 && next == layer.loop_setting {
            layer.loop_setting = 0;
            layer.loop_count = 0;
            layer.set_position(0);

            layer.start_ms = 0;
            layer.restart_ms = 0;
            layer.delay_ms = 0.0;
            layer.state = PlayState::Stopped;
        } else {
            layer.loop_count = next;

            if layer.restart_ms < 0 {
                layer.delay_ms = -layer.restart_ms as f64;
                layer.set_position(0);
            } else {
                layer.delay_ms = 0.0;
                layer.set_position(layer.restart_ms);
            }
        }
    }
}

fn div_round(num: i64, den: i64) -> i64 {
    if den == 0 {
        return 0;
    }
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

fn pcm_data_sample(layer: &Layer, right: bool) -> (i64, u64) {
    let started = std::time::Instant::now();
    let value = pcm_data_sample_inner(layer, right);
    (value, u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX))
}

fn pcm_data_sample_inner(layer: &Layer, right: bool) -> i64 {
    let Some(meta) = layer.meta.as_ref() else {
        return -1;
    };

    if !matches!(meta.channels, 1 | 2) || !matches!(meta.bits, 8 | 16) {
        return -1;
    }
    let mut guard = layer.stream_mut();
    let Some(stream) = guard.as_mut() else {
        return -1;
    };
    let rate = stream.sample_rate() as f64;
    if rate == 0.0 {
        return -1;
    }
    let total = stream.total_frames();

    let frame = (layer.playhead_ms * rate / 1000.0).floor() as i64;
    if frame < 0 || frame as u64 >= total {
        return -1;
    }

    let abs16 = |v: i16| -> i64 { i64::from(i32::from(v).wrapping_abs() as i16) };
    if !right {
        return stream.sample(frame as u64, 0).map(abs16).unwrap_or(-1);
    }
    if meta.channels == 1 {
        return -1;
    }
    if meta.bits == 8 {
        return stream.sample(frame as u64, 1).map(abs16).unwrap_or(-1);
    }

    let next = frame as u64 + 1;
    if next >= total {
        return -1;
    }
    stream.sample(next, 0).map(abs16).unwrap_or(-1)
}

pub fn normalize_name(file: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(file.len());
    let mut i = 0;
    while i < file.len() {
        let step = yu_rt::cp932_text::char_len_at(file, i);
        if step == 2 {
            out.extend_from_slice(&file[i..i + step]);
            i += step;
            continue;
        }
        let b = file[i];
        out.push(match b {
            b'\\' => b'/',
            b'A'..=b'Z' => b + 0x20,
            other => other,
        });
        i += 1;
    }
    out
}

fn ends_with_ascii_ci(name: &[u8], suffix: &[u8]) -> bool {
    name.len() >= suffix.len() && name[name.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

pub fn probe_names(file: &[u8]) -> Vec<Vec<u8>> {
    let mut out = vec![file.to_vec()];
    if !(ends_with_ascii_ci(file, b".ogg") || ends_with_ascii_ci(file, b".wav") || ends_with_ascii_ci(file, b".opus")) {
        let mut ogg = file.to_vec();
        ogg.extend_from_slice(b".ogg");
        out.push(ogg);
        let mut wav = file.to_vec();
        wav.extend_from_slice(b".wav");
        out.push(wav);
    }
    out
}

pub fn probe_names_opus(file: &[u8]) -> Vec<Vec<u8>> {
    let mut out = vec![file.to_vec()];
    if !(ends_with_ascii_ci(file, b".ogg") || ends_with_ascii_ci(file, b".wav") || ends_with_ascii_ci(file, b".opus")) {
        for ext in [b".wav".as_slice(), b".ogg", b".opus"] {
            let mut name = file.to_vec();
            name.extend_from_slice(ext);
            out.push(name);
        }
    }
    out
}

fn load_candidates(file: &[u8], opus: bool) -> Vec<Vec<u8>> {
    let file = normalize_name(file);
    if opus {
        probe_names_opus(&file)
    } else {
        probe_names(&file)
    }
}

fn prefetch_stream(layer: &Layer, position_ms: i64) -> u64 {
    let started = std::time::Instant::now();
    if let Some(stream) = layer.stream.borrow_mut().as_mut() {
        stream.prefetch(position_ms, LEAD_MS);
    }
    u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX)
}

fn normalize_start(value: i64, total_ms: i64) -> i64 {
    if value < 0 {
        value
    } else if value >= total_ms {
        0
    } else {
        value
    }
}

fn display(bytes: &[u8]) -> String {
    let mut s = String::new();
    for &b in bytes {
        if (0x20..0x7f).contains(&b) {
            s.push(b as char);
        } else {
            s.push_str(&format!("\\x{b:02x}"));
        }
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn async_sound_reads_outside_mixer_lock_and_reuses_pcm() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        struct CheckedLoader {
            state: std::sync::Weak<Mutex<SoundState>>,
            reads: Arc<AtomicUsize>,
        }
        impl SoundLoader for CheckedLoader {
            fn can_reuse_pcm(&self, name: &[u8]) -> bool {
                name == b"click.wav"
            }

            fn load(&self, name: &[u8]) -> Result<Option<Vec<u8>>, Diag> {
                let state = self.state.upgrade().unwrap();
                let _guard = state.try_lock().expect("mixer blocked during I/O");
                self.reads.fetch_add(1, Ordering::Relaxed);
                if name != b"click.wav" {
                    return Ok(None);
                }
                let mut data = std::io::Cursor::new(Vec::new());
                let mut wav = hound::WavWriter::new(
                    &mut data,
                    hound::WavSpec {
                        channels: 1,
                        sample_rate: 8_000,
                        bits_per_sample: 16,
                        sample_format: hound::SampleFormat::Int,
                    },
                )
                .unwrap();
                for _ in 0..80 {
                    wav.write_sample(100i16).unwrap();
                }
                wav.finalize().unwrap();
                Ok(Some(data.into_inner()))
            }
        }
        let reads = Arc::new(AtomicUsize::new(0));
        let sound = Arc::new_cyclic(|state| {
            let mut sound = SoundState::new(Box::new(CheckedLoader {
                state: state.clone(),
                reads: Arc::clone(&reads),
            }));
            sound.set_async_decode(true);
            Mutex::new(sound)
        });
        let mut cmd = SoundCommand {
            file: Some(b"click.wav".to_vec()),
            ..Default::default()
        };
        for id in ["A", "A", "B"] {
            cmd.id = id.as_bytes().to_vec();
            SoundState::apply_shared(&sound, &cmd);
        }
        assert_eq!(reads.load(Ordering::Relaxed), 1);
        let mut guard = sound.lock().unwrap();
        assert_eq!(guard.pcm_cache_hits(), 1);
        assert_eq!(guard.take_decode_stats().full_decodes, 1);
        assert!(guard.diags().is_empty());
        drop(guard);
        cmd.file = Some(b"missing.wav".to_vec());
        SoundState::apply_shared(&sound, &cmd);
        assert_eq!(reads.load(Ordering::Relaxed), 2);
        assert_eq!(sound.lock().unwrap().diags().last().unwrap().code, code::FILE_MISSING);
    }

    #[test]
    fn query_field_order_is_an_inverse_mapping() {
        assert_eq!(QUERY_FIELDS_IN_ORDER.len(), 22);
        for (index, field) in QUERY_FIELDS_IN_ORDER.iter().enumerate() {
            assert_eq!(usize::from(field.order()), index, "{field:?}");
        }
    }
}
