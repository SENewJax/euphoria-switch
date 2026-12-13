use std::rc::Rc;

use southstar_codecs::plmpeg::{Frame as PlmFrame, Plm};
use yu_log::{Boundary, Diag};
use yu_rt::event::{MovieAudioInfo, MovieFrame, MovieGeometry, MovieHost};

pub struct PlmMovieHost {
    plm: Option<Plm>,

    media: Option<(u32, u32)>,

    frame_interval: f64,

    playing: bool,

    start_ms: Option<u64>,

    ended: bool,

    volume: i64,

    geometry: MovieGeometry,

    rgba: Vec<u8>,
    frame_ready: bool,
    chroma_columns: Vec<usize>,
    chroma_width: usize,

    size: (u32, u32),

    frame_time: Option<f64>,

    has_audio: bool,

    audio_rate: u32,

    audio_time: f64,

    audio_out: Vec<i16>,

    audio_packets: u64,
}

impl Default for PlmMovieHost {
    fn default() -> Self {
        Self::new()
    }
}

impl PlmMovieHost {
    #[must_use]
    pub fn new() -> Self {
        Self {
            plm: None,
            media: None,
            frame_interval: 1.0 / 30.0,
            playing: false,
            start_ms: None,
            ended: false,
            volume: 256,
            geometry: MovieGeometry::default(),
            rgba: Vec::new(),
            frame_ready: false,
            chroma_columns: Vec::new(),
            chroma_width: 0,
            size: (0, 0),
            frame_time: None,
            has_audio: false,
            audio_rate: 0,
            audio_time: 0.0,
            audio_out: Vec::new(),
            audio_packets: 0,
        }
    }

    #[must_use]
    pub fn has_audio(&self) -> bool {
        self.has_audio
    }

    #[must_use]
    pub fn audio_rate(&self) -> u32 {
        self.audio_rate
    }

    #[must_use]
    pub fn audio_packets(&self) -> u64 {
        self.audio_packets
    }

    #[must_use]
    pub fn pending_audio_samples(&self) -> usize {
        self.audio_out.len()
    }

    #[must_use]
    pub fn media_size(&self) -> Option<(u32, u32)> {
        self.media
    }

    fn convert_frame(&mut self, frame: &PlmFrame<'_>) {
        let (w, h) = (frame.width, frame.height);
        if w == 0 || h == 0 {
            return;
        }
        if self.size != (w as u32, h as u32) || self.rgba.len() != w * h * 4 {
            self.size = (w as u32, h as u32);
            self.rgba.resize(w * h * 4, 0);
        }
        let chroma_w = frame.cr.width;
        let chroma_h = frame.cr.height;
        if self.chroma_columns.len() != w || self.chroma_width != chroma_w {
            self.chroma_width = chroma_w;
            self.chroma_columns.clear();
            self.chroma_columns.extend((0..w).map(|x| x * chroma_w / w));
        }
        for y in 0..h {
            let row = y * w;
            let cy = if chroma_h == 0 {
                0
            } else {
                (y * chroma_h / h).min(chroma_h - 1)
            };
            for (x, &cx) in self.chroma_columns.iter().enumerate() {
                let luma = frame.y.data[row + x] as i32;
                let cb = frame.cb.data[cy * chroma_w + cx] as i32 - 128;
                let cr = frame.cr.data[cy * chroma_w + cx] as i32 - 128;
                let c = (luma - 16).max(0);
                let r = ((298 * c + 409 * cr + 128) >> 8).clamp(0, 255) as u8;
                let g = ((298 * c - 100 * cb - 208 * cr + 128) >> 8).clamp(0, 255) as u8;
                let b = ((298 * c + 516 * cb + 128) >> 8).clamp(0, 255) as u8;
                let o = (row + x) * 4;
                self.rgba[o] = r;
                self.rgba[o + 1] = g;
                self.rgba[o + 2] = b;
                self.rgba[o + 3] = 255;
            }
        }
        self.frame_ready = true;
    }

    fn current(&self) -> Option<MovieFrame<'_>> {
        let (w, h) = self.size;
        if !self.frame_ready || w == 0 || h == 0 || self.rgba.is_empty() {
            return None;
        }
        Some(MovieFrame {
            width: w,
            height: h,
            rgba: &self.rgba,
        })
    }

    fn advance_to(&mut self, target: f64, budget: u32) {
        let Some(mut plm) = self.plm.take() else {
            return;
        };

        let rate = plm.framerate();
        if rate > 0.0 {
            self.frame_interval = 1.0 / rate;
        }
        let mut used = 0u32;
        while used < budget {
            if let Some(time) = self.frame_time {
                if time + self.frame_interval > target {
                    break;
                }
            }
            match plm.decode_video() {
                Some(frame) => {
                    let time = frame.time;
                    self.convert_frame(&frame);
                    self.frame_time = Some(time);
                    used += 1;
                }
                None => {
                    self.ended = true;
                    break;
                }
            }
        }
        self.plm = Some(plm);
    }

    fn pump_audio(&mut self, target: f64) {
        if !self.has_audio || self.audio_rate == 0 {
            return;
        }
        let Some(mut plm) = self.plm.take() else {
            return;
        };
        let rate = f64::from(self.audio_rate);
        let lead = 0.20;
        let mut packets = 0u32;
        while packets < 32 && self.audio_time <= target + lead {
            let Some(samples) = plm.decode_audio() else {
                break;
            };
            let frames = samples.interleaved.len() / 2;
            self.audio_out.reserve(samples.interleaved.len());
            for &sample in &samples.interleaved {
                self.audio_out.push((sample * 32767.0) as i16);
            }
            self.audio_time = samples.time + frames as f64 / rate;
            packets += 1;
        }
        self.audio_packets += u64::from(packets);
        self.plm = Some(plm);
    }
}

impl MovieHost for PlmMovieHost {
    fn open(&mut self, file: &[u8], bytes: &[u8]) -> Result<(), Diag> {
        self.open_owned(file, bytes.to_vec())
    }

    fn open_owned(&mut self, _file: &[u8], bytes: Vec<u8>) -> Result<(), Diag> {
        let mut plm = Plm::new(bytes);
        if !plm.has_headers() {
            return Err(Diag::recoverable("movie.decode", Boundary::Data).with_detail(
                "movie container/bitstream is not parseable (pl_mpeg supports only MPEG-1 program streams)".to_string(),
            ));
        }
        let (w, h) = (plm.width(), plm.height());
        if w <= 0 || h <= 0 {
            return Err(Diag::recoverable("movie.decode", Boundary::Data)
                .with_detail("movie has no decodable video stream".to_string()));
        }
        let rate = plm.framerate();
        self.frame_interval = if rate > 0.0 { 1.0 / rate } else { 1.0 / 30.0 };

        let audio_streams = plm.num_audio_streams();
        let audio_rate = if audio_streams > 0 {
            plm.samplerate().max(0) as u32
        } else {
            0
        };
        self.has_audio = audio_rate > 0;
        self.audio_rate = audio_rate;
        self.audio_time = 0.0;
        self.audio_out.clear();
        self.audio_packets = 0;
        self.media = Some((w as u32, h as u32));
        self.size = (0, 0);
        self.rgba.clear();
        self.frame_ready = false;
        self.frame_time = None;
        self.ended = false;
        self.playing = false;
        self.start_ms = None;
        self.plm = Some(plm);
        Ok(())
    }

    fn set_playing(&mut self, playing: bool) -> Result<(), Diag> {
        if playing == self.playing {
            return Ok(());
        }
        self.playing = playing;

        if playing {
            if self.start_ms.is_none() {
                self.start_ms = None;
            }
        } else {
            self.start_ms = None;
        }
        Ok(())
    }

    fn set_volume(&mut self, volume: i64) {
        self.volume = volume;
    }

    fn set_geometry(&mut self, geometry: MovieGeometry) {
        self.geometry = geometry;
    }

    fn is_playing(&mut self) -> bool {
        self.playing && !self.ended
    }

    fn frame(&mut self, now_ms: u64) -> Option<MovieFrame<'_>> {
        if self.playing && !self.ended {
            let start = *self.start_ms.get_or_insert(now_ms);
            let target = now_ms.saturating_sub(start) as f64 / 1000.0;
            self.advance_to(target, 4);
            self.pump_audio(target);
        }
        self.current()
    }

    fn take_frame(&mut self, now_ms: u64) -> Option<(u32, u32, Vec<u8>)> {
        // Always advance the audio lead, including ticks between video frames.
        // The texture store keeps the last frame visible until the next decode.
        self.frame(now_ms)?;
        self.frame_ready = false;
        Some((self.size.0, self.size.1, std::mem::take(&mut self.rgba)))
    }

    fn recycle_frame_buffer(&mut self, rgba: Vec<u8>) {
        if !self.frame_ready && rgba.capacity() > self.rgba.capacity() {
            self.rgba = rgba;
        }
    }

    fn take_audio(&mut self, out: &mut Vec<i16>) -> Option<MovieAudioInfo> {
        self.take_audio_limited(out, usize::MAX)
    }

    fn take_audio_limited(&mut self, out: &mut Vec<i16>, max_frames: usize) -> Option<MovieAudioInfo> {
        if !self.has_audio || self.audio_rate == 0 {
            return None;
        }

        let channels = 2usize;
        let frames = self.audio_out.len() / channels;
        let take = max_frames.min(frames);
        if take > 0 {
            let samples = take * channels;
            out.extend_from_slice(&self.audio_out[..samples]);
            self.audio_out.drain(..samples);
        }
        Some(MovieAudioInfo {
            sample_rate: self.audio_rate,
            channels: 2,
        })
    }

    fn backend_label(&self) -> &'static str {
        "builtin"
    }

    fn close(&mut self) {
        self.plm = None;
        self.media = None;
        self.rgba.clear();
        self.frame_ready = false;
        self.size = (0, 0);
        self.frame_time = None;
        self.playing = false;
        self.ended = false;
        self.start_ms = None;
        self.has_audio = false;
        self.audio_rate = 0;
        self.audio_time = 0.0;
        self.audio_out.clear();
        self.audio_packets = 0;
    }
}

impl PlmMovieHost {
    #[must_use]
    pub fn frame_shared(&self) -> Option<(u32, u32, Rc<Vec<u8>>)> {
        let frame = self.current()?;
        Some((frame.width, frame.height, Rc::new(frame.rgba.to_vec())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taking_a_decoded_frame_transfers_once_and_reuses_the_returned_pixels() {
        use southstar_codecs::plmpeg::Plane;
        let mut host = PlmMovieHost::new();
        let frame = PlmFrame {
            time: 0.0,
            width: 3,
            height: 2,
            y: Plane {
                width: 3,
                height: 2,
                data: &[16, 235, 16, 235, 16, 235],
            },
            cr: Plane {
                width: 2,
                height: 1,
                data: &[128, 128],
            },
            cb: Plane {
                width: 2,
                height: 1,
                data: &[128, 255],
            },
        };
        host.convert_frame(&frame);
        let first_ptr = host.rgba.as_ptr();
        let borrowed = host.frame(1).unwrap().rgba.to_vec();
        let (w, h, pixels) = host.take_frame(2).unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(pixels.as_ptr(), first_ptr);
        assert_eq!(pixels, borrowed);
        assert_eq!(&pixels[..12], &[0, 0, 0, 255, 255, 255, 255, 255, 0, 0, 255, 255]);
        host.recycle_frame_buffer(pixels);
        assert!(host.take_frame(3).is_none());
        host.convert_frame(&frame);
        let (_, _, next) = host.take_frame(4).unwrap();
        assert_eq!(next.as_ptr(), first_ptr);
        assert_eq!(next, borrowed);
        host.close();
        host.recycle_frame_buffer(next);
        assert!(host.take_frame(5).is_none());
    }

    fn sample() -> Option<Vec<u8>> {
        let root = std::env::var("YURIS_SAMPLE_SDK0495").ok()?;
        let path = format!("{root}/data/pac/op_movie.mpg");
        std::fs::read(&path).ok()
    }

    #[test]
    fn decodes_official_sample() {
        let Some(bytes) = sample() else {
            if std::env::var("YURIS_REQUIRE_SAMPLES").ok().as_deref() == Some("1") {
                panic!("YURIS_REQUIRE_SAMPLES=1 but YURIS_SAMPLE_SDK0495/data/pac/op_movie.mpg is missing");
            }
            return;
        };
        let mut host = PlmMovieHost::new();
        host.open(b"pac/op_movie.mpg", &bytes).expect("open");
        assert_eq!(host.media_size(), Some((800, 600)));
        assert!(host.frame(0).is_none(), "no frame before playback");

        host.set_playing(true).expect("play");

        let frame = host.frame(500).expect("frame at 0.5s");
        assert_eq!((frame.width, frame.height), (800, 600));
        assert_eq!(frame.rgba.len(), 800 * 600 * 4);
        assert!(frame.rgba.chunks_exact(4).all(|p| p[3] == 255), "alpha is always 255");

        let distinct: std::collections::BTreeSet<[u8; 4]> =
            frame.rgba.chunks_exact(4).map(|p| [p[0], p[1], p[2], p[3]]).collect();
        assert!(distinct.len() > 64, "too few distinct colors: {}", distinct.len());

        host.set_playing(false).expect("pause");
        let paused = host.frame(10_000).expect("paused frame");
        assert_eq!(paused.rgba.len(), 800 * 600 * 4);
        assert!(!host.is_playing());

        host.set_playing(true).expect("resume");
        let _ = host.frame(20_000);
        assert!(
            host.is_playing() || host.ended,
            "after 2s it should be ended or still playing"
        );

        host.close();
        assert!(host.frame(30_000).is_none(), "no frames after close");
    }

    #[test]
    fn rejects_non_mpeg1() {
        let mut host = PlmMovieHost::new();
        let err = host
            .open(b"x.avi", b"RIFF\x00\x00\x00\x00AVI LIST")
            .expect_err("non-MPEG-1 input must fail");
        assert_eq!(err.code, "movie.decode");
    }

    #[test]
    fn decodes_mp2_audio_track() {
        let Some(path) = std::env::var_os("YURIS_SAMPLE_MOVIE_MP2") else {
            if std::env::var("YURIS_REQUIRE_SAMPLES").ok().as_deref() == Some("1") {
                panic!("YURIS_REQUIRE_SAMPLES=1 but YURIS_SAMPLE_MOVIE_MP2 is missing");
            }
            println!("SKIP[count=1] decodes_mp2_audio_track: missing YURIS_SAMPLE_MOVIE_MP2");
            return;
        };
        let bytes = std::fs::read(&path).expect("failed to read the MP2 movie sample");
        let mut host = PlmMovieHost::new();
        host.open(b"trance_Ignis.mpg", &bytes).expect("open");
        assert!(host.has_audio(), "sample should have an MP2 audio track");
        assert_eq!(host.audio_rate(), 48_000, "sample MP2 is 48kHz");
        host.set_playing(true).expect("play");

        let mut frames = 0usize;
        let mut nonzero = false;
        for tick in 0..90u64 {
            let _ = host.frame(tick * 16);
            let mut pcm = Vec::new();
            if host.take_audio(&mut pcm).is_some() {
                frames += pcm.len() / 2;
                nonzero |= pcm.iter().any(|s| *s != 0);
            }
        }
        assert!(host.audio_packets() > 0, "should decode at least one MP2 packet");
        assert!(
            frames > 40_000,
            "a 1.5s movie should deliver >0.8s of audio, got {frames} frames"
        );
        assert!(nonzero, "audio samples must not be all zero");

        host.close();
        assert!(!host.has_audio());
    }
}
