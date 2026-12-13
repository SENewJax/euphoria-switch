use std::cell::RefCell;
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

use rustc_hash::{FxHashMap, FxHashSet};

use yu_gfx::{ImageFormat, TextureRef};
use yu_log::{Boundary, Diag, Severity};
use yu_vfs::{Codec, DataSource, EntryKind, LookupKey};

#[cfg(any(target_os = "android", target_os = "horizon"))]
use crate::core::tuning::PngBackend;
use crate::core::tuning::RenderTuning;

pub mod code {

    pub const MISSING: &str = "asset.missing";

    pub const DECODE: &str = "asset.decode";

    pub const UNSUPPORTED: &str = "asset.unsupported";

    pub const MOVIE: &str = "asset.movie";
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Texture {
    pub width: u32,
    pub height: u32,

    pub rgba: Vec<u8>,
}

pub const SOLID_BLACK_PX: [u8; 4] = [0, 0, 0, 255];

pub const SOLID_EMPTY: [u8; 4] = [0, 0, 0, 0];

impl Texture {
    pub fn solid_black_1x1() -> Self {
        Self {
            width: 1,
            height: 1,
            rgba: SOLID_BLACK_PX.to_vec(),
        }
    }

    pub fn pixel(&self, x: u32, y: u32) -> Option<[u8; 4]> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let i = ((y as usize) * (self.width as usize) + x as usize) * 4;
        Some([self.rgba[i], self.rgba[i + 1], self.rgba[i + 2], self.rgba[i + 3]])
    }

    fn from_rgba8(img: image::RgbaImage) -> Self {
        Self {
            width: img.width(),
            height: img.height(),
            rgba: img.into_raw(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetIssue {
    pub key: Vec<u8>,

    pub code: String,

    pub detail: String,
}

impl AssetIssue {
    pub fn key_display(&self) -> String {
        display_bytes(&self.key)
    }
}

const MAX_FAILED_CACHE_ENTRIES: usize = 4096;

type CacheKey = std::rc::Rc<[u8]>;

/// A sampler can inspect the renderer's decoded assets without pinning them
/// in either cache. Movie frames and runtime RGBA overlays are never published.
#[derive(Clone, Default)]
pub struct TextureSamples(Rc<RefCell<FxHashMap<CacheKey, Weak<Texture>>>>);

impl TextureSamples {
    pub fn get(&self, key: &[u8]) -> Option<Rc<Texture>> {
        self.0.borrow().get(key)?.upgrade()
    }
}

struct Cached {
    resolved: Option<CacheKey>,

    result: Result<std::rc::Rc<Texture>, Diag>,
}

struct Entry {
    cached: Cached,
    bytes: usize,
    used: u64,
    inserted: u64,

    issue: Option<std::rc::Rc<AssetIssue>>,
}

struct PrefetchJob {
    key: Vec<u8>,
    resolved: Vec<u8>,
    lookup: LookupKey,
    claimed: Arc<AtomicBool>,
}

enum PrefetchOutcome {
    Decoded(Result<Texture, String>),
    ReadFailed,
}

struct PrefetchDone {
    key: Vec<u8>,
    resolved: Vec<u8>,
    outcome: PrefetchOutcome,
    claimed: Arc<AtomicBool>,
}

struct Prefetched {
    tex: std::rc::Rc<Texture>,
    resolved: Vec<u8>,
    used: u64,
}

struct PrefetchWorker {
    jobs: Option<std::sync::mpsc::SyncSender<PrefetchJob>>,
    done: std::sync::mpsc::Receiver<PrefetchDone>,
    handle: Option<std::thread::JoinHandle<()>>,

    pending: FxHashMap<Vec<u8>, Arc<AtomicBool>>,
}

impl Drop for PrefetchWorker {
    fn drop(&mut self) {
        for claimed in self.pending.values() {
            claimed.store(true, Ordering::Relaxed);
        }
        self.jobs.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

const PREFETCH_MAX_PENDING: usize = 32;

type PreloadJob = (Vec<u8>, Vec<u8>, LookupKey);
type PreloadOutcome = Result<(usize, Result<Texture, String>), Diag>;

fn decode_preload(source: &dyn DataSource, lookup: &LookupKey, tuning: RenderTuning) -> PreloadOutcome {
    let bytes = source.open(lookup)?;
    let result = std::panic::catch_unwind(|| decode_asset(&bytes, tuning))
        .unwrap_or_else(|_| Err("PNG decode thread panicked".to_string()));
    Ok((bytes.len(), result))
}

struct PreloadBatch {
    jobs: Vec<PreloadJob>,
    next: AtomicUsize,
}

type PreloadRequest = (Arc<PreloadBatch>, mpsc::Sender<(usize, PreloadOutcome)>);

struct PreloadPool {
    limit: usize,
    workers: Vec<(mpsc::SyncSender<PreloadRequest>, std::thread::JoinHandle<()>)>,
}

impl PreloadPool {
    fn new() -> Self {
        let limit = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(1))
            .unwrap_or(3)
            .clamp(1, 4);
        Self {
            limit,
            workers: Vec::new(),
        }
    }

    fn decode(
        &mut self,
        source: &Arc<dyn DataSource>,
        tuning: RenderTuning,
        batch: &Arc<PreloadBatch>,
    ) -> Vec<Option<PreloadOutcome>> {
        let count = batch.jobs.len().min(self.limit);
        while self.workers.len() < count {
            let (tx, rx) = mpsc::sync_channel::<PreloadRequest>(1);
            let source = Arc::clone(source);
            let worker = std::thread::Builder::new()
                .name(format!("yu-asset-load-{}", self.workers.len()))
                .spawn(move || {
                    while let Ok((batch, done)) = rx.recv() {
                        loop {
                            let index = batch.next.fetch_add(1, Ordering::Relaxed);
                            let Some((_, _, lookup)) = batch.jobs.get(index) else {
                                break;
                            };
                            let outcome = decode_preload(source.as_ref(), lookup, tuning);
                            if done.send((index, outcome)).is_err() {
                                break;
                            }
                        }
                    }
                });
            match worker {
                Ok(handle) => self.workers.push((tx, handle)),
                Err(err) => {
                    self.limit = self.workers.len();
                    log::warn!(target: "yu-render", "[asset] reducing preload pool to {} workers: {err}", self.limit);
                    break;
                }
            }
        }
        // One reply channel per batch. Losing a worker closes its sender, so
        // a missing result never strands the caller waiting for a fixed count.
        let (done, results) = mpsc::channel();
        let mut submitted = false;
        for (tx, _) in self.workers.iter().take(count) {
            submitted |= tx.send((Arc::clone(batch), done.clone())).is_ok();
        }
        drop(done);
        if !submitted {
            self.workers.clear();
            return batch
                .jobs
                .iter()
                .map(|(_, _, lookup)| Some(decode_preload(source.as_ref(), lookup, tuning)))
                .collect();
        }
        let mut ordered: Vec<_> = (0..batch.jobs.len()).map(|_| None).collect();
        for (index, outcome) in results {
            ordered[index] = Some(outcome);
        }
        self.workers.retain(|(_, worker)| !worker.is_finished());
        ordered
    }
}

impl Drop for PreloadPool {
    fn drop(&mut self) {
        for (tx, handle) in self.workers.drain(..) {
            drop(tx);
            let _ = handle.join();
        }
    }
}

pub struct TextureStore {
    source: std::sync::Arc<dyn DataSource>,
    codec: Codec,
    probe_order: Vec<ImageFormat>,
    cache: FxHashMap<CacheKey, Entry>,
    samples: TextureSamples,

    issues: FxHashMap<(Vec<u8>, std::borrow::Cow<'static, str>), std::rc::Rc<AssetIssue>>,
    solid: Texture,
    decoded: u64,

    decode_us: u64,
    decode_bytes: u64,

    budget_bytes: usize,

    resident_bytes: usize,

    clock: u64,

    failed_entries: usize,

    trim_bounds: FxHashMap<Vec<u8>, FxHashMap<i64, Option<(u32, u32, u32, u32)>>>,

    fresh: FxHashSet<CacheKey>,

    evicted: u64,

    evicted_keys: Vec<Vec<u8>>,

    budget_warned: bool,

    name_fallback: bool,

    name_fallback_hits: u64,

    movie_keeper: FxHashMap<Vec<u8>, u32>,

    movies: FxHashMap<Vec<u8>, MovieSlot>,

    prefetch: Option<PrefetchWorker>,
    preload_pool: Option<PreloadPool>,

    tuning: RenderTuning,

    prefetch_pool: FxHashMap<Vec<u8>, Prefetched>,
    prefetch_bytes: usize,
    prefetch_budget_bytes: usize,
    prefetch_clock: u64,

    prefetch_hits: u64,

    prefetch_dropped: u64,

    prefetch_errors: u64,
}

#[derive(Clone)]
enum MovieSlot {
    Missing,

    Ready {
        path: Vec<u8>,
        container: std::rc::Rc<yu_format::ymv::DecryptedYmv>,
    },

    Broken {
        path: Vec<u8>,
        code: String,
        detail: String,
    },
}

impl TextureStore {
    #[must_use]
    pub fn decode_stats(&self) -> (u64, u64) {
        (self.decode_us, self.decode_bytes)
    }

    pub fn new(source: Box<dyn DataSource>, codec: Codec, probe_order: Vec<ImageFormat>) -> Self {
        Self::new_with_tuning(source, codec, probe_order, RenderTuning::default())
    }

    pub fn new_with_tuning(
        source: Box<dyn DataSource>,
        codec: Codec,
        probe_order: Vec<ImageFormat>,
        tuning: RenderTuning,
    ) -> Self {
        let source: std::sync::Arc<dyn DataSource> = std::sync::Arc::from(source);
        let prefetch = if tuning.prefetch {
            match Self::spawn_prefetch_worker(std::sync::Arc::clone(&source), tuning) {
                Ok(worker) => Some(worker),
                Err(err) => {
                    log::warn!(
                        target: "yu-render",
                        "[asset] prefetch worker failed to start; falling back to fully synchronous loading: {err}"
                    );
                    None
                }
            }
        } else {
            None
        };
        Self {
            source,
            codec,
            probe_order,
            cache: FxHashMap::default(),
            samples: TextureSamples::default(),
            issues: FxHashMap::default(),
            solid: Texture::solid_black_1x1(),
            decoded: 0,
            decode_us: 0,
            decode_bytes: 0,
            budget_bytes: tuning.asset_cache_mb.saturating_mul(1024 * 1024),
            resident_bytes: 0,
            clock: 0,
            failed_entries: 0,
            trim_bounds: FxHashMap::default(),
            fresh: FxHashSet::default(),
            evicted: 0,
            evicted_keys: Vec::new(),
            budget_warned: false,
            name_fallback: tuning.asset_name_fallback,
            name_fallback_hits: 0,
            movie_keeper: FxHashMap::default(),
            movies: FxHashMap::default(),
            prefetch,
            preload_pool: None,
            tuning,
            prefetch_pool: FxHashMap::default(),
            prefetch_bytes: 0,
            prefetch_budget_bytes: tuning.prefetch_mb.saturating_mul(1024 * 1024),
            prefetch_clock: 0,
            prefetch_hits: 0,
            prefetch_dropped: 0,
            prefetch_errors: 0,
        }
    }

    fn spawn_prefetch_worker(
        source: std::sync::Arc<dyn DataSource>,
        tuning: RenderTuning,
    ) -> std::io::Result<PrefetchWorker> {
        let (job_tx, job_rx) = std::sync::mpsc::sync_channel::<PrefetchJob>(PREFETCH_MAX_PENDING);
        let (done_tx, done_rx) = std::sync::mpsc::channel::<PrefetchDone>();
        let handle = std::thread::Builder::new()
            .name("yu-asset-prefetch".to_string())
            .spawn(move || {
                while let Ok(job) = job_rx.recv() {
                    if job.claimed.swap(true, Ordering::Relaxed) {
                        continue; // A foreground request already took this queued job.
                    }
                    let outcome = match source.open(&job.lookup) {
                        Ok(bytes) => {
                            let result = std::panic::catch_unwind(|| decode_asset(&bytes, tuning))
                                .unwrap_or_else(|_| Err("prefetch decode thread panicked".to_string()));
                            PrefetchOutcome::Decoded(result)
                        }
                        Err(_) => PrefetchOutcome::ReadFailed,
                    };
                    if done_tx
                        .send(PrefetchDone {
                            key: job.key,
                            resolved: job.resolved,
                            outcome,
                            claimed: job.claimed,
                        })
                        .is_err()
                    {
                        break;
                    }
                }
            })?;
        Ok(PrefetchWorker {
            jobs: Some(job_tx),
            done: done_rx,
            handle: Some(handle),
            pending: FxHashMap::default(),
        })
    }

    #[must_use]
    pub fn prefetch_enabled(&self) -> bool {
        self.prefetch.is_some()
    }

    pub fn set_prefetch_enabled(&mut self, enabled: bool) {
        if enabled == self.prefetch.is_some() {
            return;
        }
        if enabled {
            match Self::spawn_prefetch_worker(std::sync::Arc::clone(&self.source), self.tuning) {
                Ok(worker) => self.prefetch = Some(worker),
                Err(err) => log::warn!(
                    target: "yu-render",
                    "[asset] prefetch worker failed to start; staying fully synchronous: {err}"
                ),
            }
        } else {
            self.prefetch = None;
            for key in self.prefetch_pool.keys() {
                self.samples.0.borrow_mut().remove(key.as_slice());
            }
            self.prefetch_pool.clear();
            self.prefetch_bytes = 0;
        }
    }

    pub fn set_prefetch_budget_bytes(&mut self, bytes: usize) {
        self.prefetch_budget_bytes = bytes;
        self.evict_prefetch();
    }

    #[must_use]
    pub fn prefetch_stats(&self) -> (u64, u64, u64, usize, usize) {
        (
            self.prefetch_hits,
            self.prefetch_dropped,
            self.prefetch_errors,
            self.prefetch_bytes,
            self.prefetch.as_ref().map_or(0, |w| w.pending.len()),
        )
    }

    pub fn prefetch_request(&mut self, keys: &[Vec<u8>]) -> u64 {
        if self.prefetch.is_none() {
            return 0;
        }
        self.drain_prefetch();
        let mut queued = 0u64;
        for key in keys {
            if self.cache.contains_key(key.as_slice()) || self.prefetch_pool.contains_key(key) {
                continue;
            }
            let Some(worker) = self.prefetch.as_ref() else {
                break;
            };
            if worker.pending.contains_key(key) {
                continue;
            }
            if worker.pending.len() >= PREFETCH_MAX_PENDING {
                break;
            }
            let (resolved, lookup) = match self.resolve_lookup(key) {
                Ok(value) => value,
                Err(_) => continue,
            };
            let Some(worker) = self.prefetch.as_mut() else {
                break;
            };
            let claimed = Arc::new(AtomicBool::new(false));
            let sent = worker.jobs.as_ref().is_some_and(|jobs| {
                jobs.try_send(PrefetchJob {
                    key: key.clone(),
                    resolved,
                    lookup,
                    claimed: Arc::clone(&claimed),
                })
                .is_ok()
            });
            if sent {
                worker.pending.insert(key.clone(), claimed);
                queued += 1;
            } else {
                // Foreground claims can leave cancelled tickets in the channel.
                // Stop probing paths until the worker has drained those tickets.
                break;
            }
        }
        queued
    }

    fn drain_prefetch(&mut self) {
        self.collect_prefetch(None);
    }

    // Take back queued work instead of waiting behind unrelated requests. Only
    // a job already running (or finished) can win the claim against the caller.
    fn already_decoding(&mut self, key: &[u8]) -> bool {
        let Some(worker) = self.prefetch.as_mut() else {
            return false;
        };
        let Some(claimed) = worker.pending.get(key) else {
            return false;
        };
        if claimed.swap(true, Ordering::Relaxed) {
            return true;
        }
        worker.pending.remove(key);
        false
    }

    fn collect_prefetch(&mut self, wanted: Option<&[u8]>) {
        while let Some(worker) = self.prefetch.as_mut() {
            let result = if wanted.is_some_and(|key| worker.pending.contains_key(key)) {
                match worker.done.recv() {
                    Ok(done) => done,
                    Err(_) => {
                        worker.pending.clear();
                        break;
                    }
                }
            } else {
                match worker.done.try_recv() {
                    Ok(done) => done,
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        worker.pending.clear();
                        break;
                    }
                }
            };
            // A runtime overwrite may have invalidated even a running job.
            // Its completion must not remove a new request for the same key.
            let current = worker.pending.get(&result.key);
            if !current.is_some_and(|p| Arc::ptr_eq(p, &result.claimed)) {
                self.prefetch_dropped += 1;
                continue;
            }
            worker.pending.remove(&result.key);
            match result.outcome {
                PrefetchOutcome::Decoded(Ok(texture)) if wanted == Some(result.key.as_slice()) => {
                    self.accept_prefetch(&result.key, &result.resolved, Rc::new(texture));
                    break;
                }
                PrefetchOutcome::Decoded(Ok(texture)) => {
                    if self.cache.contains_key(result.key.as_slice()) {
                        self.prefetch_dropped += 1;
                        continue;
                    }
                    let bytes = texture.rgba.len();
                    if self.prefetch_budget_bytes == 0 || bytes > self.prefetch_budget_bytes {
                        self.prefetch_dropped += 1;
                        continue;
                    }
                    self.prefetch_clock = self.prefetch_clock.wrapping_add(1);
                    let entry = Prefetched {
                        tex: Rc::new(texture),
                        resolved: result.resolved,
                        used: self.prefetch_clock,
                    };
                    if Rc::strong_count(&self.samples.0) > 1 {
                        self.samples
                            .0
                            .borrow_mut()
                            .insert(Rc::from(result.key.as_slice()), Rc::downgrade(&entry.tex));
                    }
                    if let Some(old) = self.prefetch_pool.insert(result.key, entry) {
                        self.prefetch_bytes = self.prefetch_bytes.saturating_sub(old.tex.rgba.len());
                    }
                    self.prefetch_bytes = self.prefetch_bytes.saturating_add(bytes);
                    self.evict_prefetch();
                }

                PrefetchOutcome::Decoded(Err(_)) => self.prefetch_errors += 1,
                PrefetchOutcome::ReadFailed => {}
            }
        }
    }

    fn evict_prefetch(&mut self) {
        while self.prefetch_bytes > self.prefetch_budget_bytes {
            let Some(key) = self
                .prefetch_pool
                .iter()
                .min_by(|(ka, a), (kb, b)| a.used.cmp(&b.used).then_with(|| ka.cmp(kb)))
                .map(|(key, _)| key.clone())
            else {
                break;
            };
            if let Some(entry) = self.prefetch_pool.remove(&key) {
                self.samples.0.borrow_mut().remove(key.as_slice());
                self.prefetch_bytes = self.prefetch_bytes.saturating_sub(entry.tex.rgba.len());
                self.prefetch_dropped += 1;
            }
        }
    }

    fn promote_prefetch(&mut self, key: &[u8]) -> bool {
        let Some(entry) = self.prefetch_pool.remove(key) else {
            return false;
        };
        self.prefetch_bytes = self.prefetch_bytes.saturating_sub(entry.tex.rgba.len());
        self.accept_prefetch(key, &entry.resolved, entry.tex);
        true
    }

    fn accept_prefetch(&mut self, key: &[u8], resolved: &[u8], texture: Rc<Texture>) {
        self.decoded += 1;
        self.prefetch_hits += 1;
        self.insert_asset(
            Rc::from(key),
            Cached {
                resolved: Some(Rc::from(resolved)),
                result: Ok(texture),
            },
        );
    }

    pub fn set_name_fallback(&mut self, enabled: bool) {
        self.name_fallback = enabled;
    }

    #[must_use]
    pub fn name_fallback_hits(&self) -> u64 {
        self.name_fallback_hits
    }

    pub fn set_budget_bytes(&mut self, bytes: usize) {
        self.budget_bytes = bytes;
        let live = FxHashSet::default();
        self.enforce_budget(false, &live);
    }

    #[must_use]
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }

    #[must_use]
    pub fn evicted_count(&self) -> u64 {
        self.evicted
    }

    pub fn take_evicted_keys(&mut self) -> Vec<Vec<u8>> {
        std::mem::take(&mut self.evicted_keys)
    }

    pub fn with_samples(mut self, samples: TextureSamples) -> Self {
        self.samples = samples;
        self
    }

    pub fn samples(&self) -> TextureSamples {
        self.samples.clone()
    }

    fn insert_asset(&mut self, key: CacheKey, cached: Cached) {
        if Rc::strong_count(&self.samples.0) > 1 {
            if let Ok(tex) = &cached.result {
                self.samples.0.borrow_mut().insert(Rc::clone(&key), Rc::downgrade(tex));
            }
        }
        self.insert_cached(key, cached);
    }

    fn insert_cached(&mut self, key: CacheKey, cached: Cached) {
        self.clock = self.clock.wrapping_add(1);
        let bytes = cached.result.as_ref().map(|texture| texture.rgba.len()).unwrap_or(0);
        let entry = Entry {
            cached,
            bytes,
            used: self.clock,
            inserted: self.clock,
            issue: None,
        };
        if let Some(old) = self.cache.insert(key.clone(), entry) {
            self.resident_bytes = self.resident_bytes.saturating_sub(old.bytes);
            if old.bytes == 0 {
                self.failed_entries = self.failed_entries.saturating_sub(1);
            }
        }
        self.resident_bytes = self.resident_bytes.saturating_add(bytes);
        if bytes == 0 {
            self.failed_entries = self.failed_entries.saturating_add(1);
        }
        self.fresh.insert(key);
    }

    fn enforce_failed_cap(&mut self) {
        if self.failed_entries <= MAX_FAILED_CACHE_ENTRIES {
            return;
        }
        let mut failed: Vec<(CacheKey, u64)> = self
            .cache
            .iter()
            .filter(|(_, entry)| entry.bytes == 0)
            .map(|(key, entry)| (key.clone(), entry.used))
            .collect();
        if failed.len() <= MAX_FAILED_CACHE_ENTRIES {
            return;
        }
        failed.sort_by(|(ka, ua), (kb, ub)| ua.cmp(ub).then_with(|| ka.cmp(kb)));
        let excess = failed.len() - MAX_FAILED_CACHE_ENTRIES;
        for (key, _) in failed.into_iter().take(excess) {
            if self.cache.remove(&key).is_some() {
                self.failed_entries = self.failed_entries.saturating_sub(1);
            }
            self.fresh.remove(&key);
        }
    }

    fn budget_victim(&self, skip_fresh: bool, live: &FxHashSet<&[u8]>) -> Option<CacheKey> {
        self.cache
            .iter()
            .filter(|(_, entry)| entry.bytes > 0)
            .filter(|(key, _)| !(skip_fresh && self.fresh.contains(&key[..])))
            .filter(|(key, _)| !live.contains(&key[..]))
            .filter(|(_, entry)| {
                entry
                    .cached
                    .result
                    .as_ref()
                    .ok()
                    .is_some_and(|texture| std::rc::Rc::strong_count(texture) == 1)
            })
            .min_by(|(ka, a), (kb, b)| a.used.cmp(&b.used).then_with(|| ka.cmp(kb)))
            .map(|(key, _)| key.clone())
    }

    fn enforce_budget(&mut self, skip_fresh: bool, live: &FxHashSet<&[u8]>) {
        self.enforce_failed_cap();
        if self.budget_bytes == 0 {
            return;
        }
        if self.resident_bytes <= self.budget_bytes {
            self.budget_warned = false;
            return;
        }
        while self.resident_bytes > self.budget_bytes {
            let Some(key) = self.budget_victim(skip_fresh, live) else {
                if !self.budget_warned {
                    self.budget_warned = true;
                    log::warn!(
                        target: "yu-render",
                        "[asset] cache over budget ({}B > {}B); live surfaces still reference the remainder",
                        self.resident_bytes,
                        self.budget_bytes
                    );
                }
                break;
            };
            self.fresh.remove(&key);
            if let Some(entry) = self.cache.remove(&key) {
                self.samples.0.borrow_mut().remove(&key);
                self.resident_bytes = self.resident_bytes.saturating_sub(entry.bytes);
                if entry.bytes == 0 {
                    self.failed_entries = self.failed_entries.saturating_sub(1);
                }
                self.evicted += 1;
                if self.tuning.asset_timing {
                    log::debug!(
                        target: "yu-render",
                        "[asset] evicted cached asset {} ({}B)",
                        display_bytes(&key),
                        entry.bytes
                    );
                }

                self.evicted_keys.push(key.to_vec());
            }
        }
    }

    pub fn begin_frame(&mut self) {
        self.begin_frame_inner(None);
    }

    pub fn begin_frame_for(&mut self, frame: &yu_gfx::CompositorFrame) {
        if self.budget_bytes != 0 && self.resident_bytes > self.budget_bytes {
            let live = live_asset_keys(frame);
            self.begin_frame_with_live(&live);
        } else {
            self.begin_frame();
        }
    }

    pub fn begin_frame_with_live(&mut self, live: &FxHashSet<&[u8]>) {
        self.begin_frame_inner(Some(live));
    }

    fn begin_frame_inner(&mut self, live: Option<&FxHashSet<&[u8]>>) {
        self.issues.clear();
        self.decode_us = 0;
        self.decode_bytes = 0;

        self.drain_prefetch();
        if self.budget_bytes != 0 && self.resident_bytes > self.budget_bytes {
            let empty = FxHashSet::default();
            self.enforce_budget(true, live.unwrap_or(&empty));
        } else {
            self.enforce_failed_cap();
            self.budget_warned = false;
        }
        self.fresh.clear();
    }

    pub fn resolve(&mut self, key: &[u8]) -> Result<&Texture, Diag> {
        self.ensure(key)?;
        let entry = Self::touched_entry(&mut self.cache, &mut self.clock, key);
        if entry.cached.result.is_ok() {
            let tex = entry.cached.result.as_ref().expect("checked above");
            return Ok(tex.as_ref());
        }
        let (diag, issue) = Self::failure_issue(entry, key);
        self.issues.insert((key.to_vec(), diag.code.clone()), issue);
        Err(diag)
    }

    pub fn trim_bounds(&mut self, key: &[u8], mask: i64) -> Option<(u32, u32, u32, u32)> {
        if let Some(hit) = self.trim_bounds.get(key).and_then(|by_mask| by_mask.get(&mask)) {
            return *hit;
        }
        let bounds = match self.resolve(key) {
            Ok(tex) => trim_bounds_of(tex, mask),
            Err(_) => None,
        };
        self.trim_bounds.entry(key.to_vec()).or_default().insert(mask, bounds);
        bounds
    }

    pub fn resident(&self, key: &[u8]) -> bool {
        self.cache.get(key).is_some_and(|entry| entry.cached.result.is_ok())
    }

    pub fn cached(&self, key: &[u8]) -> bool {
        self.cache.contains_key(key)
    }

    #[must_use]
    pub fn generation(&self, key: &[u8]) -> Option<u64> {
        self.cache.get(key).map(|entry| entry.inserted)
    }

    pub fn resolve_shared(&mut self, key: &[u8]) -> Result<std::rc::Rc<Texture>, Diag> {
        self.ensure(key)?;
        let entry = Self::touched_entry(&mut self.cache, &mut self.clock, key);
        if entry.cached.result.is_ok() {
            let tex = entry.cached.result.as_ref().expect("checked above");
            return Ok(std::rc::Rc::clone(tex));
        }
        let (diag, issue) = Self::failure_issue(entry, key);
        self.issues.insert((key.to_vec(), diag.code.clone()), issue);
        Err(diag)
    }

    fn ensure(&mut self, key: &[u8]) -> Result<(), Diag> {
        if !self.cache.contains_key(key) {
            if self.already_decoding(key) {
                self.collect_prefetch(Some(key));
            }
            if !self.cache.contains_key(key) && !self.promote_prefetch(key) {
                let cached = self.load(key);
                self.insert_asset(Rc::from(key), cached);
            }
        }
        Ok(())
    }

    fn touched_entry<'a>(cache: &'a mut FxHashMap<CacheKey, Entry>, clock: &mut u64, key: &[u8]) -> &'a mut Entry {
        *clock = clock.wrapping_add(1);
        let used = *clock;
        let entry = cache.get_mut(key).expect("cache entry inserted above");
        entry.used = used;
        entry
    }

    fn failure_issue(entry: &mut Entry, key: &[u8]) -> (Diag, std::rc::Rc<AssetIssue>) {
        let diag = match &entry.cached.result {
            Ok(_) => unreachable!("failure_issue is for failed entries only"),
            Err(diag) => diag.clone(),
        };
        let issue = match &entry.issue {
            Some(issue) => std::rc::Rc::clone(issue),
            None => {
                let issue = std::rc::Rc::new(AssetIssue {
                    key: key.to_vec(),
                    code: diag.code.to_string(),
                    detail: diag.detail.clone(),
                });
                entry.issue = Some(std::rc::Rc::clone(&issue));
                issue
            }
        };
        (diag, issue)
    }

    pub fn resolve_ref(&mut self, texture: &TextureRef) -> Result<&Texture, Diag> {
        match texture {
            TextureRef::Asset(key) => self.resolve(key),

            TextureRef::Movie { asset, frame } => self.resolve_movie(asset, *frame),
            TextureRef::SolidBlack1x1 => Ok(&self.solid),
            TextureRef::Offscreen(id) => Err(unimplemented(
                code::UNSUPPORTED,
                id.as_bytes().to_vec(),
                "offscreen textures come from the renderer's offscreen surface, not the asset pipeline",
            )),
            TextureRef::Snapshot(id) => Err(unimplemented(
                code::UNSUPPORTED,
                id.0.to_le_bytes().to_vec(),
                "snapshot textures: COPY timing is not evidenced; the backend does not materialize them",
            )),
            TextureRef::None => Err(unimplemented(code::UNSUPPORTED, Vec::new(), "the layer has no texture")),
        }
    }

    pub fn resolve_movie(&mut self, asset: &[u8], frame: u32) -> Result<&Texture, Diag> {
        let key = movie_cache_key(asset, frame);
        self.movie_frame_keyed(asset, frame, &key)?;
        let entry = self.cache.get(key.as_slice()).expect("movie frame ensured above");
        Ok(entry
            .cached
            .result
            .as_ref()
            .expect("movie_frame_keyed returns Ok only when the frame succeeded"))
    }

    pub fn resolve_movie_shared(&mut self, asset: &[u8], frame: u32) -> Result<std::rc::Rc<Texture>, Diag> {
        let key = movie_cache_key(asset, frame);
        self.movie_frame_keyed(asset, frame, &key)
    }

    pub fn insert_rgba(&mut self, key: &[u8], width: u32, height: u32, rgba: Vec<u8>) -> Option<Vec<u8>> {
        debug_assert_eq!(rgba.len(), width as usize * height as usize * 4);
        self.samples.0.borrow_mut().remove(key);
        if let Some(claimed) = self.prefetch.as_mut().and_then(|w| w.pending.remove(key)) {
            claimed.store(true, Ordering::Relaxed);
        }
        if let Some(entry) = self.prefetch_pool.remove(key) {
            self.prefetch_bytes = self.prefetch_bytes.saturating_sub(entry.tex.rgba.len());
        }
        let spare = self.take_rgba_vec(key);
        let texture = std::rc::Rc::new(Texture { width, height, rgba });

        let key: CacheKey = std::rc::Rc::from(key);
        let cached = Cached {
            resolved: Some(std::rc::Rc::clone(&key)),
            result: Ok(texture),
        };
        self.insert_cached(key, cached);
        spare
    }

    fn take_rgba_vec(&mut self, key: &[u8]) -> Option<Vec<u8>> {
        let entry = self.cache.get_mut(key)?;
        let slot = match &mut entry.cached.result {
            Ok(rc) => rc,
            Err(_) => return None,
        };
        let old = std::mem::replace(slot, std::rc::Rc::new(Texture::solid_black_1x1()));
        match std::rc::Rc::try_unwrap(old) {
            Ok(texture) => Some(texture.rgba),
            Err(old) => {
                *slot = old;
                None
            }
        }
    }

    fn movie_container(&mut self, asset: &[u8]) -> MovieSlot {
        if let Some(hit) = self.movies.get(asset) {
            return hit.clone();
        }
        let mut candidates: Vec<Vec<u8>> = vec![asset.to_vec()];
        let mut with_ext = asset.to_vec();
        with_ext.extend_from_slice(b".ymv");
        candidates.push(with_ext);
        let mut slot = MovieSlot::Missing;
        for candidate in candidates {
            let Ok(lookup) = LookupKey::new(&candidate, self.codec) else {
                continue;
            };
            if !self.source.exists(&lookup) {
                continue;
            }
            let Ok(bytes) = self.source.open(&lookup) else {
                continue;
            };
            slot = match yu_format::ymv::DecryptedYmv::parse(&bytes, &candidate) {
                Ok(container) => MovieSlot::Ready {
                    path: candidate,
                    container: std::rc::Rc::new(container),
                },
                Err(diag) => MovieSlot::Broken {
                    path: candidate,
                    code: diag.code.to_string(),
                    detail: diag.detail.clone(),
                },
            };
            break;
        }
        self.movies.insert(asset.to_vec(), slot.clone());
        slot
    }

    fn movie_frame_keyed(&mut self, asset: &[u8], frame: u32, key: &[u8]) -> Result<std::rc::Rc<Texture>, Diag> {
        if !self.cache.contains_key(key) {
            let cached = self.load_movie(asset, frame);
            self.insert_cached(std::rc::Rc::from(key), cached);
            if let Some(previous) = self.movie_keeper.insert(asset.to_vec(), frame) {
                if previous != frame {
                    let stale = movie_cache_key(asset, previous);
                    if let Some(entry) = self.cache.remove(stale.as_slice()) {
                        self.resident_bytes = self.resident_bytes.saturating_sub(entry.bytes);
                        if entry.bytes == 0 {
                            self.failed_entries = self.failed_entries.saturating_sub(1);
                        }
                    }
                    self.fresh.remove(stale.as_slice());
                }
            }
        }
        let entry = Self::touched_entry(&mut self.cache, &mut self.clock, key);
        if entry.cached.result.is_ok() {
            let tex = entry.cached.result.as_ref().expect("checked above");
            return Ok(std::rc::Rc::clone(tex));
        }

        let (diag, issue) = Self::failure_issue(entry, asset);
        self.issues.insert((asset.to_vec(), diag.code.clone()), issue);
        Err(diag)
    }

    pub fn issues(&self) -> Vec<AssetIssue> {
        let mut out: Vec<AssetIssue> = self.issues.values().map(|issue| (**issue).clone()).collect();

        out.sort_by(|a, b| {
            a.key
                .cmp(&b.key)
                .then_with(|| a.code.cmp(&b.code))
                .then_with(|| a.detail.cmp(&b.detail))
        });
        out
    }

    pub fn decoded_count(&self) -> u64 {
        self.decoded
    }

    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    pub fn resolved_path(&self, key: &[u8]) -> Option<&[u8]> {
        self.cache.get(key).and_then(|entry| entry.cached.resolved.as_deref())
    }

    fn load(&mut self, key: &[u8]) -> Cached {
        let started = std::time::Instant::now();
        let cached = self.load_inner(key);
        let elapsed_us = started.elapsed().as_micros() as u64;
        self.decode_us = self.decode_us.saturating_add(elapsed_us);
        if let Ok(texture) = &cached.result {
            self.decode_bytes = self.decode_bytes.saturating_add(texture.rgba.len() as u64);
            if self.tuning.asset_timing {
                log::warn!(
                    target: "yu-render",
                    "[asset] key={} size={}x{} bytes={} decode={}us",
                    display_bytes(key),
                    texture.width,
                    texture.height,
                    texture.rgba.len(),
                    elapsed_us
                );
            }
        }
        cached
    }

    fn codec_as_format(codec: Codec) -> yu_format::Codec {
        match codec {
            Codec::Cp932 => yu_format::Codec::Cp932,
            Codec::Gbk => yu_format::Codec::Gbk,
            Codec::Big5 => yu_format::Codec::Big5,
        }
    }

    fn name_encoding_fallback(&self, candidate: &[u8]) -> Option<Vec<u8>> {
        if candidate.iter().all(|b| *b < 0x80) {
            return None;
        }

        let script = Self::codec_as_format(self.codec);
        let (dir, name) = split_dir_name(candidate, self.codec);
        let want = script.decode(name, name).ok()?;
        let dir_key = LookupKey::new(dir, self.codec).ok()?;
        let entries = self.source.list(&dir_key).ok()?;
        let mut hit: Option<Vec<u8>> = None;
        for entry in entries {
            if entry.kind != EntryKind::File || entry.name == name {
                continue;
            }
            let matched = yu_format::Codec::ALL.iter().any(|codec| {
                codec
                    .decode(&entry.name, &entry.name)
                    .ok()
                    .is_some_and(|text| text.eq_ignore_ascii_case(&want))
            });
            if matched {
                if hit.is_some() {
                    return None;
                }
                hit = Some(entry.name.clone());
            }
        }
        let entry = hit?;
        let mut full = dir.to_vec();
        full.extend_from_slice(&entry);
        Some(full)
    }

    fn encoding_mismatch_hint(&self, key: &[u8]) -> Option<String> {
        if key.iter().all(|b| *b < 0x80) {
            return None;
        }
        let script = Self::codec_as_format(self.codec);
        let key_text = script.decode(key, key).ok()?;
        let (dir, name) = split_dir_name(key, self.codec);
        let name_text = script.decode(name, name).ok()?;
        let name_stem = strip_image_ext(&name_text);
        let dir_key = LookupKey::new(dir, self.codec).ok()?;
        let entries = self.source.list(&dir_key).ok()?;
        for entry in entries {
            if entry.kind != EntryKind::File || entry.name == name {
                continue;
            }
            for codec in yu_format::Codec::ALL {
                let Ok(text) = codec.decode(&entry.name, &entry.name) else {
                    continue;
                };
                if strip_image_ext(&text).eq_ignore_ascii_case(name_stem) {
                    return Some(format!(
                        "; an entry with the same name exists under a different codec: script {} `{}` ↔ data source {} `{}`",
                        script.as_str(),
                        key_text,
                        codec.as_str(),
                        text
                    ));
                }
            }
        }
        None
    }

    fn resolve_lookup(&mut self, key: &[u8]) -> Result<(Vec<u8>, LookupKey), Cached> {
        let candidates = self.candidates(key);
        for (candidate, format) in candidates {
            let mut lookup = match LookupKey::new(&candidate, self.codec) {
                Ok(lookup) => lookup,
                Err(diag) => {
                    return Err(Cached {
                        resolved: None,
                        result: Err(unimplemented(
                            code::MISSING,
                            key.to_vec(),
                            format!(
                                "candidate path cannot be normalized: {} ({})",
                                display_bytes(&candidate),
                                diag.detail
                            ),
                        )),
                    });
                }
            };
            let mut resolved = candidate.clone();
            if !self.source.exists(&lookup) {
                if !self.name_fallback {
                    continue;
                }
                let Some(actual) = self.name_encoding_fallback(&candidate) else {
                    continue;
                };
                let Ok(actual_key) = LookupKey::new(&actual, self.codec) else {
                    continue;
                };
                if !self.source.exists(&actual_key) {
                    continue;
                }
                log::info!(
                    target: "yu-render",
                    "[asset] name-encoding fallback: {} -> {}",
                    display_bytes(&candidate),
                    display_bytes(&actual)
                );
                self.name_fallback_hits = self.name_fallback_hits.saturating_add(1);
                resolved = actual;
                lookup = actual_key;
            }
            if let Some(format) = format {
                if format == ImageFormat::Psb || matches!(format, ImageFormat::Other(_)) {
                    return Err(Cached {
                        resolved: Some(std::rc::Rc::from(resolved.as_slice())),
                        result: Err(unimplemented(
                            code::UNSUPPORTED,
                            key.to_vec(),
                            format!(
                                "hit {}: no decoder for engine format code {}",
                                display_bytes(&resolved),
                                format.as_str()
                            ),
                        )),
                    });
                }
            }
            return Ok((resolved, lookup));
        }
        let tried = self.candidates(key).len();
        let hint = self.encoding_mismatch_hint(key).unwrap_or_default();
        Err(Cached {
            resolved: None,
            result: Err(Diag::recoverable(code::MISSING, Boundary::Data)
                .at_data(key.to_vec(), 0)
                .with_detail(format!(
                    "asset {} does not exist; tried {tried} candidates{hint}",
                    display_bytes(key)
                ))),
        })
    }

    fn read_source(&mut self, key: &[u8]) -> Result<(Vec<u8>, Vec<u8>), Cached> {
        let (resolved, lookup) = self.resolve_lookup(key)?;
        match self.source.open(&lookup) {
            Ok(bytes) => Ok((resolved, bytes)),
            Err(diag) => Err(Cached {
                resolved: Some(std::rc::Rc::from(resolved.as_slice())),
                result: Err(Diag::recoverable(code::MISSING, Boundary::Data)
                    .at_data(resolved.clone(), 0)
                    .with_detail(format!(
                        "hit {} but reading failed: {}",
                        display_bytes(&resolved),
                        diag.detail
                    ))),
            }),
        }
    }

    fn load_inner(&mut self, key: &[u8]) -> Cached {
        let (candidate, bytes) = match self.read_source(key) {
            Ok(value) => value,
            Err(cached) => return cached,
        };
        let decoded = decode_asset(&bytes, self.tuning);
        match decoded {
            Ok(texture) => {
                self.decoded += 1;
                Cached {
                    resolved: Some(std::rc::Rc::from(candidate.as_slice())),
                    result: Ok(std::rc::Rc::new(texture)),
                }
            }
            Err(err) => Cached {
                resolved: Some(std::rc::Rc::from(candidate.as_slice())),
                result: Err(Diag::recoverable(code::DECODE, Boundary::Data)
                    .at_data(candidate.clone(), 0)
                    .with_detail(format!("hit {} but decoding failed: {err}", display_bytes(&candidate)))),
            },
        }
    }

    fn load_movie(&mut self, asset: &[u8], frame: u32) -> Cached {
        let started = std::time::Instant::now();
        let cached = self.load_movie_inner(asset, frame);
        let elapsed_us = started.elapsed().as_micros() as u64;
        self.decode_us = self.decode_us.saturating_add(elapsed_us);
        if let Ok(texture) = &cached.result {
            self.decode_bytes = self.decode_bytes.saturating_add(texture.rgba.len() as u64);
            if self.tuning.asset_timing {
                log::warn!(
                    target: "yu-render",
                    "[movie] asset={} frame={} size={}x{} bytes={} decode={}us",
                    display_bytes(asset),
                    frame,
                    texture.width,
                    texture.height,
                    texture.rgba.len(),
                    elapsed_us
                );
            }
        }
        cached
    }

    fn load_movie_inner(&mut self, asset: &[u8], frame: u32) -> Cached {
        let container = match self.movie_container(asset) {
            MovieSlot::Missing => {
                return Cached {
                    resolved: None,
                    result: Err(unimplemented(
                        code::MISSING,
                        asset.to_vec(),
                        format!("movie asset does not exist: {}", display_bytes(asset)),
                    )),
                };
            }
            MovieSlot::Broken { path, code, detail } => {
                return Cached {
                    resolved: Some(std::rc::Rc::from(path.as_slice())),
                    result: Err(Diag::recoverable(code::MOVIE, Boundary::Data)
                        .at_data(asset.to_vec(), 0)
                        .with_detail(format!("{code}: {detail}"))),
                };
            }
            MovieSlot::Ready { path, container } => (path, container),
        };
        let (candidate, container) = container;
        let ymv = &container;
        let info = ymv.info();
        if frame >= info.frames {
            return Cached {
                resolved: Some(std::rc::Rc::from(candidate.as_slice())),
                result: Err(Diag::recoverable(code::MOVIE, Boundary::Data)
                    .at_data(asset.to_vec(), 0)
                    .with_detail(format!(
                        "frame number {frame} out of range ({} frames; the gfx side should have clamped)",
                        info.frames
                    ))),
            };
        }
        let Some((color_jpeg, alpha_jpeg)) = ymv.frame_planes(frame) else {
            return Cached {
                resolved: Some(std::rc::Rc::from(candidate.as_slice())),
                result: Err(Diag::recoverable(code::MOVIE, Boundary::Data)
                    .at_data(asset.to_vec(), 0)
                    .with_detail(format!("the segment range of frame {frame} is unreadable"))),
            };
        };
        let color = match image::load_from_memory(color_jpeg) {
            Ok(img) => img.to_rgb8(),
            Err(err) => {
                return Cached {
                    resolved: Some(std::rc::Rc::from(candidate.as_slice())),
                    result: Err(Diag::recoverable(code::DECODE, Boundary::Data)
                        .at_data(asset.to_vec(), 0)
                        .with_detail(format!("color plane JPEG decode failed (frame {frame}): {err}"))),
                };
            }
        };
        let (width, height) = (color.width(), color.height());
        if width == 0 || height == 0 {
            return Cached {
                resolved: Some(std::rc::Rc::from(candidate.as_slice())),
                result: Err(Diag::recoverable(code::DECODE, Boundary::Data)
                    .at_data(asset.to_vec(), 0)
                    .with_detail(format!("color plane size is 0 (frame {frame})"))),
            };
        }

        let mut alpha_note = None;
        let alpha = alpha_jpeg.and_then(|jpeg| match image::load_from_memory(jpeg) {
            Ok(img) => {
                let luma = img.to_luma8();
                if luma.width() == width && luma.height() == height {
                    Some(luma.into_raw())
                } else {
                    alpha_note = Some(format!(
                        "alpha plane {}x{} disagrees with the color plane {}x{}; treated as opaque",
                        luma.width(),
                        luma.height(),
                        width,
                        height
                    ));
                    None
                }
            }
            Err(err) => {
                alpha_note = Some(format!("alpha plane JPEG decode failed: {err}; treated as opaque"));
                None
            }
        });
        let mut rgba = Vec::with_capacity(color.as_raw().len() / 3 * 4);
        let rgb = color.as_raw();
        for (i, px) in rgb.chunks_exact(3).enumerate() {
            rgba.extend_from_slice(px);
            rgba.push(alpha.as_ref().map_or(255, |a| a[i]));
        }
        if let Some(note) = alpha_note {
            log::warn!(
                target: "yu-render",
                "[movie] {} frame {}:{}",
                display_bytes(asset),
                frame,
                note
            );
        }
        self.decoded += 1;
        Cached {
            resolved: Some(std::rc::Rc::from(candidate.as_slice())),
            result: Ok(std::rc::Rc::new(Texture { width, height, rgba })),
        }
    }

    pub fn preload_parallel(&mut self, keys: &[Vec<u8>]) {
        self.drain_prefetch();
        let mut active = Vec::new();
        for key in keys {
            if !self.cache.contains_key(key.as_slice()) && !self.promote_prefetch(key) && self.already_decoding(key) {
                active.push(key.as_slice());
            }
        }
        self.preload_missing(keys);
        // Overlap the in-flight decode with all foreground jobs. On worker
        // failure ensure() still uses the normal synchronous error path.
        for key in active {
            let _ = self.ensure(key);
        }
    }

    fn preload_missing(&mut self, keys: &[Vec<u8>]) {
        let mut jobs: Vec<PreloadJob> = Vec::new();
        let mut seen = FxHashSet::default();
        for key in keys {
            if self.cache.contains_key(key.as_slice())
                || self.prefetch.as_ref().is_some_and(|w| w.pending.contains_key(key))
                || !seen.insert(key.as_slice())
            {
                continue;
            }
            match self.resolve_lookup(key) {
                Ok((candidate, lookup)) => {
                    jobs.push((key.clone(), candidate, lookup));
                }
                Err(cached) => {
                    self.insert_cached(std::rc::Rc::from(key.as_slice()), cached);
                }
            }
        }
        if jobs.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        let tuning = self.tuning;
        let total = jobs.len();
        let mut read_bytes = 0usize;
        if jobs.len() == 1 {
            let result = decode_preload(self.source.as_ref(), &jobs[0].2, tuning);
            read_bytes = self.apply_preload(&jobs[0], result);
        } else {
            let batch = Arc::new(PreloadBatch {
                jobs,
                next: AtomicUsize::new(0),
            });
            let pool = self.preload_pool.get_or_insert_with(PreloadPool::new);
            let decoded = pool.decode(&self.source, tuning, &batch);
            for (job, outcome) in batch.jobs.iter().zip(decoded) {
                let Some(outcome) = outcome else {
                    log::error!(target: "yu-render", "[asset] preload worker lost, falling back to lazy decode");
                    continue;
                };
                read_bytes = read_bytes.saturating_add(self.apply_preload(job, outcome));
            }
        }
        let elapsed_us = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.decode_us = self.decode_us.saturating_add(elapsed_us);
        if tuning.asset_timing {
            log::warn!(
                target: "yu-render",
                "[asset] preload keys={} total={}us bytes={}",
                total,
                elapsed_us,
                read_bytes
            );
        }
    }

    fn apply_preload(&mut self, (key, candidate, _): &PreloadJob, outcome: PreloadOutcome) -> usize {
        let (bytes, result) = match outcome {
            Ok(decoded) => decoded,
            Err(diag) => {
                self.insert_cached(
                    Rc::from(key.as_slice()),
                    Cached {
                        resolved: Some(Rc::from(candidate.as_slice())),
                        result: Err(Diag::recoverable(code::MISSING, Boundary::Data)
                            .at_data(candidate.clone(), 0)
                            .with_detail(format!(
                                "hit {} but reading failed: {}",
                                display_bytes(candidate),
                                diag.detail
                            ))),
                    },
                );
                return 0;
            }
        };
        let cached = match result {
            Ok(texture) => {
                self.decoded += 1;
                self.decode_bytes = self.decode_bytes.saturating_add(texture.rgba.len() as u64);
                Cached {
                    resolved: Some(std::rc::Rc::from(candidate.as_slice())),
                    result: Ok(std::rc::Rc::new(texture)),
                }
            }
            Err(err) => Cached {
                resolved: Some(std::rc::Rc::from(candidate.as_slice())),
                result: Err(Diag::recoverable(code::DECODE, Boundary::Data)
                    .at_data(candidate.clone(), 0)
                    .with_detail(format!("hit {} but decoding failed: {err}", display_bytes(candidate)))),
            },
        };
        self.insert_asset(Rc::from(key.as_slice()), cached);
        bytes
    }

    fn candidates(&self, key: &[u8]) -> Vec<(Vec<u8>, Option<ImageFormat>)> {
        let mut out = Vec::new();
        if has_extension(key, self.codec) {
            out.push((key.to_vec(), known_extension_format(key)));
        }
        for format in &self.probe_order {
            let Some(ext) = format.extension() else {
                continue;
            };
            let mut candidate = key.to_vec();
            candidate.extend_from_slice(ext.as_bytes());
            out.push((candidate, Some(*format)));
        }

        if !has_extension(key, self.codec) && !self.probe_order.iter().any(|f| f.extension() == Some(".webp")) {
            let mut candidate = key.to_vec();
            candidate.extend_from_slice(b".webp");
            out.push((candidate, Some(ImageFormat::Webp)));
        }
        if out.is_empty() {
            out.push((key.to_vec(), None));
        }
        out
    }
}

fn live_asset_keys(frame: &yu_gfx::CompositorFrame) -> FxHashSet<&[u8]> {
    use yu_gfx::Op;

    fn add_texture<'a>(out: &mut FxHashSet<&'a [u8]>, texture: &'a TextureRef) {
        if let TextureRef::Asset(key) = texture {
            out.insert(key.as_slice());
        }
    }

    let mut out = FxHashSet::default();
    for layer in &frame.layers {
        add_texture(&mut out, &layer.texture);
    }
    for draw in frame.text_draws.iter() {
        if let Some(image) = &draw.image {
            out.insert(image.asset.as_slice());
        }
    }
    for pass in &frame.passes {
        for op in &pass.ops {
            match op {
                Op::Layer(layer) => add_texture(&mut out, &layer.texture),
                Op::Group(group) => add_texture(&mut out, &group.layer.texture),
                Op::Transition(transition) => {
                    add_texture(&mut out, &transition.from);
                    if let Some(to) = &transition.to {
                        add_texture(&mut out, to);
                    }
                }
                Op::Mask(mask) => add_texture(&mut out, &mask.layer.texture),
                Op::Copy(copy) => {
                    if let Some(texture) = &copy.source_texture {
                        add_texture(&mut out, texture);
                    }
                }
                Op::Image(image) => {
                    if let Some(texture) = &image.source_texture {
                        add_texture(&mut out, texture);
                    }
                }
            }
        }
    }
    out
}

fn unimplemented(code: &'static str, path: Vec<u8>, detail: impl Into<String>) -> Diag {
    Diag::new(code, Severity::Unimplemented, Boundary::Data)
        .at_data(path, 0)
        .with_detail(detail)
}

fn has_extension(key: &[u8], codec: Codec) -> bool {
    let name = last_component(key, codec);
    match name.iter().rposition(|&b| b == b'.') {
        Some(0) | None => false,
        Some(_) => true,
    }
}

fn last_component(key: &[u8], codec: Codec) -> &[u8] {
    let mut start = 0;
    let mut i = 0;
    while i < key.len() {
        let step = if key[i] >= 0x80 && codec.is_lead(key[i]) && i + 1 < key.len() {
            2
        } else {
            1
        };
        if step == 1 && (key[i] == b'/' || key[i] == b'\\') {
            start = i + 1;
        }
        i += step;
    }
    &key[start..]
}

fn split_dir_name(key: &[u8], codec: Codec) -> (&[u8], &[u8]) {
    let name = last_component(key, codec);
    let dir_len = key.len() - name.len();
    (&key[..dir_len], name)
}

fn strip_image_ext(text: &str) -> &str {
    const EXTS: [&str; 10] = [
        ".png", ".bmp", ".jpg", ".jpeg", ".gif", ".psb", ".ydg", ".jxl", ".qoi", ".avif",
    ];
    let bytes = text.as_bytes();
    for ext in EXTS {
        if bytes.len() > ext.len() && bytes[bytes.len() - ext.len()..].eq_ignore_ascii_case(ext.as_bytes()) {
            return &text[..bytes.len() - ext.len()];
        }
    }
    text
}

fn ends_with_ascii_ci(name: &[u8], suffix: &[u8]) -> bool {
    name.len() >= suffix.len() && name[name.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

fn known_extension_format(key: &[u8]) -> Option<ImageFormat> {
    if ends_with_ascii_ci(key, b".png") {
        Some(ImageFormat::Png)
    } else if ends_with_ascii_ci(key, b".bmp") {
        Some(ImageFormat::Bmp)
    } else if ends_with_ascii_ci(key, b".jpg") || ends_with_ascii_ci(key, b".jpeg") {
        Some(ImageFormat::Jpg)
    } else if ends_with_ascii_ci(key, b".gif") {
        Some(ImageFormat::Gif)
    } else if ends_with_ascii_ci(key, b".psb") {
        Some(ImageFormat::Psb)
    } else if ends_with_ascii_ci(key, b".ydg") {
        Some(ImageFormat::Ydg)
    } else if ends_with_ascii_ci(key, b".jxl") {
        Some(ImageFormat::Jxl)
    } else if ends_with_ascii_ci(key, b".qoi") {
        Some(ImageFormat::Qoi)
    } else if ends_with_ascii_ci(key, b".avif") {
        Some(ImageFormat::Avif)
    } else if ends_with_ascii_ci(key, b".webp") {
        Some(ImageFormat::Webp)
    } else {
        None
    }
}

fn decode_asset(bytes: &[u8], _tuning: RenderTuning) -> Result<Texture, String> {
    if yu_format::ycg::is_ycg(bytes) {
        let image = yu_format::ycg::decode(bytes).map_err(|diag| format!("{}: {}", diag.code, diag.detail))?;
        return Ok(Texture {
            width: image.width,
            height: image.height,
            rgba: image.rgba,
        });
    }

    if yu_format::ydg::is_ydg(bytes) {
        let ydg = yu_format::ydg::parse(bytes).map_err(|diag| format!("{}: {}", diag.code, diag.detail))?;
        let width = u32::from(ydg.width);
        let height = u32::from(ydg.height);
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        let mut y = 0u32;
        for (index, frame) in ydg.frames.iter().enumerate() {
            let piece = match frame.codec {
                yu_format::ydg::YdgCodec::Qoi => {
                    let image = yu_format::ydg::decode_qoi(frame.bytes, (ydg.width, frame.height))
                        .map_err(|diag| format!("{}: {}", diag.code, diag.detail))?;
                    Texture {
                        width: image.width,
                        height: image.height,
                        rgba: image.rgba,
                    }
                }

                yu_format::ydg::YdgCodec::WebP => {
                    decode_with_image(frame.bytes).map_err(|e| format!("YDG frame {index} WebP: {e}"))?
                }
                yu_format::ydg::YdgCodec::Other(code) => {
                    return Err(format!("YDG frame codec {code} has no decoder wired"));
                }
            };
            if piece.width != width || piece.height != u32::from(frame.height) {
                return Err(format!(
                    "YDG frame {index} size {}x{} disagrees with the frame table {}x{}",
                    piece.width, piece.height, width, frame.height
                ));
            }
            let copy_h = piece.height.min(height.saturating_sub(y));
            if copy_h > 0 {
                let dst = &mut rgba[(y * width * 4) as usize..((y + copy_h) * width * 4) as usize];
                let src = &piece.rgba[..(copy_h * width * 4) as usize];
                dst.copy_from_slice(src);
            }
            y += piece.height;
        }
        return Ok(Texture { width, height, rgba });
    }

    if bytes.len() >= 14 && bytes.starts_with(b"qoif") {
        let w = u16::try_from(u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]))
            .map_err(|_| "QOI width exceeds u16".to_string())?;
        let h = u16::try_from(u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]))
            .map_err(|_| "QOI height exceeds u16".to_string())?;
        let image =
            yu_format::ydg::decode_qoi(bytes, (w, h)).map_err(|diag| format!("{}: {}", diag.code, diag.detail))?;
        return Ok(Texture {
            width: image.width,
            height: image.height,
            rgba: image.rgba,
        });
    }

    if let Some(result) = decode_bmp32_bgra(bytes) {
        return result;
    }
    #[cfg(any(target_os = "android", target_os = "horizon"))]
    if is_png(bytes) && _tuning.png_backend == PngBackend::Libpng {
        let started = std::time::Instant::now();
        let fast = crate::core::png_libpng::decode_texture(bytes);
        let fast_us = started.elapsed().as_micros();

        if _tuning.png_cmp {
            let t2 = std::time::Instant::now();
            let slow = decode_with_image(bytes);
            let slow_us = t2.elapsed().as_micros();
            match (&fast, &slow) {
                (Ok(a), Ok(b)) => log::warn!(
                    target: "yu-kernel",
                    "[pngcmp] {}x{} libpng={}us image={}us ratio={:.2}x same={}",
                    a.width,
                    a.height,
                    fast_us,
                    slow_us,
                    slow_us as f64 / fast_us.max(1) as f64,
                    a.width == b.width && a.height == b.height && a.rgba == b.rgba
                ),
                _ => log::warn!(
                    target: "yu-kernel",
                    "[pngcmp] libpng={}us(ok={}) image={}us(ok={})",
                    fast_us,
                    fast.is_ok(),
                    slow_us,
                    slow.is_ok()
                ),
            }
        }
        return fast.or_else(|_| decode_with_image(bytes));
    }
    decode_with_image(bytes)
}

fn decode_bmp32_bgra(bytes: &[u8]) -> Option<Result<Texture, String>> {
    if bytes.len() < 54 || &bytes[0..2] != b"BM" {
        return None;
    }
    let u16_at = |off: usize| u16::from_le_bytes([bytes[off], bytes[off + 1]]);
    let u32_at = |off: usize| u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
    let i32_at = |off: usize| i32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
    let data_off = u32_at(10) as usize;
    let dib = u32_at(14);
    if dib < 40 {
        return None;
    }
    let width = i32_at(18);
    let height = i32_at(22);
    let bpp = u16_at(28);
    let compression = u32_at(30);
    if width <= 0 || height == 0 || bpp != 32 || compression != 0 {
        return None;
    }
    let w = width as usize;
    let h = height.unsigned_abs() as usize;
    let stride = w.saturating_mul(4);
    let Some(end) = data_off.checked_add(stride.saturating_mul(h)) else {
        return Some(Err("BMP32 pixel region offset overflow".to_string()));
    };
    if end > bytes.len() {
        return Some(Err(format!(
            "BMP32 pixel region truncated: need {end}, got {}",
            bytes.len()
        )));
    }
    let top_down = height < 0;
    let mut rgba = vec![0u8; w.saturating_mul(h).saturating_mul(4)];
    let mut any_alpha = false;
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &bytes[data_off + src_y * stride..data_off + (src_y + 1) * stride];
        let dst = &mut rgba[y * stride..(y + 1) * stride];
        for x in 0..w {
            let b = row[x * 4];
            let g = row[x * 4 + 1];
            let r = row[x * 4 + 2];
            let a = row[x * 4 + 3];
            any_alpha |= a != 0;
            dst[x * 4] = r;
            dst[x * 4 + 1] = g;
            dst[x * 4 + 2] = b;
            dst[x * 4 + 3] = a;
        }
    }
    if !any_alpha {
        for px in rgba.chunks_exact_mut(4) {
            px[3] = 255;
        }
    }
    Some(Ok(Texture {
        width: w as u32,
        height: h as u32,
        rgba,
    }))
}

fn decode_with_image(bytes: &[u8]) -> Result<Texture, String> {
    #[cfg(target_os = "android")]
    let started = std::time::Instant::now();
    let out = image::load_from_memory(bytes)
        .map(|img| Texture::from_rgba8(img.into_rgba8()))
        .map_err(|e| e.to_string());
    #[cfg(target_os = "android")]
    {
        let us = started.elapsed().as_micros();
        match &out {
            Ok(t) => log::warn!(
                target: "yu-kernel",
                "[png] image {}x{} {}us",
                t.width,
                t.height,
                us
            ),
            Err(e) => log::warn!(target: "yu-kernel", "[png] image failed {}us: {e}", us),
        }
    }
    out
}

#[cfg(any(target_os = "android", target_os = "horizon"))]
fn is_png(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a])
}

fn display_bytes(bytes: &[u8]) -> String {
    let mut out = String::new();
    for &b in bytes {
        if (0x20..0x7f).contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("\\x{b:02x}"));
        }
    }
    out
}

fn movie_cache_key(asset: &[u8], frame: u32) -> Vec<u8> {
    let mut key = Vec::with_capacity(asset.len() + 8);
    key.extend_from_slice(b"\x00ymv\x00");
    key.extend_from_slice(asset);
    key.push(0);
    key.extend_from_slice(&frame.to_le_bytes());
    key
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::png::PngEncoder;
    use image::{ExtendedColorType, ImageEncoder, Rgba, RgbaImage};
    use yu_vfs::{Codec, MemSource};

    fn ymv_fixture(frames: u32, color: [u8; 3], alpha: u8) -> Vec<u8> {
        use yu_format::ymv::{decrypt_in_place, MAGIC};
        let mut color_jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut color_jpeg, 90)
            .encode(
                &image::RgbImage::from_pixel(3, 2, image::Rgb(color)).into_raw(),
                3,
                2,
                image::ExtendedColorType::Rgb8,
            )
            .expect("encode color jpeg");
        let mut alpha_jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut alpha_jpeg, 90)
            .encode(
                &image::GrayImage::from_pixel(3, 2, image::Luma([alpha])).into_raw(),
                3,
                2,
                image::ExtendedColorType::L8,
            )
            .expect("encode alpha jpeg");
        let n = frames as usize;
        let tables_end = 0x20 + n * 12;
        let mut out = Vec::new();
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&frames.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());

        out.extend_from_slice(&3u32.to_le_bytes());

        out.extend_from_slice(&2u32.to_le_bytes());

        out.extend_from_slice(&30u32.to_le_bytes());

        out.extend_from_slice(&0u32.to_le_bytes());
        let mut off = tables_end;
        for _ in 0..n {
            out.extend_from_slice(&(off as u32).to_le_bytes());
            off += color_jpeg.len() + alpha_jpeg.len();
        }
        for _ in 0..n {
            out.extend_from_slice(&(color_jpeg.len() as u32).to_le_bytes());
        }
        for _ in 0..n {
            out.extend_from_slice(&(alpha_jpeg.len() as u32).to_le_bytes());
        }
        for _ in 0..n {
            let mut c = color_jpeg.clone();
            let mut a = alpha_jpeg.clone();
            decrypt_in_place(&mut c);
            decrypt_in_place(&mut a);
            out.extend_from_slice(&c);
            out.extend_from_slice(&a);
        }
        out
    }

    #[test]
    fn movie_frame_composes_color_with_alpha_plane() {
        let mut store = store(
            &[(b"pac/sample2.ymv", ymv_fixture(3, [10, 200, 30], 64))],
            vec![ImageFormat::Png],
        );

        let tex = store.resolve_movie(b"pac/sample2", 0).expect("frame 0");
        assert_eq!((tex.width, tex.height), (3, 2));
        let px = tex.pixel(1, 1).expect("pixel");
        assert!((px[0] as i32 - 10).abs() <= 2, "R={}", px[0]);
        assert!((px[1] as i32 - 200).abs() <= 3, "G={}", px[1]);
        assert!((px[2] as i32 - 30).abs() <= 3, "B={}", px[2]);
        assert!((px[3] as i32 - 64).abs() <= 2, "A={}", px[3]);
        assert_eq!(
            store.resolved_path(b"\x00ymv\x00pac/sample2\x00\x00\x00\x00\x00"),
            Some(b"pac/sample2.ymv".as_slice())
        );

        let _ = store.resolve_movie(b"pac/sample2", 0).expect("cached");
        assert_eq!(store.decoded_count(), 1);

        let _ = store.resolve_movie(b"pac/sample2", 2).expect("frame 2");
        assert_eq!(store.decoded_count(), 2);
        assert_eq!(store.cache_len(), 1, "movies keep only the latest frame per asset");

        let back = store.resolve_movie(b"pac/sample2", 0).expect("frame 0 again");
        assert_eq!((back.width, back.height), (3, 2));
        assert_eq!(store.cache_len(), 1);

        let err = store.resolve_movie(b"pac/sample2", 3).expect_err("frame out of range");
        assert_eq!(err.code, code::MOVIE);
    }

    #[test]
    fn movie_missing_asset_reports_missing() {
        let mut store = store(&[], vec![ImageFormat::Png]);
        let err = store.resolve_movie(b"pac/none", 0).expect_err("missing movie");
        assert_eq!(err.code, code::MISSING);
        let issues = store.issues();
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].key, b"pac/none".to_vec());
    }

    fn png_2x1() -> Vec<u8> {
        let img = RgbaImage::from_fn(2, 1, |x, _| {
            if x == 0 {
                Rgba([255, 0, 0, 255])
            } else {
                Rgba([0, 255, 0, 128])
            }
        });
        let mut out = Vec::new();
        PngEncoder::new(&mut out)
            .write_image(img.as_raw(), 2, 1, ExtendedColorType::Rgba8)
            .expect("encode fixture png");
        out
    }

    fn png_solid(rgba: [u8; 4]) -> Vec<u8> {
        let img = RgbaImage::from_pixel(2, 1, Rgba(rgba));
        let mut out = Vec::new();
        PngEncoder::new(&mut out)
            .write_image(img.as_raw(), 2, 1, ExtendedColorType::Rgba8)
            .expect("encode fixture png");
        out
    }

    fn store(files: &[(&[u8], Vec<u8>)], order: Vec<ImageFormat>) -> TextureStore {
        let mut source = MemSource::new(Codec::Cp932);
        for (path, bytes) in files {
            source.insert(path, bytes.clone()).expect("insert");
        }
        TextureStore::new(Box::new(source), Codec::Cp932, order)
    }

    fn wait_prefetch_idle(store: &mut TextureStore) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while std::time::Instant::now() < deadline {
            store.drain_prefetch();
            let idle = store.prefetch.as_ref().is_some_and(|worker| worker.pending.is_empty());
            if idle {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    #[test]
    fn foreground_takes_queued_work_and_reuses_running_decode() {
        use std::sync::{atomic::AtomicUsize, mpsc, Mutex};
        use std::time::Duration;

        // The first worker cannot finish until the foreground reads the second
        // request. Waiting for everything in FIFO order would time out.
        struct Gated {
            started: mpsc::Sender<()>,
            release: mpsc::Sender<()>,
            wait: Mutex<mpsc::Receiver<()>>,
            reads: Arc<AtomicUsize>,
        }

        impl DataSource for Gated {
            fn open(&self, path: &LookupKey) -> Result<Vec<u8>, Diag> {
                self.reads.fetch_add(1, Ordering::Relaxed);
                if path.as_bytes() == b"a.png" {
                    self.started.send(()).unwrap();
                    self.wait.lock().unwrap().recv_timeout(Duration::from_secs(5)).unwrap();
                    Ok(png_2x1())
                } else {
                    self.release.send(()).unwrap();
                    Ok(png_solid([1, 2, 3, 255]))
                }
            }
            fn exists(&self, _: &LookupKey) -> bool {
                true
            }
            fn list(&self, _: &LookupKey) -> Result<Vec<yu_vfs::Entry>, Diag> {
                Ok(vec![])
            }
            fn source_name(&self) -> &str {
                "gated"
            }
        }
        let (started, ready) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let reads = Arc::new(AtomicUsize::new(0));
        let source = Gated {
            started,
            release,
            wait: Mutex::new(wait),
            reads: Arc::clone(&reads),
        };
        let mut store = TextureStore::new(Box::new(source), Codec::Cp932, vec![ImageFormat::Png]);
        store.set_prefetch_enabled(true);
        let keys = [b"a.png".to_vec(), b"b.png".to_vec()];
        assert_eq!(store.prefetch_request(&keys), 2);
        ready.recv_timeout(Duration::from_secs(5)).unwrap();
        store.preload_parallel(&keys);
        assert_eq!(store.prefetch_stats().0, 1);
        assert_eq!(store.prefetch_stats().4, 0);
        assert_eq!(store.resolve(&keys[0]).unwrap().width, 2);
        assert_eq!(store.resolve(&keys[1]).unwrap().pixel(0, 0), Some([1, 2, 3, 255]));
        store.set_prefetch_enabled(false);
        assert_eq!(reads.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn stale_prefetch_cannot_replace_a_new_request_after_runtime_override() {
        let mut store = store(&[], vec![ImageFormat::Png]);
        let samples = store.samples();
        let (tx, done) = std::sync::mpsc::channel();
        let old = Arc::new(AtomicBool::new(true));
        let new = Arc::new(AtomicBool::new(true));
        let key = b"foo".to_vec();
        let mut pending = FxHashMap::default();
        pending.insert(key.clone(), Arc::clone(&old));
        store.prefetch = Some(PrefetchWorker {
            jobs: None,
            done,
            handle: None,
            pending,
        });
        store.insert_rgba(&key, 1, 1, vec![1, 2, 3, 255]);
        assert!(store.prefetch.as_ref().unwrap().pending.is_empty());
        assert!(samples.get(&key).is_none());
        store.set_budget_bytes(1);
        let worker = store.prefetch.as_mut().unwrap();
        worker.pending.insert(key.clone(), Arc::clone(&new));
        for (claimed, color) in [(old, 1), (new, 2)] {
            let texture = Texture {
                width: 1,
                height: 1,
                rgba: vec![color, 0, 0, 255],
            };
            tx.send(PrefetchDone {
                key: key.clone(),
                resolved: b"foo.png".to_vec(),
                outcome: PrefetchOutcome::Decoded(Ok(texture)),
                claimed,
            })
            .unwrap();
        }
        drop(tx);
        assert_eq!(store.resolve(&key).unwrap().pixel(0, 0), Some([2, 0, 0, 255]));
        assert_eq!(store.prefetch_stats(), (1, 1, 0, 0, 0));
    }

    #[test]
    fn sampler_sees_static_assets_without_pinning_or_publishing_overlays() {
        let mut store = store(&[(b"foo.png", png_2x1())], vec![ImageFormat::Png]);
        let samples = store.samples();
        store.set_prefetch_enabled(true);
        store.prefetch_request(&[b"foo".to_vec()]);
        wait_prefetch_idle(&mut store);
        let prefetched = samples.get(b"foo").unwrap();
        let promoted = store.resolve_shared(b"foo").unwrap();
        assert!(Rc::ptr_eq(&promoted, &prefetched));
        drop((promoted, prefetched));
        store.set_budget_bytes(1);
        assert!(samples.get(b"foo").is_none());
        store.preload_parallel(&[b"foo".to_vec()]);
        let old = samples.get(b"foo").unwrap();
        store.insert_rgba(b"foo", 1, 1, vec![0, 0, 0, 255]);
        assert!(samples.get(b"foo").is_none());
        assert_eq!(old.width, 2);
        assert_eq!(store.resolve(b"foo").unwrap().width, 1);
    }

    #[test]
    fn prefetch_decodes_off_thread_and_promotes_without_second_decode() {
        let mut store = store(&[(b"img/foo.png", png_2x1())], vec![ImageFormat::Png]);
        store.set_prefetch_enabled(false);
        assert_eq!(
            store.prefetch_request(&[b"img/foo".to_vec()]),
            0,
            "no jobs may be submitted while prefetch is off"
        );
        assert!(!store.prefetch_enabled());

        store.set_prefetch_enabled(true);
        assert!(store.prefetch_enabled());
        assert_eq!(store.prefetch_request(&[b"img/foo".to_vec()]), 1);
        wait_prefetch_idle(&mut store);
        let (hits, dropped, errors, bytes, pending) = store.prefetch_stats();
        assert_eq!((hits, dropped, errors, pending), (0, 0, 0, 0));
        assert!(bytes > 0, "background results must enter the prefetch pool");
        assert_eq!(store.cache_len(), 0, "prefetch must not write the main cache early");

        let tex = store.resolve(b"img/foo").expect("resolve");
        assert_eq!((tex.width, tex.height), (2, 1));
        assert_eq!(tex.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(tex.pixel(1, 0), Some([0, 255, 0, 128]));
        assert_eq!(store.resolved_path(b"img/foo"), Some(b"img/foo.png".as_slice()));
        assert_eq!(store.decoded_count(), 1);
        assert_eq!(store.prefetch_stats().0, 1);
        let _ = store.resolve(b"img/foo").expect("cached");
        assert_eq!(store.decoded_count(), 1, "the second lookup must hit the main cache");
    }

    #[test]
    fn prefetch_miss_falls_back_to_sync_load() {
        let mut store = store(&[], vec![ImageFormat::Png]);
        store.set_prefetch_enabled(true);

        assert_eq!(store.prefetch_request(&[b"img/missing".to_vec()]), 0);
        assert!(store.resolve(b"img/missing").is_err());
        assert_eq!(
            store.prefetch_stats().2,
            0,
            "pack read failures must not count as decode failures"
        );
    }

    #[test]
    fn prefetch_budget_drops_results_but_sync_path_still_works() {
        let mut store = store(
            &[
                (b"img/a.png", png_solid([1, 2, 3, 255])),
                (b"img/b.png", png_solid([4, 5, 6, 255])),
            ],
            vec![ImageFormat::Png],
        );
        store.set_prefetch_enabled(true);
        store.set_prefetch_budget_bytes(1);
        assert_eq!(store.prefetch_request(&[b"img/a".to_vec(), b"img/b".to_vec()]), 2);
        wait_prefetch_idle(&mut store);
        assert_eq!(
            store.prefetch_stats().3,
            0,
            "over-budget results must not stay in the pool"
        );
        assert!(store.prefetch_stats().1 >= 1, "over-budget must count as dropped");
        assert_eq!(store.cache_len(), 0);

        let tex = store.resolve(b"img/a").expect("sync fallback");
        assert_eq!(tex.pixel(0, 0), Some([1, 2, 3, 255]));
        assert_eq!(store.prefetch_stats().0, 0, "this one is not a prefetch hit");
    }

    #[test]
    fn probes_in_frame_order_and_decodes_rgba8() {
        let mut store = store(
            &[(b"img/foo.png", png_2x1())],
            vec![ImageFormat::Bmp, ImageFormat::Png, ImageFormat::Jpg],
        );
        let tex = store.resolve(b"img/foo").expect("resolve");
        assert_eq!((tex.width, tex.height), (2, 1));
        assert_eq!(tex.pixel(0, 0), Some([255, 0, 0, 255]));
        assert_eq!(tex.pixel(1, 0), Some([0, 255, 0, 128]));
        assert_eq!(store.resolved_path(b"img/foo"), Some(b"img/foo.png".as_slice()));

        let _ = store.resolve(b"img/foo").expect("cached resolve");
        assert_eq!(store.decoded_count(), 1);
        assert_eq!(store.cache_len(), 1);
    }

    #[test]
    fn existing_raw_key_is_tried_first() {
        let mut store = store(&[(b"img/bar.png", png_2x1())], vec![ImageFormat::Png]);
        let tex = store.resolve(b"img/bar.png").expect("raw key");
        assert_eq!(tex.width, 2);
    }

    #[test]
    fn cp932_trail_backslash_is_not_a_path_separator() {
        let key = b"cg/\x83\x5c.png";
        assert!(has_extension(key, Codec::Cp932));
        assert_eq!(last_component(key, Codec::Cp932), b"\x83\x5c.png");
        assert_eq!(known_extension_format(key), Some(ImageFormat::Png));
        assert!(!has_extension(b"cg/\x83\x5c", Codec::Cp932));
        assert_eq!(last_component(b"cg/\x83\x5c", Codec::Cp932), b"\x83\x5c");
    }

    #[test]
    fn cp932_name_with_extension_resolves_exact_key() {
        let mut store = store(&[(b"cg/\x83\x5c.png", png_2x1())], vec![ImageFormat::Png]);
        let tex = store.resolve(b"cg/\x83\x5c.png").expect("cp932 name");
        assert_eq!(tex.width, 2);
        assert_eq!(
            store.resolved_path(b"cg/\x83\x5c.png"),
            Some(b"cg/\x83\x5c.png".as_slice())
        );
    }

    #[test]
    fn last_component_never_splits_trail_backslash() {
        for lead in (0x81u8..=0x9f).chain(0xe0..=0xfc) {
            let mut key = b"cg/".to_vec();
            key.push(lead);
            key.push(0x5c);
            assert_eq!(
                last_component(&key, Codec::Cp932),
                &[lead, 0x5c],
                "lead={lead:#04x} is split"
            );
            assert!(!has_extension(&key, Codec::Cp932));
            key.extend_from_slice(b".png");
            assert!(has_extension(&key, Codec::Cp932), "lead={lead:#04x}");
        }
    }

    #[test]
    fn preload_workers_are_lazy_reused_and_commit_in_key_order() {
        let mut store = store(
            &[
                (b"a.png", png_2x1()),
                (b"b.png", png_2x1()),
                (b"c.png", png_solid([1, 2, 3, 255])),
                (b"d.png", png_solid([4, 5, 6, 255])),
                (b"bad.png", vec![0; 8]),
            ],
            vec![ImageFormat::Png],
        );
        store.preload_parallel(&[b"a".to_vec(), b"a".to_vec()]);
        assert!(store.preload_pool.is_none());

        let ids = |store: &TextureStore| {
            store
                .preload_pool
                .as_ref()
                .unwrap()
                .workers
                .iter()
                .map(|(_, handle)| handle.thread().id())
                .collect::<Vec<_>>()
        };
        store.preload_parallel(&[b"b".to_vec(), b"c".to_vec()]);
        let first = ids(&store);
        assert!((1..=2).contains(&first.len()));
        assert!(store.generation(b"b").unwrap() < store.generation(b"c").unwrap());
        store.preload_parallel(&[b"d".to_vec(), b"bad".to_vec(), b"a".to_vec()]);
        assert_eq!(ids(&store), first);
        assert!(store.generation(b"d").unwrap() < store.generation(b"bad").unwrap());
        assert_eq!(store.resolve(b"d").unwrap().pixel(0, 0), Some([4, 5, 6, 255]));
        assert_eq!(store.resolve(b"bad").unwrap_err().code, code::DECODE);
        assert_eq!(store.decoded_count(), 4);
    }

    #[test]
    fn preload_without_workers_decodes_the_entire_batch_inline() {
        let files = [(b"a.png".as_slice(), png_2x1()), (b"b.png".as_slice(), png_2x1())];
        let mut store = store(&files, vec![ImageFormat::Png]);
        store.preload_pool = Some(PreloadPool {
            limit: 0,
            workers: Vec::new(),
        });
        store.preload_parallel(&[b"a".to_vec(), b"b".to_vec()]);
        assert_eq!(store.decoded_count(), 2);
        assert!(store.resident(b"a") && store.resident(b"b"));
        assert_eq!(store.resolve(b"b").unwrap().pixel(1, 0), Some([0, 255, 0, 128]));
    }

    #[test]
    fn parallel_preload_matches_sequential_and_caches() {
        let files = [
            (b"a/img.png".as_slice(), png_solid([1, 2, 3, 255])),
            (b"b/img.png".as_slice(), png_solid([4, 5, 6, 255])),
            (b"c/img.png".as_slice(), png_solid([7, 8, 9, 255])),
        ];
        let keys = vec![
            b"a/img".to_vec(),
            b"a/img".to_vec(),
            b"b/img".to_vec(),
            b"c/img".to_vec(),
            b"missing".to_vec(),
        ];
        let unique = [b"a/img".as_slice(), b"b/img", b"c/img"];

        let mut sequential = store(&files, vec![ImageFormat::Png]);
        for key in unique {
            sequential.resolve(key).expect("sequential");
        }
        let missing = sequential.resolve(b"missing").expect_err("missing").code.to_string();

        let mut parallel = store(&files, vec![ImageFormat::Png]);
        parallel.preload_parallel(&keys);
        assert_eq!(parallel.decoded_count(), 3);

        for key in unique {
            let want = sequential.resolve(key).expect("sequential");
            let got = parallel.resolve(key).expect("preloaded");
            assert_eq!(
                (got.width, got.height, got.rgba.as_slice()),
                (want.width, want.height, want.rgba.as_slice()),
                "parallel results must be byte-identical to serial: {}",
                String::from_utf8_lossy(key)
            );
            assert_eq!(parallel.resolved_path(key), sequential.resolved_path(key));
        }
        assert_eq!(parallel.resolve(b"missing").expect_err("missing").code, missing);

        parallel.preload_parallel(&keys);
        assert_eq!(parallel.decoded_count(), 3);
    }

    #[test]
    fn cache_budget_evicts_only_unreferenced() {
        let mut store = store(
            &[
                (b"a/img.png", png_solid([1, 2, 3, 255])),
                (b"b/img.png", png_solid([4, 5, 6, 255])),
            ],
            vec![ImageFormat::Png],
        );

        store.set_budget_bytes(8);
        let held = store.resolve_shared(b"a/img").expect("a");
        store.resolve(b"b/img").expect("b");
        assert_eq!(
            store.resident_bytes(),
            16,
            "no eviction during insertion (temporary over-budget within the frame is allowed)"
        );
        assert_eq!(
            store.resolved_path(b"a/img"),
            Some(b"a/img.png".as_slice()),
            "textures still held by layers/snapshots must not be evicted"
        );

        drop(held);
        store.set_budget_bytes(8);
        assert!(
            store.resolved_path(b"a/img").is_none(),
            "should be evicted by budget once externally unreferenced"
        );
        assert_eq!(store.resolved_path(b"b/img"), Some(b"b/img.png".as_slice()));
        assert_eq!(store.evicted_count(), 1);
        assert_eq!(store.resident_bytes(), 8);

        assert_eq!(store.take_evicted_keys(), vec![b"a/img".to_vec()]);
        assert!(
            store.take_evicted_keys().is_empty(),
            "must be cleared after one take, or the backend frees the same key every frame"
        );
    }

    #[test]
    fn live_assets_survive_budget_eviction() {
        let mut store = store(
            &[
                (b"a/img.png", png_solid([1, 2, 3, 255])),
                (b"b/img.png", png_solid([4, 5, 6, 255])),
            ],
            vec![ImageFormat::Png],
        );
        store.set_budget_bytes(8);
        store.resolve(b"a/img").expect("a");
        store.resolve(b"b/img").expect("b");

        store.begin_frame();

        let live: FxHashSet<&[u8]> = std::iter::once(b"a/img".as_slice()).collect();
        store.begin_frame_with_live(&live);
        assert_eq!(
            store.resolved_path(b"a/img"),
            Some(b"a/img.png".as_slice()),
            "assets still live this frame must not be evicted by budget"
        );
        assert!(
            store.resolved_path(b"b/img").is_none(),
            "non-live assets are evicted LRU"
        );
        assert_eq!(store.evicted_count(), 1);
        assert_eq!(store.take_evicted_keys(), vec![b"b/img".to_vec()]);
    }

    #[test]
    fn preload_batch_survives_budget_until_next_frame() {
        let mut store = store(
            &[
                (b"a/img.png", png_solid([1, 2, 3, 255])),
                (b"b/img.png", png_solid([4, 5, 6, 255])),
            ],
            vec![ImageFormat::Png],
        );
        store.set_budget_bytes(8);
        store.preload_parallel(&[b"a/img".to_vec(), b"b/img".to_vec()]);
        assert_eq!(
            store.resident_bytes(),
            16,
            "warmup allows temporary over-budget within the frame"
        );

        store.begin_frame();
        assert!(store.resolved_path(b"a/img").is_some());
        assert!(store.resolved_path(b"b/img").is_some());
        assert_eq!(store.resident_bytes(), 16);

        store.begin_frame();
        assert!(store.resolved_path(b"a/img").is_none());
        assert_eq!(store.resolved_path(b"b/img"), Some(b"b/img.png".as_slice()));
        assert_eq!(store.resident_bytes(), 8);
    }

    #[test]
    fn missing_asset_has_diag_and_issue() {
        let mut store = store(&[], vec![ImageFormat::Png, ImageFormat::Bmp]);
        let err = store.resolve(b"nope").expect_err("must fail");
        assert_eq!(err.code, code::MISSING);
        let issues = store.issues();
        assert_eq!(issues.len(), 1);
        assert_eq!(issues[0].key, b"nope");
        assert_eq!(issues[0].code, code::MISSING);

        assert!(issues[0].detail.contains("tried 3 candidates"));
    }

    #[test]
    fn resolves_same_name_in_other_encoding() {
        let mut store = store(&[(b"cgsys/x/tip_s_\xa3\xaf.png", png_2x1())], vec![ImageFormat::Png]);
        let tex = store.resolve(b"cgsys/x/tip_s_\x81\x5e").expect("fallback hit");
        assert_eq!(tex.width, 2);
        assert_eq!(
            store.resolved_path(b"cgsys/x/tip_s_\x81\x5e"),
            Some(b"cgsys/x/tip_s_\xa3\xaf.png".as_slice())
        );
        assert_eq!(store.name_fallback_hits(), 1);
    }

    #[test]
    fn missing_asset_reports_same_name_in_other_encoding_when_fallback_off() {
        let mut store = store(&[(b"cgsys/x/tip_s_\xa3\xaf.png", png_2x1())], vec![ImageFormat::Png]);
        store.set_name_fallback(false);
        let err = store
            .resolve(b"cgsys/x/tip_s_\x81\x5e")
            .expect_err("must miss with the fallback off");
        assert_eq!(err.code, code::MISSING);
        let detail = &store.issues()[0].detail;
        assert!(
            detail.contains("different codec") && detail.contains("gbk"),
            "detail must point out the GBK same-name entry: {detail}"
        );
    }

    #[test]
    fn exact_bytes_win_over_encoding_fallback() {
        let mut store = store(
            &[
                (b"cgsys/x/tip_s_\xa3\xaf.png", png_solid([1, 2, 3, 255])),
                (b"cgsys/x/tip_s_\x81\x5e.png", png_solid([4, 5, 6, 255])),
            ],
            vec![ImageFormat::Png],
        );
        let tex = store.resolve(b"cgsys/x/tip_s_\x81\x5e").expect("exact");
        assert_eq!(tex.pixel(0, 0), Some([4, 5, 6, 255]));
        assert_eq!(store.name_fallback_hits(), 0);
    }

    #[test]
    fn decode_failure_is_terminal_for_first_hit() {
        let mut store = store(
            &[(b"broken.png", b"not a png".to_vec()), (b"broken.bmp", png_2x1())],
            vec![ImageFormat::Png, ImageFormat::Bmp],
        );
        let err = store.resolve(b"broken").expect_err("decode must fail");
        assert_eq!(err.code, code::DECODE);
        assert_eq!(store.decoded_count(), 0);
    }

    #[test]
    fn psb_is_reported_as_unsupported() {
        let mut store = store(&[(b"cg/x.psb", vec![0u8; 4])], vec![ImageFormat::Psb]);
        let err = store.resolve(b"cg/x").expect_err("psb unsupported");
        assert_eq!(err.code, code::UNSUPPORTED);
        assert_eq!(store.issues()[0].code, code::UNSUPPORTED);
    }

    #[test]
    fn solid_black_and_other_refs() {
        let mut store = store(&[], vec![ImageFormat::Png]);
        let black = store.resolve_ref(&TextureRef::SolidBlack1x1).expect("solid");
        assert_eq!((black.width, black.height), (1, 1));

        assert_eq!(black.pixel(0, 0), Some(SOLID_BLACK_PX));

        for texture in [
            TextureRef::None,
            TextureRef::Snapshot(yu_gfx::CopyId(1)),
            TextureRef::Offscreen(yu_gfx::LayerId::new(b":/W0/X".to_vec())),
        ] {
            let err = store.resolve_ref(&texture).expect_err("unsupported");
            assert_eq!(err.code, code::UNSUPPORTED);
        }
        assert!(
            store.issues().is_empty(),
            "non-asset refs do not enter the missing list"
        );
    }

    #[test]
    fn insert_rgba_returns_replaced_buffer() {
        let mut store = TextureStore::new(Box::new(MemSource::new(Codec::Cp932)), Codec::Cp932, Vec::new());

        assert!(store.insert_rgba(b"movie", 1, 1, vec![1, 2, 3, 4]).is_none());
        let spare = store.insert_rgba(b"movie", 1, 1, vec![5, 6, 7, 8]);
        assert_eq!(spare.as_deref(), Some(&[1u8, 2, 3, 4][..]));
        let texture = store.resolve_shared(b"movie").expect("texture");
        assert_eq!(texture.rgba, vec![5, 6, 7, 8]);
    }
}

#[must_use]
pub fn trim_bounds_of(tex: &Texture, mask: i64) -> Option<(u32, u32, u32, u32)> {
    let (w, h) = (tex.width, tex.height);
    if w == 0 || h == 0 {
        return None;
    }
    let row_clear = |y: u32| -> bool {
        let row = (y as usize) * (w as usize) * 4;
        (0..w as usize).all(|x| tex.rgba[row + x * 4 + 3] == 0)
    };
    let col_clear =
        |x: u32| -> bool { (0..h as usize).all(|y| tex.rgba[(y * (w as usize) + x as usize) * 4 + 3] == 0) };
    let (mut top, mut bottom, mut left, mut right) = (0u32, 0u32, 0u32, 0u32);
    if mask & 8 != 0 {
        while top < h && row_clear(top) {
            top += 1;
        }
    }
    if mask & 4 != 0 {
        while bottom < h - top && row_clear(h - 1 - bottom) {
            bottom += 1;
        }
    }
    if mask & 2 != 0 {
        while left < w && col_clear(left) {
            left += 1;
        }
    }
    if mask & 1 != 0 {
        while right < w - left && col_clear(w - 1 - right) {
            right += 1;
        }
    }
    let new_w = w.saturating_sub(left + right);
    let new_h = h.saturating_sub(top + bottom);
    if new_w == 0 || new_h == 0 {
        return None;
    }
    Some((left, top, left + new_w - 1, top + new_h - 1))
}

#[cfg(test)]
mod ydg_assembly_tests {
    use super::decode_asset;

    fn qoi(width: u32, height: u32, pixels: &[[u8; 4]]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"qoif");
        out.extend_from_slice(&width.to_be_bytes());
        out.extend_from_slice(&height.to_be_bytes());
        out.push(4);
        out.push(0);
        for px in pixels {
            out.push(0xff);
            out.extend_from_slice(px);
        }
        out.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 1]);
        out
    }

    #[test]
    fn ydg_vertical_tiles_are_assembled_into_one_image() {
        let top = qoi(2, 1, &[[10, 20, 30, 40], [10, 20, 30, 40]]);
        let bottom = qoi(2, 1, &[[50, 60, 70, 80], [50, 60, 70, 80]]);
        let table = 0x34 + 2 * 16;
        let mut ydg = vec![0u8; table];
        ydg[..12].copy_from_slice(b"YDG\0YU-RIS\0\0");
        let total = table + top.len() + bottom.len();
        ydg[0x14..0x18].copy_from_slice(&(total as u32).to_le_bytes());
        ydg[0x20..0x22].copy_from_slice(&2u16.to_le_bytes());
        ydg[0x22..0x24].copy_from_slice(&2u16.to_le_bytes());
        ydg[0x30..0x34].copy_from_slice(&2u32.to_le_bytes());
        ydg[0x34..0x38].copy_from_slice(&(table as u32).to_le_bytes());
        ydg[0x38..0x3c].copy_from_slice(&(top.len() as u32).to_le_bytes());
        ydg[0x3c] = 0;

        ydg[0x3e..0x40].copy_from_slice(&1u16.to_le_bytes());
        let second = table + top.len();
        ydg[0x44..0x48].copy_from_slice(&(second as u32).to_le_bytes());
        ydg[0x48..0x4c].copy_from_slice(&(bottom.len() as u32).to_le_bytes());
        ydg[0x4c] = 0;
        ydg[0x4e..0x50].copy_from_slice(&1u16.to_le_bytes());
        ydg.extend_from_slice(&top);
        ydg.extend_from_slice(&bottom);

        let texture = decode_asset(&ydg, crate::core::RenderTuning::default()).expect("decode ydg");
        assert_eq!((texture.width, texture.height), (2, 2));
        assert_eq!(&texture.rgba[0..4], &[10, 20, 30, 40]);
        assert_eq!(&texture.rgba[8..12], &[50, 60, 70, 80]);
    }
}

#[cfg(test)]
mod ydg_real_sample_tests {
    use super::{decode_asset, decode_bmp32_bgra};

    #[test]
    fn real_bmp32_sample_preserves_alpha() {
        let Ok(path) = std::env::var("YURIS_SAMPLE_BMP32") else {
            eprintln!("skip: YURIS_SAMPLE_BMP32 not set");
            return;
        };
        let bytes = std::fs::read(&path).expect("read bmp32 sample");
        let t = decode_asset(&bytes, crate::core::RenderTuning::default()).expect("decode bmp32");
        let transparent = t.rgba.chunks_exact(4).filter(|p| p[3] == 0).count();
        let opaque = t.rgba.chunks_exact(4).filter(|p| p[3] == 255).count();
        assert!(
            transparent > 0,
            "the sample should have transparent pixels: {transparent}"
        );
        assert!(opaque > 0, "the sample should have opaque pixels: {opaque}");
    }

    fn bmp32(w: i32, h: i32, pixels: &[[u8; 4]]) -> Vec<u8> {
        let mut out = vec![0u8; 54];
        out[0..2].copy_from_slice(b"BM");
        let file_len = 54 + pixels.len() * 4;
        out[2..6].copy_from_slice(&(file_len as u32).to_le_bytes());
        out[10..14].copy_from_slice(&54u32.to_le_bytes());
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&w.to_le_bytes());
        out[22..26].copy_from_slice(&h.to_le_bytes());
        out[26..28].copy_from_slice(&1u16.to_le_bytes());
        out[28..30].copy_from_slice(&32u16.to_le_bytes());
        for px in pixels {
            out.extend_from_slice(px);
        }
        out
    }

    #[test]
    fn bmp32_bi_rgb_uses_alpha_channel() {
        let pixels = [
            [10, 20, 30, 0],
            [40, 50, 60, 128],
            [70, 80, 90, 255],
            [100, 110, 120, 255],
        ];
        let t = decode_bmp32_bgra(&bmp32(2, 2, &pixels)).unwrap().unwrap();
        assert_eq!((t.width, t.height), (2, 2));
        assert_eq!(&t.rgba[0..4], &[90, 80, 70, 255]);
        assert_eq!(&t.rgba[4..8], &[120, 110, 100, 255]);
        assert_eq!(&t.rgba[8..12], &[30, 20, 10, 0]);
        assert_eq!(&t.rgba[12..16], &[60, 50, 40, 128]);

        let opaque = decode_bmp32_bgra(&bmp32(1, 1, &[[1, 2, 3, 0]])).unwrap().unwrap();
        assert_eq!(&opaque.rgba[..], &[3, 2, 1, 255]);
    }

    #[test]
    fn real_title_background_decodes_full_canvas() {
        let Ok(path) = std::env::var("YURIS_SAMPLE_YDG_BACK") else {
            eprintln!("skip: YURIS_SAMPLE_YDG_BACK not set");
            return;
        };
        let bytes = std::fs::read(&path).expect("read ydg sample");
        let texture = decode_asset(&bytes, crate::core::RenderTuning::default()).expect("decode");
        assert_eq!((texture.width, texture.height), (1920, 1080));
        let opaque = texture.rgba.chunks_exact(4).filter(|p| p[3] > 0).count();
        assert!(
            opaque > 1920 * 1080 / 2,
            "the background should be mostly opaque: {opaque}"
        );
        let non_black = texture
            .rgba
            .chunks_exact(4)
            .filter(|p| p[0] > 16 || p[1] > 16 || p[2] > 16)
            .count();
        assert!(
            non_black > 1920 * 1080 / 2,
            "the background should be mostly non-black: {non_black}"
        );
    }
}
