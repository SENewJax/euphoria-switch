use crate::{missing, Codec, DataSource, DirTree, Entry, LookupKey};
#[cfg(not(target_os = "horizon"))]
use flate2::read::ZlibDecoder;
#[cfg(not(target_os = "horizon"))]
use flate2::{Decompress, FlushDecompress, Status};
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, TryLockError};
use yu_log::{code, Boundary, Diag};

pub const YPF_MAGIC: [u8; 4] = *b"YPF\0";

pub const VERIFIED_MAX_VERSION: u32 = 495;

pub const HEADER_LEN: usize = 0x20;

pub const INDEX_START: usize = 0x20;

pub const ENTRY_META_LEN: usize = 22;

pub const ENTRY_STEP_EXTRA: usize = 27;

pub const LEGACY_ENTRY_META_LEN: usize = 18;

pub const LEGACY_ENTRY_STEP_EXTRA: usize = 23;

pub const MAX_ENTRY_COUNT: usize = 99_999;

pub const MAX_INDEX_BYTES: usize = 256 * 1024 * 1024;

const NAME_LEN_SWAPS_00: [(u8, u8); 12] = [
    (3, 0x48),
    (6, 0x35),
    (9, 0x0B),
    (0x0C, 0x10),
    (0x0D, 0x13),
    (0x11, 0x19),
    (0x15, 0x1B),
    (0x1C, 0x1E),
    (0x20, 0x23),
    (0x26, 0x29),
    (0x2C, 0x2F),
    (0x2E, 0x32),
];

const fn build_table<const N: usize>(swaps: &[(u8, u8); N]) -> [u8; 256] {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = i as u8;
        i += 1;
    }
    let mut j = 0;
    while j < N {
        let (a, b) = swaps[j];
        let tmp = table[a as usize];
        table[a as usize] = table[b as usize];
        table[b as usize] = tmp;
        j += 1;
    }
    table
}

const NAME_LEN_TABLE_00: [u8; 256] = build_table(&NAME_LEN_SWAPS_00);

const NAME_LEN_SWAPS_04: [(u8, u8); 10] = [
    (0x0C, 0x10),
    (0x11, 0x19),
    (0x1C, 0x1E),
    (0x09, 0x0B),
    (0x0D, 0x13),
    (0x15, 0x1B),
    (0x20, 0x23),
    (0x26, 0x29),
    (0x2C, 0x2F),
    (0x2E, 0x32),
];

const NAME_LEN_SWAPS_10: [(u8, u8); 7] = [
    (0x09, 0x0B),
    (0x0D, 0x13),
    (0x15, 0x1B),
    (0x20, 0x23),
    (0x26, 0x29),
    (0x2C, 0x2F),
    (0x2E, 0x32),
];

const NAME_LEN_TABLE_04: [u8; 256] = build_table(&NAME_LEN_SWAPS_04);
const NAME_LEN_TABLE_10: [u8; 256] = build_table(&NAME_LEN_SWAPS_10);

const NAME_LEN_SWAPS_V500: [(u8, u8); 12] = [
    (3, 0x0A),
    (6, 0x35),
    (9, 0x0B),
    (0x0C, 0x10),
    (0x0D, 0x13),
    (0x11, 0x18),
    (0x15, 0x1B),
    (0x1C, 0x1E),
    (0x20, 0x23),
    (0x26, 0x29),
    (0x2C, 0x2F),
    (0x2E, 0x14),
];

const NAME_LEN_TABLE_V500: [u8; 256] = build_table(&NAME_LEN_SWAPS_V500);

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = build_crc32_table();

pub fn name_len_table(_version: u32) -> &'static [u8; 256] {
    &NAME_LEN_TABLE_00
}

pub fn meta_len(_version: u32) -> usize {
    ENTRY_META_LEN
}

pub fn name_len_from_code(len_enc: u8, version: u32) -> u8 {
    name_len_table(version)[((0xFFu16 - len_enc as u16) & 0xFF) as usize]
}

pub fn name_len_code(name_len: u8, version: u32) -> u8 {
    0xFFu8.wrapping_sub(name_len_table(version)[name_len as usize])
}

pub fn murmur2(data: &[u8], seed: u32) -> u32 {
    murmur2_xor(data, 0, seed)
}

pub fn murmur2_xor(data: &[u8], key: u8, seed: u32) -> u32 {
    const M: u32 = 0x5bd1_e995;
    const R: u32 = 24;

    let mut h: u32 = seed ^ (data.len() as u32);
    let mut chunks = data.chunks_exact(4);
    for chunk in &mut chunks {
        let mut k = u32::from_le_bytes([chunk[0] ^ key, chunk[1] ^ key, chunk[2] ^ key, chunk[3] ^ key]);
        k = k.wrapping_mul(M);
        k ^= k >> R;
        k = k.wrapping_mul(M);
        h = h.wrapping_mul(M);
        h ^= k;
    }
    let rem = chunks.remainder();
    match rem.len() {
        3 => {
            h ^= (u32::from(rem[2] ^ key)) << 16;
            h ^= (u32::from(rem[1] ^ key)) << 8;
            h ^= u32::from(rem[0] ^ key);
            h = h.wrapping_mul(M);
        }
        2 => {
            h ^= (u32::from(rem[1] ^ key)) << 8;
            h ^= u32::from(rem[0] ^ key);
            h = h.wrapping_mul(M);
        }
        1 => {
            h ^= u32::from(rem[0] ^ key);
            h = h.wrapping_mul(M);
        }
        _ => {}
    }
    h ^= h >> 13;
    h = h.wrapping_mul(M);
    h ^= h >> 15;
    h
}

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc = CRC32_TABLE[((crc ^ u32::from(byte)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

fn crc32_xor(data: &[u8], key: u8) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc = CRC32_TABLE[((crc ^ u32::from(byte ^ key)) & 0xFF) as usize] ^ (crc >> 8);
    }
    !crc
}

pub fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65_521;
    const CHUNK: usize = 5_552;

    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(CHUNK) {
        for &byte in chunk {
            a += u32::from(byte);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

fn adler32_xor(data: &[u8], key: u8) -> u32 {
    const MOD: u32 = 65_521;
    const CHUNK: usize = 5_552;
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in data.chunks(CHUNK) {
        for &byte in chunk {
            a += u32::from(byte ^ key);
            b += a;
        }
        a %= MOD;
        b %= MOD;
    }
    (b << 16) | a
}

pub fn xxh32(data: &[u8], seed: u32) -> u32 {
    xxh32_xor(data, 0, seed)
}

fn xxh32_xor(data: &[u8], key: u8, seed: u32) -> u32 {
    const P1: u32 = 0x9E37_79B1;
    const P2: u32 = 0x85EB_CA77;
    const P3: u32 = 0xC2B2_AE3D;
    const P4: u32 = 0x27D4_EB2F;
    const P5: u32 = 0x1656_67B1;

    let read = |at: usize| -> u32 {
        u32::from_le_bytes([
            data[at] ^ key,
            data[at + 1] ^ key,
            data[at + 2] ^ key,
            data[at + 3] ^ key,
        ])
    };

    let len = data.len();
    let mut at = 0usize;
    let mut h: u32;
    if len >= 16 {
        let mut v1 = seed.wrapping_add(P1).wrapping_add(P2);
        let mut v2 = seed.wrapping_add(P2);
        let mut v3 = seed;
        let mut v4 = seed.wrapping_sub(P1);
        while at <= len - 16 {
            v1 = v1
                .wrapping_add(read(at).wrapping_mul(P2))
                .rotate_left(13)
                .wrapping_mul(P1);
            at += 4;
            v2 = v2
                .wrapping_add(read(at).wrapping_mul(P2))
                .rotate_left(13)
                .wrapping_mul(P1);
            at += 4;
            v3 = v3
                .wrapping_add(read(at).wrapping_mul(P2))
                .rotate_left(13)
                .wrapping_mul(P1);
            at += 4;
            v4 = v4
                .wrapping_add(read(at).wrapping_mul(P2))
                .rotate_left(13)
                .wrapping_mul(P1);
            at += 4;
        }
        h = v1
            .rotate_left(1)
            .wrapping_add(v2.rotate_left(7))
            .wrapping_add(v3.rotate_left(12))
            .wrapping_add(v4.rotate_left(18));
    } else {
        h = seed.wrapping_add(P5);
    }
    h = h.wrapping_add(len as u32);
    while at + 4 <= len {
        h = h
            .wrapping_add(read(at).wrapping_mul(P3))
            .rotate_left(17)
            .wrapping_mul(P4);
        at += 4;
    }
    while at < len {
        h = h
            .wrapping_add(u32::from(data[at] ^ key).wrapping_mul(P5))
            .rotate_left(11)
            .wrapping_mul(P1);
        at += 1;
    }
    h ^= h >> 15;
    h = h.wrapping_mul(P2);
    h ^= h >> 13;
    h = h.wrapping_mul(P3);
    h ^= h >> 16;
    h
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HashAlg {
    Crc32,
    Adler32,
    Murmur2,
    Xxh32,
}

impl HashAlg {
    pub fn as_str(self) -> &'static str {
        match self {
            HashAlg::Crc32 => "crc32",
            HashAlg::Adler32 => "adler32",
            HashAlg::Murmur2 => "murmur2",
            HashAlg::Xxh32 => "xxh32",
        }
    }

    fn hash(self, data: &[u8]) -> u32 {
        match self {
            HashAlg::Crc32 => crc32(data),
            HashAlg::Adler32 => adler32(data),
            HashAlg::Murmur2 => murmur2(data, 0),
            HashAlg::Xxh32 => xxh32(data, 0),
        }
    }

    fn hash_xor(self, data: &[u8], key: u8) -> u32 {
        match self {
            HashAlg::Crc32 => crc32_xor(data, key),
            HashAlg::Adler32 => adler32_xor(data, key),
            HashAlg::Murmur2 => murmur2_xor(data, key, 0),
            HashAlg::Xxh32 => xxh32_xor(data, key, 0),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexSizeMode {
    AbsoluteDataStart,

    RelativeSize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryWidth {
    Meta18,
    Meta22,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LenMap {
    V000,

    V004,

    V010,

    V500,
}

impl LenMap {
    fn table(self) -> &'static [u8; 256] {
        match self {
            LenMap::V000 => &NAME_LEN_TABLE_00,
            LenMap::V004 => &NAME_LEN_TABLE_04,
            LenMap::V010 => &NAME_LEN_TABLE_10,
            LenMap::V500 => &NAME_LEN_TABLE_V500,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct YpfProfile {
    pub index_size: IndexSizeMode,
    pub entry_width: EntryWidth,
    pub name_hash: HashAlg,
    pub data_hash: HashAlg,

    pub name_key: u8,
    pub len_map: LenMap,
}

impl YpfProfile {
    pub fn meta_len(self) -> usize {
        match self.entry_width {
            EntryWidth::Meta18 => LEGACY_ENTRY_META_LEN,
            EntryWidth::Meta22 => ENTRY_META_LEN,
        }
    }

    pub fn offset_u64(self) -> bool {
        self.entry_width == EntryWidth::Meta22
    }

    pub fn describe(self) -> String {
        format!(
            "index={:?} meta={} name={} data={} key={:#04x} table={:?}",
            self.index_size,
            self.meta_len(),
            self.name_hash.as_str(),
            self.data_hash.as_str(),
            self.name_key,
            self.len_map
        )
    }
}

fn candidate_profiles() -> Vec<YpfProfile> {
    let index_modes = [IndexSizeMode::AbsoluteDataStart, IndexSizeMode::RelativeSize];
    let families = [
        (EntryWidth::Meta22, HashAlg::Murmur2, HashAlg::Murmur2),
        (EntryWidth::Meta18, HashAlg::Crc32, HashAlg::Adler32),
        (EntryWidth::Meta18, HashAlg::Adler32, HashAlg::Adler32),
    ];
    let len_maps = [LenMap::V000, LenMap::V004, LenMap::V010, LenMap::V500];

    let mut out = Vec::with_capacity(2 * families.len() * len_maps.len());
    for index_size in index_modes {
        for (entry_width, name_hash, data_hash) in families {
            for len_map in len_maps {
                out.push(YpfProfile {
                    index_size,
                    entry_width,
                    name_hash,
                    data_hash,
                    name_key: 0xFF,
                    len_map,
                });
            }
        }
    }
    out
}

fn index_len_for(mode: IndexSizeMode, dir_or_index: u32, file_len: u64) -> Option<usize> {
    let len = match mode {
        IndexSizeMode::AbsoluteDataStart => (dir_or_index as usize).checked_sub(HEADER_LEN)?,
        IndexSizeMode::RelativeSize => dir_or_index as usize,
    };
    if len == 0 || len > MAX_INDEX_BYTES {
        return None;
    }
    if HEADER_LEN as u64 + len as u64 > file_len {
        return None;
    }
    Some(len)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum YpfDialect {
    HashedLen { index_start: usize, name_key: u8 },

    Crc32U32 { index_start: usize, name_key: u8 },

    Other { index_start: usize, name_key: u8 },

    NulXor { index_start: usize, key: u8 },

    Empty,
}

impl YpfDialect {
    pub fn as_str(self) -> &'static str {
        match self {
            YpfDialect::HashedLen { .. } => "hashed-len",
            YpfDialect::Crc32U32 { .. } => "crc32-u32",
            YpfDialect::Other { .. } => "other",
            YpfDialect::NulXor { .. } => "nul-xor",
            YpfDialect::Empty => "empty",
        }
    }

    pub fn is_verified(self) -> bool {
        matches!(
            self,
            YpfDialect::HashedLen {
                index_start: INDEX_START,
                name_key: 0xFF,
            } | YpfDialect::Crc32U32 {
                index_start: INDEX_START,
                name_key: 0xFF,
            } | YpfDialect::Other {
                index_start: INDEX_START,
                name_key: 0xFF,
            }
        )
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YpfHeader {
    pub version: u32,
    pub entry_count: u32,

    pub data_start: u32,

    pub reserved: [u8; 16],
    pub file_len: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YpfEntryInfo {
    pub name: Vec<u8>,

    pub normalized: LookupKey,

    pub name_hash: u32,

    pub name_hash_ok: bool,

    pub name_hash_alg: HashAlg,

    pub file_type: u8,

    pub compressed: bool,
    pub uncompressed_size: u32,

    pub compressed_size: u32,

    pub data_offset: u64,

    pub unknown0: u32,

    pub payload_hash: u32,

    pub data_hash_alg: HashAlg,

    pub raw_tail: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YpfParseStats {
    pub declared_entries: u32,
    pub parsed_entries: usize,

    pub index_start: usize,
    pub index_bytes: usize,
    pub consumed_bytes: usize,
    pub closed: bool,

    pub name_hash_matches: usize,

    pub name_key: u8,

    pub profile: YpfProfile,

    pub meta_len: usize,

    pub type_counts: Vec<(u8, usize)>,

    pub compressed_entries: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ChecksumPolicy {
    #[default]
    Strict,

    Loose,
}

pub struct YpfSource {
    path: PathBuf,
    codec: Codec,

    base_offset: u64,
    header: YpfHeader,
    dialect: YpfDialect,
    profile: YpfProfile,
    stats: YpfParseStats,
    entries: Vec<YpfEntryInfo>,

    lookup: HashMap<LookupKey, usize>,

    lookup_ci: HashMap<Vec<u8>, Option<usize>>,
    tree: DirTree,
    file: Mutex<File>,
    // Independent cursors only for archives with concurrent readers. Cloning
    // a File would share the original file offset on several platforms.
    additional_files: [Mutex<Option<File>>; 3],
    modified: Option<std::time::SystemTime>,
    warnings: Vec<Diag>,

    checksum_policy: ChecksumPolicy,

    loose_warned: AtomicBool,
}

impl YpfSource {
    pub fn open(path: impl AsRef<Path>, codec: Codec) -> Result<Self, Diag> {
        Self::open_with_policy(path, codec, ChecksumPolicy::Strict)
    }

    pub fn open_with_policy(
        path: impl AsRef<Path>,
        codec: Codec,
        checksum_policy: ChecksumPolicy,
    ) -> Result<Self, Diag> {
        let path = path.as_ref().to_path_buf();
        let mut file = File::open(&path).map_err(|e| io_error(&path, e))?;
        let meta = file.metadata().map_err(|e| io_error(&path, e))?;
        let total_len = meta.len();
        let modified = meta.modified().ok();

        let mut magic = [0u8; 4];
        file.read_exact(&mut magic).map_err(|e| {
            Diag::fatal(code::vfs::YPF_BAD_HEADER, Boundary::Data)
                .at_data(path_bytes(&path), 0)
                .with_detail(format!("cannot read 4-byte magic: {e}"))
        })?;
        let base_offset = if magic == YPF_MAGIC {
            0
        } else if magic[..2] == *b"MZ" {
            find_embedded_ypf(&mut file, total_len, &path)?.ok_or_else(|| {
                Diag::fatal(code::vfs::YPF_BAD_MAGIC, Boundary::Data)
                    .at_data(path_bytes(&path), 0)
                    .with_detail("MZ executable has no YSER/header_size/YPF\\0 embedded pack")
            })?
        } else {
            return Err(Diag::fatal(code::vfs::YPF_BAD_MAGIC, Boundary::Data)
                .at_data(path_bytes(&path), 0)
                .with_detail(format!("expected YPF\\0 or MZ/YSER-embedded pack, found {magic:02x?}")));
        };
        let file_len = total_len - base_offset;

        let mut head = [0u8; HEADER_LEN];
        file.seek(SeekFrom::Start(base_offset))
            .map_err(|e| io_error(&path, e))?;
        file.read_exact(&mut head).map_err(|e| {
            Diag::fatal(code::vfs::YPF_BAD_HEADER, Boundary::Data)
                .at_data(path_bytes(&path), base_offset)
                .with_detail(format!("cannot read {HEADER_LEN}-byte header: {e}"))
        })?;
        if head[..4] != YPF_MAGIC {
            return Err(Diag::fatal(code::vfs::YPF_BAD_MAGIC, Boundary::Data)
                .at_data(path_bytes(&path), base_offset)
                .with_detail(format!("expected YPF\\0, found {:02x?}", &head[..4])));
        }

        let version = u32::from_le_bytes(head[4..8].try_into().unwrap());
        let entry_count = u32::from_le_bytes(head[8..12].try_into().unwrap());

        let dir_or_index = u32::from_le_bytes(head[12..16].try_into().unwrap());
        let reserved: [u8; 16] = head[0x10..0x20].try_into().unwrap();

        let _ = VERIFIED_MAX_VERSION;
        if entry_count == 0 {
            let profile = candidate_profiles()[0];
            return Ok(Self {
                path,
                codec,
                base_offset,
                header: YpfHeader {
                    version,
                    entry_count,
                    data_start: dir_or_index,
                    reserved,
                    file_len,
                },
                dialect: YpfDialect::Empty,
                profile,
                stats: YpfParseStats {
                    declared_entries: 0,
                    parsed_entries: 0,
                    index_start: HEADER_LEN,
                    index_bytes: 0,
                    consumed_bytes: 0,
                    closed: true,
                    name_hash_matches: 0,
                    name_key: 0xFF,
                    profile,
                    meta_len: profile.meta_len(),
                    type_counts: Vec::new(),
                    compressed_entries: 0,
                },
                entries: Vec::new(),
                lookup: HashMap::new(),
                lookup_ci: HashMap::new(),
                tree: DirTree::new(),
                file: Mutex::new(file),
                additional_files: Default::default(),
                modified,
                warnings: Vec::new(),
                checksum_policy,
                loose_warned: AtomicBool::new(false),
            });
        }

        if entry_count as usize > MAX_ENTRY_COUNT {
            return Err(Diag::fatal(code::vfs::YPF_BAD_HEADER, Boundary::Data)
                .at_data(path_bytes(&path), 8)
                .with_detail(format!("entryCount {entry_count} exceeds engine cap {MAX_ENTRY_COUNT}")));
        }

        let profiles = candidate_profiles();
        let max_index_len = profiles
            .iter()
            .filter_map(|p| index_len_for(p.index_size, dir_or_index, file_len))
            .max()
            .unwrap_or(0);
        if max_index_len == 0 {
            return Err(Diag::fatal(code::vfs::YPF_BAD_HEADER, Boundary::Data)
                .at_data(path_bytes(&path), 12)
                .with_detail(format!(
                    "+0x0c={dir_or_index:#x} fits neither an absolute dataStart nor a \
                     relative index size within fileLen {file_len:#x}"
                )));
        }

        let mut block = vec![0u8; max_index_len];
        file.seek(SeekFrom::Start(base_offset + HEADER_LEN as u64))
            .map_err(|e| io_error(&path, e))?;
        file.read_exact(&mut block).map_err(|e| {
            Diag::fatal(code::vfs::YPF_BAD_HEADER, Boundary::Data)
                .at_data(path_bytes(&path), HEADER_LEN as u64)
                .with_detail(format!("cannot read index block: {e}"))
        })?;

        let (dialect, profile, data_start, mut entries, stats, warnings) =
            select_layout(&block, &profiles, entry_count, dir_or_index, file_len, codec, &path)?;

        let mut lookup = HashMap::new();
        let mut tree = DirTree::new();
        for (idx, info) in entries.iter_mut().enumerate() {
            if info.normalized.is_root() && !info.name.is_empty() {
                info.normalized = LookupKey::new(&info.name, codec)?;
            }

            if lookup.insert(info.normalized.clone(), idx).is_some() {
                return Err(Diag::fatal(code::vfs::YPF_DUPLICATE_NAME, Boundary::Data)
                    .at_data(info.normalized.as_bytes().to_vec(), 0)
                    .with_detail(format!(
                        "duplicate normalized entry name (entry {idx});                          engine duplicate-name semantics are not verified"
                    )));
            }
            tree.insert_file(&info.normalized, info.uncompressed_size as u64)?;
        }

        let mut lookup_ci: HashMap<Vec<u8>, Option<usize>> = HashMap::new();
        for (idx, info) in entries.iter().enumerate() {
            let key = info.normalized.as_bytes().to_ascii_lowercase();
            match lookup_ci.get_mut(&key) {
                Some(slot) => *slot = None,
                None => {
                    lookup_ci.insert(key, Some(idx));
                }
            }
        }

        Ok(Self {
            path,
            codec,
            base_offset,
            header: YpfHeader {
                version,
                entry_count,
                data_start,
                reserved,
                file_len,
            },
            dialect,
            profile,
            stats,
            entries,
            lookup,
            lookup_ci,
            tree,
            file: Mutex::new(file),
            additional_files: Default::default(),
            modified,
            warnings,
            checksum_policy,
            loose_warned: AtomicBool::new(false),
        })
    }

    pub fn header(&self) -> &YpfHeader {
        &self.header
    }

    fn entry_index(&self, path: &LookupKey) -> Option<usize> {
        self.lookup.get(path).copied().or_else(|| {
            self.lookup_ci
                .get(&path.as_bytes().to_ascii_lowercase())
                .copied()
                .flatten()
        })
    }

    pub fn base_offset(&self) -> u64 {
        self.base_offset
    }

    pub fn dialect(&self) -> YpfDialect {
        self.dialect
    }

    pub fn profile(&self) -> YpfProfile {
        self.profile
    }

    pub fn stats(&self) -> &YpfParseStats {
        &self.stats
    }

    pub fn entries(&self) -> &[YpfEntryInfo] {
        &self.entries
    }

    pub fn warnings(&self) -> &[Diag] {
        &self.warnings
    }

    pub fn codec(&self) -> Codec {
        self.codec
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// A project can reuse its parsed immutable index across mounts. Replacing
    /// a pack with a different length or timestamp requires a fresh parse.
    pub fn matches_file(&self, metadata: &std::fs::Metadata) -> bool {
        self.base_offset + self.header.file_len == metadata.len() && self.modified == metadata.modified().ok()
    }

    fn read_stored(&self, entry: &YpfEntryInfo, len: usize) -> Result<Vec<u8>, Diag> {
        let mut bytes = vec![0; len];
        let read = |file: &mut File, buf: &mut [u8]| {
            file.seek(SeekFrom::Start(self.base_offset + entry.data_offset))
                .map_err(|e| io_error(&self.path, e))?;
            file.read_exact(buf).map_err(|e| {
                Diag::fatal(code::vfs::YPF_BAD_ENTRY, Boundary::Data)
                    .at_data(entry.name.clone(), entry.data_offset)
                    .with_detail(format!(
                        "payload read failed ({len} bytes at {:#x}): {e}",
                        entry.data_offset
                    ))
            })
        };
        match self.file.try_lock() {
            Ok(mut file) => read(&mut file, &mut bytes)?,
            Err(TryLockError::WouldBlock) => {
                for slot in &self.additional_files {
                    let Ok(mut spare) = slot.try_lock() else { continue };
                    if spare.is_none() {
                        // File descriptor pressure must not turn a readable pack
                        // into an asset failure. Fall back to the original handle.
                        let Ok(f) = File::open(&self.path) else { break };
                        if !f.metadata().is_ok_and(|m| self.matches_file(&m)) {
                            break;
                        }
                        *spare = Some(f);
                    }
                    read(spare.as_mut().expect("cursor initialized"), &mut bytes)?;
                    return Ok(bytes);
                }
                let mut file = self.file.lock().map_err(|_| self.poisoned_reader(entry))?;
                read(&mut file, &mut bytes)?;
            }
            Err(TryLockError::Poisoned(_)) => return Err(self.poisoned_reader(entry)),
        }
        Ok(bytes)
    }

    fn poisoned_reader(&self, entry: &YpfEntryInfo) -> Diag {
        Diag::fatal(code::vfs::IO, Boundary::Data)
            .at_data(entry.name.clone(), entry.data_offset)
            .with_detail("ypf file mutex poisoned")
    }

    fn verify_payload_hash(&self, entry: &YpfEntryInfo, stored: &[u8]) -> Result<(), Diag> {
        let actual = entry.data_hash_alg.hash(stored);
        if actual == entry.payload_hash {
            return Ok(());
        }

        let xxh = HashAlg::Xxh32.hash(stored);
        if entry.data_hash_alg != HashAlg::Xxh32 && xxh == entry.payload_hash {
            return Ok(());
        }

        if let Some(unscrambled) = wz_unscramble(stored) {
            if entry.data_hash_alg.hash(&unscrambled) == entry.payload_hash {
                return Ok(());
            }
            if entry.data_hash_alg != HashAlg::Xxh32 && HashAlg::Xxh32.hash(&unscrambled) == entry.payload_hash {
                return Ok(());
            }
        }
        let hashes = format!(
            "stored payload {} {actual:#010x} / xxh32 {xxh:#010x} != index {:#010x}",
            entry.data_hash_alg.as_str(),
            entry.payload_hash
        );
        if self.checksum_policy == ChecksumPolicy::Loose {
            let name = String::from_utf8_lossy(&entry.name);
            if !self.loose_warned.swap(true, Ordering::Relaxed) {
                log::warn!(
                    target: "yu-vfs",
                    "{}: {} (entry `{}` at {:#x}); compat-mode=loose: accepting patched payload \
                     (further mismatches log at debug)",
                    self.path.display(),
                    hashes,
                    name,
                    entry.data_offset
                );
            } else {
                log::debug!(
                    target: "yu-vfs",
                    "{}: {} (entry `{}` at {:#x}); compat-mode=loose: accepting",
                    self.path.display(),
                    hashes,
                    name,
                    entry.data_offset
                );
            }
            return Ok(());
        }
        Err(Diag::unimplemented(code::vfs::YPF_CHECKSUM, Boundary::Data)
            .at_data(entry.name.clone(), entry.data_offset)
            .with_detail(format!("{hashes}; engine multi-segment fallback is unimplemented")))
    }

    pub fn checksum_policy(&self) -> ChecksumPolicy {
        self.checksum_policy
    }
}

impl std::fmt::Debug for YpfSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YpfSource")
            .field("path", &self.path)
            .field("codec", &self.codec)
            .field("base_offset", &self.base_offset)
            .field("header", &self.header)
            .field("dialect", &self.dialect)
            .field("stats", &self.stats)
            .field("entries", &self.entries.len())
            .field("warnings", &self.warnings.len())
            .finish()
    }
}

impl DataSource for Arc<YpfSource> {
    fn open(&self, path: &LookupKey) -> Result<Vec<u8>, Diag> {
        self.as_ref().open(path)
    }
    fn open_prefix(&self, path: &LookupKey, max: usize) -> Result<Vec<u8>, Diag> {
        self.as_ref().open_prefix(path, max)
    }
    fn exists(&self, path: &LookupKey) -> bool {
        self.as_ref().exists(path)
    }
    fn is_packed(&self, path: &LookupKey) -> bool {
        self.as_ref().is_packed(path)
    }
    fn list(&self, path: &LookupKey) -> Result<Vec<Entry>, Diag> {
        self.as_ref().list(path)
    }
    fn source_name(&self) -> &str {
        self.as_ref().source_name()
    }
}

impl DataSource for YpfSource {
    fn open_prefix(&self, path: &LookupKey, max: usize) -> Result<Vec<u8>, Diag> {
        let Some(idx) = self.entry_index(path) else {
            return Err(missing(path, self.source_name()));
        };
        let entry = &self.entries[idx];
        // The archive checksum covers the entire stored entry. A strict mount
        // must not let a corrupt upper layer through just because this is a probe.
        if self.checksum_policy == ChecksumPolicy::Strict || entry.compressed || max >= entry.compressed_size as usize {
            let mut bytes = self.open(path)?;
            bytes.truncate(max);
            return Ok(bytes);
        }
        if entry.compressed_size != entry.uncompressed_size {
            return Err(Diag::fatal(code::vfs::YPF_BAD_ENTRY, Boundary::Data)
                .at_data(path.as_bytes().to_vec(), entry.data_offset)
                .with_detail(format!(
                    "stored entry has compressedSize {} != uncompressedSize {}",
                    entry.compressed_size, entry.uncompressed_size
                )));
        }
        self.read_stored(entry, max)
    }

    fn open(&self, path: &LookupKey) -> Result<Vec<u8>, Diag> {
        let Some(idx) = self.entry_index(path) else {
            return Err(missing(path, self.source_name()));
        };
        let entry = &self.entries[idx];
        let raw = self.read_stored(entry, entry.compressed_size as usize)?;
        self.verify_payload_hash(entry, &raw)?;

        if entry.compressed {
            decompress_payload(&raw, entry.uncompressed_size, path.as_bytes(), entry.data_offset)
        } else {
            if entry.compressed_size != entry.uncompressed_size {
                return Err(Diag::fatal(code::vfs::YPF_BAD_ENTRY, Boundary::Data)
                    .at_data(path.as_bytes().to_vec(), entry.data_offset)
                    .with_detail(format!(
                        "stored entry has compressedSize {} != uncompressedSize {}",
                        entry.compressed_size, entry.uncompressed_size
                    )));
            }
            Ok(raw)
        }
    }

    fn exists(&self, path: &LookupKey) -> bool {
        self.entry_index(path).is_some()
    }

    fn is_packed(&self, path: &LookupKey) -> bool {
        self.exists(path) && self.path.metadata().is_ok_and(|m| self.matches_file(&m))
    }

    fn list(&self, path: &LookupKey) -> Result<Vec<Entry>, Diag> {
        self.tree.list(path, self.source_name())
    }

    fn source_name(&self) -> &str {
        "ypf"
    }
}

#[derive(Clone, Debug)]
struct RawEntry {
    name_enc: Vec<u8>,

    name: Vec<u8>,
    name_hash: u32,
    name_hash_ok: bool,
    file_type: u8,
    compressed: bool,
    uncompressed_size: u32,
    compressed_size: u32,

    data_offset: u64,
    unknown0: u32,
    payload_hash: u32,
}

#[derive(Debug)]
struct Candidate {
    profile: YpfProfile,

    index_len: usize,
    entries: Vec<RawEntry>,
    consumed: usize,
    closed: bool,
    name_hash_matches: usize,
    name_key: u8,
    type_counts: Vec<(u8, usize)>,
    compressed_entries: usize,

    bad_compression: Option<(usize, u8)>,

    reject: Option<(usize, String)>,
}

impl Candidate {
    fn usable(&self) -> bool {
        self.closed && self.reject.is_none() && self.bad_compression.is_none()
    }

    fn full(&self) -> bool {
        self.usable() && self.name_hash_matches == self.entries.len()
    }

    fn reject_detail(&self) -> String {
        match &self.reject {
            Some((at, reason)) => format!("{reason} (at {at:#x})"),
            None => format!(
                "index closed but candidate is not usable (name hashes {}/{})",
                self.name_hash_matches,
                self.entries.len()
            ),
        }
    }
}

fn summarize_failures(failures: &[String]) -> String {
    if failures.is_empty() {
        return "no candidate index length fit".to_string();
    }
    let mut out = failures.iter().take(4).cloned().collect::<Vec<_>>().join(" | ");
    if failures.len() > 4 {
        out.push_str(&format!(" | … {} more", failures.len() - 4));
    }
    out
}

type LayoutOutcome = (YpfDialect, YpfProfile, u32, Vec<YpfEntryInfo>, YpfParseStats, Vec<Diag>);

fn select_layout(
    block: &[u8],
    profiles: &[YpfProfile],
    entry_count: u32,
    dir_or_index: u32,
    file_len: u64,
    codec: Codec,
    path: &Path,
) -> Result<LayoutOutcome, Diag> {
    let mut best: Option<Candidate> = None;
    let mut failures: Vec<String> = Vec::new();

    for &profile in profiles {
        let Some(index_len) = index_len_for(profile.index_size, dir_or_index, file_len) else {
            failures.push(format!("{}: index size does not fit", profile.describe()));
            continue;
        };
        if index_len > block.len() {
            failures.push(format!(
                "{}: index block {index_len} > read {}",
                profile.describe(),
                block.len()
            ));
            continue;
        }
        let min_step = profile.meta_len() + 5;
        if index_len / min_step < entry_count as usize {
            failures.push(format!(
                "{}: {entry_count} entries cannot fit in {index_len} bytes",
                profile.describe()
            ));
            continue;
        }
        let data_start = (HEADER_LEN + index_len) as u32;
        let candidate = parse_index(&block[..index_len], entry_count, data_start, file_len, profile);
        if candidate.full() {
            best = Some(candidate);
            break;
        }
        failures.push(format!("{}: {}", profile.describe(), candidate.reject_detail()));
        let better = match &best {
            None => true,
            Some(current) => {
                candidate.name_hash_matches > current.name_hash_matches
                    || (candidate.name_hash_matches == current.name_hash_matches
                        && candidate.usable()
                        && !current.usable())
            }
        };
        if better {
            best = Some(candidate);
        }
    }

    let Some(candidate) = best else {
        return Err(Diag::unimplemented(code::vfs::YPF_UNKNOWN_DIALECT, Boundary::Data)
            .at_data(path_bytes(path), INDEX_START as u64)
            .with_detail(format!(
                "no YPF profile validated; tried: {}",
                summarize_failures(&failures)
            )));
    };

    if !candidate.full() {
        let at = candidate
            .reject
            .as_ref()
            .map(|(at, _)| *at)
            .unwrap_or(candidate.consumed);

        if candidate.name_hash_matches > 0 {
            if let Some((i, value)) = candidate.bad_compression {
                return Err(Diag::unimplemented(
                    code::vfs::YPF_UNSUPPORTED,
                    Boundary::Data,
                )
                .at_data(path_bytes(path), (INDEX_START + at) as u64)
                .with_detail(format!(
                    "entry {i} isCompressed byte {value:#04x} is not 0 (stored) or 1 (zlib); semantics unknown, refusing to guess"
                )));
            }
            let reason = candidate.reject_detail();
            return Err(Diag::fatal(code::vfs::YPF_BAD_ENTRY, Boundary::Data)
                .at_data(path_bytes(path), (INDEX_START + at) as u64)
                .with_detail(format!("{}: {reason}", candidate.profile.describe())));
        }
        let reason = candidate.reject_detail();
        return Err(Diag::unimplemented(code::vfs::YPF_UNKNOWN_DIALECT, Boundary::Data)
            .at_data(path_bytes(path), (INDEX_START + at) as u64)
            .with_detail(format!(
                "no YPF profile validated (best candidate matched {}/{} name hashes): {reason}; tried: {}",
                candidate.name_hash_matches,
                candidate.entries.len(),
                summarize_failures(&failures)
            )));
    }

    let profile = candidate.profile;
    let entry_len = candidate.entries.len();
    let name_key = candidate.name_key;
    let mismatches = candidate.entries.iter().filter(|e| !e.name_hash_ok).count();

    let mut entries = Vec::with_capacity(entry_len);
    for raw in candidate.entries {
        let normalized = LookupKey::new(&raw.name, codec)?;
        entries.push(YpfEntryInfo {
            name: raw.name,
            normalized,
            name_hash: raw.name_hash,
            name_hash_ok: raw.name_hash_ok,
            name_hash_alg: profile.name_hash,
            file_type: raw.file_type,
            compressed: raw.compressed,
            uncompressed_size: raw.uncompressed_size,
            compressed_size: raw.compressed_size,
            data_offset: raw.data_offset,
            unknown0: raw.unknown0,
            payload_hash: raw.payload_hash,
            data_hash_alg: profile.data_hash,
            raw_tail: Vec::new(),
        });
    }

    let mut warnings = Vec::new();
    if mismatches > 0 {
        warnings.push(
            Diag::recoverable(code::vfs::YPF_HASH_MISMATCH, Boundary::Data)
                .at_data(path_bytes(path), INDEX_START as u64)
                .with_detail(format!(
                    "{mismatches}/{entry_len} entries have name {} mismatch under key {name_key:#04x}; official hash lookup would miss them",
                    profile.name_hash.as_str()
                )),
        );
    }
    if name_key != 0xFF {
        warnings.push(
            Diag::unimplemented(code::vfs::YPF_UNSUPPORTED, Boundary::Data)
                .at_data(path_bytes(path), INDEX_START as u64)
                .with_detail(format!(
                    "name key {name_key:#04x} differs from the engine's 0xFF; layout is not verified"
                )),
        );
    }

    let meta_len = profile.meta_len();
    let stats = YpfParseStats {
        declared_entries: entry_count,
        parsed_entries: entry_len,
        index_start: INDEX_START,
        index_bytes: candidate.index_len,
        consumed_bytes: candidate.consumed,
        closed: candidate.closed,
        name_hash_matches: candidate.name_hash_matches,
        name_key,
        profile,
        meta_len,
        type_counts: candidate.type_counts,
        compressed_entries: candidate.compressed_entries,
    };
    let data_start = (HEADER_LEN + candidate.index_len) as u32;
    Ok((
        dialect_for(profile, name_key),
        profile,
        data_start,
        entries,
        stats,
        warnings,
    ))
}

fn dialect_for(profile: YpfProfile, name_key: u8) -> YpfDialect {
    match (profile.entry_width, profile.name_hash) {
        (EntryWidth::Meta22, HashAlg::Murmur2) => YpfDialect::HashedLen {
            index_start: INDEX_START,
            name_key,
        },
        (EntryWidth::Meta18, HashAlg::Crc32) => YpfDialect::Crc32U32 {
            index_start: INDEX_START,
            name_key,
        },
        _ => YpfDialect::Other {
            index_start: INDEX_START,
            name_key,
        },
    }
}

fn detect_name_key(entries: &[RawEntry], alg: HashAlg, hint: u8, exhaustive: bool) -> u8 {
    let mut candidates: Vec<u8> = Vec::with_capacity(260);
    for key in [hint, 0xFF, 0xC9, 0xBF] {
        if !candidates.contains(&key) {
            candidates.push(key);
        }
    }
    if let Some(first) = entries.first() {
        let enc = &first.name_enc;
        if enc.len() >= 4 {
            candidates.push(enc[enc.len() - 4] ^ b'.');
        }
    }
    if exhaustive {
        candidates.extend((0u16..=255u16).map(|k| k as u8));
    }

    let mut best_key = hint;
    let mut best_score = None;
    let mut seen = [false; 256];
    for key in candidates {
        if seen[key as usize] {
            continue;
        }
        seen[key as usize] = true;
        let score = entries
            .iter()
            .filter(|e| alg.hash_xor(&e.name_enc, key) == e.name_hash)
            .count();
        let better = match best_score {
            None => true,
            Some(current) => {
                score > current || (score == current && best_key != hint && (key == hint || key < best_key))
            }
        };
        if better {
            best_score = Some(score);
            best_key = key;
        }
        if score == entries.len() {
            return key;
        }
    }
    best_key
}

fn parse_index(block: &[u8], entry_count: u32, data_start: u32, file_len: u64, profile: YpfProfile) -> Candidate {
    let table = profile.len_map.table();
    let meta = profile.meta_len();
    let step_extra = meta + 5;
    let skip = INDEX_START - HEADER_LEN;
    let mut pos = skip;

    let capacity = (entry_count as usize).min(block.len() / step_extra + 1);
    let mut entries = Vec::with_capacity(capacity);
    let mut compressed_entries = 0;
    let mut type_counts: BTreeMap<u8, usize> = BTreeMap::new();
    let mut bad_compression = None;
    let mut reject: Option<(usize, String)> = None;
    let mut zero_padded = false;

    for i in 0..entry_count as usize {
        let Some(head) = pos.checked_add(5) else {
            reject = Some((pos, format!("entry {i} offset overflow")));
            break;
        };
        if head > block.len() {
            reject = Some((pos, format!("truncated at entry {i} (offset {pos:#x})")));
            break;
        }
        let name_hash = u32::from_le_bytes(block[pos..pos + 4].try_into().unwrap());
        let len_enc = block[pos + 4];
        let name_len = table[((0xFFu16 - len_enc as u16) & 0xFF) as usize] as usize;
        let name_start = head;
        let Some(name_end) = name_start.checked_add(name_len) else {
            reject = Some((name_start, format!("entry {i} name length overflow")));
            break;
        };
        let Some(meta_end) = name_end.checked_add(meta) else {
            reject = Some((name_end, format!("entry {i} meta length overflow")));
            break;
        };
        if meta_end > block.len() {
            reject = Some((
                name_end,
                format!(
                    "entry {i} truncated: nameLen {name_len}, need {meta_end:#x}, block {}",
                    block.len()
                ),
            ));
            break;
        }
        let name_enc = block[name_start..name_end].to_vec();
        let file_type = block[name_end];
        let compression = block[name_end + 1];
        let uncompressed_size = u32::from_le_bytes(block[name_end + 2..name_end + 6].try_into().unwrap());
        let compressed_size = u32::from_le_bytes(block[name_end + 6..name_end + 10].try_into().unwrap());
        let (data_offset, unknown0, payload_hash) = if profile.offset_u64() {
            let low = u32::from_le_bytes(block[name_end + 10..name_end + 14].try_into().unwrap());
            let high = u32::from_le_bytes(block[name_end + 14..name_end + 18].try_into().unwrap());
            let checksum = u32::from_le_bytes(block[name_end + 18..name_end + 22].try_into().unwrap());
            ((u64::from(high) << 32) | u64::from(low), high, checksum)
        } else {
            let off = u32::from_le_bytes(block[name_end + 10..name_end + 14].try_into().unwrap());
            let checksum = u32::from_le_bytes(block[name_end + 14..name_end + 18].try_into().unwrap());
            (u64::from(off), 0, checksum)
        };
        pos = meta_end;

        if name_enc.is_empty() {
            reject = Some((name_start, format!("entry {i} has an empty name")));
            break;
        }
        *type_counts.entry(file_type).or_insert(0) += 1;

        if compression == 1 {
            compressed_entries += 1;
        }
        entries.push(RawEntry {
            name_enc,
            name: Vec::new(),
            name_hash,
            name_hash_ok: false,
            file_type,
            compressed: compression == 1,
            uncompressed_size,
            compressed_size,
            data_offset,
            unknown0,
            payload_hash,
        });

        if compression > 1 {
            if bad_compression.is_none() {
                bad_compression = Some((i, compression));
            }
            continue;
        }
        if compression == 0 && compressed_size != uncompressed_size {
            reject = Some((
                name_end,
                format!(
                    "entry {i}: stored sizes differ ({} != {})",
                    compressed_size, uncompressed_size
                ),
            ));
            break;
        }
        if compressed_size > 0 {
            let end = data_offset.checked_add(u64::from(compressed_size));
            if data_offset < u64::from(data_start) || end.is_none_or(|e| e > file_len) {
                reject = Some((
                    name_end,
                    format!(
                        "entry {i}: payload {data_offset:#x}+{} outside data area",
                        compressed_size
                    ),
                ));
                break;
            }
        }
        if compressed_size == 0 && data_offset != 0 && data_offset < u64::from(data_start) {
            reject = Some((name_end, format!("entry {i}: empty payload offset {data_offset:#x}")));
            break;
        }
    }

    if reject.is_none() && pos != block.len() {
        let tail = &block[pos..];
        let zero_padding = entries.len() == entry_count as usize
            && !tail.is_empty()
            && tail.len() <= 7
            && tail.iter().all(|&b| b == 0);
        if zero_padding {
            zero_padded = true;
        } else {
            reject = Some((
                pos,
                format!(
                    "index walk ended at {pos:#x}, expected {:#x} (delta {})",
                    block.len(),
                    block.len() as i64 - pos as i64
                ),
            ));
        }
    }

    let exhaustive = reject.is_none() && entries.len() == entry_count as usize;
    let mut name_hash_matches = 0usize;
    let mut name_key = profile.name_key;
    if !entries.is_empty() {
        name_key = detect_name_key(&entries, profile.name_hash, profile.name_key, exhaustive);
        for entry in &mut entries {
            entry.name_hash_ok = profile.name_hash.hash_xor(&entry.name_enc, name_key) == entry.name_hash;
            if entry.name_hash_ok {
                name_hash_matches += 1;
            }
            let mut name = std::mem::take(&mut entry.name_enc);
            for b in &mut name {
                *b ^= name_key;
            }
            entry.name = name;
        }
    }

    Candidate {
        profile,
        index_len: block.len(),
        entries,
        consumed: pos.saturating_sub(skip),
        closed: (pos == block.len() || zero_padded) && reject.is_none(),
        name_hash_matches,
        name_key,
        type_counts: type_counts.into_iter().collect(),
        compressed_entries,
        bad_compression,
        reject,
    }
}

fn decompress_payload(raw: &[u8], expected: u32, origin: &[u8], offset: u64) -> Result<Vec<u8>, Diag> {
    let zlib_error = match zlib_payload(raw, expected) {
        Ok(out) => return Ok(out),
        Err(error) => error,
    };

    let raw_zlib_error = if looks_like_zlib_header(raw) {
        match zlib_header_raw_payload(raw, expected) {
            Ok(out) => return Ok(out),
            Err(error) => Some(error),
        }
    } else {
        None
    };
    let snappy_error = match snappy_payload(raw, expected) {
        Ok(out) => return Ok(out),
        Err(error) => error,
    };
    let wz_note = match wz_unscramble(raw) {
        Some(unscrambled) => {
            if let Ok(out) = zlib_payload(&unscrambled, expected) {
                return Ok(out);
            }
            if let Ok(out) = zlib_header_raw_payload(&unscrambled, expected) {
                return Ok(out);
            }
            if let Ok(out) = snappy_payload(&unscrambled, expected) {
                return Ok(out);
            }
            "; zlib/snappy still does not close after the wz inverse transform"
        }
        None => "",
    };
    let raw_zlib_note = raw_zlib_error
        .map(|error| format!("; zlib(no-adler): {error}"))
        .unwrap_or_default();
    Err(Diag::fatal(code::vfs::YPF_DECOMPRESS, Boundary::Data)
        .at_data(origin.to_vec(), offset)
        .with_detail(format!(
            "zlib: {zlib_error}{raw_zlib_note}; snappy: {snappy_error}{wz_note}"
        )))
}

fn looks_like_zlib_header(raw: &[u8]) -> bool {
    raw.len() >= 2
        && raw[0] & 0x0f == 8
        && raw[0] >> 4 <= 7
        && raw[1] & 0x20 == 0
        && u16::from_be_bytes([raw[0], raw[1]]) % 31 == 0
}

#[cfg(target_os = "horizon")]
unsafe extern "C" {
    fn yu_zlib_inflate(
        src: *const u8,
        src_len: usize,
        dst: *mut u8,
        dst_len: usize,
        window_bits: core::ffi::c_int,
        out_consumed: *mut usize,
        out_produced: *mut usize,
    ) -> core::ffi::c_int;
}

#[cfg(target_os = "horizon")]
fn zlib_header_raw_payload(raw: &[u8], expected: u32) -> Result<Vec<u8>, String> {
    if !looks_like_zlib_header(raw) {
        return Err("not a zlib header".to_string());
    }
    let want = expected as usize;
    if want > 64 * 1024 * 1024 {
        return Err(format!("raw deflate expected size {expected} exceeds cap"));
    }
    let body = &raw[2..];
    let mut out = vec![0u8; want];
    let mut consumed = 0usize;
    let mut produced = 0usize;
    let rc = unsafe {
        yu_zlib_inflate(
            body.as_ptr(),
            body.len(),
            out.as_mut_ptr(),
            out.len(),
            -15,
            &mut consumed,
            &mut produced,
        )
    };
    if rc != 1 {
        return Err(format!("raw deflate failed: rc={rc}"));
    }
    if consumed != body.len() {
        return Err(format!(
            "{} trailing bytes after raw deflate; not the no-Adler form",
            body.len() - consumed
        ));
    }
    if produced != want {
        return Err(format!("decompressed {produced} bytes, index declares {expected}"));
    }
    Ok(out)
}

#[cfg(not(target_os = "horizon"))]
fn zlib_header_raw_payload(raw: &[u8], expected: u32) -> Result<Vec<u8>, String> {
    if !looks_like_zlib_header(raw) {
        return Err("not a zlib header".to_string());
    }
    let body = &raw[2..];
    let mut decoder = Decompress::new(false);
    let mut out = Vec::new();
    let mut buf = [0u8; 64 * 1024];
    let mut consumed = 0usize;
    loop {
        let before_in = decoder.total_in();
        let before_out = decoder.total_out();
        let status = decoder
            .decompress(&body[consumed..], &mut buf, FlushDecompress::Finish)
            .map_err(|error| format!("raw deflate failed: {error}"))?;
        let produced = (decoder.total_out() - before_out) as usize;
        consumed += (decoder.total_in() - before_in) as usize;
        out.extend_from_slice(&buf[..produced]);
        if out.len() > expected as usize {
            return Err(format!(
                "raw deflate too long: decompressed {} bytes, index declares {}",
                out.len(),
                expected
            ));
        }
        if status == Status::StreamEnd {
            break;
        }
        if produced == 0 && consumed >= body.len() {
            return Err("raw deflate unterminated: input exhausted".to_string());
        }
    }
    if consumed != body.len() {
        return Err(format!(
            "{} trailing bytes after raw deflate; not the no-Adler form",
            body.len() - consumed
        ));
    }
    if out.len() != expected as usize {
        return Err(format!("decompressed {} bytes, index declares {}", out.len(), expected));
    }
    Ok(out)
}

#[cfg(target_os = "horizon")]
fn zlib_payload(raw: &[u8], expected: u32) -> Result<Vec<u8>, String> {
    let want = expected as usize;
    if want > 64 * 1024 * 1024 {
        return Err(format!("zlib expected size {expected} exceeds cap"));
    }
    let mut out = vec![0u8; want];
    let mut consumed = 0usize;
    let mut produced = 0usize;
    let rc = unsafe {
        yu_zlib_inflate(
            raw.as_ptr(),
            raw.len(),
            out.as_mut_ptr(),
            out.len(),
            15,
            &mut consumed,
            &mut produced,
        )
    };
    if rc != 1 {
        return Err(format!("zlib inflate failed: rc={rc}"));
    }
    if produced != want {
        return Err(format!("decompressed {produced} bytes, index declares {expected}"));
    }
    Ok(out)
}

#[cfg(not(target_os = "horizon"))]
fn zlib_payload(raw: &[u8], expected: u32) -> Result<Vec<u8>, String> {
    let cap = (expected as usize).min(64 * 1024 * 1024);
    let mut out = Vec::with_capacity(cap);
    let mut decoder = ZlibDecoder::new(raw).take(u64::from(expected) + 1);
    match decoder.read_to_end(&mut out) {
        Ok(_) if out.len() as u64 == u64::from(expected) => Ok(out),
        Ok(_) => Err(format!("decompressed {} bytes, index declares {}", out.len(), expected)),
        Err(e) => Err(format!("zlib inflate failed: {e}")),
    }
}

fn snappy_payload(raw: &[u8], expected: u32) -> Result<Vec<u8>, String> {
    match yu_format::snappy::decompress(raw, expected) {
        Ok(out) if out.len() as u64 == u64::from(expected) => Ok(out),
        Ok(out) => Err(format!("decompressed {} bytes, index declares {}", out.len(), expected)),
        Err(error) => Err(error),
    }
}

fn wz_unscramble(raw: &[u8]) -> Option<Vec<u8>> {
    if raw.len() < 8 {
        return None;
    }
    let d0 = u32::from_le_bytes(raw[0..4].try_into().ok()?);
    if d0 & 0xFF != 0x5A {
        return None;
    }
    let mut out = raw.to_vec();
    out[0..4].copy_from_slice(&(d0 ^ 0x0040_FB22).to_le_bytes());
    let d1 = u32::from_le_bytes(raw[4..8].try_into().ok()?) ^ raw.len() as u32;
    out[4..8].copy_from_slice(&d1.to_le_bytes());
    Some(out)
}

fn find_embedded_ypf(file: &mut File, file_len: u64, path: &Path) -> Result<Option<u64>, Diag> {
    const CHUNK: usize = 1 << 20;
    let mut buf = vec![0u8; CHUNK + 8];
    let mut pos = 0u64;
    while pos < file_len {
        let want = ((file_len - pos) as usize).min(CHUNK + 8);
        file.seek(SeekFrom::Start(pos)).map_err(|e| io_error(path, e))?;
        file.read_exact(&mut buf[..want]).map_err(|e| io_error(path, e))?;

        let mut start = 0usize;
        while start + 4 <= want {
            let Some(rel) = buf[start..want].windows(4).position(|w| w == b"YSER") else {
                break;
            };
            let at = start + rel;
            if at + 8 <= want {
                let hs = u32::from_le_bytes(buf[at + 4..at + 8].try_into().unwrap());
                if hs > 0 && hs < 0x0100_0000 {
                    let candidate = pos + at as u64 + u64::from(hs);
                    if candidate.checked_add(4).is_some_and(|end| end <= file_len) {
                        file.seek(SeekFrom::Start(candidate)).map_err(|e| io_error(path, e))?;
                        let mut magic = [0u8; 4];
                        file.read_exact(&mut magic).map_err(|e| io_error(path, e))?;
                        if magic == YPF_MAGIC {
                            return Ok(Some(candidate));
                        }
                    }
                }
            }
            start = at + 1;
        }
        if want < CHUNK + 8 {
            break;
        }
        pos += CHUNK as u64;
    }
    Ok(None)
}

fn io_error(path: &Path, error: std::io::Error) -> Diag {
    Diag::fatal(code::vfs::IO, Boundary::Data)
        .at_data(path_bytes(path), 0)
        .with_detail(error.to_string())
}

fn path_bytes(path: &Path) -> Vec<u8> {
    path.to_string_lossy().as_bytes().to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODERN: YpfProfile = YpfProfile {
        index_size: IndexSizeMode::AbsoluteDataStart,
        entry_width: EntryWidth::Meta22,
        name_hash: HashAlg::Murmur2,
        data_hash: HashAlg::Murmur2,
        name_key: 0xFF,
        len_map: LenMap::V000,
    };
    const LEGACY_CRC: YpfProfile = YpfProfile {
        index_size: IndexSizeMode::AbsoluteDataStart,
        entry_width: EntryWidth::Meta18,
        name_hash: HashAlg::Crc32,
        data_hash: HashAlg::Adler32,
        name_key: 0xFF,
        len_map: LenMap::V000,
    };

    #[test]
    fn name_len_table_is_an_involution() {
        for i in 0..256u16 {
            let b = i as u8;
            let mapped = NAME_LEN_TABLE_00[b as usize];
            assert_eq!(NAME_LEN_TABLE_00[mapped as usize], b);
        }
        assert_eq!(NAME_LEN_TABLE_00[0x12], 0x12);
        assert_eq!(NAME_LEN_TABLE_00[3], 0x48);
        assert_eq!(NAME_LEN_TABLE_00[0x48], 3);
    }

    #[test]
    fn known_len_encodes_roundtrip() {
        for len in 0u16..=255 {
            let len = len as u8;
            let len_enc = name_len_code(len, 495);
            assert_eq!(name_len_from_code(len_enc, 495), len);
        }
    }

    #[test]
    fn candidate_profiles_cover_known_families_without_version() {
        let profiles = candidate_profiles();
        assert!(profiles.contains(&MODERN));
        assert!(profiles.contains(&LEGACY_CRC));
        assert!(profiles.iter().any(|p| p.name_hash == HashAlg::Adler32));
        for map in [LenMap::V000, LenMap::V004, LenMap::V010, LenMap::V500] {
            assert!(profiles.iter().any(|p| p.len_map == map), "{map:?}");
        }
        assert!(profiles.iter().any(|p| p.index_size == IndexSizeMode::RelativeSize));
    }

    #[test]
    fn crc32_matches_v473_pack_values() {
        assert_eq!(crc32(br"bg\dot_sq_4.png"), 0x0077_293d);
        assert_eq!(crc32(br"bg\wipeopen\openwipe23.png"), 0x0226_476e);
        assert_eq!(crc32(br"bg\ef1\bg_kaisou_wh_waku.png"), 0x00ae_2b24);
    }

    #[test]
    fn adler32_matches_reference_values() {
        assert_eq!(adler32(b""), 1);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
    }

    #[test]
    fn murmur2_matches_official_pack_values() {
        assert_eq!(murmur2(br"ysbin\yst00034.ybn", 0), 0x0033_ae52);

        assert_eq!(murmur2(b"", 0), 0);
        assert_eq!(murmur2(b"hello", 0), 0xe561_29cb);
    }

    #[test]
    fn murmur2_xor_matches_bytewise_for_all_keys() {
        let xor = |data: &[u8], key: u8| -> Vec<u8> { data.iter().map(|b| b ^ key).collect() };

        let samples: [&[u8]; 6] = [b"", b"a", b"ab", b"abc", b"abcd", br"ysbin\yst00034.ybn"];
        let long: Vec<u8> = (0..257u32).map(|i| (i * 37 + 11) as u8).collect();
        for key in 0u16..=255 {
            let key = key as u8;
            for data in samples {
                assert_eq!(
                    murmur2_xor(data, key, 0),
                    murmur2(&xor(data, key), 0),
                    "key {key:#04x} len {}",
                    data.len()
                );
            }
            assert_eq!(
                murmur2_xor(&long, key, 0),
                murmur2(&xor(&long, key), 0),
                "long key {key:#04x}"
            );

            assert_eq!(
                murmur2_xor(&long, key, 0x1234_5678),
                murmur2(&xor(&long, key), 0x1234_5678),
                "seeded long key {key:#04x}"
            );
        }
    }

    #[test]
    fn verified_dialect_requires_engine_layout() {
        assert!(YpfDialect::HashedLen {
            index_start: 0x20,
            name_key: 0xFF
        }
        .is_verified());
        assert!(!YpfDialect::HashedLen {
            index_start: 0x24,
            name_key: 0xFF
        }
        .is_verified());
        assert!(!YpfDialect::HashedLen {
            index_start: 0x20,
            name_key: 0xC9
        }
        .is_verified());
    }

    #[test]
    fn data_offset_is_read_as_u64() {
        let name = b"a.bin";
        let mut block = Vec::new();
        block.extend_from_slice(&murmur2(name, 0).to_le_bytes());
        block.push(name_len_code(name.len() as u8, 495));
        block.extend(name.iter().map(|b| !*b));
        block.push(0);

        block.push(0);

        block.extend_from_slice(&3u32.to_le_bytes());

        block.extend_from_slice(&3u32.to_le_bytes());

        block.extend_from_slice(&0u32.to_le_bytes());

        block.extend_from_slice(&1u32.to_le_bytes());

        block.extend_from_slice(&murmur2(b"abc", 0).to_le_bytes());

        let candidate = parse_index(&block, 1, 0x20, u32::MAX as u64, MODERN);
        assert_eq!(candidate.entries[0].data_offset, 1u64 << 32);
        assert_eq!(candidate.entries[0].unknown0, 1);
        assert!(
            candidate.reject.is_some(),
            "a 1<<32 offset must be out of bounds in a small file"
        );
    }

    #[test]
    fn legacy_meta18_crc32_layout_parses() {
        let name = br"bg\dot_sq_4.png";
        let payload = b"abc";
        let mut block = Vec::new();
        block.extend_from_slice(&crc32(name).to_le_bytes());
        block.push(name_len_code(name.len() as u8, 473));
        block.extend(name.iter().map(|b| !*b));
        block.push(2);

        block.push(0);

        block.extend_from_slice(&(payload.len() as u32).to_le_bytes());

        block.extend_from_slice(&(payload.len() as u32).to_le_bytes());

        block.extend_from_slice(&0x20u32.to_le_bytes());

        block.extend_from_slice(&adler32(payload).to_le_bytes());

        let candidate = parse_index(&block, 1, 0x20, 0x100, LEGACY_CRC);
        assert_eq!(candidate.entries.len(), 1);
        assert_eq!(candidate.entries[0].name, name);
        assert_eq!(candidate.entries[0].data_offset, 0x20);
        assert_eq!(candidate.entries[0].unknown0, 0);
        assert_eq!(candidate.entries[0].payload_hash, adler32(payload));
        assert_eq!(candidate.name_key, 0xFF);
        assert!(candidate.name_hash_matches == 1);
        assert!(candidate.full(), "18-byte profile must close and hash-match");
    }

    #[test]
    fn open_legacy_profile_end_to_end() {
        use std::fs;

        let base = std::env::var_os("YURIS_TEST_TMP")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp"));
        let dir = base.join(format!("yu-vfs-legacy-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("legacy.ypf");

        let name = br"bg\dot_sq_4.png";
        let payload = b"\x89PNG\r\n\x1a\nlegacy";
        let mut index = Vec::new();
        index.extend_from_slice(&crc32(name).to_le_bytes());
        index.push(name_len_code(name.len() as u8, 473));
        index.extend(name.iter().map(|b| !*b));
        index.push(2);

        index.push(0);

        index.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        index.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        index.extend_from_slice(&0u32.to_le_bytes());

        index.extend_from_slice(&adler32(payload).to_le_bytes());
        let data_start = (HEADER_LEN + index.len()) as u32;
        let meta = 4 + 1 + name.len();
        index[meta + 10..meta + 14].copy_from_slice(&data_start.to_le_bytes());

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"YPF\0");
        bytes.extend_from_slice(&473u32.to_le_bytes());
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&data_start.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 16]);
        bytes.extend_from_slice(&index);
        bytes.extend_from_slice(payload);
        fs::write(&path, &bytes).unwrap();

        let source = YpfSource::open(&path, Codec::Cp932).unwrap();
        assert_eq!(source.header().version, 473);
        assert_eq!(source.profile().entry_width, EntryWidth::Meta18);
        assert_eq!(source.profile().name_hash, HashAlg::Crc32);
        assert_eq!(source.profile().data_hash, HashAlg::Adler32);
        assert_eq!(source.profile().index_size, IndexSizeMode::AbsoluteDataStart);
        assert_eq!(source.dialect().as_str(), "crc32-u32");
        assert_eq!(source.stats().name_hash_matches, 1);
        let key = LookupKey::new(name, Codec::Cp932).unwrap();
        assert_eq!(source.open(&key).unwrap(), payload);
        assert_eq!(source.header().data_start, data_start);
        assert!(source.additional_files.iter().all(|f| f.lock().unwrap().is_none()));
        let primary = source.file.lock().unwrap();
        assert_eq!(source.open(&key).unwrap(), payload);
        assert!(source.additional_files[0].lock().unwrap().is_some());
        drop(primary);
        assert_eq!(source.open_prefix(&key, 1).unwrap(), &payload[..1]);

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn open_zero_entry_pack_as_empty_mount() {
        use std::fs;

        let base = std::env::var_os("YURIS_TEST_TMP")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp"));
        let dir = base.join(format!("yu-vfs-empty-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("config.ypf");

        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"YPF\0");
        bytes.extend_from_slice(&486u32.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&(HEADER_LEN as u32).to_le_bytes());
        bytes.extend_from_slice(&[0u8; 16]);
        assert_eq!(bytes.len(), HEADER_LEN);
        fs::write(&path, &bytes).unwrap();

        let source = YpfSource::open(&path, Codec::Cp932).unwrap();
        assert_eq!(source.dialect(), YpfDialect::Empty);
        assert_eq!(source.dialect().as_str(), "empty");
        assert!(!source.dialect().is_verified());
        assert_eq!(source.header().version, 486);
        assert_eq!(source.header().entry_count, 0);
        assert_eq!(source.header().data_start, HEADER_LEN as u32);
        assert!(source.entries().is_empty());
        assert_eq!(source.stats().parsed_entries, 0);
        assert!(source.stats().closed);
        let key = LookupKey::new(br"ysbin\yst00001.ybn", Codec::Cp932).unwrap();
        assert!(source.open(&key).is_err(), "an empty pack must not match any entry");

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn v004_and_v010_length_tables_are_selectable() {
        let name3 = b"abc";
        let code_v004 = 0xFFu8.wrapping_sub(NAME_LEN_TABLE_04[3]);
        let mut block = Vec::new();
        block.extend_from_slice(&murmur2(name3, 0).to_le_bytes());
        block.push(code_v004);
        block.extend(name3.iter().map(|b| !*b));
        block.push(0);
        block.push(0);
        block.extend_from_slice(&3u32.to_le_bytes());
        block.extend_from_slice(&3u32.to_le_bytes());
        block.extend_from_slice(&0x20u32.to_le_bytes());

        block.extend_from_slice(&0u32.to_le_bytes());

        block.extend_from_slice(&murmur2(b"abc", 0).to_le_bytes());

        let mut v004 = MODERN;
        v004.len_map = LenMap::V004;
        let candidate = parse_index(&block, 1, 0x20, 0x100, v004);
        assert_eq!(candidate.entries[0].name, name3);
        assert_eq!(candidate.name_hash_matches, 1);
        let candidate = parse_index(&block, 1, 0x20, 0x100, MODERN);
        assert_ne!(
            candidate.entries.first().map(|e| e.name.as_slice()),
            Some(name3.as_slice()),
            "V000 must fail to decode"
        );

        let name12 = b"abcdefghijkl";
        let code_v010 = 0xFFu8.wrapping_sub(NAME_LEN_TABLE_10[12]);
        let mut block = Vec::new();
        block.extend_from_slice(&murmur2(name12, 0).to_le_bytes());
        block.push(code_v010);
        block.extend(name12.iter().map(|b| !*b));
        block.push(0);
        block.push(0);
        block.extend_from_slice(&12u32.to_le_bytes());
        block.extend_from_slice(&12u32.to_le_bytes());
        block.extend_from_slice(&0x20u32.to_le_bytes());

        block.extend_from_slice(&0u32.to_le_bytes());

        block.extend_from_slice(&murmur2(name12, 0).to_le_bytes());

        let mut v010 = MODERN;
        v010.len_map = LenMap::V010;
        let candidate = parse_index(&block, 1, 0x20, 0x100, v010);
        assert_eq!(candidate.entries[0].name, name12);
        assert_eq!(candidate.name_hash_matches, 1);
        let candidate = parse_index(&block, 1, 0x20, 0x100, MODERN);
        assert_ne!(
            candidate.entries.first().map(|e| e.name.as_slice()),
            Some(name12.as_slice()),
            "V000 must fail to decode"
        );
    }

    #[test]
    fn embedded_ypf_after_yser_is_opened() {
        use std::fs;

        let name = b"a.txt";
        let payload = b"embedded";
        let mut index = Vec::new();
        index.extend_from_slice(&crc32(name).to_le_bytes());
        index.push(name_len_code(name.len() as u8, 408));
        index.extend(name.iter().map(|b| !*b));
        index.push(0);

        index.push(0);

        index.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        index.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        index.extend_from_slice(&0u32.to_le_bytes());

        index.extend_from_slice(&adler32(payload).to_le_bytes());
        let data_start = (HEADER_LEN + index.len()) as u32;
        let meta = 4 + 1 + name.len();
        index[meta + 10..meta + 14].copy_from_slice(&data_start.to_le_bytes());

        let mut pack = Vec::new();
        pack.extend_from_slice(b"YPF\0");
        pack.extend_from_slice(&408u32.to_le_bytes());
        pack.extend_from_slice(&1u32.to_le_bytes());
        pack.extend_from_slice(&data_start.to_le_bytes());
        pack.extend_from_slice(&[0u8; 16]);
        pack.extend_from_slice(&index);
        pack.extend_from_slice(payload);

        let ypf_at = 0x110usize;
        let mut exe = vec![0u8; ypf_at];
        exe[..2].copy_from_slice(b"MZ");
        exe[0x100..0x104].copy_from_slice(b"YSER");
        exe[0x104..0x108].copy_from_slice(&0x10u32.to_le_bytes());
        exe.extend_from_slice(&pack);

        let base = std::env::var_os("YURIS_TEST_TMP")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp"));
        let dir = base.join(format!("yu-vfs-embedded-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inst.exe");
        fs::write(&path, &exe).unwrap();

        let source = YpfSource::open(&path, Codec::Cp932).unwrap();
        assert_eq!(source.base_offset(), ypf_at as u64);
        assert_eq!(source.header().version, 408);
        assert_eq!(source.profile().entry_width, EntryWidth::Meta18);
        assert_eq!(source.profile().name_hash, HashAlg::Crc32);
        let key = LookupKey::new(name, Codec::Cp932).unwrap();
        assert_eq!(source.open(&key).unwrap(), payload);

        fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn decompress_payload_accepts_wz_marked_zlib() {
        use std::io::Write as _;
        let raw = b"wz payload";
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(1));
        enc.write_all(raw).unwrap();
        let packed = enc.finish().unwrap();
        assert!(packed.len() >= 8);
        let mut wz = packed.clone();
        let d0 = u32::from_le_bytes(packed[0..4].try_into().unwrap()) ^ 0x0040_FB22;
        let d1 = u32::from_le_bytes(packed[4..8].try_into().unwrap()) ^ wz.len() as u32;
        wz[0..4].copy_from_slice(&d0.to_le_bytes());
        wz[4..8].copy_from_slice(&d1.to_le_bytes());
        assert_eq!(wz[0], 0x5A, "WZ marker");

        let out = decompress_payload(&wz, raw.len() as u32, b"t", 0).expect("wz+zlib");
        assert_eq!(out, raw);
    }

    #[test]
    fn decompress_payload_accepts_snappy_fallback() {
        let raw = b"snappy fallback payload";
        let packed = yu_format::snappy::compress(raw);
        let out = decompress_payload(&packed, raw.len() as u32, b"t", 0).expect("snappy");
        assert_eq!(out, raw);

        let err = decompress_payload(&packed, raw.len() as u32 + 1, b"t", 0).unwrap_err();
        assert_eq!(err.code, code::vfs::YPF_DECOMPRESS);
    }

    #[test]
    fn decompress_payload_accepts_zlib_header_without_adler() {
        use std::io::Write as _;
        let raw = b"no-adler zlib payload".repeat(64);
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
        enc.write_all(&raw).unwrap();
        let mut packed = enc.finish().unwrap();
        assert!(looks_like_zlib_header(&packed));
        packed.truncate(packed.len() - 4);

        let out = decompress_payload(&packed, raw.len() as u32, b"t", 0).expect("no-adler zlib");
        assert_eq!(out, raw);

        let err = decompress_payload(&packed, raw.len() as u32 + 1, b"t", 0).unwrap_err();
        assert_eq!(err.code, code::vfs::YPF_DECOMPRESS);
    }

    #[test]
    fn decompress_payload_rejects_standard_zlib_with_bad_adler() {
        use std::io::Write as _;
        let raw = b"adler mismatch payload";
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::new(6));
        enc.write_all(raw).unwrap();
        let mut packed = enc.finish().unwrap();
        let last = packed.len() - 1;
        packed[last] ^= 0xFF;
        assert!(decompress_payload(&packed, raw.len() as u32, b"t", 0).is_err());
    }

    #[test]
    fn xxh32_matches_reference_vectors() {
        assert_eq!(xxh32(b"", 0), 0x02CC_5D05);
        assert_eq!(xxh32(b"a", 0), 0x550D_7456);
        assert_eq!(xxh32(b"abc", 0), 0x32D1_53FF);
    }

    #[test]
    fn hostile_entry_count_does_not_allocate() {
        let block = vec![0u8; 16];
        let candidate = parse_index(&block, 99_999, 0x30, 0x30, MODERN);
        assert!(candidate.reject.is_some());
        assert!(candidate.entries.len() <= 1, "must not preallocate by entryCount");
    }
}
