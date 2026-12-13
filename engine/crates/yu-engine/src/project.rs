use std::collections::BTreeMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use yu_vfs::{ChecksumPolicy, Codec, DataSource, DirSource, Mount, YpfSource};

use crate::{Failure, EXIT_MISSING};

pub const CODEC: Codec = Codec::Cp932;

const YPF_MAGIC: [u8; 4] = *b"YPF\0";

const CONTENT_MARKERS: &[&str] = &[
    "ysbin",
    "cg",
    "cgsys",
    "se",
    "bgm",
    "voice",
    "voicefast",
    "config",
    "save",
    "pac",
];

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PackSet {
    pub base: Vec<PathBuf>,

    pub updates: Vec<PathBuf>,

    pub skipped: Vec<PathBuf>,
}

impl PackSet {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.base.is_empty() && self.updates.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DataEntry {
    Packed(PackSet),

    Loose(PathBuf),
}

impl DataEntry {
    #[must_use]
    pub fn kind(&self) -> &'static str {
        match self {
            DataEntry::Packed(_) => "packed",
            DataEntry::Loose(_) => "loose",
        }
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        match self {
            DataEntry::Packed(packs) => packs
                .base
                .first()
                .or_else(|| packs.updates.first())
                .map_or_else(|| Path::new(""), PathBuf::as_path),
            DataEntry::Loose(dir) => dir,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SourceOrder {
    #[default]
    LooseFirst,

    PackFirst,
}

impl SourceOrder {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            SourceOrder::LooseFirst => "loose-first",
            SourceOrder::PackFirst => "pack-first",
        }
    }
}

#[derive(Clone, Debug)]
pub struct Project {
    root: PathBuf,
    aux_root: PathBuf,

    data_root: PathBuf,

    packs: PackSet,
    pack_sources: Arc<Mutex<BTreeMap<PathBuf, Arc<YpfSource>>>>,

    loose: Option<PathBuf>,

    resources: Option<PathBuf>,

    patch_root: Option<PathBuf>,

    source_order: SourceOrder,

    checksum_policy: ChecksumPolicy,

    overlay: yu_vfs::SharedMem,
}

#[derive(Clone, Debug)]
pub struct DatasetInfo {
    pub kind: &'static str,
    pub path: PathBuf,
    pub bytes: u64,

    pub packs: usize,

    pub updates: usize,

    pub skipped: usize,
}

impl DatasetInfo {
    pub fn summary(&self) -> String {
        format!(
            "{}:{} ({} bytes, packs={} updates={} skipped={})",
            self.kind,
            self.path.display(),
            self.bytes,
            self.packs,
            self.updates,
            self.skipped
        )
    }

    pub fn to_json(&self) -> String {
        format!(
            "{{\"kind\":\"{}\",\"path\":\"{}\",\"bytes\":{},\"packs\":{},\"updates\":{},\"skipped\":{}}}",
            self.kind,
            json_escape(&self.path.to_string_lossy()),
            self.bytes,
            self.packs,
            self.updates,
            self.skipped
        )
    }
}

impl Project {
    pub fn discover(root: &Path, data_override: Option<&Path>) -> Result<Self, Failure> {
        let overlay = yu_vfs::SharedMem::new(CODEC);

        if let Some(data) = data_override {
            if data.is_file() {
                let dir = parent_dir(data);
                return Self::assemble(root, &dir, false, Some(data), overlay);
            }
            if data.is_dir() {
                return Self::assemble(root, data, false, None, overlay);
            }
            return Err(Failure::new(
                EXIT_MISSING,
                format!("the path --data points to does not exist: {}", data.display()),
            ));
        }

        if root.is_file() {
            let dir = parent_dir(root);
            return Self::assemble(&dir, &dir, false, Some(root), overlay);
        }
        if !root.is_dir() {
            return Err(Failure::new(
                EXIT_MISSING,
                format!(
                    "the project root does not exist: {}; expected <project>/data.ypf, <project>/data/ or <project>/pac/*.ypf",
                    root.display()
                ),
            ));
        }

        let dev = root.join("data");
        let data_root = if dev.is_dir() { dev } else { root.to_path_buf() };
        Self::assemble(root, &data_root, true, None, overlay)
    }

    fn assemble(
        root: &Path,
        data_root: &Path,
        scan_project_root: bool,
        preferred: Option<&Path>,
        overlay: yu_vfs::SharedMem,
    ) -> Result<Self, Failure> {
        let mut packs = PackSet::default();
        let mut updates: Vec<(u32, PathBuf)> = Vec::new();
        let mut seen: Vec<PathBuf> = Vec::new();

        let mut roots: Vec<&Path> = vec![data_root];
        if scan_project_root && root != data_root {
            roots.push(root);
        }
        for dir in scan_dirs(&roots) {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            let mut files: Vec<PathBuf> = entries
                .filter_map(Result::ok)
                .map(|e| e.path())
                .filter(|p| p.is_file() && is_ypf_name(p))
                .collect();

            files.sort();
            for path in files {
                let identity = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
                if seen.contains(&identity) {
                    continue;
                }
                seen.push(identity);
                if !has_ypf_magic(&path) {
                    packs.skipped.push(path);
                } else if let Some(n) = update_number(&path) {
                    updates.push((n, path));
                } else {
                    packs.base.push(path);
                }
            }
        }

        packs.base.sort();
        if let Some(preferred) = preferred {
            if !has_ypf_magic(preferred) {
                return Err(Failure::new(
                    EXIT_MISSING,
                    format!(
                        "the given data pack is not a YPF (magic mismatch): {}",
                        preferred.display()
                    ),
                ));
            }
            packs.base = vec![preferred.to_path_buf()];
        }
        updates.sort_by_key(|(n, _)| *n);
        packs.updates = updates.into_iter().map(|(_, path)| path).collect();

        let loose = looks_like_data_root(data_root).then(|| data_root.to_path_buf());
        if packs.is_empty() && loose.is_none() {
            return Err(Failure::new(
                EXIT_MISSING,
                format!(
                    "no data entry point: no YPF packs and no loose data directories under {} (ysbin/cg/config/save/pac etc.)",
                    data_root.display()
                ),
            ));
        }
        let resources_dir = data_root.join("resources");
        let resources = resources_dir.is_dir().then_some(resources_dir);

        Ok(Self {
            root: root.to_path_buf(),

            aux_root: if root.is_dir() {
                root.to_path_buf()
            } else {
                data_root.to_path_buf()
            },
            data_root: data_root.to_path_buf(),
            packs,
            pack_sources: Default::default(),
            loose,
            resources,
            patch_root: None,
            source_order: SourceOrder::default(),

            checksum_policy: ChecksumPolicy::Strict,
            overlay,
        })
    }

    pub fn checksum_policy(&self) -> ChecksumPolicy {
        self.checksum_policy
    }

    pub fn set_checksum_policy(&mut self, policy: ChecksumPolicy) {
        self.checksum_policy = policy;
    }

    pub(crate) fn reset_pack_sources(&mut self) {
        // A restarted VM must reread the index even on filesystems without
        // modification times. Do not invalidate another live project clone.
        self.pack_sources = Default::default();
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    #[must_use]
    pub fn ysc_version(&self) -> Option<u32> {
        let source = self.open_source().ok()?;
        let key = yu_vfs::LookupKey::new(b"ysbin/ysc.ybn", CODEC).ok()?;
        let bytes = source.open(&key).ok()?;
        if bytes.len() < 8 || &bytes[..4] != b"YSCM" {
            return None;
        }
        Some(u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]))
    }

    pub fn aux_root(&self) -> &Path {
        &self.aux_root
    }

    pub fn data_root(&self) -> &Path {
        &self.data_root
    }

    pub fn packs(&self) -> &PackSet {
        &self.packs
    }

    pub fn loose(&self) -> Option<&Path> {
        self.loose.as_deref()
    }

    pub fn resources(&self) -> Option<&Path> {
        self.resources.as_deref()
    }

    pub fn patch_root(&self) -> Option<&Path> {
        self.patch_root.as_deref()
    }

    pub fn set_patch_root(&mut self, root: Option<PathBuf>) {
        self.patch_root = root;
    }

    pub fn entry(&self) -> DataEntry {
        if self.packs.is_empty() {
            DataEntry::Loose(self.loose.clone().unwrap_or_else(|| self.data_root.clone()))
        } else {
            DataEntry::Packed(self.packs.clone())
        }
    }

    pub fn update_packs(&self) -> Vec<PathBuf> {
        self.packs.updates.clone()
    }

    pub fn source_order(&self) -> SourceOrder {
        self.source_order
    }

    pub fn set_source_order(&mut self, order: SourceOrder) {
        self.source_order = order;
    }

    fn push_sources(&self, mount: &mut Mount) -> Result<(), Failure> {
        match self.source_order {
            SourceOrder::LooseFirst => {
                self.push_packs(mount)?;
                self.push_loose(mount)?;
            }
            SourceOrder::PackFirst => {
                self.push_loose(mount)?;
                self.push_packs(mount)?;
            }
        }
        self.push_resources(mount)?;

        mount.push(Box::new(self.overlay.clone()));
        Ok(())
    }

    fn push_packs(&self, mount: &mut Mount) -> Result<(), Failure> {
        // VM, renderer, sampler, captures and audio mount the same archive set.
        // Share the parsed directory, but still rebuild the loose/overlay layers.
        let mut cache = self.pack_sources.lock().unwrap_or_else(|e| e.into_inner());
        for path in self.packs.base.iter().chain(&self.packs.updates) {
            let cached = cache.get(path).filter(|source| {
                source.checksum_policy() == self.checksum_policy
                    && path.metadata().is_ok_and(|meta| source.matches_file(&meta))
            });
            let source = if let Some(source) = cached {
                Arc::clone(source)
            } else {
                let source = Arc::new(open_ypf(path, self.checksum_policy)?);
                cache.insert(path.clone(), Arc::clone(&source));
                source
            };
            mount.push(Box::new(source));
        }
        Ok(())
    }

    fn push_loose(&self, mount: &mut Mount) -> Result<(), Failure> {
        if let Some(dir) = &self.loose {
            if dir.is_dir() {
                mount.push(Box::new(DirSource::open(dir, CODEC).map_err(|d| {
                    Failure::runtime(format!("failed to open {}: {d}", dir.display()))
                })?));
            }
        }
        Ok(())
    }

    fn push_resources(&self, mount: &mut Mount) -> Result<(), Failure> {
        if let Some(patch_root) = &self.patch_root {
            let dir = patch_root.join("resources");
            if dir.is_dir() && self.resources.as_deref() != Some(dir.as_path()) {
                mount.push(Box::new(DirSource::open(&dir, CODEC).map_err(|d| {
                    Failure::runtime(format!("failed to open {}: {d}", dir.display()))
                })?));
            }
        }
        if let Some(dir) = &self.resources {
            mount.push(Box::new(DirSource::open(dir, CODEC).map_err(|d| {
                Failure::runtime(format!("failed to open {}: {d}", dir.display()))
            })?));
        }
        Ok(())
    }

    pub fn open_source(&self) -> Result<Box<dyn DataSource>, Failure> {
        let mut mount = Mount::new(CODEC);
        self.push_sources(&mut mount)?;
        Ok(Box::new(mount))
    }

    pub fn overlay(&self) -> &yu_vfs::SharedMem {
        &self.overlay
    }

    pub fn open_aux(&self) -> Result<Box<dyn DataSource>, Failure> {
        Ok(Box::new(DirSource::open(&self.aux_root, CODEC).map_err(|d| {
            Failure::runtime(format!("failed to open {}: {d}", self.aux_root.display()))
        })?))
    }

    pub fn mount(&self) -> Result<Mount, Failure> {
        let mut mount = Mount::new(CODEC);
        self.push_sources(&mut mount)?;
        Ok(mount)
    }

    pub fn describe(&self) -> DatasetInfo {
        let kind = if self.packs.is_empty() { "loose" } else { "packed" };
        let path = self
            .packs
            .base
            .first()
            .or_else(|| self.packs.updates.first())
            .cloned()
            .unwrap_or_else(|| self.data_root.clone());
        let bytes = self
            .packs
            .base
            .iter()
            .chain(self.packs.updates.iter())
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum();
        DatasetInfo {
            kind,
            path,
            bytes,
            packs: self.packs.base.len(),
            updates: self.packs.updates.len(),
            skipped: self.packs.skipped.len(),
        }
    }
}

fn parent_dir(path: &Path) -> PathBuf {
    path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
}

fn scan_dirs(roots: &[&Path]) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = Vec::with_capacity(roots.len() * 2);
    for base in roots {
        for candidate in [base.to_path_buf(), base.join("pac")] {
            if !dirs.iter().any(|d| d == &candidate) {
                dirs.push(candidate);
            }
        }
    }
    dirs
}

fn is_ypf_name(path: &Path) -> bool {
    path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("ypf"))
}

fn update_number(path: &Path) -> Option<u32> {
    let name = path.file_name()?.to_str()?.to_ascii_lowercase();
    let digits = name.strip_prefix("update")?.strip_suffix(".ypf")?;
    if digits.len() != 1 {
        return None;
    }
    let n = digits.parse::<u32>().ok()?;
    (1..=9).contains(&n).then_some(n)
}

fn has_ypf_magic(path: &Path) -> bool {
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).is_ok() && magic == YPF_MAGIC
}

fn looks_like_data_root(dir: &Path) -> bool {
    dir.is_dir() && CONTENT_MARKERS.iter().any(|marker| dir.join(marker).is_dir())
}

fn open_ypf(path: &Path, checksum_policy: ChecksumPolicy) -> Result<YpfSource, Failure> {
    YpfSource::open_with_policy(path, CODEC, checksum_policy)
        .map_err(|d| Failure::runtime(format!("failed to open {}: {d}", path.display())))
}

pub fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use yu_log::code::vfs;
    use yu_vfs::{
        ypf::{murmur2, name_len_code},
        LookupKey,
    };

    fn temp_root(tag: &str) -> PathBuf {
        let base = std::env::var_os("YURIS_TEST_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp"));
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = base.join(format!("yu-cli-{tag}-{}-{unique}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("create_dir_all({}) failed: {e}", dir.display()));
        dir
    }

    fn write_pack(path: &Path, entries: &[(&[u8], &[u8])]) {
        write_pack_ex(path, entries, false);
    }

    fn write_pack_ex(path: &Path, entries: &[(&[u8], &[u8])], stale_hash: bool) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let mut index = Vec::new();
        let mut record_starts = Vec::with_capacity(entries.len());
        for (name, _) in entries {
            record_starts.push(index.len());
            index.extend_from_slice(&murmur2(name, 0).to_le_bytes());
            index.push(name_len_code(name.len() as u8, 495));
            index.extend(name.iter().map(|b| !*b));
            index.push(0);

            index.push(0);

            index.extend_from_slice(&0u32.to_le_bytes());

            index.extend_from_slice(&0u32.to_le_bytes());

            index.extend_from_slice(&0u32.to_le_bytes());

            index.extend_from_slice(&0u32.to_le_bytes());

            index.extend_from_slice(&0u32.to_le_bytes());
        }
        let data_start = 0x20 + index.len();
        let mut data = Vec::new();
        let mut offset = data_start as u64;
        for (i, (name, bytes)) in entries.iter().enumerate() {
            let meta = record_starts[i] + 4 + 1 + name.len();
            index[meta + 2..meta + 6].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            index[meta + 6..meta + 10].copy_from_slice(&(bytes.len() as u32).to_le_bytes());
            index[meta + 10..meta + 14].copy_from_slice(&(offset as u32).to_le_bytes());
            let hash = if stale_hash { 0 } else { murmur2(bytes, 0) };
            index[meta + 18..meta + 22].copy_from_slice(&hash.to_le_bytes());
            data.extend_from_slice(bytes);
            offset += bytes.len() as u64;
        }
        let mut out = Vec::with_capacity(data_start + data.len());
        out.extend_from_slice(b"YPF\0");
        out.extend_from_slice(&495u32.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data_start as u32).to_le_bytes());
        out.extend_from_slice(&[0u8; 16]);
        out.extend_from_slice(&index);
        out.extend_from_slice(&data);
        std::fs::write(path, out).unwrap();
    }

    fn lookup(source: &dyn DataSource, raw: &[u8]) -> Vec<u8> {
        source
            .open(&LookupKey::new(raw, CODEC).unwrap())
            .unwrap_or_else(|d| panic!("open {:?} failed: {d}", String::from_utf8_lossy(raw)))
    }

    #[test]
    fn update_packs_enumerate_in_numeric_order() {
        let root = temp_root("upd-order");
        write_pack(&root.join("data.ypf"), &[(b"a.txt".as_slice(), b"base")]);
        write_pack(&root.join("update3.ypf"), &[(b"a.txt", b"u3")]);
        write_pack(&root.join("update1.ypf"), &[(b"a.txt", b"u1")]);

        write_pack(&root.join("update10.ypf"), &[(b"b.txt", b"u10")]);
        let project = Project::discover(&root, None).unwrap();
        let names: Vec<String> = project
            .update_packs()
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, vec!["update1.ypf", "update3.ypf"]);
        assert_eq!(
            project.describe().packs,
            2,
            "data.ypf + update10.ypf are both base packs"
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn open_source_layers_updates_over_base_pack() {
        let root = temp_root("upd-open");
        write_pack(
            &root.join("data.ypf"),
            &[(b"a.txt".as_slice(), b"base"), (b"shared.txt", b"base")],
        );
        write_pack(
            &root.join("update1.ypf"),
            &[(b"shared.txt", b"u1"), (b"only1.txt", b"one")],
        );
        write_pack(&root.join("update2.ypf"), &[(b"shared.txt", b"u2")]);

        let project = Project::discover(&root, None).unwrap();
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"a.txt"), b"base");

        assert_eq!(lookup(source.as_ref(), b"shared.txt"), b"u2");
        assert_eq!(lookup(source.as_ref(), b"only1.txt"), b"one");
        let diag = source.open(&LookupKey::new(b"nope.txt", CODEC).unwrap()).unwrap_err();
        assert_eq!(diag.code, vfs::MISSING);
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn open_source_defaults_to_official_loose_first() {
        let root = temp_root("loose-first");
        write_pack(
            &root.join("data.ypf"),
            &[(b"shared.txt".as_slice(), b"pack"), (b"pack-only.txt", b"pack")],
        );
        std::fs::create_dir_all(root.join("data/ysbin")).unwrap();
        std::fs::write(root.join("data/shared.txt"), b"loose").unwrap();
        std::fs::write(root.join("data/ysbin/a.ybn"), b"script").unwrap();

        let project = Project::discover(&root, None).unwrap();
        assert_eq!(project.source_order(), SourceOrder::LooseFirst);
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"shared.txt"), b"loose");
        assert_eq!(lookup(source.as_ref(), b"pack-only.txt"), b"pack");
        assert_eq!(lookup(source.as_ref(), b"ysbin/a.ybn"), b"script");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn resources_overlay_overrides_pack_content() {
        let root = temp_root("resources-overlay");
        write_pack(
            &root.join("data.ypf"),
            &[
                (b"cgsys/title/logo.png".as_slice(), b"pack"),
                (b"cg/ev/ev01.png", b"pack"),
            ],
        );

        let project = Project::discover(&root, None).unwrap();
        assert!(project.resources().is_none());
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"cgsys/title/logo.png"), b"pack");

        std::fs::create_dir_all(root.join("resources/cgsys/title")).unwrap();
        std::fs::write(root.join("resources/cgsys/title/logo.png"), b"patch").unwrap();
        let project = Project::discover(&root, None).unwrap();
        let expected = root.join("resources");
        assert_eq!(project.resources(), Some(expected.as_path()));
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"cgsys/title/logo.png"), b"patch");
        assert_eq!(lookup(source.as_ref(), b"cg/ev/ev01.png"), b"pack");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn resources_overlay_sits_above_loose() {
        let root = temp_root("resources-vs-loose");
        write_pack(&root.join("data.ypf"), &[(b"cgsys/x.png".as_slice(), b"pack")]);
        std::fs::create_dir_all(root.join("data/cgsys")).unwrap();
        std::fs::create_dir_all(root.join("data/ysbin")).unwrap();
        std::fs::write(root.join("data/cgsys/x.png"), b"loose").unwrap();
        std::fs::create_dir_all(root.join("data/resources/cgsys")).unwrap();
        std::fs::write(root.join("data/resources/cgsys/x.png"), b"resources").unwrap();

        let project = Project::discover(&root, None).unwrap();
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"cgsys/x.png"), b"resources");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn patch_root_resources_fallback_and_precedence() {
        let root = temp_root("patch-root-game");
        let patch = temp_root("patch-root-romfs");
        write_pack(
            &root.join("data.ypf"),
            &[
                (b"cg/ev/a.png".as_slice(), b"pack-a"),
                (b"cg/ev/b.png", b"pack-b"),
                (b"cg/ev/c.png", b"pack-c"),
            ],
        );
        std::fs::create_dir_all(patch.join("resources/cg/ev")).unwrap();
        std::fs::write(patch.join("resources/cg/ev/a.png"), b"romfs-a").unwrap();
        std::fs::write(patch.join("resources/cg/ev/b.png"), b"romfs-b").unwrap();
        std::fs::create_dir_all(root.join("resources/cg/ev")).unwrap();
        std::fs::write(root.join("resources/cg/ev/b.png"), b"sd-b").unwrap();

        let mut project = Project::discover(&root, None).unwrap();
        project.set_patch_root(Some(patch.clone()));
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"cg/ev/a.png"), b"romfs-a");
        assert_eq!(lookup(source.as_ref(), b"cg/ev/b.png"), b"sd-b");
        assert_eq!(lookup(source.as_ref(), b"cg/ev/c.png"), b"pack-c");
        std::fs::remove_dir_all(&root).ok();
        std::fs::remove_dir_all(&patch).ok();
    }

    #[test]
    fn mounted_archives_share_index_but_preserve_overlays() {
        let root = temp_root("shared-archive");
        let path = root.join("data.ypf");
        write_pack(&path, &[(b"a.txt".as_slice(), b"base")]);
        let mut project = Project::discover(&root, None).unwrap();
        let first = project.open_source().unwrap();
        let shared = Arc::clone(&project.pack_sources.lock().unwrap()[&path]);
        let before = Arc::strong_count(&shared);
        let other = project.mount().unwrap();
        assert_eq!(Arc::strong_count(&shared), before + 1);
        let key = LookupKey::new(b"a.txt", CODEC).unwrap();
        assert!(first.is_packed(&key));
        assert_eq!(first.open_prefix(&key, 2).unwrap(), b"ba");
        project.overlay().insert(b"a.txt", b"override".to_vec()).unwrap();
        assert!(!other.is_packed(&key));
        assert_eq!(first.open_prefix(&key, 3).unwrap(), b"ove");
        assert_eq!(other.open(&key).unwrap(), b"override");
        project.reset_pack_sources();
        let fresh = project.open_source().unwrap();
        assert!(!Arc::ptr_eq(&project.pack_sources.lock().unwrap()[&path], &shared));
        assert_eq!(fresh.open(&key).unwrap(), b"override");
        drop(fresh);
        drop((other, shared, first, project));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn project_checksum_policy_flows_into_open_source() {
        let root = temp_root("checksum-policy");
        write_pack_ex(&root.join("data.ypf"), &[(b"a.txt".as_slice(), b"patched")], true);

        let mut project = Project::discover(&root, None).unwrap();

        assert_eq!(project.checksum_policy(), ChecksumPolicy::Strict);
        let source = project.open_source().unwrap();
        let diag = source.open(&LookupKey::new(b"a.txt", CODEC).unwrap()).unwrap_err();
        assert_eq!(diag.code, vfs::YPF_CHECKSUM);
        assert_eq!(
            source
                .open_prefix(&LookupKey::new(b"a.txt", CODEC).unwrap(), 2)
                .unwrap_err()
                .code,
            vfs::YPF_CHECKSUM
        );

        project.set_checksum_policy(ChecksumPolicy::Loose);
        let loose = project.open_source().unwrap();
        assert_eq!(lookup(loose.as_ref(), b"a.txt"), b"patched");
        assert_eq!(
            source.open(&LookupKey::new(b"a.txt", CODEC).unwrap()).unwrap_err().code,
            vfs::YPF_CHECKSUM
        );
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn pack_first_source_order_puts_pack_above_loose() {
        let root = temp_root("pack-first");
        write_pack(
            &root.join("data.ypf"),
            &[(b"shared.txt".as_slice(), b"pack"), (b"pack-only.txt", b"pack")],
        );
        std::fs::create_dir_all(root.join("data/ysbin")).unwrap();
        std::fs::write(root.join("data/shared.txt"), b"loose").unwrap();
        std::fs::write(root.join("data/ysbin/a.ybn"), b"script").unwrap();

        let mut project = Project::discover(&root, None).unwrap();
        let loose = project.open_source().unwrap();
        project.set_source_order(SourceOrder::PackFirst);
        let source = project.open_source().unwrap();
        let key = LookupKey::new(b"shared.txt", CODEC).unwrap();
        assert!(!loose.is_packed(&key));
        assert!(source.is_packed(&key));
        assert_eq!(loose.open_prefix(&key, 3).unwrap(), b"loo");
        assert_eq!(source.open_prefix(&key, 3).unwrap(), b"pac");
        assert_eq!(lookup(source.as_ref(), b"shared.txt"), b"pack");
        assert_eq!(lookup(source.as_ref(), b"pack-only.txt"), b"pack");
        assert_eq!(lookup(source.as_ref(), b"ysbin/a.ybn"), b"script");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn mount_puts_updates_above_base_and_below_loose() {
        let root = temp_root("upd-mount");
        write_pack(
            &root.join("data.ypf"),
            &[(b"a.txt".as_slice(), b"base"), (b"shared.txt", b"base")],
        );
        write_pack(
            &root.join("update1.ypf"),
            &[(b"shared.txt", b"u1"), (b"only1.txt", b"one")],
        );
        std::fs::create_dir_all(root.join("data/cg")).unwrap();
        std::fs::write(root.join("data/shared.txt"), b"loose").unwrap();
        std::fs::write(root.join("data/cg/x.png"), b"png").unwrap();

        let project = Project::discover(&root, None).unwrap();
        let mount = project.mount().unwrap();

        assert_eq!(mount.open_path(b"shared.txt").unwrap(), b"loose");
        assert_eq!(mount.open_path(b"a.txt").unwrap(), b"base");
        assert_eq!(mount.open_path(b"only1.txt").unwrap(), b"one");
        assert_eq!(mount.open_path(b"cg/x.png").unwrap(), b"png");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn pac_directory_multipack_is_discovered_and_non_ypf_is_skipped() {
        let root = temp_root("pac-multi");
        write_pack(&root.join("pac/bn.ypf"), &[(b"ysbin/a.ybn", b"script")]);
        write_pack(&root.join("pac/cg.ypf"), &[(b"cg/b.png", b"png")]);
        write_pack(&root.join("pac/update1.ypf"), &[(b"cg/b.png", b"png-u1")]);

        std::fs::write(root.join("pac/ed01.ypf"), [0x00, 0x00, 0x01, 0xBA, 0x21]).unwrap();

        let project = Project::discover(&root, None).unwrap();
        let packs = project.packs();
        let names: Vec<String> = packs
            .base
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            names,
            vec!["bn.ypf", "cg.ypf"],
            "base packs sort deterministically by file name"
        );
        assert_eq!(packs.updates.len(), 1);
        assert_eq!(packs.skipped.len(), 1, "ed01.ypf is not a YPF; skipped and counted");

        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"ysbin/a.ybn"), b"script");

        assert_eq!(lookup(source.as_ref(), b"cg/b.png"), b"png-u1");

        let info = project.describe();
        assert_eq!(info.kind, "packed");
        assert_eq!((info.packs, info.updates, info.skipped), (2, 1, 1));
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn root_and_pac_packs_are_both_scanned() {
        let root = temp_root("root-pac");
        write_pack(&root.join("data.ypf"), &[(b"a.txt".as_slice(), b"root")]);
        write_pack(&root.join("pac/extra.ypf"), &[(b"b.txt", b"pac")]);

        let project = Project::discover(&root, None).unwrap();
        assert_eq!(project.describe().packs, 2);
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"a.txt"), b"root");
        assert_eq!(lookup(source.as_ref(), b"b.txt"), b"pac");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn loose_only_project_uses_data_directory() {
        let root = temp_root("loose-only");
        std::fs::create_dir_all(root.join("data/ysbin")).unwrap();
        std::fs::write(root.join("data/ysbin/yst00000.ybn"), b"loose").unwrap();

        let project = Project::discover(&root, None).unwrap();
        assert_eq!(project.describe().kind, "loose");
        assert_eq!(project.data_root(), root.join("data"));
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"ysbin/yst00000.ybn"), b"loose");
        std::fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn preferred_pack_overrides_base_and_updates_still_layer() {
        let root = temp_root("preferred");
        write_pack(&root.join("aaa.ypf"), &[(b"x.txt".as_slice(), b"aaa")]);
        write_pack(&root.join("zzz.ypf"), &[(b"x.txt", b"zzz")]);
        write_pack(&root.join("update1.ypf"), &[(b"y.txt", b"u1")]);

        let project = Project::discover(&root, Some(&root.join("zzz.ypf"))).unwrap();
        assert_eq!(
            project.describe().path.file_name().unwrap().to_string_lossy(),
            "zzz.ypf"
        );
        assert_eq!(
            project.describe().packs,
            1,
            "an override mounts only the named base packs"
        );
        let source = project.open_source().unwrap();
        assert_eq!(lookup(source.as_ref(), b"x.txt"), b"zzz");
        assert_eq!(lookup(source.as_ref(), b"y.txt"), b"u1");
        std::fs::remove_dir_all(&root).ok();
    }
}
