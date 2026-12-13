#![allow(clippy::result_large_err)]

mod codec;
mod dir;
pub mod encoding;
mod key;
mod mem;
mod mount;
pub mod ypf;

pub use codec::Codec;
pub use dir::DirSource;
pub use encoding::{detect as detect_encoding, Decision as EncodingDecision, TextEncoding};
pub use key::{normalize_component, split_components, LookupKey};
pub use mem::{MemSource, SharedMem};
pub use mount::Mount;
pub use ypf::{ChecksumPolicy, YpfDialect, YpfEntryInfo, YpfHeader, YpfParseStats, YpfSource};

use std::collections::{BTreeMap, BTreeSet};
use yu_log::{code, Boundary, Diag};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EntryKind {
    File,
    Dir,
}

impl EntryKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            EntryKind::File => "file",
            EntryKind::Dir => "dir",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: Vec<u8>,
    pub kind: EntryKind,
    pub size: Option<u64>,
}

pub trait DataSource: Send + Sync {
    fn open(&self, path: &LookupKey) -> Result<Vec<u8>, Diag>;

    fn open_prefix(&self, path: &LookupKey, max: usize) -> Result<Vec<u8>, Diag> {
        let mut bytes = self.open(path)?;
        bytes.truncate(max);
        Ok(bytes)
    }

    fn exists(&self, path: &LookupKey) -> bool;

    /// True for payloads backed by a mounted, immutable archive. Mutable
    /// overlays and loose files must be checked again by consumers.
    fn is_packed(&self, _path: &LookupKey) -> bool {
        false
    }

    fn list(&self, path: &LookupKey) -> Result<Vec<Entry>, Diag>;

    fn source_name(&self) -> &str;
}

pub(crate) fn missing(path: &LookupKey, source: &str) -> Diag {
    Diag::recoverable(code::vfs::MISSING, Boundary::Data)
        .at_data(path.as_bytes().to_vec(), 0)
        .with_detail(format!("{source}: entry not found"))
}

pub(crate) fn not_dir(path: &LookupKey, source: &str) -> Diag {
    Diag::recoverable(code::vfs::NOT_DIR, Boundary::Data)
        .at_data(path.as_bytes().to_vec(), 0)
        .with_detail(format!("{source}: path is a file"))
}

pub(crate) fn collision(path: &LookupKey, source: &str, detail: impl Into<String>) -> Diag {
    Diag::fatal(code::vfs::PATH_COLLISION, Boundary::Data)
        .at_data(path.as_bytes().to_vec(), 0)
        .with_detail(format!("{source}: {}", detail.into()))
}

#[derive(Default)]
pub(crate) struct DirTree {
    children: BTreeMap<LookupKey, BTreeMap<Vec<u8>, Entry>>,

    child_order: BTreeMap<LookupKey, Vec<Vec<u8>>>,
    dirs: BTreeSet<LookupKey>,
    files: BTreeSet<LookupKey>,
}

impl DirTree {
    pub(crate) fn new() -> Self {
        let mut tree = Self::default();
        tree.dirs.insert(LookupKey::root());
        tree
    }

    pub(crate) fn insert_dir(&mut self, path: &LookupKey) -> Result<(), Diag> {
        if path.is_root() || self.dirs.contains(path) {
            return Ok(());
        }
        if self.files.contains(path) {
            return Err(collision(
                path,
                "dir-tree",
                "same normalized path is both file and directory",
            ));
        }
        let parent = path.parent().unwrap_or_else(LookupKey::root);
        self.insert_dir(&parent)?;
        let name = path
            .file_name()
            .map(|n| n.to_vec())
            .ok_or_else(|| collision(path, "dir-tree", "directory has no name"))?;
        self.dirs.insert(path.clone());
        self.children.entry(parent.clone()).or_default().insert(
            name.clone(),
            Entry {
                name: name.clone(),
                kind: EntryKind::Dir,
                size: None,
            },
        );
        Self::note_child_order(&mut self.child_order, parent, name);
        Ok(())
    }

    pub(crate) fn insert_file(&mut self, path: &LookupKey, size: u64) -> Result<(), Diag> {
        if self.dirs.contains(path) && !path.is_root() {
            return Err(collision(
                path,
                "dir-tree",
                "same normalized path is both file and directory",
            ));
        }
        let parent = path.parent().unwrap_or_else(LookupKey::root);

        self.insert_dir(&parent)?;
        let name = path
            .file_name()
            .map(|n| n.to_vec())
            .ok_or_else(|| collision(path, "dir-tree", "file has no name"))?;
        self.files.insert(path.clone());
        self.children.entry(parent.clone()).or_default().insert(
            name.clone(),
            Entry {
                name: name.clone(),
                kind: EntryKind::File,
                size: Some(size),
            },
        );
        Self::note_child_order(&mut self.child_order, parent, name);
        Ok(())
    }

    fn note_child_order(order: &mut BTreeMap<LookupKey, Vec<Vec<u8>>>, parent: LookupKey, name: Vec<u8>) {
        let names = order.entry(parent).or_default();
        if !names.contains(&name) {
            names.push(name);
        }
    }

    pub(crate) fn list(&self, path: &LookupKey, source: &str) -> Result<Vec<Entry>, Diag> {
        if self.files.contains(path) {
            return Err(not_dir(path, source));
        }
        if !self.dirs.contains(path) {
            return Err(missing(path, source));
        }
        let Some(children) = self.children.get(path) else {
            return Ok(Vec::new());
        };
        let Some(order) = self.child_order.get(path) else {
            return Ok(children.values().cloned().collect());
        };
        Ok(order.iter().filter_map(|name| children.get(name).cloned()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dir_tree_lists_children_in_insertion_order() {
        let mut tree = DirTree::new();
        let b = LookupKey::new(b"b.txt", Codec::Cp932).unwrap();
        let a = LookupKey::new(b"a.txt", Codec::Cp932).unwrap();
        let sub = LookupKey::new(b"sub/c.bin", Codec::Cp932).unwrap();
        tree.insert_file(&b, 2).unwrap();
        tree.insert_file(&a, 1).unwrap();
        tree.insert_file(&sub, 3).unwrap();
        let root = tree.list(&LookupKey::root(), "test").unwrap();
        let names: Vec<&[u8]> = root.iter().map(|e| e.name.as_slice()).collect();
        assert_eq!(names, vec![b"b.txt".as_slice(), b"a.txt", b"sub"]);

        tree.insert_file(&b, 9).unwrap();
        let root = tree.list(&LookupKey::root(), "test").unwrap();
        let names: Vec<&[u8]> = root.iter().map(|e| e.name.as_slice()).collect();
        assert_eq!(names, vec![b"b.txt".as_slice(), b"a.txt", b"sub"]);
        assert_eq!(root[0].size, Some(9));
        let inner = tree
            .list(&LookupKey::new(b"sub", Codec::Cp932).unwrap(), "test")
            .unwrap();
        assert_eq!(inner.len(), 1);
        assert_eq!(inner[0].size, Some(3));
    }

    #[test]
    fn dir_tree_reports_file_and_missing() {
        let mut tree = DirTree::new();
        let a = LookupKey::new(b"a.txt", Codec::Cp932).unwrap();
        tree.insert_file(&a, 1).unwrap();
        assert_eq!(tree.list(&a, "test").unwrap_err().code, code::vfs::NOT_DIR);
        let missing_key = LookupKey::new(b"nope", Codec::Cp932).unwrap();
        assert_eq!(tree.list(&missing_key, "test").unwrap_err().code, code::vfs::MISSING);
    }

    #[test]
    fn dir_tree_rejects_file_dir_collision() {
        let mut tree = DirTree::new();
        let a = LookupKey::new(b"a", Codec::Cp932).unwrap();
        let ab = LookupKey::new(b"a/b", Codec::Cp932).unwrap();
        tree.insert_file(&a, 1).unwrap();
        assert_eq!(tree.insert_file(&ab, 2).unwrap_err().code, code::vfs::PATH_COLLISION);
    }
}
