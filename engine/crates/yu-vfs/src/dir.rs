use crate::{missing, Codec, DataSource, DirTree, Entry, LookupKey};
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use yu_log::{code, Boundary, Diag};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DirSkip {
    pub path: String,

    pub reason: &'static str,
}

pub struct DirSource {
    root: PathBuf,
    codec: Codec,

    files: HashMap<LookupKey, PathBuf>,
    tree: DirTree,
    skipped: Vec<DirSkip>,
}

impl DirSource {
    pub fn open(root: impl AsRef<Path>, codec: Codec) -> Result<Self, Diag> {
        let root = root.as_ref().to_path_buf();
        let meta = fs::symlink_metadata(&root).map_err(|e| io_error(&root, e))?;
        if !meta.is_dir() {
            return Err(Diag::fatal(code::vfs::IO, Boundary::Data)
                .at_data(path_bytes(&root), 0)
                .with_detail("DirSource root is not a directory"));
        }
        let mut source = Self {
            root: root.clone(),
            codec,
            files: Default::default(),
            tree: DirTree::new(),
            skipped: Vec::new(),
        };
        source.walk(&root)?;
        Ok(source)
    }

    pub fn codec(&self) -> Codec {
        self.codec
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn skipped(&self) -> &[DirSkip] {
        &self.skipped
    }

    pub fn skipped_count(&self) -> usize {
        self.skipped.len()
    }

    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    fn walk(&mut self, dir: &Path) -> Result<(), Diag> {
        let mut entries: Vec<_> = fs::read_dir(dir)
            .map_err(|e| io_error(dir, e))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| io_error(dir, e))?;
        entries.sort_by_key(|entry| entry.file_name());

        for entry in entries {
            let path = entry.path();
            let meta = fs::symlink_metadata(&path).map_err(|e| io_error(&path, e))?;
            let rel = match path.strip_prefix(&self.root) {
                Ok(rel) => rel,
                Err(_) => {
                    return Err(Diag::fatal(code::vfs::IO, Boundary::Data)
                        .at_data(path_bytes(&path), 0)
                        .with_detail("walked path escaped the DirSource root"));
                }
            };
            let Some(raw_key) = self.relative_key(rel) else {
                continue;
            };

            let file_type = meta.file_type();
            if file_type.is_symlink() {
                self.skipped.push(DirSkip {
                    path: rel.to_string_lossy().into_owned(),
                    reason: "symlink",
                });
                continue;
            }
            if file_type.is_dir() {
                let key = LookupKey::new(&raw_key, self.codec)?;
                self.tree.insert_dir(&key)?;
                self.walk(&path)?;
            } else if file_type.is_file() {
                let key = LookupKey::new(&raw_key, self.codec)?;
                let size = meta.len();
                self.tree.insert_file(&key, size)?;
                self.files.insert(key, path);
            } else {
                self.skipped.push(DirSkip {
                    path: rel.to_string_lossy().into_owned(),
                    reason: "not_a_regular_file",
                });
            }
        }
        Ok(())
    }

    fn relative_key(&mut self, rel: &Path) -> Option<Vec<u8>> {
        let mut bytes = Vec::new();
        for component in rel.components() {
            let Component::Normal(name) = component else {
                self.skipped.push(DirSkip {
                    path: rel.to_string_lossy().into_owned(),
                    reason: "non_normal_component",
                });
                return None;
            };
            let Some(text) = name.to_str() else {
                self.skipped.push(DirSkip {
                    path: rel.to_string_lossy().into_owned(),
                    reason: "non_utf8_name",
                });
                return None;
            };
            let encoded = if text.is_ascii() {
                text.as_bytes().to_vec()
            } else {
                match self.codec.to_format().encode(text, &[]) {
                    Ok(encoded) => encoded,
                    Err(_) => {
                        self.skipped.push(DirSkip {
                            path: rel.to_string_lossy().into_owned(),
                            reason: "unencodable_name",
                        });
                        return None;
                    }
                }
            };
            if !bytes.is_empty() {
                bytes.push(b'/');
            }
            bytes.extend_from_slice(&encoded);
        }
        if bytes.is_empty() {
            None
        } else {
            Some(bytes)
        }
    }

    fn read_file(&self, path: &LookupKey, read: impl FnOnce(&Path) -> io::Result<Vec<u8>>) -> Result<Vec<u8>, Diag> {
        let Some(real) = self.files.get(path) else {
            return Err(missing(path, self.source_name()));
        };
        read(real).map_err(|e| {
            if e.kind() == io::ErrorKind::NotFound {
                missing(path, self.source_name())
            } else {
                io_error(real, e)
            }
        })
    }
}

impl DataSource for DirSource {
    fn open(&self, path: &LookupKey) -> Result<Vec<u8>, Diag> {
        self.read_file(path, |real| fs::read(real))
    }

    fn open_prefix(&self, path: &LookupKey, max: usize) -> Result<Vec<u8>, Diag> {
        use std::io::Read;
        self.read_file(path, |real| {
            let mut head = Vec::with_capacity(max.min(4096));
            fs::File::open(real)?.take(max as u64).read_to_end(&mut head)?;
            Ok(head)
        })
    }

    fn exists(&self, path: &LookupKey) -> bool {
        self.files.contains_key(path)
    }

    fn list(&self, path: &LookupKey) -> Result<Vec<Entry>, Diag> {
        self.tree.list(path, self.source_name())
    }

    fn source_name(&self) -> &str {
        "dir"
    }
}

fn io_error(path: &Path, error: io::Error) -> Diag {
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
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_root(tag: &str) -> PathBuf {
        let base = std::env::var_os("YURIS_TEST_TMP")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/test-tmp"));
        let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = base.join(format!("yu-vfs-{tag}-{}-{unique}", std::process::id()));
        fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("create_dir_all({}) failed: {e}", dir.display()));
        dir
    }

    #[test]
    fn indexes_ascii_tree_and_folds_case() {
        let root = temp_root("dir");
        fs::create_dir_all(root.join("CG/Ev")).unwrap();
        fs::write(root.join("CG/Ev/A.PNG"), b"png").unwrap();
        fs::write(root.join("root.txt"), b"txt").unwrap();

        let src = DirSource::open(&root, Codec::Cp932).unwrap();
        let png = LookupKey::new(b"cg/ev/a.png", Codec::Cp932).unwrap();
        assert!(src.exists(&png));
        assert_eq!(src.open(&png).unwrap(), b"png");
        assert_eq!(src.open_prefix(&png, 2).unwrap(), b"pn");
        assert_eq!(src.open_prefix(&png, 0).unwrap(), b"");
        assert_eq!(src.open_prefix(&png, usize::MAX).unwrap(), b"png");
        let root_list = src.list(&LookupKey::root()).unwrap();
        let names: Vec<&[u8]> = root_list.iter().map(|e| e.name.as_slice()).collect();
        assert_eq!(names, vec![b"cg".as_slice(), b"root.txt"]);
        assert_eq!(src.skipped_count(), 0);

        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn non_ascii_names_are_folded_to_codec_bytes() {
        let root = temp_root("nonascii");
        fs::write(root.join("ascii.txt"), b"a").unwrap();

        let jp = root.join("日本語.txt");
        if fs::write(&jp, b"j").is_ok() {
            let src = DirSource::open(&root, Codec::Cp932).unwrap();
            assert!(src.exists(&LookupKey::new(b"ascii.txt", Codec::Cp932).unwrap()));

            let raw = [0x93, 0xFA, 0x96, 0x7B, 0x8C, 0xEA, 0x2E, 0x74, 0x78, 0x74];
            let key = LookupKey::new(&raw, Codec::Cp932).unwrap();
            assert_eq!(src.open(&key).unwrap(), b"j");
            assert_eq!(src.skipped_count(), 0);
        }
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn unencodable_name_is_skipped_and_counted() {
        let root = temp_root("unencodable");
        fs::write(root.join("ascii.txt"), b"a").unwrap();

        let emoji = root.join("🙂.txt");
        if fs::write(&emoji, b"e").is_ok() {
            let src = DirSource::open(&root, Codec::Cp932).unwrap();
            assert!(src.exists(&LookupKey::new(b"ascii.txt", Codec::Cp932).unwrap()));
            assert_eq!(src.skipped_count(), 1);
            assert_eq!(src.skipped()[0].reason, "unencodable_name");
        }
        fs::remove_dir_all(&root).ok();
    }

    #[test]
    fn gbk_codec_folds_names_and_keeps_trail_bytes() {
        let root = temp_root("gbkfold");
        let jp = root.join("日本語.txt");
        if fs::write(&jp, b"j").is_ok() {
            let src = DirSource::open(&root, Codec::Gbk).unwrap();

            let raw = [0xC8, 0xD5, 0xB1, 0xBE, 0xD5, 0x5A, 0x2E, 0x74, 0x78, 0x74];
            let key = LookupKey::new(&raw, Codec::Gbk).unwrap();
            assert_eq!(key.as_bytes(), &raw, "multibyte trail bytes must not be case-folded");
            assert_eq!(src.open(&key).unwrap(), b"j");
            assert_eq!(src.skipped_count(), 0);
        }
        fs::remove_dir_all(&root).ok();
    }
}
