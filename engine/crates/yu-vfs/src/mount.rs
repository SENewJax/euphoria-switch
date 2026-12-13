use crate::{missing, not_dir, Codec, DataSource, Entry, LookupKey};
use yu_log::Diag;

pub struct Mount {
    codec: Codec,
    sources: Vec<Box<dyn DataSource>>,
}

impl Mount {
    pub fn new(codec: Codec) -> Self {
        Self {
            codec,
            sources: Vec::new(),
        }
    }

    pub fn push(&mut self, source: Box<dyn DataSource>) {
        self.sources.push(source);
    }

    pub fn codec(&self) -> Codec {
        self.codec
    }

    pub fn sources(&self) -> &[Box<dyn DataSource>] {
        &self.sources
    }

    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    pub fn open_path(&self, raw: &[u8]) -> Result<Vec<u8>, Diag> {
        let key = LookupKey::new(raw, self.codec)?;
        DataSource::open(self, &key)
    }

    pub fn exists_path(&self, raw: &[u8]) -> bool {
        match LookupKey::new(raw, self.codec) {
            Ok(key) => DataSource::exists(self, &key),
            Err(_) => false,
        }
    }

    pub fn list_path(&self, raw: &[u8]) -> Result<Vec<Entry>, Diag> {
        let key = LookupKey::new(raw, self.codec)?;
        DataSource::list(self, &key)
    }

    fn read_from_layers(
        &self,
        path: &LookupKey,
        read: impl Fn(&dyn DataSource) -> Result<Vec<u8>, Diag>,
    ) -> Result<Vec<u8>, Diag> {
        for source in self.sources.iter().rev() {
            match read(source.as_ref()) {
                Ok(bytes) => return Ok(bytes),
                Err(diag) if diag.is_missing() => continue,
                Err(diag) => return Err(diag),
            }
        }
        Err(missing(path, self.source_name()))
    }
}

impl DataSource for Mount {
    fn open(&self, path: &LookupKey) -> Result<Vec<u8>, Diag> {
        self.read_from_layers(path, |source| source.open(path))
    }

    fn open_prefix(&self, path: &LookupKey, max: usize) -> Result<Vec<u8>, Diag> {
        self.read_from_layers(path, |source| source.open_prefix(path, max))
    }

    fn exists(&self, path: &LookupKey) -> bool {
        self.sources.iter().rev().any(|s| s.exists(path))
    }

    fn is_packed(&self, path: &LookupKey) -> bool {
        self.sources
            .iter()
            .rev()
            .find(|s| s.exists(path))
            .is_some_and(|s| s.is_packed(path))
    }

    fn list(&self, path: &LookupKey) -> Result<Vec<Entry>, Diag> {
        let mut dir_sources = Vec::new();
        let mut saw_dir = false;

        for source in self.sources.iter().rev() {
            match source.list(path) {
                Ok(entries) => {
                    saw_dir = true;
                    dir_sources.push(entries);
                }
                Err(diag) if diag.code == yu_log::code::vfs::NOT_DIR => {
                    if !saw_dir {
                        return Err(not_dir(path, self.source_name()));
                    }
                }
                Err(diag) if diag.is_missing() => continue,
                Err(diag) => return Err(diag),
            }
        }
        if !saw_dir {
            return Err(missing(path, self.source_name()));
        }

        let mut merged: Vec<Entry> = Vec::new();
        let mut at: std::collections::BTreeMap<Vec<u8>, usize> = Default::default();
        for entries in dir_sources.into_iter().rev() {
            for entry in entries {
                match at.get(&entry.name) {
                    Some(&i) => merged[i] = entry,
                    None => {
                        at.insert(entry.name.clone(), merged.len());
                        merged.push(entry);
                    }
                }
            }
        }
        Ok(merged)
    }

    fn source_name(&self) -> &str {
        "mount"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MemSource;

    fn mem(files: &[(&[u8], &[u8])]) -> Box<dyn DataSource> {
        let mut source = MemSource::new(Codec::Cp932);
        for (path, bytes) in files {
            source.insert(path, bytes.to_vec()).unwrap();
        }
        Box::new(source)
    }

    #[test]
    fn later_source_overrides_earlier() {
        let mut mount = Mount::new(Codec::Cp932);
        mount.push(mem(&[(b"a.txt", b"base"), (b"only_base.txt", b"b")]));
        mount.push(mem(&[(b"a.txt", b"update"), (b"only_update.txt", b"u")]));

        assert_eq!(mount.open_path(b"a.txt").unwrap(), b"update");
        assert_eq!(mount.open_path(b"only_base.txt").unwrap(), b"b");
        assert_eq!(mount.open_path(b"only_update.txt").unwrap(), b"u");

        let root = mount.list_path(b"").unwrap();
        let names: Vec<&[u8]> = root.iter().map(|e| e.name.as_slice()).collect();
        assert_eq!(names, vec![b"a.txt".as_slice(), b"only_base.txt", b"only_update.txt"]);

        assert_eq!(root[0].size, Some(6));
    }

    #[test]
    fn missing_uses_recoverable_code() {
        let mut mount = Mount::new(Codec::Cp932);
        mount.push(mem(&[(b"a.txt", b"a")]));
        let diag = mount.open_path(b"nope.txt").unwrap_err();
        assert_eq!(diag.code, yu_log::code::vfs::MISSING);
        assert!(!mount.exists_path(b"nope.txt"));
    }

    #[test]
    fn prefix_delegates_and_only_falls_through_missing_layers() {
        struct Probe;
        impl DataSource for Probe {
            fn open(&self, _: &LookupKey) -> Result<Vec<u8>, Diag> {
                panic!("a probe must not request the entire file")
            }
            fn open_prefix(&self, path: &LookupKey, max: usize) -> Result<Vec<u8>, Diag> {
                match path.as_bytes() {
                    b"bad" => Err(not_dir(path, self.source_name())),
                    b"head" => Ok(b"upper"[..max].to_vec()),
                    _ => Err(missing(path, self.source_name())),
                }
            }
            fn exists(&self, _: &LookupKey) -> bool {
                false
            }
            fn list(&self, _: &LookupKey) -> Result<Vec<Entry>, Diag> {
                Ok(Vec::new())
            }
            fn source_name(&self) -> &str {
                "probe"
            }
        }
        let mut m = Mount::new(Codec::Cp932);
        m.push(mem(&[(b"bad", b"lower"), (b"head", b"lower"), (b"other", b"lower")]));
        m.push(Box::new(Probe));
        let read = |path| m.open_prefix(&LookupKey::new(path, Codec::Cp932).unwrap(), 3);
        assert_eq!(read(b"head").unwrap(), b"upp");
        assert_eq!(read(b"other").unwrap(), b"low");
        assert_eq!(read(b"bad").unwrap_err().code, yu_log::code::vfs::NOT_DIR);
        assert!(read(b"absent").unwrap_err().is_missing());
    }

    #[test]
    fn upper_file_shadows_lower_directory() {
        let mut mount = Mount::new(Codec::Cp932);
        mount.push(mem(&[(b"a/b.txt", b"inner")]));
        mount.push(mem(&[(b"a", b"file")]));
        let a = LookupKey::new(b"a", Codec::Cp932).unwrap();
        let diag = mount.list(&a).unwrap_err();
        assert_eq!(diag.code, yu_log::code::vfs::NOT_DIR);
        assert_eq!(mount.open_path(b"a").unwrap(), b"file");
    }

    #[test]
    fn upper_directory_shadows_lower_file() {
        let mut mount = Mount::new(Codec::Cp932);
        mount.push(mem(&[(b"a", b"file")]));
        mount.push(mem(&[(b"a/b.txt", b"inner")]));
        let a = LookupKey::new(b"a", Codec::Cp932).unwrap();
        let entries = mount.list(&a).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, b"b.txt");
    }
}
