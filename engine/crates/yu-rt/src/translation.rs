use rustc_hash::{FxHashMap, FxHashSet};

use crate::value::Value;
use yu_format::scenario::UnitKind;

#[must_use]
pub fn normalize_scenario_path(path: &str) -> String {
    let mut out = path.replace('\\', "/").to_ascii_lowercase();
    while let Some(rest) = out.strip_prefix("./") {
        out = rest.to_string();
    }
    while out.starts_with('/') {
        out.remove(0);
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ScenarioKey {
    pub file: String,

    pub line: u32,
}

impl ScenarioKey {
    #[must_use]
    pub fn new(file: &str, line: u32) -> Self {
        Self {
            file: normalize_scenario_path(file),
            line,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScenarioUnit {
    pub seq: u32,
    pub kind: UnitKind,

    pub name: Vec<u8>,

    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CallArg {
    pub arg: u32,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiteralSegment {
    pub segment: u32,
    pub bytes: Vec<u8>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TranslationStats {
    pub word_hits: u64,
    pub word_misses: u64,
    pub scenario_line_hits: u64,
    pub scenario_line_misses: u64,
    pub scenario_units: u64,
    pub scenario_rewrite_errors: u64,
    pub call_hits: u64,
    pub call_misses: u64,
    pub literal_hits: u64,
    pub literal_misses: u64,
}

#[derive(Clone, Debug, Default)]
pub struct TranslationTable {
    words: FxHashMap<(u32, u32), Vec<u8>>,
    scenarios: FxHashMap<ScenarioKey, Vec<ScenarioUnit>>,

    scenario_files: FxHashSet<String>,
    calls: FxHashMap<(u32, u32), Vec<CallArg>>,

    literals: FxHashMap<(u32, u32), Vec<(u16, Vec<LiteralSegment>)>>,
    literal_windows: usize,
    stats: TranslationStats,
}

impl TranslationTable {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.words.is_empty() && self.scenarios.is_empty() && self.calls.is_empty() && self.literals.is_empty()
    }

    #[must_use]
    pub fn word_count(&self) -> usize {
        self.words.len()
    }

    #[must_use]
    pub fn scenario_count(&self) -> usize {
        self.scenarios.len()
    }

    #[must_use]
    pub fn call_count(&self) -> usize {
        self.calls.len()
    }

    #[must_use]
    pub fn literal_count(&self) -> usize {
        self.literal_windows
    }

    pub fn insert_word(&mut self, script_id: u32, pc: u32, bytes: Vec<u8>) {
        if !bytes.is_empty() {
            self.words.insert((script_id, pc), bytes);
        }
    }

    pub fn insert_scenario(&mut self, file: &str, line: u32, units: Vec<ScenarioUnit>) {
        if !units.is_empty() {
            let key = ScenarioKey::new(file, line);
            self.scenario_files.insert(key.file.clone());
            self.scenarios.insert(key, units);
        }
    }

    pub fn insert_call(&mut self, script_id: u32, pc: u32, arg: u32, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        let entries = self.calls.entry((script_id, pc)).or_default();
        if let Some(existing) = entries.iter_mut().find(|entry| entry.arg == arg) {
            existing.bytes = bytes;
        } else {
            entries.push(CallArg { arg, bytes });
            entries.sort_by_key(|entry| entry.arg);
        }
    }

    pub fn insert_literal(&mut self, script_id: u32, pc: u32, window: u16, segment: u32, bytes: Vec<u8>) {
        if bytes.is_empty() {
            return;
        }
        let windows = self.literals.entry((script_id, pc)).or_default();
        let index = windows.binary_search_by_key(&window, |(i, _)| *i).unwrap_or_else(|i| {
            windows.insert(i, (window, Vec::new()));
            self.literal_windows += 1;
            i
        });
        let entries = &mut windows[index].1;
        if let Some(existing) = entries.iter_mut().find(|entry| entry.segment == segment) {
            existing.bytes = bytes;
        } else {
            entries.push(LiteralSegment { segment, bytes });
            entries.sort_by_key(|entry| entry.segment);
        }
    }

    #[must_use]
    pub fn literals_for(&self, script_id: u32, pc: u32) -> Vec<(u16, Vec<LiteralSegment>)> {
        self.literal_slice(script_id, pc).to_vec()
    }

    pub(crate) fn literal_slice(&self, script_id: u32, pc: u32) -> &[(u16, Vec<LiteralSegment>)] {
        self.literals
            .get(&(script_id, pc))
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    pub fn lookup_literals(&mut self, script_id: u32, pc: u32, window: u16) -> Option<Vec<LiteralSegment>> {
        let windows = self.literal_slice(script_id, pc);
        let i = windows.binary_search_by_key(&window, |(i, _)| *i).ok()?;
        Some(windows[i].1.clone())
    }

    #[must_use]
    pub fn has_literals(&self, script_id: u32, pc: u32) -> bool {
        self.literals.contains_key(&(script_id, pc))
    }

    #[must_use]
    pub fn has_call(&self, script_id: u32, pc: u32) -> bool {
        self.calls.contains_key(&(script_id, pc))
    }

    pub fn note_literal_rewrite(&mut self, applied: usize, missing: usize) {
        self.stats.literal_hits += applied as u64;
        self.stats.literal_misses += missing as u64;
    }

    pub fn lookup_word(&mut self, script_id: u32, pc: u32) -> Option<Vec<u8>> {
        match self.words.get(&(script_id, pc)) {
            Some(bytes) => {
                self.stats.word_hits += 1;
                Some(bytes.clone())
            }
            None => {
                self.stats.word_misses += 1;
                None
            }
        }
    }

    pub fn lookup_scenario(&mut self, file: &str, line: u32) -> Option<Vec<ScenarioUnit>> {
        let key = ScenarioKey::new(file, line);
        if !self.scenario_files.contains(&key.file) {
            return None;
        }
        match self.scenarios.get(&key) {
            Some(units) => {
                self.stats.scenario_line_hits += 1;
                self.stats.scenario_units += units.len() as u64;
                Some(units.clone())
            }
            None => {
                self.stats.scenario_line_misses += 1;
                None
            }
        }
    }

    pub fn lookup_call(&mut self, script_id: u32, pc: u32) -> Option<Vec<CallArg>> {
        self.calls.get(&(script_id, pc)).cloned()
    }

    pub fn note_rewrite_error(&mut self) {
        self.stats.scenario_rewrite_errors += 1;
    }

    #[must_use]
    pub fn stats(&self) -> TranslationStats {
        self.stats
    }

    pub fn translate_call_arg(&mut self, script_id: u32, pc: u32, arg: u32, value: Value) -> Value {
        let Some(entries) = self.calls.get(&(script_id, pc)) else {
            return value;
        };
        let Some(entry) = entries.iter().find(|entry| entry.arg == arg) else {
            self.stats.call_misses += 1;
            return value;
        };
        match value {
            Value::Str(_) => {
                self.stats.call_hits += 1;
                Value::Str(entry.bytes.clone())
            }
            other => {
                self.stats.call_misses += 1;
                other
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_scenario_paths() {
        assert_eq!(normalize_scenario_path("scenario\\Foo.TXT"), "scenario/foo.txt");
        assert_eq!(normalize_scenario_path("./scenario/foo.txt"), "scenario/foo.txt");
        assert_eq!(normalize_scenario_path("/scenario/foo.txt"), "scenario/foo.txt");
    }

    #[test]
    fn literals_are_indexed_by_site_window_and_segment() {
        let mut t = TranslationTable::default();
        t.insert_literal(5, 6, 1, 1, b"a".to_vec());
        t.insert_literal(5, 6, 1, 0, b"b".to_vec());
        t.insert_literal(5, 6, 0, 0, b"c".to_vec());
        t.insert_literal(5, 6, 1, 0, b"d".to_vec());
        t.insert_literal(5, 7, 1, 0, b"e".to_vec());
        t.insert_literal(6, 6, 1, 0, vec![]);
        assert_eq!(t.literal_count(), 3);
        assert!(!t.has_literals(6, 6));
        assert!(t.lookup_literals(5, 7, 0).is_none());
        assert_eq!(t.lookup_literals(5, 7, 1).unwrap()[0].bytes, b"e");
        let windows = t.literal_slice(5, 6);
        assert_eq!(windows.len(), 2);
        assert_eq!(windows[0].1[0].bytes, b"c");
        assert_eq!(windows[1].1[0].bytes, b"d");
        assert_eq!(windows[1].1[1].bytes, b"a");
    }

    #[test]
    fn word_lookup_counts_hits_and_misses() {
        let mut table = TranslationTable::default();
        table.insert_word(3, 9, b"ok".to_vec());
        assert_eq!(table.lookup_word(3, 9), Some(b"ok".to_vec()));
        assert_eq!(table.lookup_word(3, 10), None);
        let stats = table.stats();
        assert_eq!(stats.word_hits, 1);
        assert_eq!(stats.word_misses, 1);
    }

    #[test]
    fn scenario_lookup_is_path_and_line_exact() {
        let mut table = TranslationTable::default();
        table.insert_scenario(
            "scenario\\A.txt",
            2,
            vec![ScenarioUnit {
                seq: 0,
                kind: UnitKind::Text,
                name: Vec::new(),
                bytes: b"hi".to_vec(),
            }],
        );
        assert!(table.lookup_scenario("scenario/a.txt", 2).is_some());
        assert!(table.lookup_scenario("scenario/a.txt", 1).is_none());
        assert!(table.lookup_scenario("scenario/b.txt", 2).is_none());
    }

    #[test]
    fn call_translation_replaces_only_strings_and_known_args() {
        let mut table = TranslationTable::default();
        table.insert_call(5, 12, 0, b"name".to_vec());
        assert_eq!(
            table.translate_call_arg(5, 12, 0, Value::Str(b"old".to_vec())),
            Value::Str(b"name".to_vec())
        );
        assert_eq!(table.translate_call_arg(5, 12, 0, Value::Int(1)), Value::Int(1));
        assert_eq!(
            table.translate_call_arg(5, 12, 7, Value::Str(b"x".to_vec())),
            Value::Str(b"x".to_vec())
        );
        let stats = table.stats();
        assert_eq!(stats.call_hits, 1);
        assert_eq!(stats.call_misses, 2);
    }
}
