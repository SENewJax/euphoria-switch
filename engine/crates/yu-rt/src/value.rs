use yu_log::Boundary;

use crate::code;
use crate::diag;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VarSpace {
    At,

    Dollar,

    LegacyNum,

    LegacyStr,

    Other(u8),
}

impl VarSpace {
    pub const fn from_prefix(b: u8) -> Self {
        match b {
            0x40 => VarSpace::At,
            0x24 => VarSpace::Dollar,
            0x23 => VarSpace::LegacyStr,
            0x60 => VarSpace::LegacyNum,
            other => VarSpace::Other(other),
        }
    }

    pub const fn for_elem(ty: ElemType) -> Self {
        match ty {
            ElemType::Int | ElemType::Float => VarSpace::At,
            ElemType::Str => VarSpace::Dollar,
        }
    }

    pub const fn is_legacy(self) -> bool {
        matches!(self, VarSpace::LegacyNum | VarSpace::LegacyStr)
    }

    pub const fn prefix(self) -> u8 {
        match self {
            VarSpace::At => 0x40,
            VarSpace::Dollar => 0x24,
            VarSpace::LegacyStr => 0x23,
            VarSpace::LegacyNum => 0x60,
            VarSpace::Other(b) => b,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct VarRef {
    pub space: VarSpace,
    pub id: u16,
}

impl VarRef {
    pub const fn new(space: VarSpace, id: u16) -> Self {
        Self { space, id }
    }

    pub fn display(&self) -> String {
        format!("{}{}", self.space.prefix() as char, self.id)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElemType {
    Int,
    Float,
    Str,
}

impl ElemType {
    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(ElemType::Int),
            2 => Some(ElemType::Float),
            3 => Some(ElemType::Str),
            _ => None,
        }
    }

    pub const fn default_value(self) -> Value {
        match self {
            ElemType::Int => Value::Int(0),
            ElemType::Float => Value::Float(0.0),
            ElemType::Str => Value::Str(Vec::new()),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            ElemType::Int => "INT",
            ElemType::Float => "FLT",
            ElemType::Str => "STR",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Int(i64),
    Float(f64),
    Str(Vec<u8>),
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Int(_) => "INT",
            Value::Float(_) => "FLT",
            Value::Str(_) => "STR",
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(v) => Some(*v),
            _ => None,
        }
    }

    #[must_use]
    pub fn to_int_lossy(&self) -> i64 {
        match coerce_to(ElemType::Int, self) {
            Value::Int(v) => v,
            _ => 0,
        }
    }

    pub fn to_int_param(&self) -> Result<i64, yu_log::Diag> {
        match self {
            Value::Int(v) => Ok(*v),
            Value::Float(v) => Ok(*v as i64),
            Value::Str(_) => Err(diag::fatal(
                code::rt::VAR_TYPE,
                Boundary::Script,
                format!("整数参数收到 {}", self.type_name()),
            )),
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(v) => Some(*v as f64),
            Value::Float(v) => Some(*v),
            Value::Str(_) => None,
        }
    }

    pub fn truthy(&self) -> Result<bool, yu_log::Diag> {
        match self {
            Value::Int(v) => Ok(*v != 0),
            Value::Float(v) => Ok(*v != 0.0),
            Value::Str(_) => Err(diag::unimplemented(
                code::rt::UNDETERMINED,
                Boundary::Script,
                "string truthiness semantics are not evidenced (the manual only defines numeric/string comparison; DIV-RT-002)",
            )),
        }
    }

    pub fn to_event_repr(&self) -> String {
        match self {
            Value::Int(v) => v.to_string(),
            Value::Float(v) => format_float(*v),
            Value::Str(bytes) => format!("{:?}", String::from_utf8_lossy(bytes)),
        }
    }

    pub fn add(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Str(a), Value::Str(b)) => {
                let mut v = Vec::with_capacity(a.len() + b.len());
                v.extend_from_slice(a);
                v.extend_from_slice(b);
                Ok(Value::Str(v))
            }
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_add(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(b)) => Ok(Value::Float(a + b)),
                _ => Err(type_mix("+", self, rhs)),
            },
        }
    }

    pub fn sub(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_sub(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(b)) => Ok(Value::Float(a - b)),
                _ => Err(type_mix("-", self, rhs)),
            },
        }
    }

    pub fn mul(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_mul(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(b)) => Ok(Value::Float(a * b)),
                _ => Err(type_mix("*", self, rhs)),
            },
        }
    }

    pub fn div(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(_), Value::Int(0)) => Ok(Value::Int(0)),
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_div(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(0.0)) => Ok(Value::Float(a)),
                (Some(a), Some(b)) => Ok(Value::Float(a / b)),
                _ => Err(type_mix("/", self, rhs)),
            },
        }
    }

    pub fn rem(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(_), Value::Int(0)) => Ok(Value::Int(0)),
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a.wrapping_rem(*b))),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(0.0)) => Ok(Value::Float(a)),
                (Some(a), Some(b)) => Ok(Value::Float(a % b)),
                _ => Err(type_mix("%", self, rhs)),
            },
        }
    }

    pub fn eq(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        match (self, rhs) {
            (Value::Str(a), Value::Str(b)) => Ok(a == b),
            (Value::Int(a), Value::Int(b)) => Ok(a == b),
            (Value::Float(a), Value::Float(b)) => Ok(a == b),
            _ => match (self.as_f64(), rhs.as_f64()) {
                (Some(a), Some(b)) => Ok(a == b),
                _ => Err(type_mix("==", self, rhs)),
            },
        }
    }

    pub fn ne(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(!self.eq(rhs)?)
    }

    fn ordering_number(&self) -> f64 {
        match self {
            Value::Int(v) => *v as f64,
            Value::Float(v) => *v,
            Value::Str(_) => 0.0,
        }
    }

    fn cmp(&self, rhs: &Value) -> Result<std::cmp::Ordering, yu_log::Diag> {
        let (a, b) = (self.ordering_number(), rhs.ordering_number());
        Ok(match a.partial_cmp(&b) {
            Some(o) => o,
            None => std::cmp::Ordering::Greater,
        })
    }

    pub fn lt(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(self.cmp(rhs)? == std::cmp::Ordering::Less)
    }
    pub fn le(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(self.cmp(rhs)? != std::cmp::Ordering::Greater)
    }
    pub fn gt(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(self.cmp(rhs)? == std::cmp::Ordering::Greater)
    }
    pub fn ge(&self, rhs: &Value) -> Result<bool, yu_log::Diag> {
        Ok(self.cmp(rhs)? != std::cmp::Ordering::Less)
    }

    pub fn bitand(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a & b)),
            _ => Err(type_mix("&", self, rhs)),
        }
    }
    pub fn bitor(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a | b)),
            _ => Err(type_mix("|", self, rhs)),
        }
    }
    pub fn bitxor(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        match (self, rhs) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(a ^ b)),
            _ => Err(type_mix("^", self, rhs)),
        }
    }

    pub fn logand(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        Ok(Value::Int((self.truthy()? && rhs.truthy()?) as i64))
    }
    pub fn logor(&self, rhs: &Value) -> Result<Value, yu_log::Diag> {
        Ok(Value::Int((self.truthy()? || rhs.truthy()?) as i64))
    }

    pub fn neg(&self) -> Result<Value, yu_log::Diag> {
        match self {
            Value::Int(v) => Ok(Value::Int(v.wrapping_neg())),
            Value::Float(v) => Ok(Value::Float(-v)),
            Value::Str(_) => Err(type_mix("unary -", self, self)),
        }
    }

    pub fn cast_to_str(&self) -> Result<Value, yu_log::Diag> {
        Ok(match self {
            Value::Str(_) => self.clone(),
            Value::Int(v) => Value::Str(v.to_string().into_bytes()),
            Value::Float(v) => Value::Str(format!("{v:.6}").into_bytes()),
        })
    }

    pub fn cast_to_int(&self) -> Result<Value, yu_log::Diag> {
        match self {
            Value::Int(_) => Ok(self.clone()),
            Value::Float(v) => Ok(Value::Int(*v as i64)),
            Value::Str(bytes) => {
                let text = String::from_utf8_lossy(bytes);
                let t = text.trim();

                if t.is_empty() {
                    return Ok(Value::Int(0));
                }
                let parsed = if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
                    i64::from_str_radix(hex, 16).ok()
                } else if t.contains('.') {
                    t.parse::<f64>().ok().map(|v| v as i64)
                } else {
                    t.parse::<i64>().ok()
                };
                match parsed {
                    Some(v) => Ok(Value::Int(v)),
                    None => Err(diag::unimplemented(
                        code::rt::UNDETERMINED,
                        Boundary::Script,
                        format!("string-to-number conversion failed: {t:?} (manual: β version uncertain; DIV-RT-002)"),
                    )),
                }
            }
        }
    }
}

fn format_float(v: f64) -> String {
    if v.is_nan() {
        "nan".to_string()
    } else if v.is_infinite() {
        if v > 0.0 {
            "inf".to_string()
        } else {
            "-inf".to_string()
        }
    } else if v == v.trunc() && v.abs() < 1e15 {
        format!("{v:.1}")
    } else {
        format!("{v:?}")
    }
}

fn type_mix(op: &str, a: &Value, b: &Value) -> yu_log::Diag {
    fn show(value: &Value) -> String {
        match value {
            Value::Int(v) => v.to_string(),
            Value::Float(v) => format!("{v:?}"),
            Value::Str(bytes) => {
                let head = &bytes[..bytes.len().min(32)];
                let text: String = head
                    .iter()
                    .map(|&b| if (0x20..0x7F).contains(&b) { b as char } else { '.' })
                    .collect();
                format!("STR(len={} \"{}\")", bytes.len(), text)
            }
        }
    }
    diag::unimplemented(
        code::rt::VAR_TYPE,
        Boundary::Script,
        format!(
            "{op} operand types are unsupported: {} {op} {} (engine load-time conversion details not evidenced; DIV-RT-002)",
            show(a),
            show(b)
        ),
    )
}

#[derive(Debug)]
enum SearchIndex {
    Str(rustc_hash::FxHashMap<Box<[u8]>, usize>),
    Int(rustc_hash::FxHashMap<i64, usize>),
}

#[derive(Debug)]
pub struct VarSlot {
    pub ty: ElemType,
    pub dims: Vec<usize>,
    pub data: Vec<Value>,
    search_hits: u16,
    search_index: Option<Box<SearchIndex>>,
}

impl Clone for VarSlot {
    fn clone(&self) -> Self {
        Self {
            ty: self.ty,
            dims: self.dims.clone(),
            data: self.data.clone(),
            search_hits: 0,
            search_index: None,
        }
    }
}

impl PartialEq for VarSlot {
    fn eq(&self, other: &Self) -> bool {
        self.ty == other.ty && self.dims == other.dims && self.data == other.data
    }
}

impl VarSlot {
    pub fn new(ty: ElemType, dims: &[usize], init: &Value) -> Self {
        let n = element_count(dims);

        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(coerce_to(ty, init));
        }
        Self {
            ty,
            dims: dims.to_vec(),
            data,
            search_hits: 0,
            search_index: None,
        }
    }

    pub fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }

    #[inline]
    fn invalidate_search(&mut self) {
        self.search_hits = 0;
        self.search_index = None;
    }

    fn ensure_str_index(&mut self) -> Option<&rustc_hash::FxHashMap<Box<[u8]>, usize>> {
        if self.search_index.is_none() {
            if self.data.len() < 16 {
                return None;
            }
            self.search_hits = self.search_hits.saturating_add(1);
            if self.search_hits < 4 {
                return None;
            }
            let mut map = rustc_hash::FxHashMap::with_capacity_and_hasher(self.data.len(), Default::default());
            for (index, value) in self.data.iter().enumerate() {
                if let Value::Str(bytes) = value {
                    if !map.contains_key(bytes.as_slice()) {
                        map.insert(bytes.as_slice().into(), index);
                    }
                }
            }
            self.search_index = Some(Box::new(SearchIndex::Str(map)));
        }
        match self.search_index.as_deref() {
            Some(SearchIndex::Str(map)) => Some(map),
            _ => None,
        }
    }

    fn ensure_int_index(&mut self) -> Option<&rustc_hash::FxHashMap<i64, usize>> {
        if self.search_index.is_none() {
            if self.data.len() < 16 {
                return None;
            }
            self.search_hits = self.search_hits.saturating_add(1);
            if self.search_hits < 4 {
                return None;
            }
            let mut map = rustc_hash::FxHashMap::with_capacity_and_hasher(self.data.len(), Default::default());
            for (index, value) in self.data.iter().enumerate() {
                if let Value::Int(v) = value {
                    map.entry(*v).or_insert(index);
                }
            }
            self.search_index = Some(Box::new(SearchIndex::Int(map)));
        }
        match self.search_index.as_deref() {
            Some(SearchIndex::Int(map)) => Some(map),
            _ => None,
        }
    }
}

fn trunc_f64_to_i64(f: f64) -> i64 {
    const TWO63: f64 = 9_223_372_036_854_775_808.0;
    if f.is_finite() && f < TWO63 && f >= -TWO63 {
        f as i64
    } else {
        i64::MIN
    }
}

fn coerce_to(ty: ElemType, v: &Value) -> Value {
    match (ty, v) {
        (ElemType::Int, Value::Int(i)) => Value::Int(*i),
        (ElemType::Int, Value::Float(f)) => Value::Int(trunc_f64_to_i64(*f)),
        (ElemType::Int, Value::Str(s)) => {
            let t = String::from_utf8_lossy(s);
            Value::Int(t.trim().parse::<i64>().unwrap_or(0))
        }
        (ElemType::Float, Value::Int(i)) => Value::Float(*i as f64),
        (ElemType::Float, Value::Float(f)) => Value::Float(*f),
        (ElemType::Float, Value::Str(s)) => {
            let t = String::from_utf8_lossy(s);
            Value::Float(t.trim().parse::<f64>().unwrap_or(0.0))
        }
        (ElemType::Str, Value::Str(s)) => Value::Str(s.clone()),
        (ElemType::Str, Value::Int(i)) => Value::Str(i.to_string().into_bytes()),
        (ElemType::Str, Value::Float(f)) => Value::Str(format!("{f:.6}").into_bytes()),
    }
}

fn coerce_to_owned(ty: ElemType, v: Value) -> Value {
    match (ty, v) {
        (ElemType::Int, Value::Int(i)) => Value::Int(i),
        (ElemType::Int, Value::Float(f)) => Value::Int(trunc_f64_to_i64(f)),
        (ElemType::Int, Value::Str(s)) => {
            let t = String::from_utf8_lossy(&s);

            Value::Int(t.trim().parse::<i64>().unwrap_or(0))
        }
        (ElemType::Float, Value::Int(i)) => Value::Float(i as f64),
        (ElemType::Float, Value::Float(f)) => Value::Float(f),
        (ElemType::Float, Value::Str(s)) => {
            let t = String::from_utf8_lossy(&s);

            Value::Float(t.trim().parse::<f64>().unwrap_or(0.0))
        }
        (ElemType::Str, Value::Str(s)) => Value::Str(s),
        (ElemType::Str, Value::Int(i)) => Value::Str(i.to_string().into_bytes()),
        (ElemType::Str, Value::Float(f)) => Value::Str(format!("{f:.6}").into_bytes()),
    }
}

fn element_count(dims: &[usize]) -> usize {
    if dims.is_empty() {
        1
    } else {
        const MAX_ELEMS: usize = 1 << 26;
        dims.iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .filter(|n| *n <= MAX_ELEMS)
            .unwrap_or(MAX_ELEMS)
    }
}

pub fn linear_offset(dims: &[usize], indices: &[i64]) -> Result<usize, yu_log::Diag> {
    linear_offset_for(None, dims, indices)
}

fn array_index_bounds_error(
    var: Option<VarRef>,
    k: usize,
    idx: i64,
    dim: usize,
    dims: &[usize],
    negative: bool,
) -> yu_log::Diag {
    let who = var.map(|v| format!("{} ", v.display())).unwrap_or_default();
    let detail = if negative && dim == 0 {
        format!(
            "{who} index [{k}] is negative: {idx} (dims {dims:?}); official 0x4284b9's unsigned comparison underflows and lets it pass when a dim is 0,\
             随后越界读;内核对空数组拒绝越界访问(DIV-RT-002)"
        )
    } else if negative {
        format!(
            "{who} index [{k}] is negative: {idx} (dims {dims:?}); official reports 0x1a202 as an unsigned out-of-bounds\
             (0.495 0x4284b9 cmp/ja;手册「負の値を指定」),本次访问忽略(DIV-RT-002)"
        )
    } else {
        format!(
            "{who} index [{k}]={idx} out of bounds (dimension {k} length {dim}, all dims {dims:?});\
             官方报 0x1a202 并走脚本错误路径,本次访问忽略(DIV-RT-002)"
        )
    };
    diag::recoverable(code::rt::VAR_SHAPE, Boundary::Script, detail)
}

pub fn linear_offset_for(var: Option<VarRef>, dims: &[usize], indices: &[i64]) -> Result<usize, yu_log::Diag> {
    if indices.len() != dims.len() {
        return Err(diag::fatal(
            code::rt::VAR_SHAPE,
            Boundary::Script,
            format!(
                "array dimension mismatch: target has {} dimensions, got {} indices",
                dims.len(),
                indices.len()
            ),
        ));
    }
    let mut flat: usize = 0;
    for (k, (&dim, &idx)) in dims.iter().zip(indices.iter()).enumerate() {
        if idx < 0 {
            return Err(array_index_bounds_error(var, k, idx, dim, dims, true));
        }
        let idx = idx as usize;
        if idx >= dim {
            return Err(array_index_bounds_error(var, k, idx as i64, dim, dims, false));
        }
        flat = flat * dim + idx;
    }
    Ok(flat)
}

pub fn linear_offset_prefix_for(var: Option<VarRef>, dims: &[usize], indices: &[i64]) -> Result<usize, yu_log::Diag> {
    if indices.len() > dims.len() {
        return Err(diag::fatal(
            code::rt::VAR_SHAPE,
            Boundary::Script,
            format!(
                "array dimension mismatch: target has {} dimensions, got {} indices",
                dims.len(),
                indices.len()
            ),
        ));
    }
    let mut flat: usize = 0;
    for (k, &idx) in indices.iter().enumerate() {
        let dim = dims[k];
        if idx < 0 {
            return Err(array_index_bounds_error(var, k, idx, dim, dims, true));
        }
        let idx = idx as usize;
        if idx >= dim {
            return Err(array_index_bounds_error(var, k, idx as i64, dim, dims, false));
        }
        flat = flat * dim + idx;
    }
    Ok(flat)
}

#[derive(Clone, Debug, Default)]
pub struct VariableStore {
    dense: [Vec<Option<Box<VarSlot>>>; 2],

    overflow: rustc_hash::FxHashMap<(VarSpace, u16), VarSlot>,

    generation: u64,

    pub partial_index: bool,
}

const DENSE_CAP: usize = u16::MAX as usize + 1;

#[inline]
fn int_compound_op(op: u8, cur: i64, rhs: i64) -> Option<i64> {
    Some(match op {
        0 => rhs,
        1 => cur.wrapping_add(rhs),
        2 => cur.wrapping_sub(rhs),
        3 => cur.wrapping_mul(rhs),
        4 => {
            if rhs == 0 {
                0
            } else {
                cur.wrapping_div(rhs)
            }
        }
        5 => {
            if rhs == 0 {
                0
            } else {
                cur.wrapping_rem(rhs)
            }
        }
        6 => cur & rhs,
        7 => cur | rhs,
        8 => cur ^ rhs,
        _ => return None,
    })
}

#[inline]
fn dense_index(space: VarSpace) -> usize {
    match space {
        VarSpace::Dollar | VarSpace::LegacyStr => 1,
        _ => 0,
    }
}

impl VariableStore {
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn cell(&self, r: VarRef) -> Option<&VarSlot> {
        let index = usize::from(r.id);
        if index >= DENSE_CAP {
            return self.overflow.get(&(r.space, r.id));
        }
        self.dense[dense_index(r.space)].get(index).and_then(Option::as_deref)
    }

    #[inline]
    fn cell_mut(&mut self, r: VarRef) -> Option<&mut VarSlot> {
        let index = usize::from(r.id);
        if index >= DENSE_CAP {
            return self.overflow.get_mut(&(r.space, r.id));
        }
        self.dense[dense_index(r.space)]
            .get_mut(index)
            .and_then(Option::as_deref_mut)
    }

    pub fn is_declared(&self, r: VarRef) -> bool {
        self.cell(r).is_some()
    }

    #[inline]
    pub fn scalar_int(&self, r: VarRef) -> Option<i64> {
        let slot = self.cell(r)?;
        if !slot.is_scalar() {
            return None;
        }
        match slot.data.first() {
            Some(Value::Int(v)) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn scalar_str(&self, r: VarRef) -> Option<&[u8]> {
        let slot = self.cell(r)?;
        if !slot.is_scalar() {
            return None;
        }
        match slot.data.first() {
            Some(Value::Str(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn array_int_1d(&self, r: VarRef, idx: i64) -> Option<i64> {
        let slot = self.cell(r)?;
        if slot.dims.len() != 1 || idx < 0 {
            return None;
        }
        let i = idx as usize;
        if i >= slot.dims[0] {
            return None;
        }
        match slot.data.get(i) {
            Some(Value::Int(v)) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn array_int_2d(&self, r: VarRef, i0: i64, i1: i64) -> Option<i64> {
        let slot = self.cell(r)?;
        if slot.dims.len() != 2 || i0 < 0 || i1 < 0 {
            return None;
        }
        let d0 = slot.dims[0];
        let d1 = slot.dims[1];
        let u0 = i0 as usize;
        let u1 = i1 as usize;
        if u0 >= d0 || u1 >= d1 {
            return None;
        }
        match slot.data.get(u0 * d1 + u1) {
            Some(Value::Int(v)) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn array_int_nd(&self, r: VarRef, indices: &[i64]) -> Option<i64> {
        let slot = self.cell(r)?;
        if slot.dims.len() != indices.len() {
            return None;
        }
        let mut flat = 0usize;
        for (&dim, &idx) in slot.dims.iter().zip(indices.iter()) {
            if idx < 0 {
                return None;
            }
            let u = idx as usize;
            if u >= dim {
                return None;
            }
            flat = flat * dim + u;
        }
        match slot.data.get(flat) {
            Some(Value::Int(v)) => Some(*v),
            _ => None,
        }
    }

    #[inline]
    pub fn array_str_1d(&self, r: VarRef, idx: i64) -> Option<&[u8]> {
        let slot = self.cell(r)?;
        if slot.dims.len() != 1 || idx < 0 {
            return None;
        }
        let i = idx as usize;
        if i >= slot.dims[0] {
            return None;
        }
        match slot.data.get(i) {
            Some(Value::Str(v)) => Some(v.as_slice()),
            _ => None,
        }
    }

    #[inline]
    pub fn write_scalar_int_op(&mut self, r: VarRef, op: u8, rhs: i64) -> bool {
        let Some(slot) = self.cell_mut(r) else {
            return false;
        };
        if !slot.is_scalar() || slot.ty != ElemType::Int {
            return false;
        }
        let next = if op == 0 {
            rhs
        } else {
            let Some(Value::Int(cur)) = slot.data.first() else {
                return false;
            };
            let Some(v) = int_compound_op(op, *cur, rhs) else {
                return false;
            };
            v
        };
        slot.data[0] = Value::Int(next);
        self.bump();
        true
    }

    #[inline]
    pub fn write_array_int_op(&mut self, r: VarRef, indices: &[i64], op: u8, rhs: i64) -> bool {
        let Some(slot) = self.cell_mut(r) else {
            return false;
        };
        if slot.ty != ElemType::Int || slot.dims.len() != indices.len() {
            return false;
        }
        let mut flat = 0usize;
        for (&dim, &idx) in slot.dims.iter().zip(indices.iter()) {
            if idx < 0 {
                return false;
            }
            let u = idx as usize;
            if u >= dim {
                return false;
            }
            flat = flat * dim + u;
        }
        let Some(cell) = slot.data.get_mut(flat) else {
            return false;
        };
        let next = if op == 0 {
            rhs
        } else {
            let Value::Int(cur) = *cell else {
                return false;
            };
            let Some(v) = int_compound_op(op, cur, rhs) else {
                return false;
            };
            v
        };
        *cell = Value::Int(next);
        slot.invalidate_search();
        self.bump();
        true
    }

    pub fn fill_1d_int(&mut self, r: VarRef, start: usize, count: usize, value: i64) -> bool {
        let Some(slot) = self.cell_mut(r) else {
            return false;
        };
        if slot.ty != ElemType::Int || slot.dims.len() != 1 {
            return false;
        }
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        if end > slot.dims[0] || end > slot.data.len() {
            return false;
        }
        for cell in &mut slot.data[start..end] {
            *cell = Value::Int(value);
        }
        slot.invalidate_search();
        self.bump();
        true
    }

    pub fn fill_1d_str(&mut self, r: VarRef, start: usize, count: usize, bytes: &[u8]) -> bool {
        let Some(slot) = self.cell_mut(r) else {
            return false;
        };
        if slot.ty != ElemType::Str || slot.dims.len() != 1 {
            return false;
        }
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        if end > slot.dims[0] || end > slot.data.len() {
            return false;
        }
        for cell in &mut slot.data[start..end] {
            match cell {
                Value::Str(dst) => {
                    dst.clear();
                    dst.extend_from_slice(bytes);
                }
                _ => *cell = Value::Str(bytes.to_vec()),
            }
        }
        slot.invalidate_search();
        self.bump();
        true
    }

    pub fn fill_2d_row_int(&mut self, r: VarRef, row: usize, start: usize, count: usize, value: i64) -> bool {
        let Some(slot) = self.cell_mut(r) else {
            return false;
        };
        if slot.ty != ElemType::Int || slot.dims.len() != 2 {
            return false;
        }
        let (d0, d1) = (slot.dims[0], slot.dims[1]);
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        if row >= d0 || end > d1 {
            return false;
        }
        let base = row * d1;
        if base + end > slot.data.len() {
            return false;
        }
        for cell in &mut slot.data[base + start..base + end] {
            *cell = Value::Int(value);
        }
        slot.invalidate_search();
        self.bump();
        true
    }

    pub fn fill_2d_row_str(&mut self, r: VarRef, row: usize, start: usize, count: usize, bytes: &[u8]) -> bool {
        let Some(slot) = self.cell_mut(r) else {
            return false;
        };
        if slot.ty != ElemType::Str || slot.dims.len() != 2 {
            return false;
        }
        let (d0, d1) = (slot.dims[0], slot.dims[1]);
        let Some(end) = start.checked_add(count) else {
            return false;
        };
        if row >= d0 || end > d1 {
            return false;
        }
        let base = row * d1;
        if base + end > slot.data.len() {
            return false;
        }
        for cell in &mut slot.data[base + start..base + end] {
            match cell {
                Value::Str(dst) => {
                    dst.clear();
                    dst.extend_from_slice(bytes);
                }
                _ => *cell = Value::Str(bytes.to_vec()),
            }
        }
        slot.invalidate_search();
        self.bump();
        true
    }

    #[inline]
    pub fn write_scalar_str(&mut self, r: VarRef, bytes: &[u8]) -> bool {
        let Some(slot) = self.cell_mut(r) else {
            return false;
        };
        if !slot.is_scalar() || slot.ty != ElemType::Str {
            return false;
        }
        match slot.data.first_mut() {
            Some(Value::Str(dst)) => {
                dst.clear();
                dst.extend_from_slice(bytes);
            }
            _ => return false,
        }
        self.bump();
        true
    }

    pub fn copy_scalar_str(&mut self, dst: VarRef, src: VarRef) -> bool {
        let d_table = dense_index(dst.space);
        let s_table = dense_index(src.space);
        let d_idx = usize::from(dst.id);
        let s_idx = usize::from(src.id);
        if d_table != s_table || d_idx >= DENSE_CAP || s_idx >= DENSE_CAP {
            return false;
        }
        let table = &mut self.dense[d_table];
        if d_idx >= table.len() || s_idx >= table.len() {
            return false;
        }
        if d_idx == s_idx {
            let Some(slot) = table[d_idx].as_deref() else {
                return false;
            };
            if !slot.is_scalar() || slot.ty != ElemType::Str {
                return false;
            }
            self.bump();
            return true;
        }
        let (dst_slot, src_slot) = if d_idx < s_idx {
            let (left, right) = table.split_at_mut(s_idx);
            (left[d_idx].as_deref_mut(), right[0].as_deref())
        } else {
            let (left, right) = table.split_at_mut(d_idx);
            (right[0].as_deref_mut(), left[s_idx].as_deref())
        };
        let (Some(dst_slot), Some(src_slot)) = (dst_slot, src_slot) else {
            return false;
        };
        if !dst_slot.is_scalar()
            || dst_slot.ty != ElemType::Str
            || !src_slot.is_scalar()
            || src_slot.ty != ElemType::Str
        {
            return false;
        }
        let Some(Value::Str(src_bytes)) = src_slot.data.first() else {
            return false;
        };
        match dst_slot.data.first_mut() {
            Some(Value::Str(dst_bytes)) => {
                dst_bytes.clear();
                dst_bytes.extend_from_slice(src_bytes);
            }
            _ => return false,
        }
        self.bump();
        true
    }

    #[inline]
    pub fn reset_scalar_int(&mut self, r: VarRef, value: i64) {
        if let Some(slot) = self.cell_mut(r) {
            if slot.ty == ElemType::Int && slot.dims.is_empty() {
                slot.data[0] = Value::Int(value);
                self.bump();
                return;
            }
        }
        self.declare(r, ElemType::Int, &[], &Value::Int(value));
    }

    #[inline]
    pub fn reset_scalar_float(&mut self, r: VarRef, value: f64) {
        if let Some(slot) = self.cell_mut(r) {
            if slot.ty == ElemType::Float && slot.dims.is_empty() {
                slot.data[0] = Value::Float(value);
                self.bump();
                return;
            }
        }
        self.declare(r, ElemType::Float, &[], &Value::Float(value));
    }

    #[inline]
    pub fn reset_scalar_str(&mut self, r: VarRef, bytes: &[u8]) {
        if let Some(slot) = self.cell_mut(r) {
            if slot.ty == ElemType::Str && slot.dims.is_empty() {
                if let Some(Value::Str(dst)) = slot.data.first_mut() {
                    dst.clear();
                    dst.extend_from_slice(bytes);
                    self.bump();
                    return;
                }
            }
        }
        self.declare(r, ElemType::Str, &[], &Value::Str(bytes.to_vec()));
    }

    pub fn reset_scalar_str_from(&mut self, dst: VarRef, src: VarRef) -> bool {
        if self.copy_scalar_str(dst, src) {
            return true;
        }
        let Some(bytes) = self.scalar_str(src).map(|b| b.to_vec()) else {
            return false;
        };
        self.declare(dst, ElemType::Str, &[], &Value::Str(bytes));
        true
    }

    #[inline]
    pub fn search_1d_int(&mut self, r: VarRef, start: usize, needle: i64) -> Option<Option<usize>> {
        let slot = self.cell_mut(r)?;
        if slot.dims.len() != 1 || slot.ty != ElemType::Int {
            return None;
        }
        if let Some(map) = slot.ensure_int_index() {
            return match map.get(&needle) {
                None => Some(None),
                Some(&first) if first >= start => Some(Some(first)),
                Some(_) => {
                    for (index, value) in slot.data.iter().enumerate().skip(start) {
                        if matches!(value, Value::Int(v) if *v == needle) {
                            return Some(Some(index));
                        }
                    }
                    Some(None)
                }
            };
        }
        for (index, value) in slot.data.iter().enumerate().skip(start) {
            if matches!(value, Value::Int(v) if *v == needle) {
                return Some(Some(index));
            }
        }
        Some(None)
    }

    #[inline]
    pub fn search_1d_str(&mut self, r: VarRef, start: usize, needle: &[u8]) -> Option<Option<usize>> {
        let slot = self.cell_mut(r)?;
        if slot.dims.len() != 1 || slot.ty != ElemType::Str {
            return None;
        }
        if let Some(map) = slot.ensure_str_index() {
            return match map.get(needle) {
                None => Some(None),
                Some(&first) if first >= start => Some(Some(first)),
                Some(_) => {
                    for (index, value) in slot.data.iter().enumerate().skip(start) {
                        if matches!(value, Value::Str(b) if b.as_slice() == needle) {
                            return Some(Some(index));
                        }
                    }
                    Some(None)
                }
            };
        }
        for (index, value) in slot.data.iter().enumerate().skip(start) {
            if matches!(value, Value::Str(b) if b.as_slice() == needle) {
                return Some(Some(index));
            }
        }
        Some(None)
    }

    pub fn slot(&self, r: VarRef) -> Option<&VarSlot> {
        self.cell(r)
    }

    #[must_use]
    pub fn find_by_id(&self, id: u16, prefer: VarSpace) -> Option<VarRef> {
        let index = usize::from(id);
        let prefer_str = matches!(prefer, VarSpace::Dollar | VarSpace::LegacyStr);
        let order = if prefer_str { [1usize, 0] } else { [0usize, 1] };
        if index < DENSE_CAP {
            for table in order {
                if self.dense[table].get(index).and_then(Option::as_ref).is_some() {
                    let space = if table == 1 { VarSpace::Dollar } else { VarSpace::At };
                    return Some(VarRef { space, id });
                }
            }
        }
        for table in order {
            let space = if table == 1 { VarSpace::Dollar } else { VarSpace::At };
            if self.overflow.contains_key(&(space, id)) {
                return Some(VarRef { space, id });
            }
        }
        None
    }

    pub fn declare(&mut self, r: VarRef, ty: ElemType, dims: &[usize], init: &Value) {
        let slot = VarSlot::new(ty, dims, init);
        let index = usize::from(r.id);
        if index >= DENSE_CAP {
            self.overflow.insert((r.space, r.id), slot);
        } else {
            let table = &mut self.dense[dense_index(r.space)];
            if table.len() <= index {
                table.resize_with(index + 1, || None);
            }
            table[index] = Some(Box::new(slot));
        }
        self.bump();
    }

    pub fn reset_declared(&mut self, r: VarRef, ty: ElemType, dims: &[usize], init: &Value) {
        if let Some(slot) = self.cell_mut(r) {
            if slot.ty == ty && slot.dims.as_slice() == dims {
                for value in &mut slot.data {
                    *value = coerce_to(ty, init);
                }
                slot.invalidate_search();
                self.bump();
                return;
            }
        }
        self.declare(r, ty, dims, init);
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    fn bump(&mut self) {
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn resize_1d(&mut self, r: VarRef, new_len: usize) -> Result<(), yu_log::Diag> {
        const MAX_ELEMS: usize = 1 << 26;
        if new_len > MAX_ELEMS {
            return Err(diag::fatal(
                code::rt::VAR_SHAPE,
                Boundary::Script,
                format!("DIMSIZE new length {new_len} exceeds the defensive cap {MAX_ELEMS} (malformed script)"),
            ));
        }
        let Some(slot) = self.cell_mut(r) else {
            return Err(diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!("DIMSIZE target not declared: {}", r.display()),
            ));
        };
        if slot.dims.len() != 1 {
            return Err(diag::fatal(
                code::rt::VAR_SHAPE,
                Boundary::Script,
                format!(
                    "DIMSIZE supports one-dimensional arrays only; target has {} dimensions",
                    slot.dims.len()
                ),
            ));
        }
        let old = slot.dims[0];
        if new_len == old {
            return Ok(());
        }
        let ty = slot.ty;
        slot.data.resize(new_len, ty.default_value());
        slot.dims[0] = new_len;
        slot.invalidate_search();
        self.bump();
        Ok(())
    }

    pub fn shift_1d(&mut self, r: VarRef, pos: usize, push: bool) -> Result<(), yu_log::Diag> {
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::unimplemented(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!("PUSH/POP target not declared: {}", r.display()),
            )
        })?;
        if slot.dims.len() != 1 {
            return Err(diag::fatal(
                code::rt::VAR_SHAPE,
                Boundary::Script,
                "PUSH/POP supports one-dimensional arrays only",
            ));
        }
        let n = slot.dims[0];
        if n > 0 {
            let p = pos.min(n - 1);
            if push {
                slot.data[p..n].rotate_right(1);
                slot.data[p] = slot.ty.default_value();
            } else {
                slot.data[p..n].rotate_left(1);
                slot.data[n - 1] = slot.ty.default_value();
            }
        }
        slot.invalidate_search();
        self.bump();
        Ok(())
    }

    pub fn declare_if_absent(&mut self, r: VarRef, ty: ElemType, dims: &[usize], init: &Value) {
        if self.cell(r).is_some() {
            return;
        }
        self.declare(r, ty, dims, init);
    }

    pub fn remove(&mut self, r: VarRef) -> Option<VarSlot> {
        let index = usize::from(r.id);
        let removed = if index >= DENSE_CAP {
            self.overflow.remove(&(r.space, r.id))
        } else {
            let table = &mut self.dense[dense_index(r.space)];
            table.get_mut(index).and_then(Option::take).map(|b| *b)
        };
        if removed.is_some() {
            self.bump();
        }
        removed
    }

    fn flat_offset(partial_index: bool, r: VarRef, dims: &[usize], indices: &[i64]) -> Result<usize, yu_log::Diag> {
        if indices.is_empty() {
            let zeros: smallvec::SmallVec<[i64; 4]> = smallvec::smallvec![0i64; dims.len()];
            linear_offset_for(Some(r), dims, &zeros)
        } else if partial_index && indices.len() < dims.len() {
            linear_offset_prefix_for(Some(r), dims, indices)
        } else {
            linear_offset_for(Some(r), dims, indices)
        }
    }

    pub fn read(&self, r: VarRef, indices: &[i64]) -> Result<Value, yu_log::Diag> {
        self.read_ref(r, indices).cloned()
    }

    pub(crate) fn read_ref(&self, r: VarRef, indices: &[i64]) -> Result<&Value, yu_log::Diag> {
        let slot = self.cell(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "读取未声明变量 {}(引擎错误「変数を初期化しないで使用しようとしました。」;                     声明来自工程 ysv/声明命令)",
                    r.display()
                ),
            )
        })?;
        if slot.is_scalar() && indices.is_empty() {
            return Ok(&slot.data[0]);
        }

        let flat = Self::flat_offset(self.partial_index, r, &slot.dims, indices)?;
        Ok(&slot.data[flat])
    }

    pub fn write(&mut self, r: VarRef, indices: &[i64], value: &Value) -> Result<(), yu_log::Diag> {
        let partial = self.partial_index;
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "write to undeclared variable {} (engine-family error; declare first or use the project's ysv initial values)",
                    r.display()
                ),
            )
        })?;
        let ty = slot.ty;
        if slot.is_scalar() && indices.is_empty() {
            slot.data[0] = coerce_to(ty, value);
            self.bump();
            return Ok(());
        }
        let stored = coerce_to(ty, value);
        let flat = Self::flat_offset(partial, r, &slot.dims, indices)?;
        slot.data[flat] = stored;
        slot.invalidate_search();
        self.bump();
        Ok(())
    }

    pub fn shape(&self, r: VarRef) -> Option<(ElemType, &[usize])> {
        self.cell(r).map(|s| (s.ty, s.dims.as_slice()))
    }

    pub fn write_owned(&mut self, r: VarRef, indices: &[i64], value: Value) -> Result<(), yu_log::Diag> {
        let partial = self.partial_index;
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "write to undeclared variable {} (engine-family error; declare first or use the project's ysv initial values)",
                    r.display()
                ),
            )
        })?;
        let ty = slot.ty;
        if slot.is_scalar() && indices.is_empty() {
            slot.data[0] = coerce_to_owned(ty, value);
            self.bump();
            return Ok(());
        }
        let stored = coerce_to_owned(ty, value);
        let flat = Self::flat_offset(partial, r, &slot.dims, indices)?;
        slot.data[flat] = stored;
        slot.invalidate_search();
        self.bump();
        Ok(())
    }

    pub fn restore_elements(&mut self, r: VarRef, data: Vec<Value>) -> Result<(), yu_log::Diag> {
        let slot = self.cell_mut(r).ok_or_else(|| {
            diag::fatal(
                code::rt::VAR_UNDECLARED,
                Boundary::Script,
                format!(
                    "restore target not declared: {} (manual: declare before loading)",
                    r.display()
                ),
            )
        })?;
        if slot.data.len() != data.len() {
            return Err(diag::fatal(
                code::rt::VAR_SHAPE,
                Boundary::Script,
                format!(
                    "restore element count mismatch: {} slots {} entries, block has {}",
                    r.display(),
                    slot.data.len(),
                    data.len()
                ),
            ));
        }
        slot.data = data;
        slot.invalidate_search();
        self.bump();
        Ok(())
    }

    pub fn search_1d(&mut self, r: VarRef, start: usize, needle: &Value, ty: ElemType) -> Option<usize> {
        match (ty, needle) {
            (ElemType::Str, Value::Str(bytes)) => return self.search_1d_str(r, start, bytes).flatten(),
            (ElemType::Int, Value::Int(v)) => return self.search_1d_int(r, start, *v).flatten(),
            _ => {}
        }
        let slot = self.cell(r)?;
        for (index, value) in slot.data.iter().enumerate().skip(start) {
            let hit = match ty {
                ElemType::Str => {
                    matches!((needle, value), (Value::Str(a), Value::Str(b)) if a == b)
                }
                _ => needle.as_f64() == value.as_f64(),
            };
            if hit {
                return Some(index);
            }
        }
        None
    }

    pub fn iter(&self) -> impl Iterator<Item = (VarRef, &VarSlot)> {
        let mut rows: Vec<(VarSpace, u16, &VarSlot)> = Vec::with_capacity(self.len());
        for (table_index, table) in self.dense.iter().enumerate() {
            let space = if table_index == 1 {
                VarSpace::Dollar
            } else {
                VarSpace::At
            };
            for (id, cell) in table.iter().enumerate() {
                if let Some(slot) = cell.as_deref() {
                    rows.push((space, id as u16, slot));
                }
            }
        }
        for (&(space, id), slot) in &self.overflow {
            rows.push((space, id, slot));
        }
        rows.sort_unstable_by_key(|(space, id, _)| (*space, *id));
        rows.into_iter().map(|(space, id, slot)| (VarRef { space, id }, slot))
    }

    pub fn len(&self) -> usize {
        let dense: usize = self
            .dense
            .iter()
            .map(|table| table.iter().filter(|cell| cell.is_some()).count())
            .sum();
        dense + self.overflow.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cast_empty_string_to_int_is_zero() {
        assert_eq!(Value::Str(Vec::new()).cast_to_int().unwrap(), Value::Int(0));
        assert_eq!(Value::Str(b"  ".to_vec()).cast_to_int().unwrap(), Value::Int(0));
    }

    #[test]
    fn string_ordering_uses_official_numeric_zero() {
        let name = Value::Str(b"\x83\x6c\x83\x93".to_vec());
        assert!(name.lt(&Value::Int(8192)).unwrap());
        assert!(!name.gt(&Value::Int(8192)).unwrap());
        assert!(name.le(&Value::Int(8192)).unwrap());
        assert!(!name.ge(&Value::Int(8192)).unwrap());

        assert!(Value::Int(8192).gt(&name).unwrap());

        let other = Value::Str(b"abc".to_vec());
        assert!(!name.lt(&other).unwrap());
        assert!(name.le(&other).unwrap());
        assert!(name.ge(&other).unwrap());
    }

    #[test]
    fn row_major_last_dim_fastest() {
        let dims = [2, 3];
        assert_eq!(linear_offset(&dims, &[0, 0]).unwrap(), 0);
        assert_eq!(linear_offset(&dims, &[0, 2]).unwrap(), 2);
        assert_eq!(linear_offset(&dims, &[1, 0]).unwrap(), 3);
        assert_eq!(linear_offset(&dims, &[1, 2]).unwrap(), 5);
    }

    #[test]
    fn prefix_index_uses_provided_rank() {
        let dims = [256, 256];
        assert_eq!(linear_offset_prefix_for(None, &dims, &[129]).unwrap(), 129);
        assert_eq!(linear_offset_prefix_for(None, &dims, &[129, 0]).unwrap(), 129 * 256);
        assert_eq!(linear_offset_prefix_for(None, &dims, &[1, 2]).unwrap(), 256 + 2);
        assert!(linear_offset_prefix_for(None, &dims, &[256]).is_err());
    }

    #[test]
    fn partial_index_store_is_opt_in() {
        let mut store = VariableStore::new();
        let r = VarRef::new(VarSpace::At, 1177);
        store.declare(r, ElemType::Int, &[256, 256], &Value::Int(0));

        assert!(store.write(r, &[129], &Value::Int(2)).is_err());
        store.partial_index = true;
        store.write(r, &[129], &Value::Int(2)).unwrap();
        assert_eq!(store.read(r, &[129]).unwrap(), Value::Int(2));
        assert_eq!(store.read(r, &[129, 0]).unwrap(), Value::Int(0));
        assert_eq!(store.read(r, &[0, 129]).unwrap(), Value::Int(2));
    }

    #[test]
    fn array_write_fills_scalar_and_reads_zero_element() {
        let mut store = VariableStore::new();
        let r = VarRef::new(VarSpace::At, 1000);
        store.declare(r, ElemType::Int, &[10], &Value::Int(0));
        store.write(r, &[3], &Value::Int(7)).unwrap();

        assert_eq!(store.read(r, &[]).unwrap(), Value::Int(0));
        assert_eq!(store.read(r, &[3]).unwrap(), Value::Int(7));
    }

    #[test]
    fn out_of_range_is_fatal() {
        let mut store = VariableStore::new();
        let r = VarRef::new(VarSpace::At, 1001);
        store.declare(r, ElemType::Int, &[2, 2], &Value::Int(0));
        let d = store.write(r, &[2, 0], &Value::Int(1)).unwrap_err();
        assert_eq!(d.code.as_ref(), code::rt::VAR_SHAPE);
    }

    #[test]
    fn negative_index_is_official_bounds_error() {
        let mut store = VariableStore::new();
        let r = VarRef::new(VarSpace::At, 1002);
        store.declare(r, ElemType::Int, &[50], &Value::Int(0));
        let d = store.read(r, &[-1]).unwrap_err();
        assert_eq!(d.code.as_ref(), code::rt::VAR_SHAPE);
        assert_eq!(d.severity, yu_log::Severity::Recoverable);
        assert!(d.detail.contains("0x1a202"), "{d:?}");

        let d = linear_offset_prefix_for(None, &[50], &[-1]).unwrap_err();
        assert_eq!(d.severity, yu_log::Severity::Recoverable);
    }

    #[test]
    fn float_div_zero_keeps_dividend() {
        assert_eq!(Value::Float(5.0).div(&Value::Float(0.0)).unwrap(), Value::Float(5.0));
        assert_eq!(Value::Float(-5.0).div(&Value::Float(0.0)).unwrap(), Value::Float(-5.0));
        assert_eq!(Value::Float(0.0).div(&Value::Float(0.0)).unwrap(), Value::Float(0.0));
    }

    #[test]
    fn string_concat_and_int_div_zero() {
        let a = Value::Str(b"ABC".to_vec());
        let b = Value::Str(b".BMP".to_vec());
        assert_eq!(a.add(&b).unwrap(), Value::Str(b"ABC.BMP".to_vec()));

        assert_eq!(Value::Int(1).div(&Value::Int(0)).unwrap(), Value::Int(0));
        assert_eq!(Value::Int(7).rem(&Value::Int(0)).unwrap(), Value::Int(0));
    }

    #[test]
    fn float_to_string_is_six_decimals() {
        assert_eq!(
            Value::Float(1.5).cast_to_str().unwrap(),
            Value::Str(b"1.500000".to_vec())
        );
        assert_eq!(Value::Int(123).cast_to_str().unwrap(), Value::Str(b"123".to_vec()));
    }

    #[test]
    fn to_int_lossy_truncates_float_toward_zero_and_parses_strings() {
        assert_eq!(Value::Float(3.7).to_int_lossy(), 3);
        assert_eq!(Value::Float(-3.7).to_int_lossy(), -3);
        assert_eq!(Value::Float(0.9).to_int_lossy(), 0);
        assert_eq!(Value::Str(b"42".to_vec()).to_int_lossy(), 42);
        assert_eq!(Value::Str(b" 42 ".to_vec()).to_int_lossy(), 42);
        assert_eq!(Value::Str(b"x".to_vec()).to_int_lossy(), 0);
        assert_eq!(Value::Int(-7).to_int_lossy(), -7);

        assert_eq!(Value::Float(9_223_372_036_854_775_808.0).to_int_lossy(), i64::MIN);
        assert_eq!(Value::Float(-9_223_372_036_854_775_808.0).to_int_lossy(), i64::MIN);
        assert_eq!(Value::Float(f64::INFINITY).to_int_lossy(), i64::MIN);
        assert_eq!(Value::Float(f64::NAN).to_int_lossy(), i64::MIN);
    }

    #[test]
    fn search_1d_index_matches_linear_across_duplicates_and_mutations() {
        let mut store = VariableStore::new();
        let s = VarRef::new(VarSpace::Dollar, 1200);
        store.declare(s, ElemType::Str, &[32], &Value::Str(Vec::new()));
        for i in 0..32usize {
            let label = format!("k{}", i % 10);
            store
                .write_owned(s, &[i as i64], Value::Str(label.into_bytes()))
                .unwrap();
        }
        for _ in 0..8 {
            assert_eq!(store.search_1d_str(s, 0, b"k3"), Some(Some(3)));
            assert_eq!(store.search_1d_str(s, 4, b"k3"), Some(Some(13)));
            assert_eq!(store.search_1d_str(s, 24, b"k3"), Some(None));
            assert_eq!(store.search_1d_str(s, 0, b"missing"), Some(None));
        }
        store.write_owned(s, &[3], Value::Str(b"replaced".to_vec())).unwrap();
        assert_eq!(store.search_1d_str(s, 0, b"k3"), Some(Some(13)));
        assert_eq!(store.search_1d_str(s, 0, b"replaced"), Some(Some(3)));
        store.shift_1d(s, 0, true).unwrap();
        assert_eq!(store.search_1d_str(s, 0, b"replaced"), Some(Some(4)));
        store.resize_1d(s, 4).unwrap();
        assert_eq!(store.search_1d_str(s, 0, b"replaced"), Some(None));
    }

    #[test]
    fn fast_typed_writes_preserve_semantics_and_fallback_on_mismatch() {
        let mut store = VariableStore::new();
        let a = VarRef::new(VarSpace::At, 1000);
        let f = VarRef::new(VarSpace::At, 1001);
        let s1 = VarRef::new(VarSpace::Dollar, 1002);
        let s2 = VarRef::new(VarSpace::Dollar, 1003);
        store.declare(a, ElemType::Int, &[], &Value::Int(10));
        store.declare(f, ElemType::Float, &[], &Value::Float(1.5));
        store.declare(s1, ElemType::Str, &[], &Value::Str(b"hello".to_vec()));
        store.declare(s2, ElemType::Str, &[], &Value::Str(b"world".to_vec()));

        assert!(store.write_scalar_int_op(a, 1, 5));
        assert_eq!(store.scalar_int(a), Some(15));
        assert!(store.write_scalar_int_op(a, 4, 0));
        assert_eq!(store.scalar_int(a), Some(0));
        assert!(!store.write_scalar_int_op(f, 0, 7));
        assert!(store.copy_scalar_str(s1, s2));
        assert_eq!(store.scalar_str(s1), Some(b"world".as_slice()));
        assert!(store.copy_scalar_str(s1, s1));
        assert_eq!(store.scalar_str(s1), Some(b"world".as_slice()));
    }

    #[test]
    fn bulk_array_fill_respects_bounds_and_invalidates_search_index() {
        let mut store = VariableStore::new();
        let a1 = VarRef::new(VarSpace::At, 1300);
        let a2 = VarRef::new(VarSpace::At, 1301);
        let s2 = VarRef::new(VarSpace::Dollar, 1302);
        store.declare(a1, ElemType::Int, &[20], &Value::Int(7));
        store.declare(a2, ElemType::Int, &[4, 8], &Value::Int(9));
        store.declare(s2, ElemType::Str, &[3, 6], &Value::Str(b"keep".to_vec()));

        for _ in 0..5 {
            assert_eq!(store.search_1d_int(a1, 0, 7), Some(Some(0)));
        }
        assert!(store.fill_1d_int(a1, 1, 18, 0));
        assert_eq!(store.array_int_1d(a1, 0), Some(7));
        assert_eq!(store.array_int_1d(a1, 1), Some(0));
        assert_eq!(store.array_int_1d(a1, 18), Some(0));
        assert_eq!(store.array_int_1d(a1, 19), Some(7));
        assert_eq!(store.search_1d_int(a1, 1, 7), Some(Some(19)));
        assert!(!store.fill_1d_int(a1, 15, 6, 0));

        assert!(store.fill_2d_row_int(a2, 2, 1, 6, 0));
        assert_eq!(store.array_int_2d(a2, 2, 0), Some(9));
        assert_eq!(store.array_int_2d(a2, 2, 1), Some(0));
        assert_eq!(store.array_int_2d(a2, 2, 6), Some(0));
        assert_eq!(store.array_int_2d(a2, 2, 7), Some(9));
        assert!(!store.fill_2d_row_int(a2, 4, 0, 1, 0));

        assert!(store.fill_2d_row_str(s2, 1, 1, 4, b""));
        assert_eq!(store.read(s2, &[1, 0]).unwrap(), Value::Str(b"keep".to_vec()));
        assert_eq!(store.read(s2, &[1, 1]).unwrap(), Value::Str(Vec::new()));
        assert_eq!(store.read(s2, &[1, 4]).unwrap(), Value::Str(Vec::new()));
        assert_eq!(store.read(s2, &[1, 5]).unwrap(), Value::Str(b"keep".to_vec()));
    }
}
