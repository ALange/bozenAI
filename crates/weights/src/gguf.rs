//! GGUF (llama.cpp) container reader: header, metadata key/values, tensor table, split files. Files are
//! memory-mapped read-only; tensor data is decoded on demand with `gguf_dequant`.
use crate::gguf_dequant::{self, GgmlType};
use memmap2::{Mmap, MmapOptions};
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8), I8(i8), U16(u16), I16(i16), U32(u32), I32(i32), F32(f32), Bool(bool), Str(String),
    Arr(Vec<Value>), U64(u64), I64(i64), F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        Some(match *self {
            Value::U8(v) => v as u64, Value::U16(v) => v as u64, Value::U32(v) => v as u64, Value::U64(v) => v,
            Value::I8(v) if v >= 0 => v as u64, Value::I16(v) if v >= 0 => v as u64,
            Value::I32(v) if v >= 0 => v as u64, Value::I64(v) if v >= 0 => v as u64,
            Value::Bool(v) => v as u64,
            _ => return None,
        })
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self { Value::F32(v) => Some(v as f64), Value::F64(v) => Some(v), _ => self.as_u64().map(|v| v as f64) }
    }
    pub fn as_str(&self) -> Option<&str> { if let Value::Str(s) = self { Some(s) } else { None } }
    pub fn as_arr(&self) -> Option<&[Value]> { if let Value::Arr(a) = self { Some(a) } else { None } }
}

#[derive(Debug, Clone)]
pub struct GgufTensor {
    pub name: String,
    /// shape in row-major (HF / numpy) order: the LAST dim is contiguous (GGUF `ne` reversed)
    pub shape: Vec<usize>,
    pub ty: GgmlType,
    pub file: usize,
    /// absolute byte offset in `file`
    pub offset: usize,
    pub nbytes: usize,
}

impl GgufTensor {
    /// Values in the contiguous (last) dimension.
    pub fn row_len(&self) -> usize { *self.shape.last().unwrap_or(&1) }
    pub fn n_rows(&self) -> usize { self.shape.iter().rev().skip(1).product::<usize>().max(1) }
    pub fn n_values(&self) -> usize { self.shape.iter().product() }
}

pub struct Gguf {
    pub paths: Vec<PathBuf>,
    maps: Vec<Mmap>,
    pub kv: BTreeMap<String, Value>,
    pub tensors: BTreeMap<String, GgufTensor>,
}

struct Rd<'a> { b: &'a [u8], p: usize }
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self.b.get(self.p..self.p + n).ok_or("GGUF: unexpected end of file in header")?;
        self.p += n; Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> { Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap())) }
    fn u64(&mut self) -> Result<u64, String> { Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap())) }
    fn str(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        if n > 1 << 30 { return Err("GGUF: string too long".into()); }
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn val(&mut self, ty: u32) -> Result<Value, String> {
        let b = |s: &mut Self, n| s.take(n);
        Ok(match ty {
            0 => Value::U8(b(self, 1)?[0]), 1 => Value::I8(b(self, 1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(b(self, 2)?.try_into().unwrap())),
            3 => Value::I16(i16::from_le_bytes(b(self, 2)?.try_into().unwrap())),
            4 => Value::U32(self.u32()?), 5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(b(self, 4)?.try_into().unwrap())),
            7 => Value::Bool(b(self, 1)?[0] != 0), 8 => Value::Str(self.str()?),
            9 => { let et = self.u32()?; let n = self.u64()? as usize;
                   if n > 1 << 28 { return Err("GGUF: array too long".into()); }
                   let mut v = Vec::with_capacity(n); for _ in 0..n { v.push(self.val(et)?); } Value::Arr(v) }
            10 => Value::U64(self.u64()?), 11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(b(self, 8)?.try_into().unwrap())),
            _ => return Err(format!("GGUF: unknown metadata value type {ty}")),
        })
    }
}

/// All files of a split set (`name-00001-of-0000N.gguf`), or just `path`.
pub fn split_files(path: &Path) -> Vec<PathBuf> {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if let Some(stem) = name.strip_suffix(".gguf") {
        // ...-00001-of-00003
        if let Some(pos) = stem.rfind("-of-") {
            let (head, tot) = (&stem[..pos], &stem[pos + 4..]);
            if let (Some(dash), Ok(n)) = (head.rfind('-'), tot.parse::<usize>()) {
                let base = &head[..dash];
                let w = tot.len();
                let dir = path.parent().unwrap_or(Path::new("."));
                let all: Vec<PathBuf> = (1..=n).map(|i| dir.join(format!("{base}-{i:0w$}-of-{tot}.gguf"))).collect();
                if all.iter().all(|p| p.exists()) { return all; }
            }
        }
    }
    vec![path.to_path_buf()]
}

impl Gguf {
    /// Open a GGUF file (and the rest of its split set, if it is one).
    pub fn open(path: &Path) -> Result<Self, String> {
        let paths = split_files(path);
        let mut g = Gguf { paths: paths.clone(), maps: Vec::new(), kv: BTreeMap::new(), tensors: BTreeMap::new() };
        for (fi, p) in paths.iter().enumerate() {
            let f = File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let m = unsafe { MmapOptions::new().map(&f) }.map_err(|e| format!("{}: {e}", p.display()))?;
            let (kv, tens) = parse(&m, fi).map_err(|e| format!("{}: {e}", p.display()))?;
            if fi == 0 { g.kv = kv; } else {
                for (k, v) in kv { g.kv.entry(k).or_insert(v); }
            }
            for t in tens {
                if g.tensors.insert(t.name.clone(), t).is_some() { return Err(format!("{}: duplicate tensor", p.display())); }
            }
            g.maps.push(m);
        }
        if let Some(n) = g.kv.get("split.count").and_then(|v| v.as_u64()) {
            if n as usize != paths.len() {
                return Err(format!("{}: split set has {n} files but only {} were found next to it", path.display(), paths.len()));
            }
        }
        Ok(g)
    }

    pub fn get(&self, key: &str) -> Option<&Value> { self.kv.get(key) }
    pub fn u64(&self, key: &str) -> Result<u64, String> {
        self.kv.get(key).and_then(|v| v.as_u64()).ok_or_else(|| format!("GGUF metadata `{key}` missing or not an integer"))
    }
    pub fn f64(&self, key: &str) -> Result<f64, String> {
        self.kv.get(key).and_then(|v| v.as_f64()).ok_or_else(|| format!("GGUF metadata `{key}` missing or not a number"))
    }
    pub fn str(&self, key: &str) -> Result<&str, String> {
        self.kv.get(key).and_then(|v| v.as_str()).ok_or_else(|| format!("GGUF metadata `{key}` missing or not a string"))
    }
    pub fn arch(&self) -> Result<&str, String> { self.str("general.architecture") }

    pub fn raw(&self, t: &GgufTensor) -> &[u8] { &self.maps[t.file][t.offset..t.offset + t.nbytes] }

    /// Decode a whole tensor to f32 (row-major, HF order).
    pub fn to_f32(&self, t: &GgufTensor) -> Vec<f32> {
        let mut y = vec![0f32; t.n_values()];
        gguf_dequant::dequantize(t.ty, self.raw(t), &mut y);
        y
    }

    /// Decode rows `r0..r1` (of `row_len` values each) to f32.
    pub fn rows_f32(&self, t: &GgufTensor, r0: usize, r1: usize, out: &mut [f32]) {
        let rb = t.ty.row_bytes(t.row_len());
        gguf_dequant::dequantize(t.ty, &self.raw(t)[r0 * rb..r1 * rb], &mut out[..(r1 - r0) * t.row_len()]);
    }

    /// Total bytes of tensor data (all files).
    pub fn data_bytes(&self) -> usize { self.tensors.values().map(|t| t.nbytes).sum() }

    /// The dominant weight type (most bytes among quantized tensors), for display.
    pub fn main_type(&self) -> &'static str {
        let mut by: BTreeMap<&'static str, usize> = BTreeMap::new();
        for t in self.tensors.values() { *by.entry(t.ty.name()).or_default() += t.nbytes; }
        by.into_iter().max_by_key(|&(_, b)| b).map(|(n, _)| n).unwrap_or("?")
    }
}

fn parse(m: &[u8], fi: usize) -> Result<(BTreeMap<String, Value>, Vec<GgufTensor>), String> {
    let mut r = Rd { b: m, p: 0 };
    if r.take(4)? != b"GGUF" { return Err("not a GGUF file (bad magic)".into()); }
    let ver = r.u32()?;
    if ver != 2 && ver != 3 { return Err(format!("unsupported GGUF version {ver} (need 2 or 3)")); }
    let nt = r.u64()? as usize;
    let nkv = r.u64()? as usize;
    let mut kv = BTreeMap::new();
    for _ in 0..nkv {
        let k = r.str()?; let ty = r.u32()?; let v = r.val(ty)?;
        kv.insert(k, v);
    }
    if kv.keys().any(|k| k.starts_with("prism.hadamard")) {
        return Err("this GGUF stores Hadamard-rotated weights (prism.hadamard.*), which BozenAI does not support".into());
    }
    struct Raw { name: String, ne: Vec<usize>, ty: u32, off: u64 }
    let mut raws = Vec::with_capacity(nt);
    for _ in 0..nt {
        let name = r.str()?;
        let nd = r.u32()? as usize;
        if nd > 4 { return Err(format!("{name}: {nd} dimensions")); }
        let mut ne = Vec::with_capacity(nd);
        for _ in 0..nd { ne.push(r.u64()? as usize); }
        let ty = r.u32()?; let off = r.u64()?;
        raws.push(Raw { name, ne, ty, off });
    }
    let align = kv.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32) as usize;
    if align == 0 || !align.is_power_of_two() { return Err(format!("bad general.alignment {align}")); }
    let data = r.p.div_ceil(align) * align;
    let mut out = Vec::with_capacity(nt);
    for rw in raws {
        let ty = GgmlType::from_id(rw.ty).map_err(|e| format!("tensor {}: {e}", rw.name))?;
        let (bs, _) = ty.block();
        let row = *rw.ne.first().unwrap_or(&1);
        if row % bs != 0 { return Err(format!("{}: row of {row} values is not a whole number of {} blocks", rw.name, ty.name())); }
        let n: usize = rw.ne.iter().product();
        let nbytes = ty.row_bytes(row) * (n / row.max(1));
        let offset = data + rw.off as usize;
        if offset + nbytes > m.len() { return Err(format!("{}: data out of range", rw.name)); }
        let shape: Vec<usize> = rw.ne.iter().rev().copied().collect();
        out.push(GgufTensor { name: rw.name, shape, ty, file: fi, offset, nbytes });
    }
    Ok((kv, out))
}
