//! Own safetensors parser + mmap loader. Shards are mapped, never copied.
//! Also: a GGUF reader with GGML dequantizers, an MLX affine encoder and a safetensors writer (GGUF conversion).
pub mod gguf;
pub mod fp_quant;
pub mod gguf_dequant;
mod gguf_grids;
pub mod mlx_quant;
pub mod st_write;
use memmap2::{MmapMut, MmapOptions};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType { F32, F16, BF16, U8, U32, I32, I64, Other }

impl DType {
    fn parse(s: &str) -> Self {
        match s {
            "F32" => Self::F32, "F16" => Self::F16, "BF16" => Self::BF16,
            "U8" => Self::U8, "U32" => Self::U32, "I32" => Self::I32, "I64" => Self::I64,
            _ => Self::Other,
        }
    }
}

#[derive(Deserialize)]
struct RawEntry { dtype: String, shape: Vec<usize>, data_offsets: [usize; 2] }

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dtype: DType,
    pub dtype_str: String,
    pub shape: Vec<usize>,
    pub shard: usize,
    /// byte offset from the start of the shard file
    pub offset: usize,
    pub nbytes: usize,
}

pub struct Shard {
    pub path: PathBuf,
    pub mmap: MmapMut,
}

pub struct Checkpoint {
    pub shards: Vec<Shard>,
    pub tensors: BTreeMap<String, TensorInfo>,
}

fn parse_header(mmap: &[u8], shard: usize, out: &mut BTreeMap<String, TensorInfo>) -> Result<(), String> {
    if mmap.len() < 8 { return Err("file too small".into()); }
    let hlen = u64::from_le_bytes(mmap[..8].try_into().unwrap()) as usize;
    let hdr = mmap.get(8..8 + hlen).ok_or("header out of range")?;
    let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(hdr).map_err(|e| e.to_string())?;
    let base = 8 + hlen;
    for (name, v) in raw {
        if name == "__metadata__" { continue; }
        let e: RawEntry = serde_json::from_value(v).map_err(|e| format!("{name}: {e}"))?;
        let (b, en) = (e.data_offsets[0], e.data_offsets[1]);
        if base + en > mmap.len() || b > en { return Err(format!("{name}: bad offsets")); }
        out.insert(name.clone(), TensorInfo {
            name, dtype: DType::parse(&e.dtype), dtype_str: e.dtype, shape: e.shape,
            shard, offset: base + b, nbytes: en - b,
        });
    }
    Ok(())
}

impl Checkpoint {
    /// Open every `*.safetensors` file in `dir`.
    pub fn open(dir: &Path) -> Result<Self, String> {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(dir).map_err(|e| e.to_string())?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        paths.sort();
        let mut shards = Vec::new();
        let mut tensors = BTreeMap::new();
        for (i, p) in paths.into_iter().enumerate() {
            let f = File::open(&p).map_err(|e| format!("{}: {e}", p.display()))?;
            let mmap = unsafe { MmapOptions::new().map_copy(&f) }.map_err(|e| e.to_string())?;   // private copy-on-write mapping (experiments may patch weights in place)
            parse_header(&mmap, i, &mut tensors).map_err(|e| format!("{}: {e}", p.display()))?;
            shards.push(Shard { path: p, mmap });
        }
        Ok(Self { shards, tensors })
    }

    pub fn bytes(&self, t: &TensorInfo) -> &[u8] {
        &self.shards[t.shard].mmap[t.offset..t.offset + t.nbytes]
    }

    /// Page-aligned (ptr, len) of a whole shard, for MTLBuffer no-copy wrapping.
    pub fn shard_region(&self, i: usize) -> (*mut u8, usize) {
        let m = &self.shards[i].mmap;
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
        (m.as_ptr() as *mut u8, m.len().div_ceil(page) * page)
    }
}
