//! Safetensors writer for large checkpoints. The full tensor list (name, dtype, shape) is given up front, so every
//! shard's header and every tensor's offset is known before any data exists: files are created at their final size
//! and tensors are written in place (any order, from any thread). Files carry a `.tmp` suffix until `finish`, so an
//! interrupted conversion never looks complete.
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

#[derive(Clone)]
pub struct Planned { pub name: String, pub dtype: &'static str, pub shape: Vec<usize>, pub nbytes: usize }

struct Slot { shard: usize, offset: u64, nbytes: usize }

pub struct StWriter {
    files: Vec<(File, PathBuf, PathBuf)>, // (handle, tmp path, final path)
    slots: std::collections::HashMap<String, Slot>,
}

pub fn dtype_size(dtype: &str) -> usize {
    match dtype { "F32" | "U32" | "I32" => 4, "BF16" | "F16" => 2, "U8" | "I8" => 1, "I64" | "U64" => 8, _ => panic!("dtype {dtype}") }
}

impl StWriter {
    /// Lay out `plan` (in order) into shards of at most `shard_bytes` of data each and create the files.
    pub fn create(dir: &Path, plan: &[Planned], shard_bytes: usize) -> Result<Self, String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut groups: Vec<Vec<&Planned>> = vec![vec![]];
        let mut cur = 0usize;
        for t in plan {
            if cur > 0 && cur + t.nbytes > shard_bytes { groups.push(vec![]); cur = 0; }
            groups.last_mut().unwrap().push(t); cur += t.nbytes;
        }
        let n = groups.len();
        let mut files = Vec::with_capacity(n);
        let mut slots = std::collections::HashMap::new();
        for (si, g) in groups.iter().enumerate() {
            let name = format!("model-{:05}-of-{:05}.safetensors", si + 1, n);
            let (tmp, fin) = (dir.join(format!("{name}.tmp")), dir.join(&name));
            let mut hdr = serde_json::Map::new();
            let mut off = 0usize;
            for t in g {
                hdr.insert(t.name.clone(), serde_json::json!({"dtype": t.dtype, "shape": t.shape, "data_offsets": [off, off + t.nbytes]}));
                off += t.nbytes;
            }
            hdr.insert("__metadata__".into(), serde_json::json!({"format": "pt", "converted_by": "bozenai"}));
            let mut h = serde_json::to_vec(&serde_json::Value::Object(hdr)).map_err(|e| e.to_string())?;
            while (8 + h.len()) % 8 != 0 { h.push(b' '); }
            let f = File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
            f.write_all_at(&(h.len() as u64).to_le_bytes(), 0).map_err(|e| e.to_string())?;
            f.write_all_at(&h, 8).map_err(|e| e.to_string())?;
            let base = 8 + h.len() as u64;
            f.set_len(base + off as u64).map_err(|e| format!("{}: {e}", tmp.display()))?;
            let mut o = 0u64;
            for t in g { slots.insert(t.name.clone(), Slot { shard: si, offset: base + o, nbytes: t.nbytes }); o += t.nbytes as u64; }
            files.push((f, tmp, fin));
        }
        Ok(Self { files, slots })
    }

    /// Write one tensor's bytes (exactly its planned size). Thread-safe (positional writes).
    pub fn write(&self, name: &str, bytes: &[u8]) -> Result<(), String> {
        let s = self.slots.get(name).ok_or_else(|| format!("st_write: `{name}` was not planned"))?;
        if bytes.len() != s.nbytes { return Err(format!("st_write: `{name}` has {} bytes, planned {}", bytes.len(), s.nbytes)); }
        self.files[s.shard].0.write_all_at(bytes, s.offset).map_err(|e| format!("st_write {name}: {e}"))
    }

    /// Flush and give the shards their final names.
    pub fn finish(self) -> Result<(), String> {
        for (f, tmp, fin) in self.files {
            f.sync_all().map_err(|e| e.to_string())?;
            drop(f);
            std::fs::rename(&tmp, &fin).map_err(|e| format!("{}: {e}", fin.display()))?;
        }
        Ok(())
    }
}

/// Helpers to view typed slices as bytes for `write`.
pub fn u16_bytes(v: &[u16]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) } }
pub fn f32_bytes(v: &[f32]) -> &[u8] { unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) } }
