//! GGUF -> native checkpoint conversion. A llama.cpp GGUF of a supported architecture is decoded, every
//! transformation llama.cpp's converter applied is inverted (per architecture: `arch::<arch>::gguf`), and the
//! weights are re-encoded in the MLX affine layout the kernels read. The result is an ordinary model directory
//! (config.json + tokenizer.json + safetensors) cached under ~/.cache/bozenai/gguf/, so the normal loader, the
//! calibration / sidecar pipeline and the MTP head all work on it unchanged.
use std::path::{Path, PathBuf};
use weights::gguf::{Gguf, GgufTensor};
use weights::{mlx_quant, st_write};

/// Bump when the conversion output changes, so stale caches are rebuilt.
pub const CONVERTER_VERSION: u32 = 1;

pub enum Enc {
    /// stored as bf16 (norms, conv, A_log, MTP head, ...)
    Bf16,
    /// MLX affine: `{name}.weight` (U32) + `.scales` / `.biases` (BF16)
    Quant { bits: u32, gs: usize },
}

pub type Build = Box<dyn Fn(&Gguf) -> Result<Vec<f32>, String> + Send + Sync>;

/// One output tensor: `name` is the full name for `Bf16`, the prefix (without `.weight`) for `Quant`.
/// `shape` is row-major; for `Quant` the last dim is k (values), quantized per row.
pub struct Out { pub name: String, pub shape: Vec<usize>, pub enc: Enc, pub build: Build }

/// What an architecture module produces for one GGUF.
pub struct Plan { pub outs: Vec<Out>, pub config: serde_json::Value, pub notes: Vec<String> }

// ---------------- helpers for the architecture modules ----------------

pub fn tensor<'a>(g: &'a Gguf, name: &str) -> Result<&'a GgufTensor, String> {
    g.tensors.get(name).ok_or_else(|| format!("GGUF tensor `{name}` not found"))
}

/// Decode a whole tensor to f32 (row-major, HF order), rows split over threads.
pub fn decode(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = tensor(g, name)?;
    let (rows, rl) = (t.n_rows(), t.row_len());
    let mut y = vec![0f32; rows * rl];
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(rows.max(1));
    let per = rows.div_ceil(threads);
    std::thread::scope(|s| {
        for (i, chunk) in y.chunks_mut(per * rl).enumerate() {
            let r0 = i * per;
            let r1 = (r0 + per).min(rows);
            s.spawn(move || g.rows_f32(t, r0, r1, chunk));
        }
    });
    Ok(y)
}

/// Inverse of llama.cpp's `_reorder_v_heads` along the ROW dimension of a [rows][cols] matrix whose rows are
/// `nk * nvk * d` V-head rows: the GGUF stores them tiled ([nvk][nk][d]); HF / MLX group them by key head ([nk][nvk][d]).
pub fn unreorder_v_rows(x: &[f32], cols: usize, nk: usize, nvk: usize, d: usize) -> Vec<f32> {
    let mut y = vec![0f32; x.len()];
    for a in 0..nvk { for b in 0..nk { for e in 0..d {
        let src = (a * nk + b) * d + e;          // tiled index
        let dst = (b * nvk + a) * d + e;         // grouped index
        y[dst * cols..(dst + 1) * cols].copy_from_slice(&x[src * cols..(src + 1) * cols]);
    } } }
    y
}

/// Same inverse along the COLUMN dimension of a [rows][nk*nvk*d] matrix.
pub fn unreorder_v_cols(x: &[f32], rows: usize, nk: usize, nvk: usize, d: usize) -> Vec<f32> {
    let cols = nk * nvk * d;
    let mut perm = vec![0usize; cols];
    for a in 0..nvk { for b in 0..nk { for e in 0..d { perm[(b * nvk + a) * d + e] = (a * nk + b) * d + e; } } }
    let mut y = vec![0f32; x.len()];
    for r in 0..rows { let (xs, ys) = (&x[r * cols..(r + 1) * cols], &mut y[r * cols..(r + 1) * cols]);
        for c in 0..cols { ys[c] = xs[perm[c]]; } }
    y
}

/// Rows `r0..r1` of a [rows][cols] matrix.
pub fn row_slice(x: &[f32], cols: usize, r0: usize, r1: usize) -> Vec<f32> { x[r0 * cols..r1 * cols].to_vec() }

/// Columns `c0..c1` of a [rows][cols] matrix.
pub fn col_slice(x: &[f32], rows: usize, cols: usize, c0: usize, c1: usize) -> Vec<f32> {
    let mut y = Vec::with_capacity(rows * (c1 - c0));
    for r in 0..rows { y.extend_from_slice(&x[r * cols + c0..r * cols + c1]); }
    y
}

// ---------------- tokenizer.json ----------------

/// tokenizer.json in the shape `Tokenizer::load` reads (model.vocab / model.merges / added_tokens), built from the
/// GGUF's `tokenizer.ggml.*` arrays. Only byte-level BPE with the Qwen 3.5 pre-tokenizer is accepted: that is what
/// the built-in pre-tokenizer, chat template and EOS ids implement.
pub fn tokenizer_json(g: &Gguf) -> Result<serde_json::Value, String> {
    let model = g.str("tokenizer.ggml.model")?;
    if model != "gpt2" { return Err(format!("GGUF tokenizer `{model}` is not byte-level BPE (gpt2); not supported")); }
    if let Ok(pre) = g.str("tokenizer.ggml.pre") {
        if pre != "qwen35" { return Err(format!("GGUF pre-tokenizer `{pre}` is not the Qwen 3.5 one; not supported")); }
    }
    let toks = g.get("tokenizer.ggml.tokens").and_then(|v| v.as_arr()).ok_or("GGUF has no tokenizer.ggml.tokens")?;
    let types: Vec<u64> = g.get("tokenizer.ggml.token_type").and_then(|v| v.as_arr())
        .map(|a| a.iter().map(|x| x.as_u64().unwrap_or(1)).collect()).unwrap_or_else(|| vec![1; toks.len()]);
    let merges = g.get("tokenizer.ggml.merges").and_then(|v| v.as_arr()).ok_or("GGUF has no tokenizer.ggml.merges")?;
    let mut vocab = serde_json::Map::new();
    let mut added = Vec::new();
    for (id, t) in toks.iter().enumerate() {
        let s = t.as_str().ok_or("non-string token")?;
        match types.get(id).copied().unwrap_or(1) {
            1 | 2 => { vocab.insert(s.to_string(), serde_json::json!(id)); }           // NORMAL, UNKNOWN
            3 | 4 => added.push(serde_json::json!({"id": id, "content": s, "special": types[id] == 3,
                                                   "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})),
            _ => {}                                                                     // UNUSED padding, BYTE
        }
    }
    let merges: Vec<serde_json::Value> = merges.iter().filter_map(|m| m.as_str().map(|s| serde_json::json!(s))).collect();
    Ok(serde_json::json!({
        "version": "1.0",
        "added_tokens": added,
        "model": {"type": "BPE", "vocab": vocab, "merges": merges, "byte_fallback": false},
    }))
}

// ---------------- cache location ----------------

fn home() -> PathBuf { PathBuf::from(std::env::var("HOME").unwrap_or_default()) }

/// Where a GGUF converts to: ~/.cache/bozenai/gguf/<stem>-<hash of path, size, mtime, converter version>.
pub fn cache_dir_for(path: &Path) -> Result<PathBuf, String> {
    let files = weights::gguf::split_files(path);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325 ^ CONVERTER_VERSION as u64;
    let mut mix = |b: &[u8]| { for &x in b { h ^= x as u64; h = h.wrapping_mul(0x100_0000_01b3); } };
    for f in &files {
        let m = std::fs::metadata(f).map_err(|e| format!("{}: {e}", f.display()))?;
        mix(f.canonicalize().unwrap_or(f.clone()).to_string_lossy().as_bytes());
        mix(&m.len().to_le_bytes());
        let mt = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        mix(&mt.to_le_bytes());
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("model");
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    let stem = match stem.rfind("-of-") { Some(p) => stem[..p].rsplit_once('-').map(|x| x.0).unwrap_or(stem), None => stem };
    Ok(home().join(".cache/bozenai/gguf").join(format!("{stem}-{:08x}", h as u32)))
}

/// A converted directory is complete once `config.json` exists (it is written last).
pub fn is_converted(dir: &Path) -> bool { dir.join("config.json").is_file() }

fn free_bytes(dir: &Path) -> Option<u64> {
    let mut p = dir.to_path_buf();
    while !p.exists() { if !p.pop() { return None; } }
    let c = std::ffi::CString::new(p.to_string_lossy().as_bytes()).ok()?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 { return None; }
    Some(s.f_bavail as u64 * s.f_frsize as u64)
}

// ---------------- conversion ----------------

/// The architecture module that maps this GGUF, by `general.architecture`.
pub fn plan_for(g: &Gguf) -> Result<Plan, String> {
    match g.arch()? {
        "qwen35" => crate::arch::qwen35::gguf::plan(g),
        "qwen4exp" => crate::arch::qwen4_exp::gguf::plan(g),
        other => Err(format!("GGUF architecture `{other}` is not supported (supported: qwen35 = Qwen3.8-27B, qwen4exp = Qwen3.8-Flash-Next)")),
    }
}

fn planned(o: &Out) -> Vec<st_write::Planned> {
    match o.enc {
        Enc::Bf16 => vec![st_write::Planned { name: o.name.clone(), dtype: "BF16", shape: o.shape.clone(), nbytes: o.shape.iter().product::<usize>() * 2 }],
        Enc::Quant { bits, gs } => {
            let (lead, k) = (&o.shape[..o.shape.len() - 1], *o.shape.last().unwrap());
            let rows: usize = lead.iter().product();
            let mut ws = lead.to_vec(); ws.push(k * bits as usize / 32);
            let mut ss = lead.to_vec(); ss.push(k / gs);
            vec![
                st_write::Planned { name: format!("{}.weight", o.name), dtype: "U32", shape: ws, nbytes: rows * k * bits as usize / 8 },
                st_write::Planned { name: format!("{}.scales", o.name), dtype: "BF16", shape: ss.clone(), nbytes: rows * k / gs * 2 },
                st_write::Planned { name: format!("{}.biases", o.name), dtype: "BF16", shape: ss, nbytes: rows * k / gs * 2 },
            ]
        }
    }
}

/// Convert `gguf_path` into `out` (a model directory). Progress goes to stderr.
pub fn convert(gguf_path: &Path, out: &Path) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let g = Gguf::open(gguf_path)?;
    eprintln!("[gguf] {}: {} ({}), {} tensors, {:.1} GB", gguf_path.display(), g.arch()?, g.main_type(), g.tensors.len(), g.data_bytes() as f64 / 1e9);
    let plan = plan_for(&g)?;
    for n in &plan.notes { eprintln!("[gguf] note: {n}"); }
    let tok = tokenizer_json(&g)?;
    let layout: Vec<st_write::Planned> = plan.outs.iter().flat_map(planned).collect();
    let total: usize = layout.iter().map(|p| p.nbytes).sum();
    if let Some(free) = free_bytes(out) {
        let need = total as u64 + (2u64 << 30);
        if free < need {
            return Err(format!("not enough disk space to convert: need {:.1} GB in {}, {:.1} GB free (delete old entries under ~/.cache/bozenai/gguf to make room)",
                               need as f64 / 1e9, out.display(), free as f64 / 1e9));
        }
    }
    if out.exists() { let _ = std::fs::remove_dir_all(out); }
    let w = st_write::StWriter::create(out, &layout, 5_000_000_000)?;
    eprintln!("[gguf] converting {} tensors -> {} ({:.1} GB)", plan.outs.len(), out.display(), total as f64 / 1e9);
    let mut done = 0usize;
    for (i, o) in plan.outs.iter().enumerate() {
        let x = (o.build)(&g).map_err(|e| format!("{}: {e}", o.name))?;
        let n: usize = o.shape.iter().product();
        if x.len() != n { return Err(format!("{}: built {} values, expected {} ({:?})", o.name, x.len(), n, o.shape)); }
        match o.enc {
            Enc::Bf16 => {
                let b: Vec<u16> = x.iter().map(|&v| mlx_quant::bf16(v)).collect();
                w.write(&o.name, st_write::u16_bytes(&b))?;
            }
            Enc::Quant { bits, gs } => {
                let k = *o.shape.last().unwrap();
                let q = mlx_quant::quantize(&x, n / k, k, bits, gs);
                w.write(&format!("{}.weight", o.name), &q.w)?;
                w.write(&format!("{}.scales", o.name), st_write::u16_bytes(&q.scales))?;
                w.write(&format!("{}.biases", o.name), st_write::u16_bytes(&q.biases))?;
            }
        }
        done += planned(o).iter().map(|p| p.nbytes).sum::<usize>();
        if i % 16 == 15 || i + 1 == plan.outs.len() {
            eprint!("\r[gguf] {:5.1}% ({}/{} tensors, {:.0}s)", 100.0 * done as f64 / total as f64, i + 1, plan.outs.len(), t0.elapsed().as_secs_f64());
        }
    }
    eprintln!();
    w.finish()?;
    std::fs::write(out.join("tokenizer.json"), serde_json::to_vec(&tok).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    if let Ok(tpl) = g.str("tokenizer.chat_template") { let _ = std::fs::write(out.join("chat_template.jinja"), tpl); }
    let src = serde_json::json!({"gguf": gguf_path.to_string_lossy(), "converter_version": CONVERTER_VERSION, "type": g.main_type()});
    let _ = std::fs::write(out.join("bozenai_gguf_source.json"), serde_json::to_vec_pretty(&src).unwrap());
    // config.json last: its presence marks the conversion complete
    std::fs::write(out.join("config.json"), serde_json::to_vec_pretty(&plan.config).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    eprintln!("[gguf] done in {:.0}s: {}", t0.elapsed().as_secs_f64(), out.display());
    Ok(())
}

/// Resolve a GGUF to its converted directory, converting first if the cache is missing or stale.
pub fn ensure_converted(gguf_path: &Path) -> Result<PathBuf, String> {
    let dir = cache_dir_for(gguf_path)?;
    if !is_converted(&dir) {
        eprintln!("[gguf] first use of {}: converting it to BozenAI's native format (one time)", gguf_path.display());
        convert(gguf_path, &dir)?;
    }
    Ok(dir)
}

#[cfg(test)]
mod tests {
    use super::*;
    /// The inverse reorder undoes llama.cpp's `_reorder_v_heads` (grouped -> tiled).
    #[test]
    fn v_reorder_inverse() {
        let (nk, nvk, d, cols) = (2usize, 3usize, 2usize, 3usize);
        let n = nk * nvk * d;
        let grouped: Vec<f32> = (0..n * cols).map(|i| i as f32).collect();
        // forward (llama.cpp): [nk][nvk][d] -> [nvk][nk][d]
        let mut tiled = vec![0f32; n * cols];
        for b in 0..nk { for a in 0..nvk { for e in 0..d {
            let (src, dst) = ((b * nvk + a) * d + e, (a * nk + b) * d + e);
            tiled[dst * cols..(dst + 1) * cols].copy_from_slice(&grouped[src * cols..(src + 1) * cols]);
        } } }
        assert_eq!(unreorder_v_rows(&tiled, cols, nk, nvk, d), grouped);
        // columns: transpose view
        let rows = cols;
        let gt: Vec<f32> = (0..rows * n).map(|i| i as f32).collect();
        let mut tt = vec![0f32; rows * n];
        for r in 0..rows { for b in 0..nk { for a in 0..nvk { for e in 0..d {
            tt[r * n + (a * nk + b) * d + e] = gt[r * n + (b * nvk + a) * d + e];
        } } } }
        assert_eq!(unreorder_v_cols(&tt, rows, nk, nvk, d), gt);
    }
}
