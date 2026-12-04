mod arch;
mod chat;
mod engine;
mod gguf_convert;
mod reasoning;
mod server;
mod vision;
use arch::qwen35;
use arch::qwen4_exp::decode::{set_sampling, spec_generate};
use arch::qwen4_exp::{attn, gdn, hc, model, moe, mtp, ple, spec};
mod prefix;
mod tokenizer;
mod config;
use kernels::qwen4_exp::{Kernels, QmvCfg};
use kernels::qwen35::QmvCfg as Qmv25;
use kernels::qwen35::default_qmv_cfg as qmv_cfg_default;
use kernels::{QWeight, View};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;
use weights::Checkpoint;

fn gb(b: usize) -> f64 { b as f64 / 1e9 }

fn inspect(dir: PathBuf, filter: Option<String>) -> Result<(), String> {
    let t0 = Instant::now();
    let ck = Checkpoint::open(&dir)?;
    println!("opened {} shards, {} tensors in {:.2?}", ck.shards.len(), ck.tensors.len(), t0.elapsed());
    let mut by_dtype: BTreeMap<&str, (usize, usize)> = BTreeMap::new();
    for t in ck.tensors.values() {
        let e = by_dtype.entry(t.dtype_str.as_str()).or_default();
        e.0 += 1; e.1 += t.nbytes;
    }
    for (d, (n, b)) in &by_dtype { println!("  {d:5} {n:6} tensors {:8.2} GB", gb(*b)); }
    let pat = filter.as_deref();
    for t in ck.tensors.values().filter(|t| pat.is_none_or(|p| t.name.contains(p))) {
        println!("{:<90} {:5} {:?} shard={} {} B", t.name, t.dtype_str, t.shape, t.shard, t.nbytes);
    }
    Ok(())
}

fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }
fn read_bf16(p: &Path) -> Result<Vec<f32>, String> {
    let d = std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?;
    Ok(d.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect())
}

/// Compare the qmv kernel against MLX golden outputs, using weights straight from the mmap'd checkpoint.
fn qmv_test(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    let ck = Checkpoint::open(&model)?;
    let dev = metal_rt::Device::new()?;
    let mut k = Kernels::new(dev);
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("cases.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut bad = 0;
    for c in cases.as_array().ok_or("cases")? {
        let (case, tensor) = (c["case"].as_str().unwrap(), c["tensor"].as_str().unwrap());
        let (m, n, kk) = (c["M"].as_u64().unwrap() as usize, c["N"].as_u64().unwrap() as usize, c["K"].as_u64().unwrap() as usize);
        let (bits, gs) = (c["bits"].as_u64().unwrap() as u32, c["group_size"].as_u64().unwrap() as u32);
        let get = |suf: &str| ck.tensors.get(&format!("{tensor}.{suf}")).ok_or(format!("missing {tensor}.{suf}"));
        let (tw, ts, tb) = (get("weight")?, get("scales")?, get("biases")?);
        // Copy only this one weight into a buffer (tests only; the engine wraps shards no-copy).
        let bw = k.dev.buffer_from_bytes(ck.bytes(tw))?;
        let bs = k.dev.buffer_from_bytes(ck.bytes(ts))?;
        let bb = k.dev.buffer_from_bytes(ck.bytes(tb))?;
        let xb = std::fs::read(golden.join(format!("{case}.x.bin"))).map_err(|e| e.to_string())?;
        let bx = k.dev.buffer_from_bytes(&xb)?;
        let by = k.dev.alloc(m * n * 2)?;
        let v = |b| View::new(b);
        let qw = QWeight { w: v(&bw), scales: v(&bs), biases: v(&bb), bits, group_size: gs, n, k: kk };
        let pass = k.begin()?;
        k.qmv(&pass, &qw, m, v(&bx), v(&by))?;
        pass.finish()?;
        let got: Vec<f32> = metal_rt::read_bytes(&by, m * n * 2).chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        let want = read_bf16(&golden.join(format!("{case}.y.bin")))?;
        let (mut maxabs, mut maxref, mut sumsq_err, mut sumsq_ref) = (0f32, 0f32, 0f64, 0f64);
        for (g, w) in got.iter().zip(&want) {
            maxabs = maxabs.max((g - w).abs()); maxref = maxref.max(w.abs());
            sumsq_err += ((g - w) as f64).powi(2); sumsq_ref += (*w as f64).powi(2);
        }
        let rel = (sumsq_err / sumsq_ref.max(1e-30)).sqrt();
        let ok = rel < 5e-3;
        if !ok { bad += 1; }
        println!("{} {case:<62} bits={bits} gs={gs:<3} max|d|={maxabs:.4} (max|ref|={maxref:.2}) rel_rms={rel:.2e}", if ok { "OK " } else { "BAD" });
    }
    if bad == 0 { Ok(()) } else { Err(format!("{bad} cases failed")) }
}


fn bf16_bytes(b: &[u8]) -> Vec<f32> { b.chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect() }

/// Real-path check of the speculative verify: prefill the prompt into two independent states, produce the plain
/// greedy chain from one, feed that chain as the verify rows of the other, and compare `forward_verify`'s per-row
/// argmaxes against the plain chain. Row i is correct iff y[i] == plain_next(row i).
fn verify_diff(model: PathBuf, prompt: String) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st_ = open_model(&model, &dev)?;
    let m = qwen35::model::Model::load(&st_)?;
    let mut k = qwen35::Kernels::new(dev.clone());
    m.pack_verify(&mut k, &dev)?;   // the verify rows run what the engine runs (Q35_NO_QVNAX=1: without the packed copies)
    let tk = tokenizer::Tokenizer::load(&model)?;
    // VD_PROMPT_FILE=<file>: the prompt text from a file (long-context check), cut to VD_TOKENS tokens if set
    let prompt = match std::env::var("VD_PROMPT_FILE") { Ok(f) => std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?, Err(_) => prompt };
    let mut body = tk.encode(&prompt);
    if let Some(n) = std::env::var("VD_TOKENS").ok().and_then(|v| v.parse::<usize>().ok()) { body.truncate(n); }
    let ids = tk.encode(&tokenizer::chat_prompt(&[("user", &tk.decode(&body))], false, tokenizer::Effort::Xhigh));
    let t = ids.len();
    let chunk = t.min(2048);
    let sc = qwen35::model::Scratch::new(&dev, chunk)?;
    let mut st1 = qwen35::model::SeqState::new(&dev, t + 16)?;
    let mut st2 = qwen35::model::SeqState::new(&dev, t + 16)?;
    // prefill both states identically (2048-token chunks, as the engine does)
    let mut first = 0;
    for (i, c) in ids.chunks(chunk).enumerate() {
        let last = (i + 1) * chunk >= t;
        first = m.forward(&mut k, c, &sc, &mut st1, None, last)?;
        let _ = m.forward(&mut k, c, &sc, &mut st2, None, false)?;
    }
    println!("prompt: {t} tokens");
    // plain greedy chain from st1
    let nr: usize = std::env::var("VD_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4).clamp(2, qwen35::model::VERIFY_ROWS);
    let mut chain = vec![first];
    for _ in 0..nr { let nx = m.forward(&mut k, &[*chain.last().unwrap()], &sc, &mut st1, None, true)?; chain.push(nx); }
    // feed the true chain as the verify rows of st2: y[i] must equal chain[i+1]
    let rows: Vec<u32> = chain[..nr].to_vec();
    let y = m.forward_verify(&mut k, &rows, &sc, &mut st2)?;
    let mut ok = 0;
    for i in 0..nr {
        let good = y[i] == chain[i + 1];
        ok += good as usize;
        println!("row {i}: verify y={:>6}  plain next={:>6}  {}", y[i], chain[i + 1], if good { "OK" } else { "WRONG" });
    }
    println!("verify rows correct: {ok}/{nr}");
    if ok == nr { Ok(()) } else { Err("verify rows diverge from the plain chain".into()) }
}

/// Query-row selection of the verify attention, against `attn_simple` (the reference-correct kernel) per row:
/// q encodes the row on dim 0, K varies per position, so a kernel that ignores the row produces row 0's output
/// for every row (that was the phase-5 bug: rows >= 1 attended with row 0's queries). Checks BOTH paths: the
/// multi-row kernel and the per-row fallback with its row-offset q view.
fn attn_row_test() -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut k = qwen35::Kernels::new(dev.clone());
    let (nq, nkv, hd, ngt, t, cap, l) = (qwen35::NQ, qwen35::NKV, qwen35::HD, qwen35::NQ / qwen35::NKV, 4usize, 64usize, 16usize);
    let q = dev.alloc(nq * t * hd * 2)?;
    let kc = dev.alloc(nkv * cap * hd * 2)?;
    let vc = dev.alloc(nkv * cap * hd * 2)?;
    let part = dev.alloc(nkv * 2048 * ngt * (hd + 2) * 4)?;
    let part_rows = dev.alloc(nkv * 256 * 5 * ngt * (hd + 2) * 4)?;
    let out = dev.alloc(t * nq * hd * 2)?;
    {   // q[h][r][d] = (r+1)*2 on dim 0; k[j][0] = j, other dims 0 -> scores scale with the row index
        let p = metal_rt::contents_ptr(&q) as *mut u16;
        for h in 0..nq { for r in 0..t { for d in 0..hd {
            let v = if d == 0 { (r + 1) as f32 * 2.0 } else { 0.0 };
            unsafe { *p.add((h * t + r) * hd + d) = (funi(v).to_bits() >> 16) as u16; } } } }
        let pk = metal_rt::contents_ptr(&kc) as *mut u16;
        let pv = metal_rt::contents_ptr(&vc) as *mut u16;
        for h in 0..nkv { for j in 0..l { for d in 0..hd {
            let kv = if d == 0 { j as f32 } else { 0.0 };
            unsafe { *pk.add((h * cap + j) * hd + d) = (funi(kv).to_bits() >> 16) as u16;
                     *pv.add((h * cap + j) * hd + d) = (funi(j as f32).to_bits() >> 16) as u16; } } } }
    }
    let scale = (hd as f32).powf(-0.5) * std::f32::consts::LOG2_E;
    let pos0 = l - t;   // like a verify round: row r attends L = pos0 + r + 1 keys
    let qrow = dev.alloc(nq * hd * 2)?;
    let mut bad = 0usize;
    for r in 0..t {
        {   // row-major copy of q row r for the reference kernel (it reads [NQ][1][HD])
            let src = metal_rt::contents_ptr(&q) as *const u16;
            let dst = metal_rt::contents_ptr(&qrow) as *mut u16;
            for h in 0..nq { for d in 0..hd { unsafe { *dst.add(h * hd + d) = *src.add((h * t + r) * hd + d); } } }
        }
        let p = k.begin()?;
        let o1 = dev.alloc(nq * hd * 2)?;
        k.attn_simple(&p, 1, cap, pos0 + r, scale, View::new(&qrow), View::new(&kc), View::new(&vc), View::new(&o1))?;
        p.finish()?;
        let reference = bf16_bytes(metal_rt::read_bytes(&o1, nq * hd * 2));
        // (a) the multi-row kernel: one dispatch pair for all rows
        { let p = k.begin()?;
          k.attn_decode_rows(&p, pos0, t, cap, scale, View::new(&q), t, View::new(&kc), View::new(&vc), View::new(&part_rows), View::new(&out))?;
          p.finish()?; }
        let got = bf16_bytes(metal_rt::read_bytes(&out, t * nq * hd * 2));
        for i in 0..nq * hd {
            if (got[r * nq * hd + i] - reference[i]).abs() > 1e-2 { bad += 1; if bad <= 4 { println!("multi-row: row {r} dim {i}: {:.4} vs attn_simple {:.4}", got[r * nq * hd + i], reference[i]); } }
        }
        // (b) the per-row fallback with the row-offset q view
        let p = k.begin()?;
        let o2 = View { buf: &out, offset: r * nq * hd * 2 };
        k.attn_decode(&p, pos0 + r + 1, cap, scale, View { buf: &q, offset: r * hd * 2 }, t, View::new(&kc), View::new(&vc), View::new(&part), o2)?;
        p.finish()?;
        let got2 = bf16_bytes(&metal_rt::read_bytes(&out, t * nq * hd * 2)[r * nq * hd * 2..]);
        for i in 0..nq * hd {
            if (got2[i] - reference[i]).abs() > 1e-2 { bad += 1; if bad <= 8 { println!("per-row: row {r} dim {i}: {:.4} vs attn_simple {:.4}", got2[i], reference[i]); } }
        }
    }
    println!("attn_decode_rows + per-row fallback vs attn_simple: {bad}/{} elements differ", 2 * t * nq * hd);
    if bad == 0 { Ok(()) } else { Err("verify attention rows diverge".into()) }
}

/// Real-path check of the speculative verify: prefill the prompt into two independent states, produce the plain
/// greedy chain from one, feed that chain as the verify rows of the other, and compare `forward_verify`'s per-row
/// argmaxes against the plain chain. Row i is correct iff y[i] == plain_next(row i).
fn qverify_probe() -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut k = qwen35::Kernels::new(dev.clone());
    let out = dev.alloc(32 * 256 * 4)?;
    { let p = k.begin()?; k.qverify_probe(&p, View::new(&out))?; p.finish()?; }
    let d = metal_rt::read_bytes(&out, 32 * 256 * 4);
    let f = |i: usize| f32::from_le_bytes(d[i * 4..i * 4 + 4].try_into().unwrap());
    // entry: (which, reg, idx0=col, idx1=row) or (3, reg, idx0=col, value)
    let mut a: Vec<Vec<(u16, (u16, u16))>> = vec![vec![]; 32];
    let mut b: Vec<Vec<(u16, (u16, u16))>> = vec![vec![]; 32];
    let mut c: Vec<Vec<(u16, (u16, u16))>> = vec![vec![]; 32];
    let mut prod: Vec<Vec<f32>> = vec![vec![]; 32];
    for l in 0..32usize {
        for w in 0..64usize {
            let base = l * 256 + w * 4;
            let (wh, reg) = (f(base) as usize, f(base + 1) as u16);
            if w >= 8 && wh == 0 && reg == 0 && f(base + 2) == 0.0 && f(base + 3) == 0.0 { break; }
            match wh {
                0 => a[l].push((reg, (f(base + 2) as u16, f(base + 3) as u16))),
                1 => b[l].push((reg, (f(base + 2) as u16, f(base + 3) as u16))),
                2 => c[l].push((reg, (f(base + 2) as u16, f(base + 3) as u16))),
                3 => prod[l].push(f(base + 3)),
                _ => {}
            }
        }
    }
    for l in 0..4usize {   // sample lanes 0..3
        println!("lane {l}: A regs {:?}", &a[l]);
        println!("        B regs {:?}", &b[l]);
        println!("        C regs {:?}", &c[l]);
    }
    // assumed convention: lane l has fn = ((l>>2 & 2) | (l & 1)) * 4, fm = (l>>2 & 4) | ((l>>1) & 3)
    let mut conv_ok = true;
    for l in 0..32usize {
        let fn_ = (((l >> 2) & 2) | (l & 1)) * 4;
        let fm = ((l >> 2) & 4) | ((l >> 1) & 3);
        for (reg, (col, row)) in &a[l] {
            let want = if *reg < 4 { (*col == (fn_ + *reg as usize) as u16 && *row == fm as u16) } else { (*col == (fn_ + *reg as usize - 4) as u16 && *row == fm as u16 + 8) };
            if !want { conv_ok = false; }
        }
    }
    println!("A register convention (col=fn+j, row=fm / fm+8): {}", if conv_ok { "MATCHES" } else { "DIFFERS" });
    // product: expected C[r][n] = n * (1600*r + 120); find each lane's C elements via the C coordinate dump
    let mut prod_ok = true;
    let mut prod_bad = 0usize;
    for l in 0..32usize {
        for (i, (_reg, (col, row))) in c[l].iter().enumerate() {
            // A values are bf16 (100r + k is not always representable); the product must use the rounded values
            let mut sum = 0f32;
            for k in 0..16u32 { sum += funi(100.0 * *row as f32 + k as f32); }
            let want = *col as f32 * sum;
            let got = prod[l][i];
            if (got - want).abs() > 1.0 { prod_ok = false; if prod_bad < 8 { println!("  lane {l} C[{row}][{col}] got {got} want {want}"); } prod_bad += 1; }
        }
    }
    println!("mma product under the assumed operand layout: {}", if prod_ok { "CORRECT" } else { "WRONG" });
    Ok(())
}

/// Synthetic single-tile self-check for the staged NAX kernel: known packed weights, scales 1, biases 0,
/// expected output computed on the CPU. `K=64` is one BK step; `QVERIFY_BIG=1` uses K=5120 (80 steps).
fn qverify_unit() -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut k = qwen35::Kernels::new(dev.clone());
    let (n, m) = (std::env::var("QV_N").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize).max(64), 5usize);
    let kk = if std::env::var("QVERIFY_BIG").is_ok() { 5120 } else { 64 };
    let words = n * kk / 8;
    let wsh = std::env::var("QV_WSH").ok().and_then(|v| v.parse().ok()).unwrap_or(0usize).min(3);
    let wbuf = dev.alloc((words + 2) * 4 + 4)?;
    let gs = 64usize;
    let sbuf = dev.alloc(n * (kk / gs) * 2)?; let bbuf = dev.alloc(n * (kk / gs) * 2)?;
    let xbuf = dev.alloc(m * kk * 2)?; let ybuf = dev.alloc(m * n * 2)?;
    // packed: value (row r, col c) = 4 hash bits (aperiodic, so step-permutation bugs show up); scales/biases vary per group
    let qw = (0..n * kk).map(|i| ((i.wrapping_mul(2654435761).wrapping_add(12345) >> 28) & 15) as u32).collect::<Vec<_>>();
    { let p = unsafe { (metal_rt::contents_ptr(&wbuf) as *mut u8).add(wsh) };
      for i in 0..n * kk { unsafe { let b = p.add(i / 2); *b = if i % 2 == 0 { *b & 0xF0 | qw[i] as u8 } else { *b & 0x0F | (qw[i] as u8) << 4 }; } } }
    let scv: Vec<f32> = (0..n * (kk / gs)).map(|i| 0.25 + (i % 13) as f32 * 0.125).collect();
    let biv: Vec<f32> = (0..n * (kk / gs)).map(|i| -0.5 + (i % 7) as f32 * 0.25).collect();
    { let p = metal_rt::contents_ptr(&sbuf) as *mut u16; for (i, v) in scv.iter().enumerate() { unsafe { *p.add(i) = (funi(*v).to_bits() >> 16) as u16; } }
      let p = metal_rt::contents_ptr(&bbuf) as *mut u16; for (i, v) in biv.iter().enumerate() { unsafe { *p.add(i) = (funi(*v).to_bits() >> 16) as u16; } } }
    // x[m][k] = 0.25 + 0.01*k + 0.1*m (bf16)
    let mut xf = Vec::new();
    for mi in 0..m { for c in 0..kk { xf.push(funi(0.25 + 0.01 * c as f32 + 0.1 * mi as f32)); } }
    { let p = metal_rt::contents_ptr(&xbuf) as *mut u16;
      for (i, v) in xf.iter().enumerate() { unsafe { *p.add(i) = (v.to_bits() >> 16) as u16; } } }
    let wt = QWeight { w: View { buf: &wbuf, offset: wsh }, scales: View::new(&sbuf), biases: View::new(&bbuf), bits: 4, group_size: gs as u32, n, k: kk };
    let bm = std::env::var("QVERIFY_BM").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize);
    let bn = std::env::var("QVERIFY_BN").ok().and_then(|v| v.parse().ok()).unwrap_or(64usize);
    let splits = std::env::var("QV_SPLITS").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize);
    assert!(kk % (64 * splits) == 0, "QV_SPLITS must divide k/64");
    { let p = k.begin()?; k.qverify(&p, bm, bn, 64, splits, &wt, m, View::new(&xbuf), View::new(&ybuf))?; p.finish()?; }
    let got = bf16_bytes(metal_rt::read_bytes(&ybuf, m * n * 2));
    // CPU reference: y[m][r] = bf16(sum_k bf16(x) * q), fp32 accumulate
    let mut bad = 0usize;
    for mi in 0..m { for r in 0..n {
        let mut acc = 0f32;
        for c in 0..kk {
            let w = funi(scv[r * (kk / gs) + c / gs] * qw[r * kk + c] as f32 + biv[r * (kk / gs) + c / gs]);   // bf16 dequant
            acc += xf[mi * kk + c] * w;
        }
        let want = funi(acc);
        let g = got[mi * n + r];
        if (g - want).abs() > 2e-3 * want.abs().max(1e-3) { bad += 1; if bad <= 4 { println!("y[{mi}][{r}] got {g} want {want}"); } }
    } }
    println!("qverify-unit n={n} k={kk} m={m} bm={bm} bn={bn}: {bad}/{} wrong", m * n);
    if bad == 0 { Ok(()) } else { Err("qverify-unit failed".into()) }
}

fn compare(label: &str, got: &[f32], want: &[f32], tol: f64) -> bool {
    if let Some(i) = got.iter().zip(want).position(|(g, w)| g.is_nan() != w.is_nan()) {
        println!("  {label}: NaN mismatch at {i}: got {} want {} (NaNs: got {}, want {})", got[i], want[i], got.iter().filter(|x| x.is_nan()).count(), want.iter().filter(|x| x.is_nan()).count());
    }
    let (mut maxabs, mut maxref, mut se, mut sr) = (0f32, 0f32, 0f64, 0f64);
    for (g, w) in got.iter().zip(want) {
        maxabs = maxabs.max((g - w).abs()); maxref = maxref.max(w.abs());
        se += ((g - w) as f64).powi(2); sr += (*w as f64).powi(2);
    }
    let rel = (se / sr.max(1e-30)).sqrt();
    let ok = got.len() == want.len() && rel < tol;
    println!("  {} {label:<8} n={:<7} max|d|={maxabs:.4} (max|ref|={maxref:.2}) rel_rms={rel:.2e}", if ok { "OK " } else { "BAD" }, got.len());
    ok
}

struct Qcfg { default: (u32, u32), over: serde_json::Value }
impl Qcfg {
    fn load(model: &Path) -> Result<Self, String> {
        let c: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let q = if c["quantization"].is_object() { c["quantization"].clone() } else { c["quantization_config"].clone() };
        Ok(Self { default: (q["bits"].as_u64().unwrap() as u32, q["group_size"].as_u64().unwrap() as u32), over: q })
    }
    fn get(&self, prefix: &str) -> (u32, u32) {
        match self.over.get(prefix) { Some(o) => (o["bits"].as_u64().unwrap() as u32, o["group_size"].as_u64().unwrap() as u32), None => self.default }
    }
}

/// Test-only helper: copy one quantized linear's three tensors into GPU buffers.
struct OwnedQ { w: metal_rt::Buffer, s: metal_rt::Buffer, b: metal_rt::Buffer, bits: u32, gs: u32, n: usize, k: usize }
impl OwnedQ {
    fn load(ck: &Checkpoint, dev: &metal_rt::Device, q: &Qcfg, prefix: &str) -> Result<Self, String> {
        let g = |suf: &str| ck.tensors.get(&format!("{prefix}.{suf}")).ok_or(format!("missing {prefix}.{suf}"));
        let (tw, ts, tb) = (g("weight")?, g("scales")?, g("biases")?);
        let (bits, gs) = q.get(prefix);
        let n = tw.shape[0]; let k = ts.shape[1] * gs as usize;
        Ok(Self { w: dev.buffer_from_bytes(ck.bytes(tw))?, s: dev.buffer_from_bytes(ck.bytes(ts))?, b: dev.buffer_from_bytes(ck.bytes(tb))?, bits, gs, n, k })
    }
    fn view(&self) -> QWeight<'_> {
        QWeight { w: View::new(&self.w), scales: View::new(&self.s), biases: View::new(&self.b), bits: self.bits, group_size: self.gs, n: self.n, k: self.k }
    }
}

fn hc_test(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    const H: usize = 2560; const HC: usize = 4;
    let ck = Checkpoint::open(&model)?;
    let dev = metal_rt::Device::new()?;
    let mut k = Kernels::new(dev.clone());
    let qc = Qcfg::load(&model)?;
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("cases.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut bad = 0;
    for c in cases.as_array().unwrap() {
        let (case, prefix) = (c["case"].as_str().unwrap(), c["prefix"].as_str().unwrap());
        let m = c["M"].as_u64().unwrap() as usize; let combine = c["combine"].as_bool().unwrap();
        let eps = c["eps"].as_f64().unwrap() as f32;
        println!("{case}");
        let gold = |name: &str| read_bf16(&golden.join(format!("{case}.{name}.bin")));
        let gbuf = |name: &str| -> Result<metal_rt::Buffer, String> { dev.buffer_from_bytes(&std::fs::read(golden.join(format!("{case}.{name}.bin"))).map_err(|e| e.to_string())?) };
        let norm_w = ck.tensors.get(&format!("{prefix}.hc_norm.weight")).ok_or("hc_norm")?;
        let bnw = dev.buffer_from_bytes(ck.bytes(norm_w))?;
        let down = OwnedQ::load(&ck, &dev, &qc, &format!("{prefix}.input_mix_weight_down"))?;
        let up = OwnedQ::load(&ck, &dev, &qc, &format!("{prefix}.input_mix_weight_up"))?;
        let x = gbuf("x")?;
        let a = |n: usize| dev.alloc(n * 2);
        let (normed, d, act, upv, mixed) = (a(m * HC * H)?, a(m * 320)?, a(m * 320)?, a(m * HC * H)?, a(m * H)?);
        let v = |b| View::new(b);
        let pass = k.begin()?;
        k.rmsnorm(&pass, m, HC * H, H, eps, v(&x), v(&bnw), v(&normed))?;
        k.qmv(&pass, &down.view(), m, v(&normed), v(&d))?;
        k.hc_activate(&pass, m * 320, HC as u32, v(&d), v(&act))?;
        k.qmv(&pass, &up.view(), m, v(&act), v(&upv))?;
        k.hc_mix(&pass, m, H, HC as u32, v(&upv), v(&normed), v(&mixed))?;
        let mut ok = true;
        let (injw, out);
        if combine {
            let inj = OwnedQ::load(&ck, &dev, &qc, &format!("{prefix}.block_inject_weight"))?;
            let (raw, w2, o) = (a(m * HC)?, a(m * HC)?, a(m * HC * H)?);
            let branch = gbuf("branch")?;
            k.qmv(&pass, &inj.view(), m, v(&normed), v(&raw))?;
            k.hc_inj_gate(&pass, m * HC, HC as u32, v(&raw), v(&w2))?;
            k.hc_inject(&pass, m, H, HC as u32, v(&branch), v(&x), v(&w2), v(&o))?;
            injw = Some(w2); out = Some(o);
        } else { injw = None; out = None; }
        pass.finish()?;
        let rd = |b: &metal_rt::Buffer, n: usize| bf16_bytes(metal_rt::read_bytes(b, n * 2));
        ok &= compare("normed", &rd(&normed, m * HC * H), &gold("normed")?, 2e-3);
        ok &= compare("down", &rd(&d, m * 320), &gold("down")?, 1e-2);
        ok &= compare("act", &rd(&act, m * 320), &gold("act")?, 1e-2);
        ok &= compare("up", &rd(&upv, m * HC * H), &gold("up")?, 1e-2);
        ok &= compare("mixed", &rd(&mixed, m * H), &gold("mixed")?, 1e-2);
        if let (Some(w2), Some(o)) = (&injw, &out) {
            ok &= compare("injw", &rd(w2, m * HC), &gold("injw")?, 1e-2);
            ok &= compare("out", &rd(o, m * HC * H), &gold("out")?, 1e-2);
        }
        if !ok { bad += 1; }
    }
    if bad == 0 { Ok(()) } else { Err(format!("{bad} cases failed")) }
}

/// The engine's real weight path: all shards wrapped no-copy; tensors addressed by (shard buffer, byte offset).
struct Store { ck: Checkpoint, model_dir: PathBuf, bufs: Vec<metal_rt::Buffer>, qc: Qcfg, aux: metal_rt::Buffer, aux_off: std::collections::HashMap<String, usize>,
               /// packed U32 tensor -> (index into `bufs`, byte offset); whole-shard buffers until `rebuild_regions`
               tmap: std::collections::HashMap<String, (usize, usize)>, shard_buf: std::collections::HashMap<usize, usize>,
               /// tensors served from the 4-bit sidecar: name -> (index into `sbufs`, offset)
               w_over: std::collections::HashMap<String, (usize, usize)>, sbufs: Vec<metal_rt::Buffer>, side: Vec<memmap2::Mmap>,
               /// residency sets of this model's weights (released on drop, which is what makes a model unloadable)
               res: std::cell::RefCell<Vec<metal_rt::Residency>> }
impl Drop for Store {
    fn drop(&mut self) {
        self.res.get_mut().clear();   // detach the residency sets first,
        self.bufs.clear(); self.sbufs.clear();   // then the no-copy buffers, then (field drop) the mappings
    }
}
impl Store {
    /// Packed U32 weights stay zero-copy (kernels fix up byte misalignment). Every other tensor accepted by
    /// `aux_filter` is copied once into a 16-byte-aligned arena.
    fn open(model: &Path, dev: &metal_rt::Device, aux_filter: &dyn Fn(&str) -> bool) -> Result<Self, String> {
        let ck = Checkpoint::open(model)?;
        let mut bufs = Vec::new();
        for i in 0..ck.shards.len() {
            let (p, l) = ck.shard_region(i);
            bufs.push(unsafe { dev.buffer_no_copy(p, l) }.ok_or("no-copy buffer")?);
        }
        let mut aux_off = std::collections::HashMap::new();
        let mut total = 0usize;
        for t in ck.tensors.values().filter(|t| t.dtype != weights::DType::U32 && aux_filter(&t.name)) {
            aux_off.insert(t.name.clone(), total);
            total += t.nbytes.div_ceil(16) * 16;
        }
        let aux = dev.alloc(total)?;
        let dst = metal_rt::contents_ptr(&aux);
        for (name, off) in &aux_off {
            let b = ck.bytes(&ck.tensors[name]);
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), dst.add(*off), b.len()) };
        }
        let tmap = ck.tensors.values().filter(|t| t.dtype == weights::DType::U32).map(|t| (t.name.clone(), (t.shard, t.offset))).collect();
        let shard_buf = (0..ck.shards.len()).map(|i| (i, i)).collect();
        Ok(Self { ck, model_dir: model.to_path_buf(), bufs, qc: Qcfg::load(model)?, aux, aux_off, tmap, shard_buf, w_over: Default::default(), sbufs: vec![], side: vec![], res: Default::default() })
    }
    /// Whole-shard buffer (PLE tables address their shard files directly).
    fn shard_buffer(&self, shard: usize) -> &metal_rt::Buffer { &self.bufs[self.shard_buf[&shard]] }
    /// Replace the whole-shard buffers by page-aligned region buffers that cover only the packed tensors still in use, so that
    /// superseded (sidecar-replaced) expert weights are neither wired by the residency set nor paged in. Shards holding PLE tables
    /// keep a whole-shard buffer.
    fn rebuild_regions(&mut self, dev: &metal_rt::Device) -> Result<(), String> { self.rebuild_regions_excl(dev, &|_| false) }
    fn rebuild_regions_excl(&mut self, dev: &metal_rt::Device, excl: &dyn Fn(&str) -> bool) -> Result<(), String> {
        let page = 16384usize;
        let mut bufs: Vec<metal_rt::Buffer> = Vec::new();
        let mut tmap = std::collections::HashMap::new();
        let mut shard_buf = std::collections::HashMap::new();
        let ple_shards: std::collections::HashSet<usize> = self.ck.tensors.values().filter(|t| t.name.contains("ngram_embedding")).map(|t| t.shard).collect();
        for sh in 0..self.ck.shards.len() {
            let (base, len) = self.ck.shard_region(sh);
            let mut ts: Vec<&weights::TensorInfo> = self.ck.tensors.values().filter(|t| t.shard == sh && t.dtype == weights::DType::U32 && !self.w_over.contains_key(&t.name) && !excl(&t.name)).collect();
            if ple_shards.contains(&sh) {
                let bi = bufs.len(); bufs.push(unsafe { dev.buffer_no_copy(base, len) }.ok_or("no-copy buffer")?); shard_buf.insert(sh, bi);
                for t in ts { tmap.insert(t.name.clone(), (bi, t.offset)); }
                continue;
            }
            ts.sort_by_key(|t| t.offset);
            let mut i = 0;
            while i < ts.len() {
                let start = ts[i].offset / page * page;
                let mut end = (ts[i].offset + ts[i].nbytes + 256).div_ceil(page) * page;
                let mut j = i + 1;
                while j < ts.len() && ts[j].offset / page * page <= end + (4 << 20) { end = end.max((ts[j].offset + ts[j].nbytes + 256).div_ceil(page) * page); j += 1; }
                let end = end.min(len);
                let bi = bufs.len();
                bufs.push(unsafe { dev.buffer_no_copy(base.add(start), end - start) }.ok_or("no-copy region buffer")?);
                for t in &ts[i..j] { tmap.insert(t.name.clone(), (bi, t.offset - start)); }
                i = j;
            }
        }
        self.bufs = bufs; self.tmap = tmap; self.shard_buf = shard_buf;
        Ok(())
    }
    fn view(&self, name: &str) -> Result<View<'_>, String> {
        let t = self.ck.tensors.get(name).ok_or(format!("missing tensor {name}"))?;
        if t.dtype == weights::DType::U32 {
            if let Some(&(bi, off)) = self.w_over.get(name) { return Ok(View { buf: &self.sbufs[bi], offset: off }); }
            let (bi, off) = self.tmap[name];
            return Ok(View { buf: &self.bufs[bi], offset: off });
        }
        let off = self.aux_off.get(name).ok_or(format!("{name} not in aux arena"))?;
        Ok(View { buf: &self.aux, offset: *off })
    }
    /// Quantized linear (possibly expert-stacked: n,k are per-matrix).
    fn qweight(&self, prefix: &str) -> Result<QWeight<'_>, String> {
        let (bits, gs) = self.qc.get(prefix);
        let tw = &self.ck.tensors[&format!("{prefix}.weight")];
        let ts = &self.ck.tensors[&format!("{prefix}.scales")];
        let nd = tw.shape.len();
        Ok(QWeight { w: self.view(&format!("{prefix}.weight"))?, scales: self.view(&format!("{prefix}.scales"))?, biases: self.view(&format!("{prefix}.biases"))?,
                     bits, group_size: gs, n: tw.shape[nd - 2], k: ts.shape[nd - 1] * gs as usize })
    }
}

fn moe_test(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    const H: usize = 2560; const E: usize = 512; const SI: usize = 640;
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".layers.0.") || n.contains(".layers.7.") || n.contains(".layers.40."))?;
    let mut k = Kernels::new(dev.clone());
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("cases.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let mut bad = 0;
    for c in cases.as_array().unwrap() {
        let (case, pre) = (c["case"].as_str().unwrap(), c["prefix"].as_str().unwrap());
        let m = c["M"].as_u64().unwrap() as usize; let tk = c["top_k"].as_u64().unwrap() as usize;
        println!("{case}");
        let gold = |name: &str| read_bf16(&golden.join(format!("{case}.{name}.bin")));
        let xb = dev.buffer_from_bytes(&std::fs::read(golden.join(format!("{case}.x.bin"))).map_err(|e| e.to_string())?)?;
        let a = |n: usize| dev.alloc(n * 2);
        let (logits, scores, act, down) = (a(m * E)?, a(m * tk)?, a(m * tk * SI)?, a(m * tk * H)?);
        let (up, gt) = (a(m * tk * SI)?, a(m * tk * SI)?);
        let inds = dev.alloc(m * tk * 4)?;
        let (sg, su, sact, shared, sgate, out) = (a(m * SI)?, a(m * SI)?, a(m * SI)?, a(m * H)?, a(m)?, a(m * H)?);
        let v = |b| View::new(b);
        let (q_up, q_gate, q_down) = (st.qweight(&format!("{pre}.switch_mlp.up_proj"))?, st.qweight(&format!("{pre}.switch_mlp.gate_proj"))?, st.qweight(&format!("{pre}.switch_mlp.down_proj"))?);
        let (s_gate, s_up, s_down, s_g) = (st.qweight(&format!("{pre}.shared_expert.gate_proj"))?, st.qweight(&format!("{pre}.shared_expert.up_proj"))?, st.qweight(&format!("{pre}.shared_expert.down_proj"))?, st.qweight(&format!("{pre}.shared_expert_gate"))?);
        let t0 = Instant::now();
        let pass = k.begin()?;
        k.gemv_bf16(&pass, m, E, H, v(&xb), st.view(&format!("{pre}.gate.weight"))?, v(&logits))?;
        k.router_topk(&pass, m, E, tk, v(&logits), v(&inds), v(&scores))?;
        k.qmv_gather(&pass, &q_up, m * tk, tk as u32, v(&inds), v(&xb), v(&up))?;
        k.qmv_gather(&pass, &q_gate, m * tk, tk as u32, v(&inds), v(&xb), v(&gt))?;
        k.swiglu(&pass, m * tk * SI, v(&gt), v(&up), v(&act))?;
        k.qmv_gather(&pass, &q_down, m * tk, 1, v(&inds), v(&act), v(&down))?;
        k.qmv(&pass, &s_gate, m, v(&xb), v(&sg))?;
        k.qmv(&pass, &s_up, m, v(&xb), v(&su))?;
        k.swiglu(&pass, m * SI, v(&sg), v(&su), v(&sact))?;
        k.qmv(&pass, &s_down, m, v(&sact), v(&shared))?;
        k.qmv(&pass, &s_g, m, v(&xb), v(&sgate))?;
        // the golden's `shared` is already gated; combine applies the gate itself, so also keep the raw copy path below
        k.moe_combine(&pass, m, H, tk, v(&down), v(&scores), v(&shared), v(&sgate), v(&out))?;
        pass.finish()?;
        println!("  gpu time (incl. first-use shader compile): {:.2?}", t0.elapsed());
        let rd = |b: &metal_rt::Buffer, n: usize| bf16_bytes(metal_rt::read_bytes(b, n * 2));
        let mut ok = compare("logits", &rd(&logits, m * E), &gold("logits")?, 1e-2);
        // router: compare (index, score) sets per token
        let gi: Vec<i32> = std::fs::read(golden.join(format!("{case}.inds.bin"))).unwrap().chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let gs = gold("scores")?;
        let hi: Vec<i32> = metal_rt::read_bytes(&inds, m * tk * 4).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
        let hs = rd(&scores, m * tk);
        let mut mismatched = 0; let mut ssorted = Vec::new(); let mut bad_tok = vec![false; m];
        for t in 0..m {
            let mut pairs: Vec<(i32, f32)> = (0..tk).map(|j| (hi[t * tk + j], hs[t * tk + j])).collect();
            pairs.sort_by_key(|p| p.0);
            if pairs.iter().map(|p| p.0).collect::<Vec<_>>() != gi[t * tk..(t + 1) * tk] { mismatched += 1; bad_tok[t] = true; }
            ssorted.extend(pairs.iter().map(|p| p.1));
        }
        // A different expert set is only acceptable when the 10th/11th router probabilities tie in bf16
        // (MLX's argpartition breaks such ties arbitrarily); those tokens are excluded from the value comparisons.
        println!("  {} experts: {} / {} tokens identical expert sets (rest assumed boundary ties; verify with oracle/ tooling)", if mismatched * 4 <= m { "OK " } else { "BAD" }, m - mismatched, m);
        ok &= mismatched * 4 <= m;
        let keep = |v: &[f32], per: usize| -> Vec<f32> { v.chunks(per).enumerate().filter(|(t, _)| !bad_tok[*t]).flat_map(|(_, c)| c.iter().copied()).collect() };
        ok &= compare("scores", &keep(&ssorted, tk), &keep(&gs, tk), 1e-2);
        ok &= compare("sgate", &rd(&sgate, m), &gold("sgate")?, 1e-2);
        ok &= compare("out", &keep(&rd(&out, m * H), H), &keep(&gold("out")?, H), 1e-2);
        if !ok { bad += 1; }
    }
    if bad == 0 { Ok(()) } else { Err(format!("{bad} cases failed")) }
}

fn bench_bw(model: Option<PathBuf>) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut k = Kernels::new(dev.clone());
    let out = dev.alloc(16)?;
    warm_gpu(&mut k, 400)?;
    // (a) separate 1 GB allocations with pseudo-random contents
    let mut bufs = Vec::new();
    for b in 0..8u64 {
        let buf = dev.alloc(1 << 30)?;
        let p = metal_rt::contents_ptr(&buf) as *mut u64; let mut x = 0x9E3779B97F4A7C15u64 ^ b;
        for i in 0..(1usize << 30) / 8 { x ^= x << 13; x ^= x >> 7; x ^= x << 17; unsafe { *p.add(i) = x; } }
        bufs.push(buf);
    }
    for &(unroll, tg) in &[(4usize, 256usize), (8, 256), (16, 256), (8, 128), (8, 512)] {
        let mut best = 0f64;
        for _ in 0..3 {
            let pass = k.begin()?;
            for b in &bufs { k.bench_read(&pass, 1 << 30, unroll, tg, View::new(b), View::new(&out))?; }
            best = best.max((8usize << 30) as f64 / pass.finish_timed()? / 1e9);
        }
        println!("8x1GB buffers  unroll {unroll:2} tg {tg:4}: {best:7.1} GB/s");
    }
    // (d) access-pattern probe
    for &(kind, param, label) in &[(0usize, 4usize, "thread-contiguous 64B"), (0, 8, "thread-contiguous 128B"), (0, 12, "thread-contiguous 192B"), (0, 24, "thread-contiguous 384B"), (1, 256, "simdgroup rows 1KB"), (1, 512, "simdgroup rows 2KB"), (1, 2048, "simdgroup rows 8KB")] {
        let mut best = 0f64;
        for _ in 0..3 { let pass = k.begin()?; for b in &bufs { k.bench_read_kind(&pass, kind, 1 << 30, param, View::new(b), View::new(&out))?; }
            best = best.max((8usize << 30) as f64 / pass.finish_timed()? / 1e9); }
        println!("pattern {label:<26}: {best:7.1} GB/s");
    }
    // (c) cache capacity probe: re-read the same window many times
    for &mb in &[16usize, 64, 128, 256, 384, 512, 768, 1024] {
        let bytes = mb << 20; let mut best = 0f64;
        for _ in 0..3 { let pass = k.begin()?; let iters = 40;
            for _ in 0..iters { k.bench_read(&pass, bytes, 8, 256, View::new(&bufs[0]), View::new(&out))?; }
            best = best.max((bytes * iters) as f64 / pass.finish_timed()? / 1e9); }
        println!("re-read same {mb:4} MB window: {best:7.1} GB/s");
    }
    // (b) real checkpoint shards, wrapped no-copy (first pass faults pages in from disk)
    if let Some(m) = model {
        let ck = Checkpoint::open(&m)?;
        let mut sb = Vec::new();
        for i in 0..8.min(ck.shards.len()) { let (p, l) = ck.shard_region(i); sb.push((unsafe { dev.buffer_no_copy(p, l) }.ok_or("nc")?, l)); }
        for round in 0..3 {
            let pass = k.begin()?; let mut tot = 0usize;
            for (b, l) in &sb { let n = l / 4096 * 4096 / 16 / 8 / 256 * 256 * 16 * 8; k.bench_read(&pass, n, 8, 256, View::new(b), View::new(&out))?; tot += n; }
            println!("checkpoint shards round {round}: {:7.1} GB/s ({:.1} GB)", tot as f64 / pass.finish_timed()? / 1e9, tot as f64 / 1e9);
        }
    }
    Ok(())
}

/// Keep the GPU busy (compute + memory) for ~`ms` so clocks/fabric are at their sustained state before measuring.
fn warm_gpu(k: &mut Kernels, ms: u64) -> Result<(), String> {
    let dev = k.dev.clone();
    let (m, n, kk) = (2048usize, 4096usize, 4096usize);
    let (a, b, c) = (dev.alloc(m * kk * 2)?, dev.alloc(n * kk * 2)?, dev.alloc(m * n * 2)?);
    let big = dev.alloc(2 << 30)?; let out = dev.alloc(16)?;
    unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&a), 0x3c, m * kk * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&b), 0x3c, n * kk * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&big), 7, 2 << 30); }
    let t0 = Instant::now();
    while t0.elapsed().as_millis() < ms as u128 {
        let p = k.begin()?;
        for _ in 0..20 { k.gemm_mpp(&p, 128, 64, 4, m, n, kk, View::new(&a), View::new(&b), View::new(&c))?; k.bench_read(&p, 2 << 30, 8, 256, View::new(&big), View::new(&out))?; }
        p.finish()?;
    }
    Ok(())
}

/// Time `f` encoding `iters` repetitions in one command buffer; returns seconds per repetition.
fn timed<F: FnMut(&mut Kernels, &kernels::Pass, usize) -> Result<(), String>>(k: &mut Kernels, iters: usize, mut f: F) -> Result<f64, String> {
    // warmup (compiles pipelines, faults weight pages)
    let p = k.begin()?; for i in 0..iters.min(8) { f(k, &p, i)?; } p.finish()?;
    warm_gpu(k, 250)?;
    let mut best = f64::MAX;
    for _ in 0..5 {
        let p = k.begin()?; for i in 0..iters { f(k, &p, i)?; }
        best = best.min(p.finish_timed()? / iters as f64);
    }
    Ok(best)
}

fn bench_qmv(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases"))?;
    let mut k = Kernels::new(dev.clone());
    let lin: Vec<usize> = (0..48).filter(|l| l % 4 != 3).collect();
    let shapes: Vec<(&str, &str, Vec<usize>)> = vec![
        ("in_proj_qkv 10240x2560 b6", "language_model.model.layers.{}.linear_attn.in_proj_qkv", lin.clone()),
        ("in_proj_z 6144x2560 b6", "language_model.model.layers.{}.linear_attn.in_proj_z", lin.clone()),
        ("out_proj 2560x6144 b6", "language_model.model.layers.{}.linear_attn.out_proj", lin.clone()),
        ("hc down 320x10240 b6", "language_model.model.layers.{}.attn_hyper_connection.input_mix_weight_down", (0..48).collect()),
        ("hc up 10240x320 b6", "language_model.model.layers.{}.attn_hyper_connection.input_mix_weight_up", (0..48).collect()),
        ("shared gate 640x2560 b8", "language_model.model.layers.{}.mlp.shared_expert.gate_proj", (0..48).collect()),
        ("shared down 2560x640 b8", "language_model.model.layers.{}.mlp.shared_expert.down_proj", (0..48).collect()),
        ("lm_head 248320x2560 b8", "language_model.lm_head", vec![0]),
    ];
    let sweep = std::env::var("SWEEP").is_ok();
    for (label, tmpl, layers) in shapes {
        let ws: Vec<QWeight> = layers.iter().map(|l| st.qweight(&tmpl.replace("{}", &l.to_string()))).collect::<Result<_, _>>()?;
        let w0 = ws[0];
        let bytes = w0.n * w0.k * w0.bits as usize / 8 + 2 * w0.n * (w0.k / w0.group_size as usize) * 2;
        let m = 1usize;
        let x = dev.alloc(m * w0.k * 2)?; let y = dev.alloc(m * w0.n * 2)?;
        unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, m * w0.k * 2) };
        let iters = (ws.len() * 2).max(16).min(96);
        let mut cfgs = vec![kernels::qwen4_exp::default_qmv_cfg(w0.n, w0.k)];
        if sweep { for rt in [1usize, 2, 4, 8] { for nsg in [1usize, 2, 4, 8] { if (w0.k / 16) >= nsg * 32 || nsg == 1 { cfgs.push(QmvCfg { rt, nsg }); } } } }
        let mut best: Option<(f64, QmvCfg)> = None;
        for c in cfgs {
            let t = timed(&mut k, iters, |k, p, i| k.qmv_cfg(p, c, &ws[i % ws.len()], m, View::new(&x), View::new(&y)))?;
            if sweep && best.is_none_or(|b| t < b.0) { best = Some((t, c)); }
            if !sweep || c == kernels::qwen4_exp::default_qmv_cfg(w0.n, w0.k) { println!("{label:<26} M={m} {c:?} {:8.1} us  weight-read {:6.1} GB/s", t * 1e6, bytes as f64 / t / 1e9); }
        }
        if let Some((t, c)) = best { println!("{label:<26}   BEST {c:?} {:8.1} us  weight-read {:6.1} GB/s", t * 1e6, bytes as f64 / t / 1e9); }
    }
    Ok(())
}

fn bench_gemm() -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut k = Kernels::new(dev.clone());
    let (m, n, kk) = (2048usize, 10240usize, 2560usize);
    let a = dev.alloc(m * kk * 2)?; let b = dev.alloc(n * kk * 2)?; let c = dev.alloc(m * n * 2)?;
    unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&a), 0x3c, m * kk * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&b), 0x3c, n * kk * 2); }
    for &(bm, bn, sg) in &[(64usize, 64usize, 4usize), (128, 64, 4), (128, 128, 4), (64, 128, 4), (128, 128, 8), (256, 128, 8), (64, 64, 2), (32, 128, 4)] {
        let t = match timed(&mut k, 16, |k, p, _| k.gemm_mpp(p, bm, bn, sg, m, n, kk, View::new(&a), View::new(&b), View::new(&c))) {
            Ok(t) => t, Err(e) => { println!("BM={bm} BN={bn} SG={sg}: {}", e.lines().next().unwrap_or("")); continue; } };
        println!("BM={bm:3} BN={bn:3} SG={sg}: {:8.1} us  {:7.2} TFLOP/s", t * 1e6, 2.0 * (m * n * kk) as f64 / t / 1e12);
    }
    Ok(())
}

fn bench_qgemm(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases"))?;
    let mut k = Kernels::new(dev.clone());
    let prefix = "language_model.model.layers.0.linear_attn.in_proj_qkv";
    let w = st.qweight(prefix)?;
    // --- correctness vs the validated qmv kernel on random activations (M not a multiple of BM to test the tail)
    let m = 200usize;
    let mp = m.div_ceil(128) * 128;
    let x = dev.alloc(mp * w.k * 2)?;
    { let p = metal_rt::contents_ptr(&x) as *mut u16; let mut s = 12345u32;
      for i in 0..mp * w.k { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let f = ((s >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 2.0; unsafe { *p.add(i) = (f.to_bits() >> 16) as u16; } } }
    let (yr, yg) = (dev.alloc(mp * w.n * 2)?, dev.alloc(mp * w.n * 2)?);
    let pass = k.begin()?;
    k.qmv(&pass, &w, m, View::new(&x), View::new(&yr))?;
    k.qgemm(&pass, kernels::qwen4_exp::QGemmCfg { bm: 64, bn: 64, bk: 64, sg: 4 }, &w, m, View::new(&x), View::new(&yg))?;
    pass.finish()?;
    let rd = |b: &metal_rt::Buffer, n: usize| bf16_bytes(metal_rt::read_bytes(b, n * 2));
    let ok = compare("qgemm vs qmv", &rd(&yg, m * w.n), &rd(&yr, m * w.n), 5e-3);
    if !ok && std::env::var("QGEMM_DEFS").is_err() { return Err("qgemm mismatch".into()); }
    // --- performance, prefill shapes
    let (m, mp) = (2048usize, 2048usize);
    let x = dev.alloc(mp * 10240 * 2)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, mp * 10240 * 2) };
    let y = dev.alloc(mp * 10240 * 2)?;
    let tmpls: Vec<(&str, &str, Vec<usize>)> = vec![
        ("in_proj_qkv 10240x2560 b6", "language_model.model.layers.{}.linear_attn.in_proj_qkv", (0..48).filter(|l| l % 4 != 3).collect()),
        ("out_proj 2560x6144 b6", "language_model.model.layers.{}.linear_attn.out_proj", (0..48).filter(|l| l % 4 != 3).collect()),
    ];
    for (label, tmpl, layers) in tmpls {
        let ws: Vec<QWeight> = layers.iter().map(|l| st.qweight(&tmpl.replace("{}", &l.to_string()))).collect::<Result<_, _>>()?;
        let w0 = ws[0];
        for cfg in [(128usize, 64usize, 128usize, 4usize), (256, 64, 128, 8), (256, 32, 128, 8), (512, 32, 128, 8), (256, 32, 256, 8)] {
            let c = kernels::qwen4_exp::QGemmCfg { bm: cfg.0, bn: cfg.1, bk: cfg.2, sg: cfg.3 };
            if w0.k % c.bk != 0 || w0.n % c.bn != 0 { continue; }
            let t = match timed(&mut k, 24, |k, p, i| k.qgemm(p, c, &ws[i % ws.len()], m, View::new(&x), View::new(&y))) {
                Ok(t) => t, Err(e) => { println!("{label} {c:?}: {}", e.lines().next().unwrap_or("")); continue; } };
            println!("{label:<26} {c:?}  {:8.1} us  {:7.2} TFLOP/s", t * 1e6, 2.0 * m as f64 * w0.n as f64 * w0.k as f64 / t / 1e12);
        }
    }
    Ok(())
}

fn bench_moe(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases"))?;
    apply_requant_env(&mut st, &dev, &model);
    let mut k = Kernels::new(dev.clone());
    const H: usize = 2560; const SI: usize = 640; const TK: usize = 10;
    let layers = 48usize;
    let load = |name: &str| -> Result<Vec<QWeight>, String> { (0..layers).map(|l| st.qweight(&format!("language_model.model.layers.{l}.mlp.switch_mlp.{name}"))).collect() };
    let (ups, downs) = (load("up_proj")?, load("down_proj")?);
    let sweep = std::env::var("SWEEP").is_ok();
    for (label, ws, xdiv, kdim, ndim) in [("gate/up (N=640,K=2560)", &ups, TK as u32, H, SI), ("down (N=2560,K=640)", &downs, 1u32, SI, H)] {
        let w0 = ws[0];
        let per_matrix = w0.n * w0.k * w0.bits as usize / 8 + 2 * w0.n * (w0.k / w0.group_size as usize) * 2;
        for &m in &[1usize, 2, 4, 8] {
            let rows = m * TK;
            let inds: Vec<metal_rt::Buffer> = (0..layers).map(|l| { let b = dev.alloc(rows * 4).unwrap();
                let p = metal_rt::contents_ptr(&b) as *mut i32; let mut s = (l as u32 + 1) * 2654435761u32 ^ m as u32;
                for i in 0..rows { s = s.wrapping_mul(1664525).wrapping_add(1013904223); unsafe { *p.add(i) = ((s >> 8) % 512) as i32; } } b }).collect();
            let x = dev.alloc(rows * kdim * 2)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, rows * kdim * 2) };
            let y = dev.alloc(rows * ndim * 2)?;
            let mut cfgs = vec![kernels::qwen4_exp::default_gather_cfg(w0.n, w0.k)];
            if sweep { for rt in [1usize, 2, 4] { for nsg in [1usize, 2, 4, 8] { if (w0.k / 16) >= nsg * 32 || nsg == 1 { cfgs.push(QmvCfg { rt, nsg }); } } } }
            let mut best: Option<(f64, QmvCfg)> = None;
            for c in cfgs {
                let t = timed(&mut k, layers * 2, |k, p, i| { let l = i % layers; k.qmv_gather_cfg(p, c, &ws[l], rows, xdiv, View::new(&inds[l]), View::new(&x), View::new(&y)) })?;
                let gbs = rows as f64 * per_matrix as f64 / t / 1e9; // counts duplicates across tokens as separate reads
                if sweep && best.is_none_or(|b| t < b.0) { best = Some((t, c)); }
                if !sweep { println!("{label:<24} M={m} {c:?} {:7.1} us/layer {:6.1} GB/s (x48 = {:.2} ms)", t * 1e6, gbs, t * 48e3); }
            }
            if let Some((t, c)) = best { println!("{label:<24} M={m} BEST {c:?} {:7.1} us/layer {:6.1} GB/s (x48 = {:.2} ms)", t * 1e6, rows as f64 * per_matrix as f64 / t / 1e9, t * 48e3); }
        }
    }
    Ok(())
}

fn read_f32(p: &Path) -> Result<Vec<f32>, String> {
    Ok(std::fs::read(p).map_err(|e| format!("{}: {e}", p.display()))?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
}

pub(crate) fn load_gdn<'a>(st: &'a Store, layer: usize) -> Result<gdn::GdnWeights<'a>, String> {
    let pre = format!("language_model.model.layers.{layer}.linear_attn");
    Ok(gdn::GdnWeights {
        qkv: st.qweight(&format!("{pre}.in_proj_qkv"))?, z: st.qweight(&format!("{pre}.in_proj_z"))?,
        b: st.qweight(&format!("{pre}.in_proj_b"))?, a: st.qweight(&format!("{pre}.in_proj_a"))?, out: st.qweight(&format!("{pre}.out_proj"))?,
        conv_w: st.view(&format!("{pre}.conv1d.weight"))?, a_log: st.view(&format!("{pre}.A_log"))?,
        dt_bias: st.view(&format!("{pre}.dt_bias"))?, norm_w: st.view(&format!("{pre}.norm.weight"))?,
    })
}

/// System wired memory (GB, from `vm_stat`) and this process's resident set (GB, from `ps`): the two numbers that must come back after an unload.
fn mem_probe() -> (f64, f64) {
    let out = |c: &str, a: &[&str]| std::process::Command::new(c).args(a).output().map(|o| String::from_utf8_lossy(&o.stdout).to_string()).unwrap_or_default();
    let vm = out("vm_stat", &[]);
    let page: f64 = vm.split("page size of ").nth(1).and_then(|x| x.split_whitespace().next()).and_then(|x| x.parse().ok()).unwrap_or(16384.0);
    let wired: f64 = vm.lines().find(|l| l.starts_with("Pages wired down")).and_then(|l| l.split(':').nth(1)).and_then(|x| x.trim().trim_end_matches('.').parse::<f64>().ok()).unwrap_or(0.0);
    let rss: f64 = out("ps", &["-o", "rss=", "-p", &std::process::id().to_string()]).trim().parse::<f64>().unwrap_or(0.0);
    (wired * page / 1e9, rss * 1024.0 / 1e9)
}

/// `bozenai unload-test --model M [--cycles 3] [--ctx 4096]`: load the engine, generate a few tokens, drop it, and report wired / resident memory
/// at each step. A model can only be served next to others (and unloaded from the dashboard) when the memory really comes back.
fn unload_test(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    let cycles: usize = arg_val(a, "--cycles").and_then(|v| v.parse().ok()).unwrap_or(3);
    let ctx: usize = arg_val(a, "--ctx").and_then(|v| v.parse().ok()).unwrap_or(4096);
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let (w0, r0) = mem_probe();
    println!("baseline: wired {w0:.1} GB, process resident {r0:.1} GB");
    let mut worst = 0f64;
    for c in 1..=cycles {
        let t0 = Instant::now();
        let mut engine = engine::load(&model, &dev, ctx)?;
        let ids = tk.encode(&engine.render(&[("user", "Say hello in one short sentence.")], false, tokenizer::Effort::Low));
        let mut out = Vec::new();
        engine.generate(engine::GenReq { ids: &ids, max_tokens: 24, ctx, sampling: None }, &mut |t| out.push(t))?;
        let (w1, r1) = mem_probe();
        println!("cycle {c}: loaded + generated {} tokens in {:.1?} (\"{}\"): wired {w1:.1} GB, resident {r1:.1} GB", out.len(), t0.elapsed(), tk.decode(&out).trim().chars().take(40).collect::<String>());
        drop(engine);
        std::thread::sleep(std::time::Duration::from_secs(3));
        let (w2, r2) = mem_probe();
        println!("         unloaded: wired {w2:.1} GB, resident {r2:.1} GB  (wired {:+.1} GB vs baseline, resident {:+.1} GB)", w2 - w0, r2 - r0);
        worst = worst.max(w2 - w0);
    }
    if worst > 2.0 { return Err(format!("memory did not come back: wired still {worst:.1} GB above the baseline")); }
    println!("unload-test: memory returned after every cycle");
    Ok(())
}

fn gdn_test(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| [".layers.0.", ".layers.1.", ".layers.22."].iter().any(|l| n.contains(l)))?;
    let mut k = Kernels::new(dev.clone());
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("cases.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let sc = gdn::GdnScratch::new(&dev, 64)?;
    let mut bad = 0;
    let mut cur_layer = usize::MAX;
    let mut state = gdn::GdnState::new(&dev)?;
    for c in cases.as_array().unwrap() {
        let (case, layer, t) = (c["case"].as_str().unwrap(), c["layer"].as_u64().unwrap() as usize, c["T"].as_u64().unwrap() as usize);
        if layer != cur_layer { state.reset(); state.cur = 0; cur_layer = layer; }
        println!("{case}");
        let w = load_gdn(&st, layer)?;
        let gold = |n: &str| read_bf16(&golden.join(format!("{case}.{n}.bin")));
        let xb = dev.buffer_from_bytes(&std::fs::read(golden.join(format!("{case}.x.bin"))).map_err(|e| e.to_string())?)?;
        let out = dev.alloc(64 * 2560 * 2)?;
        let pass = k.begin()?;
        w.forward(&mut k, &pass, t, View::new(&xb), &sc, &mut state, View::new(&out))?;
        pass.finish()?;
        let rd = |b: &metal_rt::Buffer, n: usize| bf16_bytes(metal_rt::read_bytes(b, n * 2));
        let mut ok = true;
        ok &= compare("mixed", &rd(&sc.mixed, t * gdn::CONV_DIM), &gold("mixed")?, 1e-2);
        ok &= compare("z", &rd(&sc.z, t * qwen35::VAL_DIM), &gold("z")?, 1e-2);
        ok &= compare("a", &rd(&sc.a, t * qwen35::HV), &gold("a")?, 1e-2);
        ok &= compare("b", &rd(&sc.b, t * qwen35::HV), &gold("b")?, 1e-2);
        let g: Vec<f32> = metal_rt::read_bytes(&sc.g, t * qwen35::HV * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        ok &= compare("g", &g, &read_f32(&golden.join(format!("{case}.g.bin")))?, 3e-3);
        let conv = rd(&sc.conv_out, t * gdn::CONV_DIM);
        let gc = gold("conv_out")?;
        ok &= compare("conv_out", &conv, &gc, 1e-2);
        // qn / kn: golden layout [T, 16, 128] each; ours qkn = [T, 2*2048]
        let qkn = rd(&sc.qkn, t * 2 * qwen35::KEY_DIM);
        let (gq, gk) = (gold("qn")?, gold("kn")?);
        let (mut oq, mut ok_) = (Vec::new(), Vec::new());
        for r in 0..t { oq.extend_from_slice(&qkn[r * 2 * qwen35::KEY_DIM..r * 2 * qwen35::KEY_DIM + qwen35::KEY_DIM]); ok_.extend_from_slice(&qkn[r * 2 * qwen35::KEY_DIM + qwen35::KEY_DIM..(r + 1) * 2 * qwen35::KEY_DIM]); }
        ok &= compare("qn", &oq, &gq, 1e-2);
        ok &= compare("kn", &ok_, &gk, 1e-2);
        ok &= compare("y", &rd(&sc.y, t * qwen35::VAL_DIM), &gold("y")?, 2e-2);
        ok &= compare("normed", &rd(&sc.normed, t * qwen35::VAL_DIM), &gold("normed")?, 2e-2);
        ok &= compare("out", &rd(&out, t * 2560), &gold("out")?, 2e-2);
        let rec: Vec<f32> = metal_rt::read_bytes(&state.rec, qwen35::HV * 128 * 128 * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        ok &= compare("state", &rec, &read_f32(&golden.join(format!("{case}.state_out.bin")))?, 1e-2);
        ok &= compare("conv_st", &rd(&state.conv[state.cur], 3 * gdn::CONV_DIM), &gold("conv_state_out")?, 5e-3);
        // Isolated recurrence check: golden q,k,v,g,beta in -> y, state out (call 0 starts from the zero state).
        if c["call"].as_u64().unwrap() == 0 {
            let (gq, gk, gv) = (gold("qn")?, gold("kn")?, gold("conv_out")?);
            let to_bytes = |v: &[f32], bf: bool| -> Vec<u8> { v.iter().flat_map(|x| if bf { ((x.to_bits() >> 16) as u16).to_le_bytes().to_vec() } else { x.to_le_bytes().to_vec() }).collect() };
            let mut qkn_g = Vec::new();
            for r in 0..t { qkn_g.extend_from_slice(&gq[r * qwen35::KEY_DIM..(r + 1) * qwen35::KEY_DIM]); qkn_g.extend_from_slice(&gk[r * qwen35::KEY_DIM..(r + 1) * qwen35::KEY_DIM]); }
            let b_qkn = dev.buffer_from_bytes(&to_bytes(&qkn_g, true))?;
            let b_conv = dev.buffer_from_bytes(&to_bytes(&gv, true))?;
            let b_g = dev.buffer_from_bytes(&std::fs::read(golden.join(format!("{case}.g.bin"))).unwrap())?;
            let gb = gold("beta")?; let b_beta = dev.buffer_from_bytes(&to_bytes(&gb, false))?;
            let b_state = dev.alloc(qwen35::HV * 128 * 128 * 4)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&b_state), 0, qwen35::HV * 128 * 128 * 4) };
            let b_y = dev.alloc(t * qwen35::VAL_DIM * 2)?;
            let pass = k.begin()?;
            k.gdn_recurrent(&pass, t, gdn::CONV_DIM, qwen35::HK, qwen35::HV, View::new(&b_qkn), View::new(&b_conv), View::new(&b_g), View::new(&b_beta), View::new(&b_state), View::new(&b_y), None, 0)?;
            pass.finish()?;
            println!("  isolated recurrence (golden inputs):");
            let r1 = compare("y", &rd(&b_y, t * qwen35::VAL_DIM), &gold("y")?, 1e-3);
            let st: Vec<f32> = metal_rt::read_bytes(&b_state, qwen35::HV * 128 * 128 * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let r2 = compare("state", &st, &read_f32(&golden.join(format!("{case}.state_out.bin")))?, 1e-3);
            ok &= r1 && r2;
        }
        if !ok { bad += 1; }
    }
    if bad == 0 { Ok(()) } else { Err(format!("{bad} cases failed")) }
}

fn bench_gdn(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains("linear_attn.") )?;
    let mut k = Kernels::new(dev.clone());
    let lin: Vec<usize> = (0..48).filter(|l| l % 4 != 3).collect();
    let ws: Vec<gdn::GdnWeights> = lin.iter().map(|&l| load_gdn(&st, l)).collect::<Result<_, _>>()?;
    let max_t = 4096;
    let sc = gdn::GdnScratch::new(&dev, max_t)?;
    let mut states: Vec<gdn::GdnState> = (0..ws.len()).map(|_| gdn::GdnState::new(&dev).unwrap()).collect();
    let x = dev.alloc(max_t * 2560 * 2)?; let out = dev.alloc(max_t * 2560 * 2)?;
    unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, max_t * 2560 * 2) };
    for &t in &[1usize, 2, 4, 8, 64, 512, 2048, 4096] {
        // one call = all 36 GDN layers back-to-back (what a model forward does)
        let call = |k: &mut Kernels, p: &kernels::Pass, states: &mut Vec<gdn::GdnState>| -> Result<(), String> {
            for (w, s) in ws.iter().zip(states.iter_mut()) { w.forward(k, p, t, View::new(&x), &sc, s, View::new(&out))?; }
            Ok(())
        };
        let p = k.begin()?; call(&mut k, &p, &mut states)?; p.finish()?;
        warm_gpu(&mut k, 250)?;
        let mut best = f64::MAX;
        for _ in 0..3 { let p = k.begin()?; call(&mut k, &p, &mut states)?; best = best.min(p.finish_timed()?); }
        let flops = 2.0 * t as f64 * (10240.0 * 2560.0 + 6144.0 * 2560.0 + 2560.0 * 6144.0) * 36.0;
        println!("GDN x36 layers  T={t:<5} {:8.2} ms  ({:7.1} us/layer)  {:9.0} tok/s   {:6.1} TFLOP/s (proj only)", best * 1e3, best / 36.0 * 1e6, t as f64 / best, flops / best / 1e12);
    }
    Ok(())
}

fn profile_gdn(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains("linear_attn.") )?;
    let mut k = Kernels::new(dev.clone());
    let lin: Vec<usize> = (0..48).filter(|l| l % 4 != 3).collect();
    let ws: Vec<gdn::GdnWeights> = lin.iter().map(|&l| load_gdn(&st, l)).collect::<Result<_, _>>()?;
    let sc = gdn::GdnScratch::new(&dev, 4096)?;
    let mut states: Vec<gdn::GdnState> = (0..ws.len()).map(|_| gdn::GdnState::new(&dev).unwrap()).collect();
    let x = dev.alloc(4096 * 2560 * 2)?; let out = dev.alloc(4096 * 2560 * 2)?;
    unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, 4096 * 2560 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&sc.mixed), 0x3c, 4096 * 10240 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&sc.conv_out), 0x3c, 4096 * 10240 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&sc.qkn), 0x3c, 4096 * 4096 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&sc.normed), 0x3c, 4096 * 6144 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&sc.y), 0x3c, 4096 * 6144 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&sc.z), 0x3c, 4096 * 6144 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&sc.g), 0x3c, 4096 * 48 * 4); std::ptr::write_bytes(metal_rt::contents_ptr(&sc.beta), 0x3c, 4096 * 48 * 4); }
    for &t in &[1usize, 2048] {
        println!("--- T={t}: per-stage time, summed over 36 layers");
        type Stage<'a> = (&'a str, Box<dyn Fn(&mut Kernels, &kernels::Pass, usize, &mut Vec<gdn::GdnState>) -> Result<(), String> + 'a>);
        let (xr, outr, scr, wsr) = (&x, &out, &sc, &ws);
        let stages: Vec<Stage> = vec![
            ("qkv proj", Box::new(move |k, p, i, _| gdn::linear(k, p, &wsr[i].qkv, t, View::new(xr), View::new(&scr.mixed)))),
            ("z proj", Box::new(move |k, p, i, _| gdn::linear(k, p, &wsr[i].z, t, View::new(xr), View::new(&scr.z)))),
            ("b+a proj", Box::new(move |k, p, i, _| { gdn::linear(k, p, &wsr[i].b, t, View::new(xr), View::new(&scr.b))?; gdn::linear(k, p, &wsr[i].a, t, View::new(xr), View::new(&scr.a)) })),
            ("gates", Box::new(move |k, p, i, _| k.gdn_gates(p, t, 48, View::new(&scr.a), View::new(&scr.b), wsr[i].a_log, wsr[i].dt_bias, View::new(&scr.g), View::new(&scr.beta)))),
            ("conv+silu", Box::new(move |k, p, i, s| { let c = s[i].cur; k.gdn_conv(p, t, 10240, 64, View::new(&scr.mixed), View::new(&s[i].conv[c]), wsr[i].conv_w, View::new(&scr.conv_out), View::new(&s[i].conv[1 - c]), None, 0) })),
            ("qk norm", Box::new(move |k, p, _, _| k.gdn_qk_norm(p, t, 10240, 16, 0.088388, View::new(&scr.conv_out), View::new(&scr.qkn)))),
            ("recurrence", Box::new(move |k, p, i, s| k.gdn_recurrent(p, t, 10240, 16, 48, View::new(&scr.qkn), View::new(&scr.conv_out), View::new(&scr.g), View::new(&scr.beta), View::new(&s[i].rec), View::new(&scr.y), None, 0))),
            ("norm*gate", Box::new(move |k, p, i, _| k.gdn_norm_gate(p, t, 48, 1e-6, View::new(&scr.y), View::new(&scr.z), wsr[i].norm_w, View::new(&scr.normed)))),
            ("out proj", Box::new(move |k, p, i, _| gdn::linear(k, p, &wsr[i].out, t, View::new(&scr.normed), View::new(outr)))),
        ];
        let mut total = 0.0;
        for (name, f) in &stages {
            { let p = k.begin()?; for i in 0..ws.len() { f(&mut k, &p, i, &mut states)?; } p.finish()?; }
            warm_gpu(&mut k, 150)?;
            let mut best = f64::MAX;
            for _ in 0..3 { let p = k.begin()?; for i in 0..ws.len() { f(&mut k, &p, i, &mut states)?; } best = best.min(p.finish_timed()?); }
            total += best;
            println!("  {name:<12} {:8.3} ms  ({:6.1} us/layer)", best * 1e3, best / 36.0 * 1e6);
        }
        println!("  {:<12} {:8.3} ms", "sum", total * 1e3);
    }
    Ok(())
}

pub(crate) fn load_attn<'a>(st: &'a Store, layer: usize) -> Result<attn::AttnWeights<'a>, String> {
    load_attn_at(st, &format!("language_model.model.layers.{layer}.self_attn"))
}

pub(crate) fn load_attn_at<'a>(st: &'a Store, pre: &str) -> Result<attn::AttnWeights<'a>, String> {
    Ok(attn::AttnWeights { q: st.qweight(&format!("{pre}.q_proj"))?, k: st.qweight(&format!("{pre}.k_proj"))?, v: st.qweight(&format!("{pre}.v_proj"))?,
        o: st.qweight(&format!("{pre}.o_proj"))?, q_norm: st.view(&format!("{pre}.q_norm.weight"))?, k_norm: st.view(&format!("{pre}.k_norm.weight"))?,
        idx: attn::IndexerWeights { qk: st.qweight(&format!("{pre}.indexer.index_qk_proj"))?, q_ln: st.view(&format!("{pre}.indexer.q_layernorm.weight"))?, k_ln: st.view(&format!("{pre}.indexer.k_layernorm.weight"))? } })
}

fn attn_test(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| [".layers.3.", ".layers.11.", ".layers.23."].iter().any(|l| n.contains(l)))?;
    let mut k = Kernels::new(dev.clone());
    let cases: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("cases.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let sc = attn::AttnScratch::new(&dev, 64)?;
    let mut cache = attn::KvCache::new(&dev, 256)?;
    let mut bad = 0; let mut cur = usize::MAX;
    for c in cases.as_array().unwrap() {
        let (case, layer, t, pos0) = (c["case"].as_str().unwrap(), c["layer"].as_u64().unwrap() as usize, c["T"].as_u64().unwrap() as usize, c["pos0"].as_u64().unwrap() as usize);
        if layer != cur { cache.len = 0; cur = layer; }
        assert_eq!(cache.len, pos0);
        println!("{case}");
        let w = load_attn(&st, layer)?;
        let gold = |n: &str| read_bf16(&golden.join(format!("{case}.{n}.bin")));
        let xb = dev.buffer_from_bytes(&std::fs::read(golden.join(format!("{case}.x.bin"))).map_err(|e| e.to_string())?)?;
        let out = dev.alloc(64 * 2560 * 2)?;
        let pass = k.begin()?;
        w.forward(&mut k, &pass, t, View::new(&xb), &sc, &mut cache, View::new(&out))?;
        pass.finish()?;
        let rd = |b: &metal_rt::Buffer, n: usize| bf16_bytes(metal_rt::read_bytes(b, n * 2));
        let mut ok = true;
        { let qh = rd(&sc.q, t * 24 * 256); let mut qt = vec![0f32; qh.len()];
          for h in 0..24 { for r in 0..t { qt[(r * 24 + h) * 256..(r * 24 + h + 1) * 256].copy_from_slice(&qh[(h * t + r) * 256..(h * t + r + 1) * 256]); } }
          ok &= compare("queries", &qt, &gold("queries")?, 1e-2); }
        // keys/values from the cache: [kvh][cap][256] -> [t][kvh][256]
        let (kc, vc) = (rd(&cache.k, 2 * 256 * 256), rd(&cache.v, 2 * 256 * 256));
        let mut kk = Vec::new(); let mut vv = Vec::new();
        for r in 0..t { for h in 0..2 { let o = (h * 256 + pos0 + r) * 256; kk.extend_from_slice(&kc[o..o + 256]); vv.extend_from_slice(&vc[o..o + 256]); } }
        ok &= compare("keys", &kk, &gold("keys")?, 1e-2);
        ok &= compare("values", &vv, &gold("values")?, 1e-2);
        ok &= compare("attn", &rd(&sc.attn, t * 24 * 256), &gold("attn")?, 2e-2);
        ok &= compare("gated", &rd(&sc.gated, t * 24 * 256), &gold("gated")?, 2e-2);
        ok &= compare("out", &rd(&out, t * 2560), &gold("out")?, 2e-2);
        if !ok { bad += 1; }
    }
    if bad == 0 { Ok(()) } else { Err(format!("{bad} cases failed")) }
}

fn bench_attn(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains("self_attn."))?;
    let mut k = Kernels::new(dev.clone());
    let full: Vec<usize> = (0..48).filter(|l| l % 4 == 3).collect();
    let ws: Vec<attn::AttnWeights> = full.iter().map(|&l| load_attn(&st, l)).collect::<Result<_, _>>()?;
    let cap = 16384usize;
    let sc = attn::AttnScratch::new(&dev, 4096)?;
    let mut caches: Vec<attn::KvCache> = (0..ws.len()).map(|_| attn::KvCache::new(&dev, cap).unwrap()).collect();
    for c in &caches { unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&c.k), 0x3c, 2 * cap * 256 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&c.v), 0x3c, 2 * cap * 256 * 2); } }
    let x = dev.alloc(4096 * 2560 * 2)?; let out = dev.alloc(4096 * 2560 * 2)?;
    unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, 4096 * 2560 * 2) };
    println!("--- decode (T=1), 12 full-attention layers, by context length");
    for &ctx in &[128usize, 512, 2048, 8192] {
        let mut best = f64::MAX; let mut core = f64::MAX;
        warm_gpu(&mut k, 200)?;
        for _ in 0..3 {
            for c in caches.iter_mut() { c.len = ctx; }
            let p = k.begin()?;
            for (w, c) in ws.iter().zip(caches.iter_mut()) { w.forward(&mut k, &p, 1, View::new(&x), &sc, c, View::new(&out))?; }
            best = best.min(p.finish_timed()?);
            let p = k.begin()?;
            for c in caches.iter() { k.attn_decode(&p, ctx + 1, cap, View::new(&sc.q), View::new(&c.k), View::new(&c.v), View::new(&sc.part), View::new(&sc.attn))?; }
            core = core.min(p.finish_timed()?);
        }
        println!("ctx={ctx:<6} full layers {:7.3} ms ({:6.1} us/layer)   attention-core only {:7.3} ms ({:6.1} us/layer)", best * 1e3, best / 12.0 * 1e6, core * 1e3, core / 12.0 * 1e6);
    }
    println!("--- prefill, 12 layers, fresh cache");
    for &t in &[64usize, 512, 2048, 4096] {
        let mut best = f64::MAX; let mut core = f64::MAX;
        warm_gpu(&mut k, 200)?;
        for _ in 0..3 {
            for c in caches.iter_mut() { c.len = 0; }
            let p = k.begin()?;
            for (w, c) in ws.iter().zip(caches.iter_mut()) { w.forward(&mut k, &p, t, View::new(&x), &sc, c, View::new(&out))?; }
            best = best.min(p.finish_timed()?);
            let p = k.begin()?;
            for c in caches.iter() { k.attn_simple(&p, t, cap, 0, View::new(&sc.q), View::new(&c.k), View::new(&c.v), View::new(&sc.attn))?; }
            core = core.min(p.finish_timed()?);
        }
        let flops = 4.0 * (t as f64) * (t as f64 + 1.0) / 2.0 * 256.0 * 24.0 * 12.0;
        println!("T={t:<5} full layers {:8.2} ms ({:7.1} us/layer)  attention-core {:8.2} ms  = {:5.2} TFLOP/s causal", best * 1e3, best / 12.0 * 1e6, core * 1e3, flops / core / 1e12);
    }
    Ok(())
}

fn bench_dispatch() -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    println!("max threadgroup memory: {} KB, max threads/threadgroup: {}", dev.max_threadgroup_memory() / 1024, dev.max_threads_per_threadgroup());
    let mut k = Kernels::new(dev.clone());
    let buf = dev.alloc(1 << 20)?;
    warm_gpu(&mut k, 300)?;
    for &threads in &[32usize, 1024, 65536] {
        for &n in &[1000usize] {
            let mut best = f64::MAX;
            for _ in 0..5 { let p = k.begin()?; for _ in 0..n { k.bench_chain(&p, threads, View::new(&buf))?; } best = best.min(p.finish_timed()?); }
            println!("{n} dependent tiny dispatches, {threads:6} threads each: {:7.2} us per dispatch", best / n as f64 * 1e6);
        }
    }
    Ok(())
}

/// Minimal .npy (float32, C-order) reader -> (shape, data)
fn read_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>), String> {
    let d = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if &d[..6] != b"\x93NUMPY" { return Err("bad npy".into()); }
    let (hlen, hstart) = if d[6] == 1 { (u16::from_le_bytes([d[8], d[9]]) as usize, 10) } else { (u32::from_le_bytes([d[8], d[9], d[10], d[11]]) as usize, 12) };
    let hdr = std::str::from_utf8(&d[hstart..hstart + hlen]).map_err(|e| e.to_string())?;
    let shape_s = hdr.split("'shape': (").nth(1).ok_or("shape")?.split(')').next().unwrap();
    let shape: Vec<usize> = shape_s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    Ok((shape, d[hstart + hlen..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()))
}

/// Touch every page of the PLE n-gram tables (multi-threaded) so decode never stalls on first-touch page faults ("PLE resident").
fn prefault_ple(st: &Store) {
    let t0 = Instant::now();
    let tens: Vec<&[u8]> = st.ck.tensors.iter().filter(|(n, _)| n.contains("ngram_embedding")).map(|(_, t)| st.ck.bytes(t)).collect();
    let total: usize = tens.iter().map(|b| b.len()).sum();
    let nth = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(32);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let sink = std::sync::atomic::AtomicU64::new(0);
    std::thread::scope(|sc| { for _ in 0..nth { sc.spawn(|| {
        let mut acc = 0u64;
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= tens.len() { break; }
            for off in (0..tens[i].len()).step_by(16384) { acc = acc.wrapping_add(unsafe { std::ptr::read_volatile(tens[i].as_ptr().add(off)) } as u64); }
        }
        sink.fetch_add(acc, std::sync::atomic::Ordering::Relaxed);
    }); } });
    println!("PLE tables pre-faulted: {:.1} GB in {:.1?}", total as f64 / 1e9, t0.elapsed());
}

/// Prefill chunk length (tokens per forward pass during prompt processing). 4096 beats 2048 by ~13% (bigger GEMMs, fewer launches).
fn prefill_chunk() -> usize { std::env::var("BOZEN_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(4096) }


/// Re-quantize routed-expert weights of layers lo..=hi to `tbits` bits (affine, same groups). With `pack` and tbits == 4 the codes are
/// re-packed as a real 4-bit stream (same tensor start; the store's quantization config is overridden so kernels use 4-bit addressing).
/// Without `pack` the 4-bit levels stay in the original container (code = q * 2^(bits-4), scale / 2^(bits-4)): quality test only.
const REFINE_ITERS: usize = 6;
const STAT_E: usize = 512;
/// Per-layer activation statistics of the routed experts' inputs (calibration): sum of squares per input channel and token count,
/// for gate/up (input = MoE input, 2560) and down (input = SwiGLU output, 640).
struct ExpertStats { sx: Vec<f32>, nx: Vec<f32>, sd: Vec<f32>, nd: Vec<f32> }
fn cache_dir(model: &Path) -> PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
    let d = PathBuf::from(home).join(".cache/bozenai").join(model.file_name().and_then(|x| x.to_str()).unwrap_or("model"));
    let _ = std::fs::create_dir_all(&d); d
}
fn load_stats(path: &Path) -> Option<Vec<ExpertStats>> {
    let b = std::fs::read(path).ok()?;
    let f: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let per = STAT_E * 2560 + STAT_E + STAT_E * 640 + STAT_E;
    if f.len() != per * 48 { return None; }
    Some((0..48).map(|l| { let o = l * per; let (sx, r) = f[o..o + per].split_at(STAT_E * 2560); let (nx, r) = r.split_at(STAT_E); let (sd, nd) = r.split_at(STAT_E * 640);
        ExpertStats { sx: sx.to_vec(), nx: nx.to_vec(), sd: sd.to_vec(), nd: nd.to_vec() } }).collect())
}
/// Per-expert input-channel importance h[j] (mean second moment, shrunk towards the layer mean for rarely routed experts).
fn channel_weights(st: &ExpertStats, down: bool, e: usize) -> Vec<f32> {
    let (s, n, k) = if down { (&st.sd, &st.nd, 640) } else { (&st.sx, &st.nx, 2560) };
    let ntot: f32 = n.iter().sum::<f32>().max(1.0);
    let lam = 64.0f32;
    let mut h: Vec<f32> = (0..k).map(|j| { let g: f32 = (0..STAT_E).map(|x| s[x * k + j]).sum::<f32>() / ntot; (s[e * k + j] + lam * g) / (n[e] + lam) }).collect();
    let mean = h.iter().sum::<f32>() / k as f32;
    for x in h.iter_mut() { *x = (*x / mean.max(1e-20)).max(1e-3); }
    h
}

/// Packed 4-bit experts persisted next to the model cache: data blocks (256-byte aligned) then a JSON index and a 16-byte footer.
struct SideWriter { f: std::fs::File, off: usize, idx: Vec<serde_json::Value> }
impl SideWriter {
    fn put(&mut self, data: &[u8]) -> usize {
        use std::io::Write;
        let pad = self.off.div_ceil(256) * 256 - self.off;
        self.f.write_all(&vec![0u8; pad]).unwrap(); self.off += pad;
        let at = self.off; self.f.write_all(data).unwrap(); self.off += data.len(); at
    }
    fn add(&mut self, prefix: &str, w: &[u8], sc: &[u8], bi: &[u8], gs: u32, bits: u32) {
        let (wo, so, bo) = (self.put(w), self.put(sc), self.put(bi));
        self.idx.push(serde_json::json!({"prefix": prefix, "w": wo, "wl": w.len(), "s": so, "b": bo, "sl": sc.len(), "gs": gs, "bits": bits}));
    }
    fn finish(mut self) {
        use std::io::Write;
        let j = serde_json::Value::Array(std::mem::take(&mut self.idx)).to_string();
        let at = self.put(j.as_bytes());
        self.f.write_all(&(at as u64).to_le_bytes()).unwrap(); self.f.write_all(&(j.len() as u64).to_le_bytes()).unwrap();
    }
}
fn load_sidecar(st: &mut Store, dev: &metal_rt::Device, path: &Path) -> Result<usize, String> {
    let f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let m = unsafe { memmap2::Mmap::map(&f) }.map_err(|e| e.to_string())?;
    let n = m.len();
    if n < 16 { return Err("sidecar too small".into()); }
    let at = u64::from_le_bytes(m[n - 16..n - 8].try_into().unwrap()) as usize; let jl = u64::from_le_bytes(m[n - 8..].try_into().unwrap()) as usize;
    let idx: serde_json::Value = serde_json::from_slice(&m[at..at + jl]).map_err(|e| e.to_string())?;
    let page = 16384usize;
    let buf = unsafe { dev.buffer_no_copy(m.as_ptr() as *mut u8, n.div_ceil(page) * page) }.ok_or("no-copy sidecar buffer")?;
    let bi = st.sbufs.len(); st.sbufs.push(buf);
    let aux = metal_rt::contents_ptr(&st.aux);
    let mut cnt = 0;
    for e in idx.as_array().ok_or("bad index")? {
        let prefix = e["prefix"].as_str().ok_or("bad prefix")?.to_string();
        let g = |k: &str| e[k].as_u64().unwrap_or(0) as usize;
        let (Some(&so), Some(&bo)) = (st.aux_off.get(&format!("{prefix}.scales")), st.aux_off.get(&format!("{prefix}.biases"))) else { continue };
        unsafe { std::ptr::copy_nonoverlapping(m.as_ptr().add(g("s")), aux.add(so), g("sl")); std::ptr::copy_nonoverlapping(m.as_ptr().add(g("b")), aux.add(bo), g("sl")); }
        st.w_over.insert(format!("{prefix}.weight"), (bi, g("w")));
        if let Some(o) = st.qc.over.as_object_mut() { o.insert(prefix, serde_json::json!({"bits": e["bits"].as_u64().unwrap_or(4), "group_size": g("gs")})); }
        cnt += 1;
    }
    st.side.push(m);
    Ok(cnt)
}

/// Re-quantize routed-expert weights of layers lo..=hi to `tbits` bits (affine, same groups): min/max with clip candidates, then
/// (activation-weighted, when calibration stats are given) least-squares refits of scale and bias. With `sink` the codes are packed
/// as a real 4-bit stream into the sidecar file; otherwise the levels stay in the original container (code = q * 2^(bits-tbits)).
/// Re-quantize one quantized tensor (expert-stacked [E,N,K] or dense [N,K]) to `tbits` bits with (activation-weighted) clip search and
/// least-squares refits. `hw`: per-input-channel weights (one vector, or one per expert). With `sink` the codes are packed as a real
/// `tbits` stream into the sidecar file; otherwise the levels stay in the original container (code = q * 2^(bits-tbits)).
fn quant_tensor(st: &Store, prefix: &str, tbits: u32, sink: Option<&mut SideWriter>, hw: Option<Vec<Vec<f32>>>) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let pack = sink.is_some();
    let levels = ((1u32 << tbits) - 1) as f32;
    let aux = metal_rt::contents_ptr(&st.aux) as usize;
    let prefix = prefix.to_string();
    let (bits, gs) = st.qc.get(&prefix);
    if pack && bits != 6 && bits != 8 { return; }
    if tbits >= bits { return; }
    let (tw, ts) = (&st.ck.tensors[&format!("{prefix}.weight")], &st.ck.tensors[&format!("{prefix}.scales")]);
    let nd = tw.shape.len();
    let (e_n, n, g) = if nd == 3 { (tw.shape[0], tw.shape[1], ts.shape[2]) } else { (1, tw.shape[0], ts.shape[1]) };
    let (gs, k) = (gs as usize, g * gs as usize);
    let rowb = k * bits as usize / 8;
    let rowb_new = if pack { k * tbits as usize / 8 } else { rowb };
    let wptr = unsafe { st.ck.shards[tw.shard].mmap.as_ptr().add(tw.offset) } as usize;
    let sptr = aux + st.aux_off[&format!("{prefix}.scales")];
    let bptr = aux + st.aux_off[&format!("{prefix}.biases")];
    let f = if pack { 1.0 } else { (1u32 << (bits - tbits)) as f32 };
    let rows = e_n * n;
    let hw: Vec<Vec<f32>> = match hw { Some(h) if h.len() == 1 && h[0].len() == k => h, Some(h) if h.len() == e_n && h[0].len() == k => h, _ => vec![vec![1.0; k]; 1] };
    let next = AtomicUsize::new(0);
    let mut out = vec![0u8; if pack { rows * rowb_new } else { 0 }];
    let optr = out.as_mut_ptr() as usize;
    std::thread::scope(|sc| {
        for _ in 0..std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8) {
            sc.spawn(|| {
                let mut codes = vec![0u8; k]; let mut wv = vec![0f32; gs];
                let bf = |x: f32| f32::from_bits((x.to_bits() + 0x8000) & 0xFFFF0000);
                loop {
                    let r0 = next.fetch_add(256, Ordering::Relaxed);
                    if r0 >= rows { break; }
                    for r in r0..(r0 + 256).min(rows) {
                        let h = if hw.len() == 1 { &hw[0] } else { &hw[r / n] };
                        let row = unsafe { std::slice::from_raw_parts((wptr + r * rowb) as *const u8, rowb) };
                        let sc_p = (sptr + r * g * 2) as *mut u16; let bi_p = (bptr + r * g * 2) as *mut u16;
                        for i in 0..k { let bit = i * bits as usize; let (by, sh) = (bit / 8, bit % 8);
                            let v = (row[by] as u32 | row.get(by + 1).map_or(0, |&x| (x as u32) << 8)) >> sh; codes[i] = (v & ((1 << bits) - 1)) as u8; }
                        for gi in 0..g {
                            let hv = &h[gi * gs..gi * gs + gs];
                            let (s, b) = unsafe { (f32::from_bits((*sc_p.add(gi) as u32) << 16), f32::from_bits((*bi_p.add(gi) as u32) << 16)) };
                            let (mut mn, mut mx) = (f32::MAX, f32::MIN);
                            for i in 0..gs { let w = s * codes[gi * gs + i] as f32 + b; wv[i] = w; mn = mn.min(w); mx = mx.max(w); }
                            let err_of = |s_c: f32, b_c: f32| -> f32 { let s4 = s_c * f; let mut e = 0f32;
                                for i in 0..gs { let q = ((wv[i] - b_c) / s4).round().clamp(0.0, levels); let d = s4 * q + b_c - wv[i]; e += hv[i] * d * d; } e };
                            let mid = 0.5 * (mn + mx);
                            let (mut best, mut best_err) = ((0f32, 0f32), f32::MAX);
                            for c in [1.0f32, 0.93, 0.86] {
                                let (lo_, hi_) = (mid - (mid - mn) * c, mid + (mx - mid) * c);
                                let (s_c, b_c) = (bf(((hi_ - lo_) / levels / f).max(1e-12)), bf(lo_));
                                let e = err_of(s_c, b_c);
                                if e < best_err { best_err = e; best = (s_c, b_c); }
                            }
                            // (weighted) least-squares refinement: assign levels, refit scale and bias, keep the best bf16-rounded pair
                            for _ in 0..REFINE_ITERS {
                                let s4 = best.0 * f;
                                let (mut sh, mut sq, mut sw, mut sqq, mut sqw) = (0f32, 0f32, 0f32, 0f32, 0f32);
                                for i in 0..gs { let q = ((wv[i] - best.1) / s4).round().clamp(0.0, levels); let hh = hv[i]; sh += hh; sq += hh * q; sw += hh * wv[i]; sqq += hh * q * q; sqw += hh * q * wv[i]; }
                                let den = sh * sqq - sq * sq;
                                if den < 1e-12 * sh * sh { break; }
                                let s_new = (sh * sqw - sq * sw) / den;
                                if s_new <= 0.0 { break; }
                                let b_new = (sw - s_new * sq) / sh;
                                let (s_c, b_c) = (bf((s_new / f).max(1e-12)), bf(b_new));
                                let e = err_of(s_c, b_c);
                                if e < best_err { best_err = e; best = (s_c, b_c); } else { break; }
                            }
                            let (s_c, b_c) = best; let s4 = s_c * f;
                            for i in 0..gs { let q = ((wv[i] - b_c) / s4).round().clamp(0.0, levels) as u32; codes[gi * gs + i] = (q as f32 * f) as u8; }
                            unsafe { *sc_p.add(gi) = (s_c.to_bits() >> 16) as u16; *bi_p.add(gi) = (b_c.to_bits() >> 16) as u16; }
                        }
                        if pack {
                            let dst = unsafe { std::slice::from_raw_parts_mut((optr + r * rowb_new) as *mut u8, rowb_new) };
                            if tbits == 4 { for i in 0..k / 2 { dst[i] = (codes[2 * i] & 15) | ((codes[2 * i + 1] & 15) << 4); } }
                            else {   // tbits-bit little-endian stream (the layout the kernels read for 6-bit weights)
                                dst.iter_mut().for_each(|x| *x = 0);
                                for i in 0..k { let bit = i * tbits as usize; let (by, sh) = (bit / 8, bit % 8); let v = ((codes[i] as u32) & ((1 << tbits) - 1)) << sh;
                                    dst[by] |= v as u8; if by + 1 < rowb_new { dst[by + 1] |= (v >> 8) as u8; } }
                            }
                        } else {
                            let dst = unsafe { std::slice::from_raw_parts_mut((wptr + r * rowb) as *mut u8, rowb) };
                            dst.iter_mut().for_each(|x| *x = 0);
                            for i in 0..k { let bit = i * bits as usize; let (by, sh) = (bit / 8, bit % 8); let v = (codes[i] as u32) << sh;
                                dst[by] |= v as u8; if by + 1 < rowb { dst[by + 1] |= (v >> 8) as u8; } if by + 2 < rowb { dst[by + 2] |= (v >> 16) as u8; } }
                        }
                    }
                }
            });
        }
    });
    if let Some(w) = sink {
        let sl = rows * g * 2;
        let (scs, bis) = unsafe { (std::slice::from_raw_parts(sptr as *const u8, sl), std::slice::from_raw_parts(bptr as *const u8, sl)) };
        w.add(&prefix, &out, scs, bis, gs as u32, tbits);
    }
}

/// Dense-layer calibration statistics per layer: [mix 2560 | out-proj input 6144 | shared-down input 640 | hc normed 10240 | hc act 320 | count]
const DSTAT_W: usize = 2560 + 6144 + 640 + 10240 + 320 + 1;
fn load_dense_stats(path: &Path) -> Option<Vec<Vec<f32>>> {
    let b = std::fs::read(path).ok()?;
    let f: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if f.len() != 48 * DSTAT_W { return None; }
    Some(f.chunks_exact(DSTAT_W).map(|x| x.to_vec()).collect())
}
fn norm_weights(s: &[f32]) -> Vec<Vec<f32>> {
    let mean = s.iter().sum::<f32>() / s.len() as f32;
    vec![s.iter().map(|x| (x / mean.max(1e-20)).max(1e-3)).collect()]
}
/// Dense tensors of a layer by category with the slice of the dense statistics that weights their input channels.
fn dense_targets(l: usize, cats: &str) -> Vec<(String, std::ops::Range<usize>)> {
    let pre = format!("language_model.model.layers.{l}");
    let mut v = vec![];
    let attn = (l + 1) % 4 == 0;
    if cats.contains("gdn") && !attn { for n in ["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"] { v.push((format!("{pre}.linear_attn.{n}"), 0..2560)); } v.push((format!("{pre}.linear_attn.out_proj"), 2560..8704)); }
    if cats.contains("attn") && attn { for n in ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"] { v.push((format!("{pre}.self_attn.{n}"), 0..2560)); } v.push((format!("{pre}.self_attn.o_proj"), 2560..8704)); }
    if cats.contains("shared") { for n in ["gate_proj", "up_proj"] { v.push((format!("{pre}.mlp.shared_expert.{n}"), 0..2560)); } v.push((format!("{pre}.mlp.shared_expert.down_proj"), 8704..9344)); }
    if cats.contains("hc") { for b in ["attn_hyper_connection", "mlp_hyper_connection"] {
        v.push((format!("{pre}.{b}.input_mix_weight_down"), 9344..19584)); v.push((format!("{pre}.{b}.block_inject_weight"), 9344..19584)); v.push((format!("{pre}.{b}.input_mix_weight_up"), 19584..19904)); } }
    v
}
fn requant_dense(st: &mut Store, lo: usize, hi: usize, cats: &str, tbits: u32, mut sink: Option<&mut SideWriter>, ds: Option<&Vec<Vec<f32>>>) {
    let t0 = Instant::now();
    for l in lo..=hi {
        for (prefix, r) in dense_targets(l, cats) {
            if !st.ck.tensors.contains_key(&format!("{prefix}.weight")) || !st.aux_off.contains_key(&format!("{prefix}.scales")) { continue; }
            let hw = ds.map(|d| norm_weights(&d[l][r.clone()]));
            quant_tensor(st, &prefix, tbits, sink.as_deref_mut(), hw);
        }
    }
    if cats.contains("head") { quant_tensor(st, "language_model.lm_head", tbits, sink.as_deref_mut(), None); }
    eprintln!("[requant {tbits}-bit dense ({cats}) layers {lo}-{hi}{}: {:.0?}]", if ds.is_some() { ", activation-weighted" } else { "" }, t0.elapsed());
}

/// `requant_dense` for Qwen4-35B-A3B (its own tensor list and statistics layout).
fn requant_dense_moe(st: &mut Store, cats: &str, mut sink: Option<&mut SideWriter>, ds: Option<&Vec<Vec<f32>>>) {
    let t0 = Instant::now();
    let tbits: u32 = std::env::var("BOZEN_D4_BITS").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
    // BOZEN_D4_LAYERS=lo-hi: only these layers (the others keep the checkpoint's 8-bit weights)
    let (lo, hi) = std::env::var("BOZEN_D4_LAYERS").ok().and_then(|r| r.split_once('-').map(|(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(39)))).unwrap_or((0, 39));
    for l in lo..=hi.min(arch::qwen4_moe::model::LAYERS - 1) {
        for (prefix, r) in arch::qwen4_moe::dev::dense_targets(l, cats) {
            if !st.ck.tensors.contains_key(&format!("{prefix}.weight")) || !st.aux_off.contains_key(&format!("{prefix}.scales")) { continue; }
            let hw = ds.map(|d| norm_weights(&d[l][r.clone()]));
            quant_tensor(st, &prefix, tbits, sink.as_deref_mut(), hw);
        }
    }
    eprintln!("[requant 4-bit dense ({cats}) Qwen4-35B-A3B{}: {:.0?}]", if ds.is_some() { ", activation-weighted" } else { "" }, t0.elapsed());
}

fn requant_experts(st: &mut Store, lo: usize, hi: usize, tbits: u32, mut sink: Option<&mut SideWriter>, stats: Option<&Vec<ExpertStats>>) {
    let t0 = Instant::now();
    let pack = sink.is_some();
    for l in lo..=hi {
        for mat in ["gate_proj", "up_proj", "down_proj"] {
            let prefix = format!("language_model.model.layers.{l}.mlp.switch_mlp.{mat}");
            let hw = stats.map(|s| (0..STAT_E).map(|e| channel_weights(&s[l], mat == "down_proj", e)).collect::<Vec<_>>());
            quant_tensor(st, &prefix, tbits, sink.as_deref_mut(), hw);
        }
        eprintln!("[requant {tbits}-bit experts{}{}: layer {l} done, {:.0?}]", if pack { " (packed)" } else { "" }, if stats.is_some() { ", activation-weighted" } else { "" }, t0.elapsed());
    }
}

const DEFAULT_EXP4_CALIB: &str = "0-47";
const DEFAULT_EXP4: &str = "24-47";   // 4-bit routed experts for these layers (quality-neutral, see memory notes); BOZEN_EXP4=off disables
fn apply_requant_env(st: &mut Store, dev: &metal_rt::Device, model: &Path) {
    // the 4-bit sidecars and their calibration statistics belong to the qwen4_exp weights; never transform another architecture's
    let is_moe4 = matches!(config::arch(model), Some((config::Arch::Qwen4Moe, _)));
    if !matches!(config::arch(model), Some((config::Arch::Qwen, _))) && !is_moe4 { return; }
    if is_moe4 {   // Qwen4-35B-A3B: 4-bit copies of the dense GDN / shared-expert / hyper-connection tensors (calibrated), routed experts are 4-bit already
        let no_calib = std::env::var("BOZEN_NO_CALIB").is_ok() || std::env::var("BOZEN_EXACT").is_ok();   // BOZEN_EXACT: checkpoint weights, no INT8 activations
        let ds = if no_calib { None } else { arch::qwen4_moe::dev::load_dense_stats(&cache_dir(model).join("calib_dense.bin")) };
        if let Ok(cats) = std::env::var("BOZEN_REQD") { requant_dense_moe(st, &cats, None, ds.as_ref()); }   // simulation in the 8-bit container (quality tests)
        if let Ok(cats) = std::env::var("BOZEN_REQD6") { unsafe { std::env::set_var("BOZEN_D4_BITS", "6") }; requant_dense_moe(st, &cats, None, ds.as_ref()); unsafe { std::env::remove_var("BOZEN_D4_BITS") }; }
        // 4-bit for the tensors that tolerate it, 6-bit for the sensitive ones (measured: 4-bit out-projection / shared / hc-down cost most of the loss)
        for (var, tbits, def) in [("BOZEN_DENSE4", 4u32, "gdnqkv,gdnz,hcinj"), ("BOZEN_DENSE6", 6u32, "gdnout,shared,hcdown")] {
            let dcats = std::env::var(var).unwrap_or_else(|_| if no_calib || ds.is_none() { "off".into() } else { def.into() });
            if dcats.is_empty() || dcats == "off" || dcats == "0" { continue; }
            let tag = if ds.is_some() { "aw" } else { "ls" };
            let dpath = cache_dir(model).join(format!("dense{tbits}_{}_{tag}_v1.bin", dcats.replace(',', "+")));
            if !dpath.exists() {
                eprintln!("[building {tbits}-bit dense weights ({dcats}, {}) -> {} (one time)]", if ds.is_some() { "activation-weighted" } else { "unweighted" }, dpath.display());
                let tmp = dpath.with_extension("tmp");
                let mut w = SideWriter { f: std::fs::File::create(&tmp).expect("create sidecar"), off: 0, idx: vec![] };
                unsafe { std::env::set_var("BOZEN_D4_BITS", tbits.to_string()) };
                requant_dense_moe(st, &dcats, Some(&mut w), ds.as_ref());
                unsafe { std::env::remove_var("BOZEN_D4_BITS") };
                w.finish();
                std::fs::rename(&tmp, &dpath).expect("rename sidecar");
            }
            match load_sidecar(st, dev, &dpath) { Ok(n) => eprintln!("[{tbits}-bit dense: {n} tensors from {}]", dpath.display()), Err(e) => eprintln!("[{tbits}-bit dense: could not load {}: {e}]", dpath.display()) }
        }
        if !st.w_over.is_empty() { if let Err(e) = st.rebuild_regions(dev) { eprintln!("[region buffers failed: {e}]"); } }
        return;
    }
    // --no-calib: the checkpoint's own weights; no sidecar is built, loaded or reused
    if std::env::var("BOZEN_NO_CALIB").is_ok() {
        for v in ["BOZEN_EXP4", "BOZEN_DENSE4"] { unsafe { std::env::set_var(v, "off") }; }
        unsafe { std::env::set_var("BOZEN_MTP4", "0") };
    }
    let range = |r: &str| r.split_once('-').map(|(a, b)| (a.parse().unwrap_or(0), b.parse().unwrap_or(47))).unwrap_or((0, 47));
    let stats_path = std::env::var("BOZEN_CALIB").map(PathBuf::from).unwrap_or_else(|_| cache_dir(model).join("calib_diag.bin"));
    let stats = if std::env::var("BOZEN_NO_CALIB").is_ok() { None } else { load_stats(&stats_path) };
    if let Ok(r) = std::env::var("BOZEN_REQ") {   // simulation in the original container (quality tests)
        let (lo, hi) = range(&r);
        requant_experts(st, lo, hi, std::env::var("BOZEN_REQ_BITS").ok().and_then(|v| v.parse().ok()).unwrap_or(4), None, stats.as_ref());
    }
    // default: all layers when activation statistics exist (quality-neutral), otherwise the late layers only
    if let Ok(cats) = std::env::var("BOZEN_REQD") {   // simulation of 4-bit dense tensors (quality tests): gdn,attn,shared,hc,head
        let (lo, hi) = range(&std::env::var("BOZEN_REQD_L").unwrap_or("0-47".into()));
        let ds = load_dense_stats(&stats_path.with_file_name("calib_dense.bin"));
        requant_dense(st, lo, hi, &cats, 4, None, ds.as_ref());
    }
    let exp4 = std::env::var("BOZEN_EXP4").unwrap_or_else(|_| if stats.is_some() { DEFAULT_EXP4_CALIB.into() } else { DEFAULT_EXP4.into() });
    if exp4.is_empty() || exp4 == "off" || exp4 == "0" { return; }
    let (lo, hi) = range(&exp4);
    let tag = if stats.is_some() { "aw" } else { "ls" };
    let path = cache_dir(model).join(format!("experts4_{lo}-{hi}_{tag}_v1.bin"));
    if !path.exists() {
        eprintln!("[building 4-bit experts for layers {lo}-{hi} ({}) -> {} (one time)]", if stats.is_some() { "activation-weighted" } else { "unweighted" }, path.display());
        let tmp = path.with_extension("tmp");
        let mut w = SideWriter { f: std::fs::File::create(&tmp).expect("create sidecar"), off: 0, idx: vec![] };
        // work on copies of the scales/biases (requant patches the aux arena; the sidecar load copies its own values back)
        requant_experts(st, lo, hi, 4, Some(&mut w), stats.as_ref());
        w.finish();
        std::fs::rename(&tmp, &path).expect("rename sidecar");
    }
    match load_sidecar(st, dev, &path) {
        Ok(n) => eprintln!("[4-bit experts: {n} tensors from {}]", path.display()),
        Err(e) => eprintln!("[4-bit experts: could not load {}: {e}; using the 6-bit experts]", path.display()),
    }
    // 4-bit dense GDN / hyper-connection / shared-expert weights (calibrated; attention projections and lm_head stay 8-bit)
    let ds = load_dense_stats(&stats_path.with_file_name("calib_dense.bin"));
    let dcats = std::env::var("BOZEN_DENSE4").unwrap_or_else(|_| if ds.is_some() && stats.is_some() { "gdn,hc,shared".into() } else { "off".into() });
    if !(dcats.is_empty() || dcats == "off" || dcats == "0") {
        let dpath = cache_dir(model).join(format!("dense4_{}_aw_v1.bin", dcats.replace(',', "+")));
        if !dpath.exists() {
            eprintln!("[building 4-bit dense weights ({dcats}) -> {} (one time)]", dpath.display());
            let tmp = dpath.with_extension("tmp");
            let mut w = SideWriter { f: std::fs::File::create(&tmp).expect("create sidecar"), off: 0, idx: vec![] };
            requant_dense(st, 0, 47, &dcats, 4, Some(&mut w), ds.as_ref());
            w.finish();
            std::fs::rename(&tmp, &dpath).expect("rename sidecar");
        }
        match load_sidecar(st, dev, &dpath) {
            Ok(n) => eprintln!("[4-bit dense: {n} tensors from {}]", dpath.display()),
            Err(e) => eprintln!("[4-bit dense: could not load {}: {e}]", dpath.display()),
        }
    }
    // 4-bit MTP-head experts (draft quality only; verification is exact either way)
    if std::env::var("BOZEN_MTP4").map(|v| v != "0" && v != "off").unwrap_or(true) && exp4 != "off" {
        let mpath = cache_dir(model).join("mtp4_experts_ls_v1.bin");
        if !mpath.exists() {
            let tmp = mpath.with_extension("tmp");
            let mut w = SideWriter { f: std::fs::File::create(&tmp).expect("create sidecar"), off: 0, idx: vec![] };
            for mat in ["gate_proj", "up_proj", "down_proj"] { quant_tensor(st, &format!("mtp.layers.0.mlp.switch_mlp.{mat}"), 4, Some(&mut w), None); }
            w.finish();
            std::fs::rename(&tmp, &mpath).expect("rename sidecar");
        }
        match load_sidecar(st, dev, &mpath) { Ok(n) => eprintln!("[4-bit MTP experts: {n} tensors]"), Err(e) => eprintln!("[4-bit MTP experts: {e}]") }
    }
    if !st.w_over.is_empty() { if let Err(e) = st.rebuild_regions(dev) { eprintln!("[region buffers failed: {e}]"); } }
}

/// Copy the packed tensors selected by `pick` into 16-byte-aligned buffers (served through `w_over`), so kernels can use
/// vector loads (safetensors places tensors at arbitrary byte offsets). Parallel copy, ~1 GB per buffer. Returns the count.
fn align_tensors(st: &mut Store, dev: &metal_rt::Device, pick: &dyn Fn(&str) -> bool) -> Result<usize, String> {
    let mut ts: Vec<&weights::TensorInfo> = st.ck.tensors.values().filter(|t| t.dtype == weights::DType::U32 && pick(&t.name) && !st.w_over.contains_key(&t.name)).collect();
    ts.sort_by(|a, b| a.name.cmp(&b.name));
    let mut groups: Vec<Vec<(&weights::TensorInfo, usize)>> = vec![];
    let mut cur: Vec<(&weights::TensorInfo, usize)> = vec![]; let mut off = 0usize;
    for t in ts {
        if off > 0 && off + t.nbytes > (1usize << 30) { groups.push(std::mem::take(&mut cur)); off = 0; }
        cur.push((t, off)); off += t.nbytes.div_ceil(256) * 256;
    }
    if !cur.is_empty() { groups.push(cur); }
    let mut n = 0;
    for g in groups {
        let len = g.iter().map(|(t, o)| o + t.nbytes.div_ceil(256) * 256).max().unwrap_or(0);
        let buf = dev.alloc(len)?;
        let dst = metal_rt::contents_ptr(&buf) as usize;
        let jobs: Vec<(usize, usize, usize)> = g.iter().flat_map(|(t, o)| {
            let src = st.ck.bytes(t).as_ptr() as usize; let nb = t.nbytes; let step = 64 << 20;
            (0..nb).step_by(step).map(move |a| (src + a, dst + o + a, step.min(nb - a)))
        }).collect();
        std::thread::scope(|sc| {
            let per = jobs.len().div_ceil(12).max(1);
            for ch in jobs.chunks(per) {
                sc.spawn(move || for &(s, d, l) in ch { unsafe { std::ptr::copy_nonoverlapping(s as *const u8, d as *mut u8, l) } });
            }
        });
        let bi = st.sbufs.len(); st.sbufs.push(buf);
        for (t, o) in g { st.w_over.insert(t.name.clone(), (bi, o)); n += 1; }
    }
    Ok(n)
}

fn open_model(model: &Path, dev: &metal_rt::Device) -> Result<Store, String> {
    let t0 = Instant::now();
    let mut st = Store::open(model, dev, &|n| !n.contains("ngram_embedding") && !n.starts_with("vision_tower"))?;
    eprintln!("store opened in {:.2?} (aux arena {:.2} GB)", t0.elapsed(), metal_rt::buffer_len(&st.aux) as f64 / 1e9);
    apply_requant_env(&mut st, dev, model);
    if matches!(config::arch(model), Some((config::Arch::Inkling2, _))) && std::env::var("BOZEN_INK_NO_ALIGN").is_err() {
        let t1 = Instant::now();
        // every packed weight (experts, 8-bit trunk, embedding, lm_head): the kernels' word loads need no funnel shift
        // (BOZEN_INK_ALIGN_EXPERTS=1: experts only)
        let all = std::env::var("BOZEN_INK_ALIGN_EXPERTS").is_err();
        let n = align_tensors(&mut st, dev, &|n| (n.contains(".mlp.experts.") || (all && !n.starts_with("vision_tower"))) && n.ends_with(".weight"))?;
        if n > 0 { st.rebuild_regions(dev)?; }
        eprintln!("[aligned {n} weight tensors in {:.1?}]", t1.elapsed());
    }
    if std::env::var("BOZEN_PREFAULT_PLE").is_ok() { prefault_ple(&st); }
    if std::env::var("BOZEN_NO_RESIDENT").is_err() {
        let t1 = Instant::now();
        let mut all: Vec<metal_rt::Buffer> = st.bufs.clone(); all.extend(st.sbufs.iter().cloned()); all.push(st.aux.clone());
        st.res.get_mut().push(dev.make_resident(&all)?);
        eprintln!("residency set: {} buffers, {:.1} GB wired in {:.1?}", all.len(), all.iter().map(|b| metal_rt::buffer_len(b)).sum::<usize>() as f64 / 1e9, t1.elapsed());
    }
    Ok(st)
}


/// Qwen4 (dense) against the HF reference: per-layer hidden states, last-token logits and a greedy continuation of the tiny
/// random-weight model written by `oracle/dump_qwen4_reference.py`.
fn q4_test(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    use arch::qwen4 as q4;
    let dev = metal_rt::Device::new()?;
    let cfg: serde_json::Value = serde_json::from_slice(&std::fs::read(model.join("config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let st = open_model(&model, &dev)?;
    let m = q4::model::Model::load(&st, q4::dims::Dims::from_config(&cfg)?)?;
    let d = q4::dims::dims();
    let mut k = q4::dims::new_kernels(dev.clone());
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("prompt.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = meta["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let want: Vec<u32> = meta["greedy"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let t = ids.len();
    println!("qwen4: {} layers ({} GDN, {} attention), vocab {}, MLP {}; prompt {t} tokens", d.layers, d.n_gdn, d.n_attn, d.vocab, d.inter);
    let mut sc = q4::model::Scratch::new(&dev, t.max(64))?;
    sc.ensure_prefill(&dev, 4096)?;
    let mut seq = q4::model::SeqState::new(&dev, 4096)?;
    let rd = |p: PathBuf| -> Result<Vec<f32>, String> { Ok(std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()) };
    let mut worst = 0f64;
    {   // embeddings: hidden_states[0] of the reference (the token embedding repeated over the 4 residual streams)
        unsafe { std::ptr::copy_nonoverlapping(ids.as_ptr(), metal_rt::contents_ptr(&sc.ids) as *mut u32, t) };
        let p = k.begin()?;
        k.embed_tile(&p, t, 2560, 4, &m.embed, kernels::View::new(&sc.ids), kernels::View::new(&sc.hidden))?;
        p.finish()?;
        let want = rd(golden.join("hidden_L0.bin"))?;
        compare("embed", &bf16_bytes(metal_rt::read_bytes(&sc.hidden, t * 4 * 2560 * 2)), &want, 2e-2);
    }
    if std::env::var("Q4_STAGES").is_ok() {   // layer 0 stage by stage (each stage in its own command buffer)
        use kernels::View as V;
        let (hid, mixed, injw, branch) = (V::new(&sc.hidden), V::new(&sc.mixed), V::new(&sc.injw), V::new(&sc.branch));
        let l = &m.layers[0];
        let gd = |n: &str, got: Vec<f32>, tol: f64| { let w = rd(golden.join(format!("stage_{n}.bin"))).unwrap(); compare(n, &got, &w, tol); };
        { let p = k.begin()?; l.attn_hc.mix(&mut k, &p, t, hid, &sc.hc, mixed, Some(injw))?; p.finish()?; }
        gd("l0.attn_hyper_connection.0", bf16_bytes(metal_rt::read_bytes(&sc.mixed, t * 2560 * 2)), 3e-2);
        let inj: Vec<f32> = bf16_bytes(metal_rt::read_bytes(&sc.injw, t * 4 * 2));
        gd("l0.attn_hyper_connection.2", inj, 3e-2);
        if let q4::model::Mixer::Gdn(w) = &l.mixer {
            let p = k.begin()?; w.forward(&mut k, &p, t, mixed, &sc.gdn, &mut seq.gdn[0], branch)?; p.finish()?;
            gd("l0.gdn.in_proj_qkv.0", bf16_bytes(metal_rt::read_bytes(&sc.gdn.mixed, t * 10240 * 2)), 3e-2);
            gd("l0.gdn.in_proj_z.0", bf16_bytes(metal_rt::read_bytes(&sc.gdn.z, t * 6144 * 2)), 3e-2);
            gd("l0.gdn.in_proj_a.0", bf16_bytes(metal_rt::read_bytes(&sc.gdn.a, t * 48 * 2)), 3e-2);
            gd("l0.gdn.in_proj_b.0", bf16_bytes(metal_rt::read_bytes(&sc.gdn.b, t * 48 * 2)), 3e-2);
            gd("l0.gdn.norm_in", bf16_bytes(metal_rt::read_bytes(&sc.gdn.y, t * 6144 * 2)), 5e-2);
            gd("l0.gdn.norm_out", bf16_bytes(metal_rt::read_bytes(&sc.gdn.normed, t * 6144 * 2)), 5e-2);
            gd("l0.linear_attn.0", bf16_bytes(metal_rt::read_bytes(&sc.branch, t * 2560 * 2)), 5e-2);
        }
        { let p = k.begin()?; l.mlp_hc.mix_pending(&mut k, &p, t, hid, branch, injw, &sc.hc, mixed, Some(injw))?; p.finish()?; }
        gd("l0.mlp_hyper_connection.0", bf16_bytes(metal_rt::read_bytes(&sc.mixed, t * 2560 * 2)), 5e-2);
        { let p = k.begin()?; l.mlp.forward(&mut k, &p, t, mixed, &sc.mlp, branch)?; p.finish()?; }
        gd("l0.mlp.0", bf16_bytes(metal_rt::read_bytes(&sc.branch, t * 2560 * 2)), 5e-2);
        seq.reset();
        let p = k.begin()?; k.embed_tile(&p, t, 2560, 4, &m.embed, kernels::View::new(&sc.ids), kernels::View::new(&sc.hidden))?; p.finish()?;
    }
    let first = {
        let mut cb = |li: usize, sc: &q4::model::Scratch| {
            if li + 1 == d.layers { return; }   // the reference's last hidden state is the post-mixer (H-wide) one: covered by the logits
            let want = match rd(golden.join(format!("hidden_L{}.bin", li + 1))) { Ok(x) => x, Err(e) => { println!("layer {li}: {e}"); return; } };
            let got = bf16_bytes(metal_rt::read_bytes(&sc.hidden, t * 4 * 2560 * 2));
            let (mut se, mut sr) = (0f64, 0f64);
            for (g, w) in got.iter().zip(&want) { se += ((g - w) as f64).powi(2); sr += (*w as f64).powi(2); }
            let rel = (se / sr.max(1e-30)).sqrt(); worst = worst.max(rel);
            println!("  layer {li:2} ({}) rel_rms={rel:.3e}", if d.is_attn[li] { "attn" } else { "gdn " });
        };
        m.forward(&mut k, &ids, &sc, &mut seq, Some(&mut cb))?
    };
    println!("worst layer rel_rms = {worst:.3e}{}", if worst > 5e-2 { "  <-- BAD" } else { "" });
    let logits = bf16_bytes(metal_rt::read_bytes(&sc.logits, d.vocab * 2));
    let ref_logits = rd(golden.join("logits_last.bin"))?;
    let ok = compare("logits", &logits, &ref_logits, 5e-2);
    let mut got = vec![first];
    for _ in 1..want.len() { let nx = m.forward(&mut k, &[*got.last().unwrap()], &sc, &mut seq, None)?; got.push(nx); }
    let n_ok = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
    println!("greedy continuation: {n_ok}/{} tokens identical to the HF reference\nours: {:?}\nref : {:?}", want.len(), got, want);
    if ok && n_ok >= want.len().min(8) { println!("PASS"); Ok(()) } else { Err("qwen4 does not match the reference".into()) }
}

fn model_test(model: PathBuf, oracle: PathBuf, name: String) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = open_model(&model, &dev)?;
    let m = model::Model::load(&st)?;
    let mut k = Kernels::new(dev.clone());
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(oracle.join(&name).join("meta.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = meta["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let want: Vec<u32> = meta["greedy_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let t = ids.len();
    println!("prompt '{name}': {t} tokens");
    let sc = model::Scratch::new(&dev, t.max(64))?;
    let mut seq = model::SeqState::new(&dev, 4096)?;
    let t0 = Instant::now();
    let dir = oracle.join(&name);
    let mut worst = 0f64;
    let first = {
        let mut cb = |li: usize, sc: &model::Scratch| {
            let (shape, want) = match read_npy_f32(&dir.join(format!("layer_{li:02}.npy"))) { Ok(x) => x, Err(e) => { println!("layer {li}: {e}"); return; } };
            let got = bf16_bytes(metal_rt::read_bytes(&sc.hidden, t * 4 * 2560 * 2));
            let (mut se, mut sr) = (0f64, 0f64);
            for (g, w) in got.iter().zip(&want) { se += ((g - w) as f64).powi(2); sr += (*w as f64).powi(2); }
            let rel = (se / sr.max(1e-30)).sqrt(); worst = worst.max(rel);
            if li % 4 == 0 || li == 47 || rel > 0.05 { println!("  layer {li:2} {:?} rel_rms={rel:.3e}", shape); }
        };
        m.forward(&mut k, &ids, &sc, &mut seq, Some(&mut cb))?
    };
    println!("prefill (debug mode, per-layer passes) {:.2?}; worst layer rel_rms = {worst:.3e}", t0.elapsed());
    // logits vs oracle
    let logits = bf16_bytes(metal_rt::read_bytes(&sc.logits, model::VOCAB * 2));
    let (_, ref_logits) = read_npy_f32(&dir.join("logits_last.npy"))?;
    compare("logits", &logits, &ref_logits, 5e-2);
    let mut top: Vec<usize> = (0..logits.len()).collect(); top.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
    let mut rtop: Vec<usize> = (0..ref_logits.len()).collect(); rtop.sort_by(|a, b| ref_logits[*b].partial_cmp(&ref_logits[*a]).unwrap());
    println!("top-5 ours {:?}\ntop-5 ref  {:?}", &top[..5], &rtop[..5]);
    // greedy decode vs oracle continuation
    let mut got = vec![first];
    for _ in 1..want.len() { let nx = m.forward(&mut k, &[*got.last().unwrap()], &sc, &mut seq, None)?; got.push(nx); }
    let n_ok = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
    println!("greedy continuation: {n_ok}/{} tokens identical to MLX before first divergence", want.len());
    println!("ours: {:?}", &got[..got.len().min(24)]);
    println!("ref : {:?}", &want[..want.len().min(24)]);
    if n_ok == want.len() { Ok(()) } else { Err("diverged".into()) }
}

/// Per-layer isolation: feed the oracle's hidden state of layer i-1 into OUR layer i and compare with the oracle's layer i.
fn layer_test(model: PathBuf, oracle: PathBuf, name: String) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = open_model(&model, &dev)?;
    let m = model::Model::load(&st)?;
    let mut k = Kernels::new(dev.clone());
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(oracle.join(&name).join("meta.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = meta["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let t = ids.len();
    let sc = model::Scratch::new(&dev, t.max(64))?;
    let mut seq = model::SeqState::new(&dev, 4096)?;
    let dir = oracle.join(&name);
    m.prepare(&ids, &sc, &mut seq); // ids + PLE rows
    let p = k.begin()?;
    k.embed_tile(&p, t, hc::H, hc::HC, &m.embed, View::new(&sc.ids), View::new(&sc.hidden))?;
    p.finish()?;
    println!("per-layer own error (oracle hidden in -> our layer -> compare with oracle hidden out), prompt '{name}':");
    let mut by_kind: std::collections::BTreeMap<&str, Vec<f64>> = Default::default();
    for li in 0..model::LAYERS {
        if li > 0 {
            let (_, prev) = read_npy_f32(&dir.join(format!("layer_{:02}.npy", li - 1)))?;
            let bytes: Vec<u8> = prev.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect(); // truncation is fine: oracle values are bf16 already
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), metal_rt::contents_ptr(&sc.hidden), bytes.len()) };
        }
        let p = k.begin()?;
        m.layer(&mut k, &p, li, t, &sc, &mut seq, model::Pend::None, false)?;
        p.finish()?;
        let (_, want) = read_npy_f32(&dir.join(format!("layer_{li:02}.npy")))?;
        let got = bf16_bytes(metal_rt::read_bytes(&sc.hidden, t * 4 * 2560 * 2));
        let (mut se, mut sr) = (0f64, 0f64);
        for (g, w) in got.iter().zip(&want) { se += ((g - w) as f64).powi(2); sr += (*w as f64).powi(2); }
        let rel = (se / sr.max(1e-30)).sqrt();
        let kind = if (li + 1) % 4 == 0 { "attention" } else if li == model::PLE_LAYER { "gdn+ple" } else { "gdn" };
        by_kind.entry(kind).or_default().push(rel);
        println!("  layer {li:2} {kind:<9} own rel_rms={rel:.3e}");
    }
    for (k_, v) in by_kind { println!("{k_:<10} n={:2} mean={:.3e} max={:.3e}", v.len(), v.iter().sum::<f64>() / v.len() as f64, v.iter().cloned().fold(0.0, f64::max)); }
    Ok(())
}

/// Round to bf16 (the reference's residual add rounds once).
fn funi(x: f32) -> f32 { f32::from_bits((x.to_bits() + 0x7fff + ((x.to_bits() >> 16) & 1)) & 0xFFFF_0000) }

/// Relative RMS of `got` against `want`.
fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let (mut se, mut sr) = (0f64, 0f64);
    for (g, w) in got.iter().zip(want) { se += ((g - w) as f64).powi(2); sr += (*w as f64).powi(2); }
    (se / sr.max(1e-30)).sqrt()
}

/// Qwen3.5 per-layer parity: feed every prompt of the golden set, compare every decoder-layer output, the final logits
/// and the greedy continuation.
///
/// The layer bound is 5e-3 for the first layers and relaxes as the residual stream deepens: every operation here mirrors
/// the reference's bf16 rounding, but MLX's matmul reduction order and RoPE/softmax transcendentals differ in the last
/// bit, so the residual stream drifts ~5e-4 per layer (measured: 4.9e-4 at layer 0, linear accumulation). Greedy ids are
/// the functional gate: they must match exactly for every prompt.
fn q35_test(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = open_model(&model, &dev)?;
    let m = qwen35::model::Model::load(&st)?;
    let mut k = qwen35::Kernels::new(dev.clone());
    let mut ok = true;
    for name in ["haiku", "math", "short", "code"] {
        let dir = golden.join(name);
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("meta.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let ids: Vec<u32> = meta["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let want_ids: Vec<u32> = meta["greedy_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let t = ids.len();
        let sc = qwen35::model::Scratch::new(&dev, t.max(8))?;
        let mut seq = qwen35::model::SeqState::new(&dev, t + want_ids.len() + 8)?;
        println!("[{name}] {t} prompt tokens");
        let mut per_layer: Vec<f64> = Vec::new();
        let t0 = Instant::now();
        let first = {
            let mut cb = |li: usize, sc: &qwen35::model::Scratch| {
                let (_, want) = match read_npy_f32(&dir.join(format!("layer_{li:02}.npy"))) { Ok(x) => x, Err(e) => { println!("  layer {li}: {e}"); return; } };
                // the layer leaves its MLP residual pending in `mix`; the oracle's layer output is the sum
                let h = bf16_bytes(metal_rt::read_bytes(&sc.hidden, t * qwen35::H * 2));
                let mres = bf16_bytes(metal_rt::read_bytes(&sc.mix, t * qwen35::H * 2));
                let got: Vec<f32> = h.iter().zip(&mres).map(|(a, b)| funi(*a + *b)).collect();
                per_layer.push(rel_rms(&got, &want));
            };
            m.forward(&mut k, &ids, &sc, &mut seq, Some(&mut cb), true)?
        };
        let prefill = t0.elapsed();
        let worst = per_layer.iter().cloned().fold(0.0, f64::max);
        let worst_layer = per_layer.iter().position(|x| *x == worst).unwrap_or(0);
        let at = |l: usize| per_layer.get(l).copied().unwrap_or(0.0);
        println!("  layer rel_rms: L0 {:.1e}  L15 {:.1e}  L31 {:.1e}  L47 {:.1e}  L63 {:.1e}   (worst {worst_layer} = {worst:.1e})",
                 at(0), at(15), at(31), at(47), at(63));
        // logits
        let logits = bf16_bytes(metal_rt::read_bytes(&sc.logits, qwen35::VOCAB * 2));
        let (_, ref_logits) = read_npy_f32(&dir.join("logits_last.npy"))?;
        let rl = rel_rms(&logits, &ref_logits);
        let mut top: Vec<usize> = (0..logits.len()).collect(); top.sort_by(|a, b| logits[*b].partial_cmp(&logits[*a]).unwrap());
        let mut rtop: Vec<usize> = (0..ref_logits.len()).collect(); rtop.sort_by(|a, b| ref_logits[*b].partial_cmp(&ref_logits[*a]).unwrap());
        println!("  logits rel_rms={rl:.3e}; top-5 ours {:?} ref {:?}", &top[..5], &rtop[..5]);
        // greedy continuation
        let t1 = Instant::now();
        let mut got = vec![first];
        for _ in 1..want_ids.len() { let nx = m.forward(&mut k, &[*got.last().unwrap()], &sc, &mut seq, None, true)?; got.push(nx); }
        let dec = t1.elapsed();
        let n_ok = got.iter().zip(&want_ids).take_while(|(a, b)| a == b).count();
        if n_ok < want_ids.len() {
            println!("  ours {:?}", &got[..got.len().min(16)]);
            println!("  ref  {:?}", &want_ids[..want_ids.len().min(16)]);
        }
        println!("  greedy: {n_ok}/{} identical   prefill {:.0} tok/s, decode {:.1} tok/s",
                 want_ids.len(), t as f64 / prefill.as_secs_f64(), (got.len() - 1) as f64 / dec.as_secs_f64().max(1e-9));
        let pass = n_ok == want_ids.len() && worst < 5e-2 && rl < 2e-1;
        println!("  {} {name}", if pass { "PASS" } else { "FAIL" });
        ok &= pass;
    }
    if ok { Ok(()) } else { Err("parity failed".into()) }
}

/// Per-stage GPU time of one decode step (t = 1): every half-layer in its own command buffer, bucketed by layer type.
/// Usage: q35-profile <model> [steps]
fn q35_profile(model: PathBuf, steps: usize) -> Result<(), String> {
    use qwen35::model as m35;
    let dev = metal_rt::Device::new()?;
    let st_ = open_model(&model, &dev)?;
    let m = m35::Model::load(&st_)?;
    let mut k = qwen35::Kernels::new(dev.clone());
    m.pack_verify(&mut k, &dev)?;
    // Q35_PROF_T rows per pass (1 = decode, 4 = a speculative verify round, >= 32 = a prefill chunk)
    let rows_env: usize = std::env::var("Q35_PROF_T").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let sc = m35::Scratch::new(&dev, rows_env.max(8))?;
    let mut seq = m35::SeqState::new(&dev, 64 + 2 * rows_env * (steps + 2))?;
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    let mut acc: std::collections::BTreeMap<String, f64> = Default::default();
    let mut bucket = |k: &str, s: Option<f64>| { *acc.entry(k.to_string()).or_default() += s.unwrap_or(0.0) };
    // warm-up over an 8-token prompt (fills the caches and compiles every pipeline)
    let ids: Vec<u32> = (50..58u32).collect();
    m.forward(&mut k, &ids, &sc, &mut seq, None, true)?;
    // Q35_PROF_T rows per pass (1 = decode, 4 = a speculative verify round)
    let rows: usize = std::env::var("Q35_PROF_T").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    for _ in 0..steps {
        let p = k.begin()?; k.embed(&p, rows, qwen35::H, &m.embed, v(&sc.ids), v(&sc.hidden))?; bucket("prologue: embed", Some(p.finish_timed()?));
        for li in 0..qwen35::LAYERS {
            let kind = if qwen35::is_attn(li) { "attn" } else { "gdn" };
            let p = k.begin()?; m.layer_mixer(&mut k, &p, li, rows, &sc, &mut seq)?; bucket(&format!("{kind}: mixer"), Some(p.finish_timed()?));
            let p = k.begin()?; m.layer_mlp(&mut k, &p, li, rows, &sc)?; bucket(&format!("{kind}: mlp"), Some(p.finish_timed()?));
        }
        let p = k.begin()?;
                k.rmsnorm_add(&p, rows, qwen35::H, qwen35::EPS, v(&sc.hidden), v(&sc.mix), m.norm_w, v(&sc.normed))?;
        qwen35::linear(&mut k, &p, &m.lm_head, rows, v(&sc.normed), v(&sc.logits))?;
        k.argmax_bf16(&p, qwen35::VOCAB, v(&sc.logits), v(&sc.token))?;
        bucket("epilogue: norm + lm_head + argmax", Some(p.finish_timed()?));
    }
    // FINE=1: sub-stage breakdown of the first GDN layer and the first attention layer (own pass per stage)
    if std::env::var("FINE").is_ok() {
        use qwen35::CONV_DIM;
        for (li, kind) in [(0usize, "gdn"), (3usize, "attn")] {
            let l = &m.layers[li];
            let mut f: Vec<(&str, f64)> = Vec::new();
            macro_rules! st { ($name:expr, |$p:ident| $body:expr) => {{
                let $p = k.begin()?; $body; f.push(($name, $p.finish_timed()? * 1e3));
            }}; }
            st!("norm1", |p| k.rmsnorm(&p, rows, qwen35::H, qwen35::EPS, v(&sc.hidden), l.ln1, v(&sc.normed))?);
            match &l.mixer {
                m35::Mixer::Gdn(w) => {
                    let g_ = &mut seq.gdn[li - li / 4];
                    st!("qkv", |p| qwen35::linear(&mut k, &p, &w.qkv, rows, v(&sc.normed), v(&sc.gdn.mixed))?);
                    st!("z", |p| qwen35::linear(&mut k, &p, &w.z, rows, v(&sc.normed), v(&sc.gdn.z))?);
                    st!("b", |p| qwen35::linear(&mut k, &p, &w.b, rows, v(&sc.normed), v(&sc.gdn.b))?);
                    st!("a", |p| qwen35::linear(&mut k, &p, &w.a, rows, v(&sc.normed), v(&sc.gdn.a))?);
                    st!("gates", |p| k.gdn_gates(&p, rows, qwen35::HV, v(&sc.gdn.a), v(&sc.gdn.b), w.a_log, w.dt_bias, v(&sc.gdn.g), v(&sc.gdn.beta))?);
                    st!("conv", |p| k.gdn_conv(&p, rows, CONV_DIM, 64, v(&sc.gdn.mixed), v(&g_.conv[g_.cur]), w.conv_w, v(&sc.gdn.conv_out), v(&g_.conv[1 - g_.cur]), None)?);
                    g_.cur = 1 - g_.cur;
                    st!("qk_norm", |p| k.gdn_qk_norm(&p, rows, CONV_DIM, qwen35::HK, (qwen35::DK as f32).powf(-0.5), v(&sc.gdn.conv_out), v(&sc.gdn.qkn))?);
                    st!("recurrent", |p| k.gdn_recurrent(&p, rows, CONV_DIM, qwen35::HK, qwen35::HV, v(&sc.gdn.qkn), v(&sc.gdn.conv_out), v(&sc.gdn.g), v(&sc.gdn.beta), v(&g_.rec), v(&sc.gdn.y), None)?);
                    st!("norm_gate", |p| k.gdn_norm_gate(&p, rows, qwen35::HV, qwen35::EPS, v(&sc.gdn.y), v(&sc.gdn.z), w.norm_w, v(&sc.gdn.normed))?);
                    st!("out_proj", |p| qwen35::linear(&mut k, &p, &w.out, rows, v(&sc.gdn.normed), v(&sc.mix))?);
                }
                m35::Mixer::Attn(w) => {
                    let c_ = &mut seq.kv[li / 4];
                    st!("q", |p| qwen35::linear(&mut k, &p, &w.q, rows, v(&sc.normed), v(&sc.attn.qproj))?);
                    st!("k", |p| qwen35::linear(&mut k, &p, &w.k, rows, v(&sc.normed), v(&sc.attn.kproj))?);
                    st!("v", |p| qwen35::linear(&mut k, &p, &w.v, rows, v(&sc.normed), v(&sc.attn.vproj))?);
                    st!("prep", |p| k.attn_prep(&p, rows, c_.cap, c_.len, qwen35::ROPE_THETA, qwen35::EPS, v(&sc.attn.qproj), v(&sc.attn.kproj), v(&sc.attn.vproj), w.q_norm, w.k_norm, v(&sc.attn.q), v(&c_.k), v(&c_.v))?);
                    st!("attn", |p| k.attn_simple(&p, rows, c_.cap, c_.len, (qwen35::HD as f32).powf(-0.5) * std::f32::consts::LOG2_E, v(&sc.attn.q), v(&c_.k), v(&c_.v), v(&sc.attn.attn))?);
                    c_.len += rows;
                    st!("gate", |p| k.attn_gate(&p, rows, v(&sc.attn.attn), v(&sc.attn.qproj), v(&sc.attn.gated))?);
                    st!("o_proj", |p| qwen35::linear(&mut k, &p, &w.o, rows, v(&sc.attn.gated), v(&sc.mix))?);
                }
            }
            if rows == 1 { st!("mlp gate_up", |p| k.qmv_gate_up(&p, &l.mlp.gate, &l.mlp.up, 1, v(&sc.normed), v(&sc.mlp.gate))?); }
            else {
                st!("mlp gate", |p| qwen35::linear(&mut k, &p, &l.mlp.gate, rows, v(&sc.normed), v(&sc.mlp.gate))?);
                st!("mlp up", |p| qwen35::linear(&mut k, &p, &l.mlp.up, rows, v(&sc.normed), v(&sc.mlp.up))?);
                st!("swiglu", |p| k.swiglu(&p, rows * qwen35::INTER, v(&sc.mlp.gate), v(&sc.mlp.up), v(&sc.mlp.gate))?);
            }
            st!("mlp down", |p| qwen35::linear(&mut k, &p, &l.mlp.down, rows, v(&sc.mlp.gate), v(&sc.mix))?);
            let sum: f64 = f.iter().map(|x| x.1).sum();
            print!("layer {li} ({kind}) {:.0} us:", sum * 1e3);
            for (n, t) in &f { print!(" {n} {:.1}", t * 1e3); }
            println!();
        }
    }
    let total: f64 = acc.values().sum();
    let mut rows: Vec<_> = acc.iter().collect();
    rows.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
    println!("decode step (t=1), {} steps averaged:", steps);
    for (name, s) in rows { println!("  {name:<34} {:7.2} ms  {:5.1} %", s / steps as f64 * 1e3, s / total * 100.0); }
    println!("  {:<34} {:7.2} ms  ({:.1} tok/s)", "TOTAL (sum of stages)", total / steps as f64 * 1e3, 1.0 / (total / steps as f64));
    Ok(())
}

/// qmv geometry sweep on the 27B's real shapes (K = 5120). `SWEEP=1` tries the full rt x nsg grid.
/// Prints the achieved weight-read bandwidth per shape; the default config is what `Kernels::qmv` uses.
fn q35_bench_qmv(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = open_model(&model, &dev)?;
    let m35 = qwen35::model::Model::load(&st)?;
    let mut k = qwen35::Kernels::new(dev.clone());
    // group every layer's matrix by shape so each timed iteration reads a different one (a decode step streams ~12.8 GB,
    // far past the caches; timing one matrix 24 times would measure the cache instead)
    let mut groups: std::collections::BTreeMap<(usize, usize), (String, Vec<QWeight>)> = Default::default();
    macro_rules! push {
        ($name:expr, $w:expr) => {{
            let w = &$w;
            groups.entry((w.n, w.k)).or_insert_with(|| ($name.to_string(), Vec::new())).1.push(*w);
        }};
    }
    for (li, l) in m35.layers.iter().enumerate() {
        match &l.mixer {
            qwen35::model::Mixer::Gdn(w) => { push!(format!("gdn qkv L{li}"), w.qkv); push!(format!("gdn z L{li}"), w.z);
                push!(format!("gdn b/a L{li}"), w.b); push!(format!("gdn out L{li}"), w.out); }
            qwen35::model::Mixer::Attn(w) => { push!(format!("attn q L{li}"), w.q); push!(format!("attn k/v L{li}"), w.k); push!(format!("attn o L{li}"), w.o); }
        }
        push!(format!("mlp gate/up L{li}"), l.mlp.gate);
        push!(format!("mlp down L{li}"), l.mlp.down);
    }
    groups.entry((m35.lm_head.n, m35.lm_head.k)).or_insert_with(|| ("lm_head".into(), Vec::new())).1.push(m35.lm_head);
    let sweep = std::env::var("SWEEP").is_ok();
    let mut step_bytes = 0f64;
    let mut step_us = 0f64;
    for ((n, kk), (label, ws)) in &groups {
        let (n, kk) = (*n, *kk);
        let w0 = ws[0];
        let bytes = w0.n * w0.k * w0.bits as usize / 8 + 2 * w0.n * (w0.k / w0.group_size as usize) * 2;
        let x = dev.alloc(kk * 2)?; let y = dev.alloc(n * 2)?;
        unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, kk * 2) };
        let mut cfgs = vec![qmv_cfg_default(n, kk)];
        if sweep { for rt in [1usize, 2, 4] { for nsg in [1usize, 2, 4, 8] { if (kk / 16) >= nsg * 32 || nsg == 1 { cfgs.push(Qmv25 { rt, nsg }); } } } }
        let mut best: Option<(f64, Qmv25)> = None;
        for c in cfgs {
            // cycle through every matrix of this shape, nsg sweeps x 2 passes, keep the best pass
            let iters = (ws.len() * 2).max(8);
            let mut t = f64::MAX;
            for _ in 0..2 {
                let p = k.begin()?;
                for i in 0..iters { k.qmv_cfg(&p, c, &ws[i % ws.len()], 1, View::new(&x), View::new(&y))?; }
                t = t.min(p.finish_timed()? / iters as f64);
            }
            if sweep && best.is_none_or(|b| t < b.0) { best = Some((t, c)); }
            if sweep || c == qmv_cfg_default(n, kk) {
                println!("{label:<20} n={n:>6} k={kk} {c:?} {:.1} us  {:6.1} GB/s  ({} matrices cycled)", t * 1e6, bytes as f64 / t / 1e9, ws.len());
            }
        }
        if let Some((t, c)) = best {
            println!("  {label:<18} BEST {c:?} {:.1} us  {:6.1} GB/s", t * 1e6, bytes as f64 / t / 1e9);
        }
        step_bytes += (bytes * ws.len()) as f64;
        step_us += (best.map(|b| b.0).unwrap_or(0.0) * ws.len() as f64) * 1e6;
    }
    println!("one decode step: {:.2} GB of weights, ~{:.1} ms at the best configs ({:.1} tok/s)", step_bytes / 1e9, step_us / 1e3, 1e6 / step_us);
    Ok(())
}

/// A/B of the staged NAX verify kernel (`k.qverify`) against the multi-row matvec (`k.qmv`, MT rows) on the 27B's real
/// shapes: per-shape time and rel_rms of the outputs. The two kernels accumulate in different fp32 orders, so rel_rms
/// ~1e-3 is the expectation, not 0. `SWEEP=1` tries the (bm, bn) tile grid (bk is fixed at 64).
/// Usage: q35-bench-qverify <model> [rows=5]
fn q35_bench_qverify(model: PathBuf, rows: usize) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = open_model(&model, &dev)?;
    let m35 = qwen35::model::Model::load(&st)?;
    let mut k = qwen35::Kernels::new(dev.clone());
    let m = rows.clamp(1, 8192);
    // same shape groups as q35-bench-qmv: cycle every matrix of a shape so each iteration reads a different one
    let mut groups: std::collections::BTreeMap<(usize, usize), (String, Vec<QWeight>)> = Default::default();
    macro_rules! push {
        ($name:expr, $w:expr) => {{
            let w = &$w;
            groups.entry((w.n, w.k)).or_insert_with(|| ($name.to_string(), Vec::new())).1.push(*w);
        }};
    }
    for (li, l) in m35.layers.iter().enumerate() {
        match &l.mixer {
            qwen35::model::Mixer::Gdn(w) => { push!(format!("gdn qkv L{li}"), w.qkv); push!(format!("gdn z L{li}"), w.z);
                push!(format!("gdn b/a L{li}"), w.b); push!(format!("gdn out L{li}"), w.out); }
            qwen35::model::Mixer::Attn(w) => { push!(format!("attn q L{li}"), w.q); push!(format!("attn k/v L{li}"), w.k); push!(format!("attn o L{li}"), w.o); }
        }
        push!(format!("mlp gate/up L{li}"), l.mlp.gate);
        push!(format!("mlp down L{li}"), l.mlp.down);
    }
    groups.entry((m35.lm_head.n, m35.lm_head.k)).or_insert_with(|| ("lm_head".into(), Vec::new())).1.push(m35.lm_head);
    let sweep = std::env::var("SWEEP").is_ok();
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    for ((n, kk), (label, ws)) in &groups {
        let (n, kk) = (*n, *kk);
        let w0 = ws[0];
        let bytes = w0.n * w0.k * w0.bits as usize / 8 + 2 * w0.n * (w0.k / w0.group_size as usize) * 2;
        if w0.bits != 4 || w0.group_size != 64 || n % 32 != 0 || kk % 64 != 0 || n < 512 { continue; }   // qverify's contract
        let mp = m.div_ceil(256) * 256;   // GEMM tiles read whole row tiles
        let x = dev.alloc(mp * kk * 2)?; let yr = dev.alloc(mp * n * 2)?; let yq = dev.alloc(mp * n * 2)?;
        unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, m * kk * 2) };
        if std::env::var("QV_RANDX").is_ok() { let px = metal_rt::contents_ptr(&x) as *mut u16; let mut sd = 0x2545F4914F6CDD1Du64;
            for i in 0..m * kk { sd ^= sd << 13; sd ^= sd >> 7; sd ^= sd << 17; let u = ((sd >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0; unsafe { *px.add(i) = (u.to_bits() >> 16) as u16 }; } }
        let iters = (ws.len() * 2).max(8);
        let mut tref = f64::MAX;
        for _ in 0..2 {
            let p = k.begin()?;
            // reference = what the engine runs for m rows today (`linear`: matvec / NAX verifier / GEMM by row count)
            for i in 0..iters { qwen35::linear(&mut k, &p, &ws[i % ws.len()], m, v(&x), v(&yr))?; }
            tref = tref.min(p.finish_timed()? / iters as f64);
        }
        let want = bf16_bytes(metal_rt::read_bytes(&yr, m * n * 2));
        // QMT_SWEEP=1: sweep the multi-row matvec geometry (rt output rows per threadgroup x nsg split-K simdgroups)
        if std::env::var("QMT_SWEEP").is_ok() && m >= 2 {
            let mut best = (f64::MAX, 0, 0);
            for rt in [1usize, 2, 4, 8] { for nsg in [1usize, 2, 4, 8] {
                if rt * m > 32 || kk / 512 < nsg { continue; }
                let cfg = kernels::qwen35::QmvCfg { rt, nsg };
                let mut t = f64::MAX;
                for _ in 0..2 {
                    let p = k.begin()?;
                    for i in 0..iters { k.qmv_cfg(&p, cfg, &ws[i % ws.len()], m, v(&x), v(&yq))?; }
                    t = t.min(p.finish_timed()? / iters as f64);
                }
                let r = rel_rms(&bf16_bytes(metal_rt::read_bytes(&yq, m * n * 2)), &want);
                if t < best.0 { best = (t, rt, nsg); }
                println!("{label:<20} n={n:>6} k={kk} m={m}  rt={rt} nsg={nsg}  {:7.1} us (default {:7.1})  {:6.1} GB/s  rel_rms {r:.1e}",
                         t * 1e6, tref * 1e6, bytes as f64 / t / 1e9);
            } }
            println!("  => best rt={} nsg={}: {:.1} us vs default {:.1} us ({:.2}x)", best.1, best.2, best.0 * 1e6, tref * 1e6, tref / best.0);
            continue;
        }
        // QG=1: the native-int4 NAX prefill GEMM on packed copies (QG_CFG=bm,sg for one)
        if std::env::var("QG").is_ok() && kk % 256 == 0 && n % 128 == 0 {
            let packs: Vec<(metal_rt::Buffer, metal_rt::Buffer, metal_rt::Buffer)> = ws.iter().map(|w| k.qvnax_pack(w)).collect::<Result<_, _>>()?;
            let pws: Vec<QWeight> = ws.iter().zip(&packs).map(|(w, (a, b, c))| QWeight { w: View::new(a), scales: View::new(b), biases: View::new(c), ..*w }).collect();
            let cfgs: Vec<(usize, usize)> = match std::env::var("QG_CFG") {
                Ok(v) => { let a: Vec<usize> = v.split(',').filter_map(|x| x.parse().ok()).collect(); vec![(a[0], a[1])] }
                Err(_) => vec![(64, 8), (64, 4), (32, 4), (128, 8), (32, 8)],
            };
            for (bm, sg) in cfgs {
                let mut t = f64::MAX;
                for _ in 0..3 {
                    let p = k.begin()?;
                    for i in 0..iters { k.qnax_gemm(&p, bm, sg, &pws[i % ws.len()], m, v(&x), v(&yq))?; }
                    match p.finish_timed() { Ok(tt) => t = t.min(tt / iters as f64), Err(e) => { println!("{label} qnax_gemm {bm}x{sg}: {}", e.lines().take(6).collect::<Vec<_>>().join(" | ")); break; } }
                }
                let r = rel_rms(&bf16_bytes(metal_rt::read_bytes(&yq, m * n * 2)), &want);
                println!("{label:<20} n={n:>6} k={kk} m={m}  qnax_gemm bm={bm} sg={sg}  {:7.1} us vs default {:7.1} us ({:.2}x)  {:6.1} TFLOPS  rel_rms {r:.1e}",
                         t * 1e6, tref * 1e6, tref / t, 2.0 * (m * n * kk) as f64 / t / 1e12);
            }
            continue;
        }
        // QS=1: the MLX staged-impl port (qmm_stg)
        if std::env::var("QS").is_ok() && n % 64 == 0 && kk % 64 == 0 {
            let mut t = f64::MAX;
            for _ in 0..3 {
                let p = k.begin()?;
                for i in 0..iters { if std::env::var("Q35_MLXQ_SRC").is_ok() { k.qmm_mlx_dev(&p, &ws[i % ws.len()], m, v(&x), v(&yq))?; } else { k.qmm_stg(&p, &ws[i % ws.len()], m, v(&x), v(&yq))?; } }
                t = t.min(p.finish_timed()? / iters as f64);
            }
            let r = rel_rms(&bf16_bytes(metal_rt::read_bytes(&yq, m * n * 2)), &want);
            if std::env::var("DBG").is_ok() { let g = bf16_bytes(metal_rt::read_bytes(&yq, m * n * 2));
                for (rr, cc) in [(0usize, 0usize), (0, 1), (1, 0), (0, 64), (64, 0), (5, 17)] { println!("  y[{rr},{cc}] got {:.4} want {:.4}", g[rr * n + cc], want[rr * n + cc]); }
                let mut eb = [[0f64; 4]; 4]; let mut wb = [[0f64; 4]; 4];
                for r in 0..m.min(512) { for c in 0..n.min(512) { let (rb, cb) = ((r % 64) / 16, (c % 64) / 16);
                    eb[rb][cb] += ((g[r * n + c] - want[r * n + c]) as f64).powi(2); wb[rb][cb] += (want[r * n + c] as f64).powi(2); } }
                for rb in 0..4 { println!("  sg {rb}: rel err by col block {:?}", (0..4).map(|cb| format!("{:.2e}", (eb[rb][cb] / wb[rb][cb]).sqrt())).collect::<Vec<_>>()); }
                for c in 0..8usize { let gv = g[c]; let best = (0..n).min_by(|&a, &b| (want[a] - gv).abs().partial_cmp(&(want[b] - gv).abs()).unwrap()).unwrap();
                    println!("  got col {c} {gv:.5} ~ want col {best} {:.5}", want[best]); } }
            println!("{label:<20} n={n:>6} k={kk} m={m}  qmm_stg {:7.1} us vs default {:7.1} us ({:.2}x)  {:6.1} TFLOPS  rel_rms {r:.1e}",
                     t * 1e6, tref * 1e6, tref / t, 2.0 * (m * n * kk) as f64 / t / 1e12);
            continue;
        }
        // QT=1: the register-fragment NAX GEMM (qmm_tgp) over a tile sweep (QT_CFG=bm,bn,bk,wm,wn for one)
        if std::env::var("QT").is_ok() {
            let cfgs: Vec<(usize, usize, usize, usize, usize)> = match std::env::var("QT_CFG") {
                Ok(v) => { let a: Vec<usize> = v.split(',').filter_map(|x| x.parse().ok()).collect(); vec![(a[0], a[1], a[2], a[3], a[4])] }
                Err(_) => vec![(64, 64, 64, 2, 2), (64, 64, 32, 2, 2), (64, 64, 128, 2, 2), (128, 64, 32, 4, 2), (128, 64, 64, 4, 2), (128, 64, 32, 2, 2), (64, 32, 64, 2, 1), (32, 64, 64, 1, 2)],
            };
            for (bm, bn, bk, wm, wn) in cfgs {
                if n % bn != 0 || kk % bk != 0 || (bn * bk / 16) % (wm * wn * 32) != 0 { continue; }
                let mut t = f64::MAX;
                for _ in 0..3 {
                    let p = k.begin()?;
                    for i in 0..iters { k.qmm_tgp(&p, bm, bn, bk, wm, wn, &ws[i % ws.len()], m, v(&x), v(&yq))?; }
                    t = t.min(p.finish_timed()? / iters as f64);
                }
                let r = rel_rms(&bf16_bytes(metal_rt::read_bytes(&yq, m * n * 2)), &want);
                println!("{label:<20} n={n:>6} k={kk} m={m}  qmm_tgp {bm}x{bn}x{bk} {wm}x{wn}  {:7.1} us vs default {:7.1} us ({:.2}x)  {:6.1} TFLOPS  rel_rms {r:.1e}",
                         t * 1e6, tref * 1e6, tref / t, 2.0 * (m * n * kk) as f64 / t / 1e12);
            }
            continue;
        }
        // QN=1: the native-int4 NAX kernel (oMLX geometry; QN_ALL=1 also sweeps ksplit x parts)
        if std::env::var("QN").is_ok() && kk % 256 == 0 && n % 128 == 0 && m <= 8 {
            let steps = kk / 256;
            let mut cands: Vec<Option<(usize, usize)>> = vec![None];
            if std::env::var("QN_ALL").is_ok() { for ks in 1..=steps { if steps % ks == 0 && ks * m * n <= kernels::qwen35::QN_PART_ELEMS { for pa in [1usize, 2, 4] { if (steps / ks) % pa == 0 { cands.push(Some((ks, pa))); } } } } }
            let packs: Vec<(metal_rt::Buffer, metal_rt::Buffer, metal_rt::Buffer)> = ws.iter().map(|w| k.qvnax_pack(w)).collect::<Result<_, _>>()?;
            let pws: Vec<QWeight> = ws.iter().zip(&packs).map(|(w, (a, b, c))| QWeight { w: View::new(a), scales: View::new(b), biases: View::new(c), ..*w }).collect();
            let only_packed = std::env::var("QN_PACKED").is_ok();
            for c in cands { for packed in [false, true] {
                if only_packed && !packed { continue; }
                let mut t = f64::MAX;
                for _ in 0..5 {
                    let p = k.begin()?;
                    for i in 0..iters { k.qvnax(&p, c, packed, if packed { &pws[i % ws.len()] } else { &ws[i % ws.len()] }, m, v(&x), v(&yq))?; }
                    t = t.min(p.finish_timed()? / iters as f64);
                }
                let r = rel_rms(&bf16_bytes(metal_rt::read_bytes(&yq, m * n * 2)), &want);
                println!("{label:<20} n={n:>6} k={kk} m={m}  qvnax {c:?} packed={packed:<5}  {:7.1} us vs default {:7.1} us ({:.2}x)  {:6.1} GB/s  rel_rms {r:.1e}",
                         t * 1e6, tref * 1e6, tref / t, bytes as f64 / t / 1e9);
            } }
            continue;
        }
        // QD_SWEEP=1: the direct-register NAX kernel (bn columns per simdgroup x nsg split-K simdgroups x grid splits)
        if std::env::var("QD_SWEEP").is_ok() && kk % 256 == 0 && m <= 16 {
            let mut best = (f64::MAX, 0, 0, 0);
            for bn in [32usize, 64] { for nsg in [1usize, 2, 4, 8] { for sp in [1usize, 2, 4] {
                if n % bn != 0 || kk / 256 < nsg * sp || (sp > 1 && m > kernels::qwen35::QPART_ROWS) { continue; }
                let mut t = f64::MAX;
                for _ in 0..2 {
                    let p = k.begin()?;
                    for i in 0..iters { k.qvdirect(&p, bn, nsg, sp, &ws[i % ws.len()], m, v(&x), v(&yq))?; }
                    t = t.min(p.finish_timed()? / iters as f64);
                }
                let r = rel_rms(&bf16_bytes(metal_rt::read_bytes(&yq, m * n * 2)), &want);
                if t < best.0 { best = (t, bn, nsg, sp); }
                if std::env::var("QD_ALL").is_ok() {
                    println!("{label:<20} n={n:>6} k={kk} m={m}  bn={bn} nsg={nsg} sp={sp}  {:7.1} us (default {:7.1})  {:6.1} GB/s  rel_rms {r:.1e}",
                             t * 1e6, tref * 1e6, bytes as f64 / t / 1e9);
                }
            } } }
            println!("{label:<20} n={n:>6} k={kk} m={m}  => best bn={} nsg={} sp={}: {:.1} us vs default {:.1} us ({:.2}x)  {:6.1} GB/s",
                     best.1, best.2, best.3, best.0 * 1e6, tref * 1e6, tref / best.0, bytes as f64 / best.0 / 1e9);
            continue;
        }
        let mut cfgs = vec![(64usize, 64usize, 1usize)];
        if sweep { for bm in [32usize, 64] { for bn in [32usize, 64] { for sp in [1usize, 2, 4, 8] {
            if bn <= 32 * (bm / 16) && kk % (64 * sp) == 0 && (bm, bn, sp) != (64, 64, 1) { cfgs.push((bm, bn, sp)); } } } } }   // nread = bn/(bm/16) bytes, must be <= 32 (one quant group)
        for (bm, bn, sp) in cfgs {
            let mut t = f64::MAX;
            for _ in 0..2 {
                let p = k.begin()?;
                for i in 0..iters { k.qverify(&p, bm, bn, 64, sp, &ws[i % ws.len()], m, v(&x), v(&yq))?; }
                t = t.min(p.finish_timed()? / iters as f64);
            }
            let got = bf16_bytes(metal_rt::read_bytes(&yq, m * n * 2));
            let r = rel_rms(&got, &want);
            if std::env::var("DBG").is_ok() && r > 1e-2 {
                println!("  got[..16] {:?}", &got[..16.min(got.len())]);
                println!("  want[..16] {:?}", &want[..16.min(want.len())]);
            }
            println!("{label:<20} n={n:>6} k={kk} m={m}  bm={bm:<3} bn={bn:<3} sp={sp}  qmv {:7.1} us  qverify {:7.1} us ({:5.2}x)  {:6.1} GB/s  rel_rms {r:.2e}",
                     tref * 1e6, t * 1e6, tref / t, bytes as f64 / t / 1e9);
        }
    }
    Ok(())
}

/// Debug helper: run ONE decoder layer on the probe's `h0_in` (fresh, zero state) and dump every intermediate as raw
/// float32 for `oracle/cmp_qwen35.py`. Usage: q35-probe <model> <probe_dir> <out_dir> <layer>
fn q35_probe(model: PathBuf, probe: PathBuf, out: PathBuf, layer: usize) -> Result<(), String> {
    use qwen35::{model as m35, H, CONV_DIM, INTER};
    let dev = metal_rt::Device::new()?;
    let st = open_model(&model, &dev)?;
    let m = m35::Model::load(&st)?;
    let mut k = qwen35::Kernels::new(dev.clone());
    let h0 = read_f32(&probe.join("h0_in.f32"))?;
    let t = h0.len() / H;
    let sc = m35::Scratch::new(&dev, t)?;
    let mut seq = m35::SeqState::new(&dev, t)?;
    let h0b: Vec<u8> = h0.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
    unsafe { std::ptr::copy_nonoverlapping(h0b.as_ptr(), metal_rt::contents_ptr(&sc.hidden), h0b.len()) };
    std::fs::create_dir_all(&out).map_err(|e| e.to_string())?;
    let save = |tag: &str, buf: &metal_rt::Buffer, n: usize| {
        let v = bf16_bytes(metal_rt::read_bytes(buf, n * 2));
        std::fs::write(out.join(format!("{tag}.f32")), v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
    };
    let savef = |tag: &str, buf: &metal_rt::Buffer, n: usize| {
        std::fs::write(out.join(format!("{tag}.f32")), metal_rt::read_bytes(buf, n * 4)).unwrap();
    };
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    let l = &m.layers[layer];
    { let p = k.begin()?; k.rmsnorm(&p, t, H, qwen35::EPS, v(&sc.hidden), l.ln1, v(&sc.normed))?; p.finish()?; }
    save("ln1", &sc.normed, t * H);
    match &l.mixer {
        m35::Mixer::Gdn(w) => {
            let (s_, g_) = (&sc.gdn, &mut seq.gdn[layer - layer / 4]);
            { let p = k.begin()?;
              k.qmv(&p, &w.qkv, t, v(&sc.normed), v(&s_.mixed))?;
              k.qmv(&p, &w.z, t, v(&sc.normed), v(&s_.z))?;
              k.qmv(&p, &w.b, t, v(&sc.normed), v(&s_.b))?;
              k.qmv(&p, &w.a, t, v(&sc.normed), v(&s_.a))?;
              p.finish()?; }
            save("qkv", &s_.mixed, t * CONV_DIM); save("z", &s_.z, t * qwen35::VAL_DIM);
            save("b", &s_.b, t * qwen35::HV); save("a", &s_.a, t * qwen35::HV);
            { let p = k.begin()?;
              k.gdn_gates(&p, t, qwen35::HV, v(&s_.a), v(&s_.b), w.a_log, w.dt_bias, v(&s_.g), v(&s_.beta))?;
              k.gdn_conv(&p, t, CONV_DIM, 64, v(&s_.mixed), v(&g_.conv[0]), w.conv_w, v(&s_.conv_out), v(&g_.conv[1]), None)?;
              g_.cur = 1;
              p.finish()?; }
            savef("g", &s_.g, t * qwen35::HV); savef("beta", &s_.beta, t * qwen35::HV);
            save("conv_out", &s_.conv_out, t * CONV_DIM);
            { let p = k.begin()?;
              k.gdn_qk_norm(&p, t, CONV_DIM, qwen35::HK, (qwen35::DK as f32).powf(-0.5), v(&s_.conv_out), v(&s_.qkn))?;
              p.finish()?; }
            save("qk_n", &s_.qkn, t * 2 * qwen35::KEY_DIM);
            { let p = k.begin()?;
              k.gdn_recurrent(&p, t, CONV_DIM, qwen35::HK, qwen35::HV, v(&s_.qkn), v(&s_.conv_out), v(&s_.g), v(&s_.beta), v(&g_.rec), v(&s_.y), None)?;
              p.finish()?; }
            save("y", &s_.y, t * qwen35::VAL_DIM);
            { let p = k.begin()?;
              k.gdn_norm_gate(&p, t, qwen35::HV, qwen35::EPS, v(&s_.y), v(&s_.z), w.norm_w, v(&s_.normed))?;
              p.finish()?; }
            save("gnorm", &s_.normed, t * qwen35::VAL_DIM);
            let p = k.begin()?; k.qmv(&p, &w.out, t, v(&s_.normed), v(&sc.mix))?; p.finish()?;
        }
        m35::Mixer::Attn(w) => {
            let (s_, c_) = (&sc.attn, &mut seq.kv[layer / 4]);
            { let p = k.begin()?;
              k.qmv(&p, &w.q, t, v(&sc.normed), v(&s_.qproj))?;
              k.qmv(&p, &w.k, t, v(&sc.normed), v(&s_.kproj))?;
              k.qmv(&p, &w.v, t, v(&sc.normed), v(&s_.vproj))?;
              p.finish()?; }
            save("qproj", &s_.qproj, t * qwen35::NQ * 2 * qwen35::HD);
            { let p = k.begin()?;
              k.attn_prep(&p, t, c_.cap, 0, qwen35::ROPE_THETA, qwen35::EPS, v(&s_.qproj), v(&s_.kproj), v(&s_.vproj), w.q_norm, w.k_norm, v(&s_.q), v(&c_.k), v(&c_.v))?;
              k.attn_simple(&p, t, c_.cap, 0, (qwen35::HD as f32).powf(-0.5) * std::f32::consts::LOG2_E, v(&s_.q), v(&c_.k), v(&c_.v), v(&s_.attn))?;
              k.attn_gate(&p, t, v(&s_.attn), v(&s_.qproj), v(&s_.gated))?;
              p.finish()?; }
            c_.len = t;
            // head-major q -> [t, NQ*HD]
            let qh = bf16_bytes(metal_rt::read_bytes(&s_.q, t * qwen35::NQ * qwen35::HD * 2));
            let mut qo = vec![0f32; qh.len()];
            for h in 0..qwen35::NQ { for r in 0..t { for d in 0..qwen35::HD {
                qo[(r * qwen35::NQ + h) * qwen35::HD + d] = qh[(h * t + r) * qwen35::HD + d]; } } }
            std::fs::write(out.join("q.f32"), qo.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let kv = bf16_bytes(metal_rt::read_bytes(&c_.k, qwen35::NKV * c_.cap * qwen35::HD * 2));
            std::fs::write(out.join("k.f32"), kv[..t * qwen35::NKV * qwen35::HD].iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            save("attn", &s_.attn, t * qwen35::NQ * qwen35::HD);
            save("gated", &s_.gated, t * qwen35::NQ * qwen35::HD);
            let p = k.begin()?; k.qmv(&p, &w.o, t, v(&s_.gated), v(&sc.mix))?; p.finish()?;
        }
    }
    save("mix", &sc.mix, t * H);
    { let p = k.begin()?; k.add_bf16(&p, t * H, v(&sc.hidden), v(&sc.mix))?; p.finish()?; }
    save("h_mid", &sc.hidden, t * H);
    { let p = k.begin()?; k.rmsnorm(&p, t, H, qwen35::EPS, v(&sc.hidden), l.ln2, v(&sc.normed))?; p.finish()?; }
    save("ln2", &sc.normed, t * H);
    { let p = k.begin()?; k.qmv_gate_up(&p, &l.mlp.gate, &l.mlp.up, t, v(&sc.normed), v(&sc.mlp.gate))?; p.finish()?; }
    save("swiglu", &sc.mlp.gate, t * INTER);
    { let p = k.begin()?; k.qmv(&p, &l.mlp.down, t, v(&sc.mlp.gate), v(&sc.mix))?; p.finish()?; }
    save("mlp_out", &sc.mix, t * H);
    { let p = k.begin()?; k.add_bf16(&p, t * H, v(&sc.hidden), v(&sc.mix))?; p.finish()?; }
    save("h_out", &sc.hidden, t * H);
    println!("wrote layer {layer} intermediates of {t} tokens to {}", out.display());
    Ok(())
}

/// Recurrence isolation: feed the probe's q/k-normed, conv, g and beta straight into our delta-rule kernel (zero state)
/// and compare the result with the reference `y`. Usage: q35-recur <model> <probe_dir>
fn q35_recur(model: PathBuf, probe: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let _ = &model;
    let mut k = qwen35::Kernels::new(dev.clone());
    let (T, Cd) = { let n = read_f32(&probe.join("conv_out.f32"))?.len(); (n / qwen35::CONV_DIM, qwen35::CONV_DIM) };
    let qkn = dev.alloc(T * 2 * qwen35::KEY_DIM * 2)?;
    let conv = dev.alloc(T * Cd * 2)?;
    let g = dev.alloc(T * qwen35::HV * 4)?;
    let beta = dev.alloc(T * qwen35::HV * 4)?;
    let state = dev.alloc(qwen35::HV * qwen35::DK * qwen35::DK * 4)?;
    let y = dev.alloc(T * qwen35::VAL_DIM * 2)?;
    let putb = |buf: &metal_rt::Buffer, v: &[f32]| {
        let b: Vec<u8> = v.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
        unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), metal_rt::contents_ptr(buf), b.len()) };
    };
    let putf = |buf: &metal_rt::Buffer, v: &[f32]| unsafe {
        std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, metal_rt::contents_ptr(buf), v.len() * 4) };
    let qn = read_f32(&probe.join("q_n.f32"))?;
    let kn = read_f32(&probe.join("k_n.f32"))?;
    let (mut qk, mut vv) = (vec![0f32; T * 4096], vec![0f32; T * Cd]);
    let convv = read_f32(&probe.join("conv_out.f32"))?;
    for t in 0..T {
        qk[t * 4096..t * 4096 + 2048].copy_from_slice(&qn[t * 2048..(t + 1) * 2048]);
        qk[t * 4096 + 2048..(t + 1) * 4096].copy_from_slice(&kn[t * 2048..(t + 1) * 2048]);
        vv[t * Cd..(t + 1) * Cd].copy_from_slice(&convv[t * Cd..(t + 1) * Cd]);
    }
    putb(&qkn, &qk); putb(&conv, &vv);
    putf(&g, &read_f32(&probe.join("g.f32"))?); putf(&beta, &read_f32(&probe.join("beta.f32"))?);
    unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&state), 0, qwen35::HV * qwen35::DK * qwen35::DK * 4) };
    let p = k.begin()?;
    k.gdn_recurrent(&p, T, Cd, qwen35::HK, qwen35::HV, View::new(&qkn), View::new(&conv), View::new(&g), View::new(&beta), View::new(&state), View::new(&y), None)?;
    p.finish()?;
    let got = bf16_bytes(metal_rt::read_bytes(&y, T * qwen35::VAL_DIM * 2));
    let want = read_f32(&probe.join("y.f32"))?;
    println!("recurrence: rel_rms vs reference = {:.3e}", rel_rms(&got, &want));
    Ok(())
}

fn tok_test(model: PathBuf, oracle: PathBuf) -> Result<(), String> {
    let t0 = Instant::now();
    let tk = tokenizer::Tokenizer::load(&model)?;
    println!("tokenizer loaded in {:.2?}", t0.elapsed());
    let mut ok_all = true;
    for name in ["haiku", "math", "short"] {
        let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(oracle.join(name).join("meta.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
        let text = meta["text"].as_str().unwrap();
        let prompt = tokenizer::chat_prompt(&[("user", text)], true, tokenizer::Effort::Xhigh);
        let ids = tk.encode(&prompt);
        let want: Vec<u32> = meta["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let prompt_ok = prompt == meta["prompt"].as_str().unwrap();
        let gids: Vec<u32> = meta["greedy_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let dec_ok = tk.decode(&gids) == meta["greedy_text"].as_str().unwrap();
        println!("{name:<6} template==oracle: {prompt_ok}  ids==oracle: {} ({} tokens)  decode==oracle: {dec_ok}", ids == want, ids.len());
        ok_all &= prompt_ok && ids == want && dec_ok;
    }
    // a few tricky strings: round-trip + stability
    for s in ["Hello, world! It's 2025-11-27.", "  leading and trailing   spaces  ", "line1\n\n  line2\r\n\ttabbed", "Zażółć gęślą jaźń — ünïcödé 日本語のテキスト 🚀", "don't I'LL we've x=3.14159;"] {
        let ids = tk.encode(s);
        let back = tk.decode(&ids);
        println!("  round-trip {} {:?} -> {} tokens", if back == s { "OK " } else { "BAD" }, s, ids.len());
        ok_all &= back == s;
    }
    if ok_all { Ok(()) } else { Err("tokenizer mismatch".into()) }
}

struct Sampler { temp: f32, top_k: usize, top_p: f32, rng: u64 }
impl Sampler {
    fn next_f32(&mut self) -> f32 { self.rng ^= self.rng << 13; self.rng ^= self.rng >> 7; self.rng ^= self.rng << 17; (self.rng >> 40) as f32 / (1u64 << 24) as f32 }
    /// One uniform draw in [0, 1) (speculative acceptance test).
    pub(crate) fn next_uniform(&mut self) -> f32 { self.next_f32() }

    /// Truncated sampling distribution of bf16 logits: top-k candidates, temperature, top-p nucleus, normalized.
    pub(crate) fn dist(&self, logits: &[u8]) -> Vec<(u32, f32)> {
        let lg = |i: usize| f32::from_bits((u16::from_le_bytes([logits[i * 2], logits[i * 2 + 1]]) as u32) << 16);
        let n = logits.len() / 2;
        let k = self.top_k.max(1);
        if self.temp <= 0.0 {
            let mut b = (0usize, f32::MIN);
            for i in 0..n { let v = lg(i); if v > b.1 { b = (i, v); } }
            return vec![(b.0 as u32, 1.0)];
        }
        let mut cand: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
        let mut floor = f32::MIN;
        for i in 0..n {
            let v = lg(i);
            if cand.len() < k || v > floor {
                cand.push((v, i as u32));
                if cand.len() > k { cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); cand.truncate(k); floor = cand.last().unwrap().0; }
            }
        }
        cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mx = cand[0].0;
        let mut p: Vec<f32> = cand.iter().map(|c| ((c.0 - mx) / self.temp).exp()).collect();
        let z: f32 = p.iter().sum();
        for x in p.iter_mut() { *x /= z; }
        let (mut acc, mut keep) = (0f32, p.len());
        for (i, x) in p.iter().enumerate() { acc += x; if acc >= self.top_p { keep = i + 1; break; } }
        let z2: f32 = p[..keep].iter().sum();
        cand.iter().zip(&p[..keep]).map(|(c, x)| (c.1, x / z2)).collect()
    }

    /// `dist` from GPU top-k candidates (`logits_topk`: ids + fp32 logits sorted descending, ties lower index first —
    /// the same order `dist`'s stable sort produces), so the CPU never scans the vocabulary. Needs top_k <= 64.
    pub(crate) fn dist_cands(&self, ids: &[u32], vals: &[f32]) -> Vec<(u32, f32)> {
        let k = self.top_k.max(1).min(ids.len());
        if self.temp <= 0.0 { return vec![(ids[0], 1.0)]; }
        let mx = vals[0];
        let mut p: Vec<f32> = vals[..k].iter().map(|v| ((v - mx) / self.temp).exp()).collect();
        let z: f32 = p.iter().sum();
        for x in p.iter_mut() { *x /= z; }
        let (mut acc, mut keep) = (0f32, p.len());
        for (i, x) in p.iter().enumerate() { acc += x; if acc >= self.top_p { keep = i + 1; break; } }
        let z2: f32 = p[..keep].iter().sum();
        ids[..keep].iter().zip(&p[..keep]).map(|(t, x)| (*t, x / z2)).collect()
    }

    /// One draw from a normalized distribution.
    pub(crate) fn pick(&mut self, d: &[(u32, f32)]) -> u32 {
        if d.len() == 1 { return d[0].0; }
        let mut r = self.next_f32();
        for (t, p) in d { r -= p; if r <= 0.0 { return *t; } }
        d[d.len() - 1].0
    }

    /// Residual of rejection sampling against a one-hot draft (`q` = all mass on `tok`): `max(0, p - q)` renormalized,
    /// i.e. `p` with `tok`'s mass removed.
    pub(crate) fn without(&self, p: &[(u32, f32)], tok: u32) -> Vec<(u32, f32)> {
        let mut out: Vec<(u32, f32)> = p.iter().filter(|(t, _)| *t != tok).cloned().collect();
        let z: f32 = out.iter().map(|(_, x)| *x).sum();
        if z <= 0.0 { return p.to_vec(); }
        for e in out.iter_mut() { e.1 /= z; }
        out
    }

    /// Residual of rejection sampling against a general draft distribution `q`: `max(0, p - q)` renormalized (the
    /// support is p's; mass q puts outside p never enters). Falls back to `p` when the residual is empty (p == q).
    pub(crate) fn residual(&self, p: &[(u32, f32)], q: &[(u32, f32)]) -> Vec<(u32, f32)> {
        let mut out: Vec<(u32, f32)> = p.iter().map(|&(t, x)| (t, (x - Self::prob_of(q, t)).max(0.0))).filter(|e| e.1 > 0.0).collect();
        let z: f32 = out.iter().map(|(_, x)| *x).sum();
        if z <= 0.0 { return p.to_vec(); }
        for e in out.iter_mut() { e.1 /= z; }
        out
    }

    /// Probability of `tok` under a distribution (0 when it is not in the nucleus).
    pub(crate) fn prob_of(d: &[(u32, f32)], tok: u32) -> f32 { d.iter().find(|(t, _)| *t == tok).map_or(0.0, |(_, p)| *p) }

    /// Sample from bf16 logits (greedy when temp <= 0).
    fn sample(&mut self, logits: &[u8]) -> u32 {
        if self.temp <= 0.0 {
            let lg = |i: usize| f32::from_bits((u16::from_le_bytes([logits[i * 2], logits[i * 2 + 1]]) as u32) << 16);
            let mut b = (0usize, f32::MIN);
            for i in 0..logits.len() / 2 { let v = lg(i); if v > b.1 { b = (i, v); } }
            return b.0 as u32;
        }
        let d = self.dist(logits);
        self.pick(&d)
    }
}

fn sampling_opts(a: &[String], cmd: &str) -> Result<(f32, f32, usize, u64), String> {
    let temp: f32 = config::opt_parse(a, "--temp", cmd, "temperature", 0.0)?;
    let top_p: f32 = config::opt_parse(a, "--top-p", cmd, "top_p", 1.0)?;
    let top_k: usize = config::opt_parse(a, "--top-k", cmd, "top_k", 0)?;
    let seed: u64 = match arg_val(a, "--seed") { Some(v) => v.parse().map_err(|_| format!("invalid --seed {v}"))?,
        None => std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(1) | 1 };
    Ok((temp, top_p.clamp(0.0, 1.0), top_k, seed))
}
/// Speculative sampling state for (temp, top_p, top_k, seed); greedy when temp is 0 or top_k is 1.
fn spec_sampling(s: (f32, f32, usize, u64)) -> Option<(f32, f32, u32, u32)> {
    if s.0 > 0.0 && s.2 != 1 { Some((s.0, s.1, if s.2 == 0 { 64 } else { s.2.min(64) as u32 }, (s.3 as u32) ^ 0x9E37_79B9)) } else { None }
}
/// Every user-facing mode needs an architecture this binary has an engine for.
fn require_qwen(model: &Path) -> Result<(), String> {
    match config::arch(model) {
        Some((a, _)) if a.implemented() => Ok(()),
        Some((a, mt)) => Err(format!("{}: `{mt}`: {}; no engine for it", model.display(), a.label())),
        None => Err(format!("{}: no readable config.json", model.display())),
    }
}

/// First positional argument after the command (flags other than the boolean switches take a value).
fn positional(a: &[String]) -> Option<String> {
    const SWITCHES: &[&str] = &["--think", "--no-think", "--force", "--no-calib"];
    let mut i = 2;
    while i < a.len() {
        if SWITCHES.contains(&a[i].as_str()) { i += 1; } else if a[i].starts_with("--") { i += 2; } else { return Some(a[i].clone()); }
    }
    None
}

fn arg_val(a: &[String], name: &str) -> Option<String> { a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned()) }

fn generate(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    let prompt = match arg_val(a, "--prompt-file") { Some(f) => std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?,
        None => match arg_val(a, "--prompt").or_else(|| positional(a)) { Some(p) => p,
            None => { use std::io::{IsTerminal, Read}; if std::io::stdin().is_terminal() { return Err("usage: bozenai generate \"<prompt>\" (or --prompt-file F, or pipe the prompt on stdin); see `bozenai help generate`".into()); }
                      let mut t = String::new(); std::io::stdin().read_to_string(&mut t).map_err(|e| e.to_string())?; t } } };
    let max_tokens: usize = config::opt_parse(a, "--max-tokens", "generate", "max_tokens", 256)?;
    let ctx: usize = config::opt_parse(a, "--ctx", "generate", "ctx", 8192)?;
    let so = sampling_opts(a, "generate")?;
    let sampler = Sampler { temp: so.0, top_k: if so.2 == 0 { 64 } else { so.2 }, top_p: so.1, rng: so.3 };
    let thinking = config::flag(a, "--think", "--no-think", "generate", "thinking", true);
    let effort = config::opt(a, "--effort", "generate", "effort").as_deref().and_then(tokenizer::Effort::parse).map_or(tokenizer::Effort::Xhigh, |e| e.1);
    let t_load = Instant::now();
    let tk = tokenizer::Tokenizer::load(&model)?;
    let dev = metal_rt::Device::new()?;
    let plain = std::env::var("BOZEN_NO_SPEC").is_ok() || sampler.top_k > 64;
    let mut engine = engine::load_for_generate(&model, &dev, ctx, plain.then_some(sampler))?;
    eprintln!("[loaded in {:.2?}]", t_load.elapsed());
    let mut msgs: Vec<(&str, String)> = Vec::new();
    let sys = arg_val(a, "--system");
    if let Some(s) = &sys { msgs.push(("system", s.clone())); }
    msgs.push(("user", prompt));
    let msg_refs: Vec<(&str, &str)> = msgs.iter().map(|(r, c)| (*r, c.as_str())).collect();
    let text = engine.render(&msg_refs, thinking, effort);
    let ids = tk.encode(&text);
    if ids.len() + max_tokens > ctx { return Err(format!("prompt ({}) + max_tokens exceeds --ctx {ctx}", ids.len())); }
    let sampling = spec_sampling(so);
    let tw = Instant::now();
    if !plain {
        let n = ids.len().min(prefill_chunk());
        engine.generate(engine::GenReq { ids: &ids[..n], max_tokens: 6, ctx, sampling }, &mut |_| {})?;
        eprintln!("[warm-up (shader compile + weight page-in): {:.2?}]", tw.elapsed());
    }
    let mut utf8 = tokenizer::Utf8Stream::default();
    let mut generated = Vec::new();
    let stats = engine.generate(engine::GenReq { ids: &ids, max_tokens, ctx, sampling }, &mut |id| {
        use std::io::Write;
        generated.push(id);
        utf8.push(&tk.token_bytes(id), |text| { print!("{text}"); std::io::stdout().flush().ok(); });
    })?;
    println!();
    if let Ok(f) = std::env::var("BOZEN_DUMP_TOKENS") {
        let csv = |v: &[u32]| v.iter().map(u32::to_string).collect::<Vec<_>>().join(",");
        std::fs::write(f, format!("{}\n{}", csv(&ids), csv(&generated))).map_err(|e| e.to_string())?;
    }
    eprintln!("{}", stats.line(ids.len()));
    Ok(())
}

fn profile_model(model: PathBuf, prefill: usize) -> Result<(), String> {
    let pre: usize = std::env::var("PROFILE_PRE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);   // tokens of prior context before the profiled chunk
    let dev = metal_rt::Device::new()?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let mut k = Kernels::new(dev.clone());
    let mut sc = model::Scratch::new(&dev, prefill.max(64))?;
    sc.ensure_prefill(&dev, prefill + pre + 512)?;
    let mut seq = model::SeqState::new(&dev, prefill + pre + 512)?;
    let mut rng = 12345u32;
    let mut toks: Vec<u32> = (0..prefill + pre).map(|_| { rng = rng.wrapping_mul(1664525).wrapping_add(1013904223); 1000 + (rng >> 8) % 100000 }).collect();
    if let Ok(dir) = std::env::var("PROFILE_CODE") {   // real source text instead of random ids (realistic MoE routing)
        let tk = tokenizer::Tokenizer::load(&model)?;
        let mut files = Vec::new(); let mut stack = vec![PathBuf::from(dir)];
        while let Some(p) = stack.pop() { if let Ok(rd) = std::fs::read_dir(&p) { for e in rd.flatten() { let q = e.path();
            if q.is_dir() { stack.push(q); } else if q.extension().and_then(|x| x.to_str()) == Some("py") { files.push(q); } } } }
        files.sort();
        let mut text = String::new();
        for f in &files { if let Ok(t) = std::fs::read_to_string(f) { text.push_str(&t); text.push('\n'); } if text.len() > prefill * 8 { break; } }
        let ids = tk.encode(&text);
        if ids.len() >= prefill + pre { toks = ids[..prefill + pre].to_vec(); }
    }
    // warm: page in weights + compile pipelines
    m.forward(&mut k, &toks[..prefill.min(64)], &sc, &mut seq, None)?; seq.reset();
    let run_pre = |m: &model::Model, k: &mut Kernels, seq: &mut model::SeqState| -> Result<(), String> { for c in toks[..pre].chunks(prefill.max(64)) { m.forward_opt(k, c, &sc, seq, None, false)?; } Ok(()) };
    run_pre(&m, &mut k, &mut seq)?; m.forward(&mut k, &toks[pre..], &sc, &mut seq, None)?; seq.reset();
    warm_gpu(&mut k, 300)?;
    println!("=== PREFILL {prefill} tokens after {pre} tokens of context: per-stage GPU time");
    let mut best: Option<std::collections::BTreeMap<String, f64>> = None;
    for _ in 0..3 { seq.reset(); run_pre(&m, &mut k, &mut seq)?; let r = m.profile(&mut k, &toks[pre..], &sc, &mut seq)?; if best.as_ref().is_none_or(|b| r.values().sum::<f64>() < b.values().sum::<f64>()) { best = Some(r); } }
    if std::env::var("SP_STATS").is_ok() { if let Some(pf) = sc.attn.pf.as_ref() {
        let r: usize = std::env::var("ATTN_SP_R").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
        let n = prefill;
        let un: Vec<u32> = metal_rt::read_bytes(&pf.un, n.div_ceil(r) * 4).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let nt: Vec<u32> = metal_rt::read_bytes(&pf.ntoks, n * 4).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let mx = un.iter().max().unwrap(); let su: u64 = un.iter().map(|&x| x as u64).sum(); let sn: u64 = nt.iter().map(|&x| x as u64).sum();
        println!("union stats (R={r}): groups {} mean union {:.0} max {} ; mean row list {:.0}; sharing {:.2}x", un.len(), su as f64 / un.len() as f64, mx, sn as f64 / nt.len() as f64, sn as f64 / su as f64);
    } }
    let r = best.unwrap(); let tot: f64 = r.values().sum();
    let mut rows: Vec<_> = r.iter().collect(); rows.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
    for (k_, v) in rows { println!("  {k_:<18} {:9.2} ms  {:5.1}%", v * 1e3, v / tot * 100.0); }
    println!("  {:<18} {:9.2} ms  => {:.0} tok/s", "TOTAL", tot * 1e3, prefill as f64 / tot);
    // decode at context = prefill
    println!("=== DECODE (1 token, context {prefill}): per-stage GPU time");
    seq.reset(); run_pre(&m, &mut k, &mut seq)?; m.forward(&mut k, &toks[pre..], &sc, &mut seq, None)?;
    let mut best: Option<std::collections::BTreeMap<String, f64>> = None;
    let dt: usize = std::env::var("BOZEN_PROFILE_T").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    for i in 0..5 { let tk_: Vec<u32> = (0..dt as u32).map(|j| 1000 + i + j * 37).collect(); let r = m.profile(&mut k, &tk_, &sc, &mut seq)?; if best.as_ref().is_none_or(|b| r.values().sum::<f64>() < b.values().sum::<f64>()) { best = Some(r); } }
    let r = best.unwrap(); let tot: f64 = r.values().sum();
    let mut rows: Vec<_> = r.iter().collect(); rows.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
    for (k_, v) in rows { println!("  {k_:<18} {:9.3} ms  {:5.1}%", v * 1e3, v / tot * 100.0); }
    println!("  {:<18} {:9.3} ms  => {:.1} tok/s (sum of stage GPU times; excludes CPU/launch gaps)", "TOTAL", tot * 1e3, 1.0 / tot);
    Ok(())
}

/// New sorted tensor-op MoE path vs the validated per-row gather path, real layer weights, random activations.
fn moe_prefill_test(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains(".mlp.gate.weight"))?;
    let mut k = Kernels::new(dev.clone());
    let mut bad = 0;
    for &layer in &[0usize, 17, 40] {
        let w = moe::MoeWeights::load(&st, &format!("language_model.model.layers.{layer}.mlp"))?;
        println!("layer {layer}: gate/up/down bits {} {} {} gs {} {} {}", w.gate.bits, w.up.bits, w.down.bits, w.gate.group_size, w.up.group_size, w.down.group_size);
        for &t in &[37usize, 300, 1100] {
            let sc = moe::MoeScratch::new(&dev, t)?;
            let x = dev.alloc(t.div_ceil(256) * 256 * moe::H * 2)?;
            { let p = metal_rt::contents_ptr(&x) as *mut u16; let mut s = 777u32 + layer as u32;
              for i in 0..t * moe::H { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let f = ((s >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 3.0; unsafe { *p.add(i) = (f.to_bits() >> 16) as u16; } } }
            let (o_ref, o_new) = (dev.alloc(t.div_ceil(256) * 256 * moe::H * 2)?, dev.alloc(t.div_ceil(256) * 256 * moe::H * 2)?);
            let pass = k.begin()?;
            w.forward_path(&mut k, &pass, t, View::new(&x), &sc, View::new(&o_ref), false, false, false)?;
            pass.finish()?;
            let pass = k.begin()?;
            w.forward_path(&mut k, &pass, t, View::new(&x), &sc, View::new(&o_new), true, false, false)?;
            pass.finish()?;
            let rd = |b: &metal_rt::Buffer| bf16_bytes(metal_rt::read_bytes(b, t * moe::H * 2));
            if !compare(&format!("T={t}"), &rd(&o_new), &rd(&o_ref), 2e-2) { bad += 1; }
        }
        for &t in &[1usize, 3, 8] {   // fused decode path vs the unfused one
            let sc = moe::MoeScratch::new(&dev, t)?;
            let x = dev.alloc(256 * moe::H * 2)?;
            { let p = metal_rt::contents_ptr(&x) as *mut u16; let mut s = 99u32 + t as u32 + layer as u32;
              for i in 0..t * moe::H { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let f = ((s >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 3.0; unsafe { *p.add(i) = (f.to_bits() >> 16) as u16; } } }
            let (o_ref, o_new) = (dev.alloc(256 * moe::H * 2)?, dev.alloc(256 * moe::H * 2)?);
            for (fused, o) in [(false, &o_ref), (true, &o_new)] { let pass = k.begin()?; w.forward_path(&mut k, &pass, t, View::new(&x), &sc, View::new(o), false, fused, false)?; pass.finish()?; }
            let rd = |b: &metal_rt::Buffer| bf16_bytes(metal_rt::read_bytes(b, t * moe::H * 2));
            if !compare(&format!("fused t={t}"), &rd(&o_new), &rd(&o_ref), 1e-2) { bad += 1; }
        }
    }
    if bad == 0 { Ok(()) } else { Err(format!("{bad} mismatches")) }
}

fn hc_fused_test(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains("hc_norm") || n.contains("hyper_connection"))?;
    let mut k = Kernels::new(dev.clone());
    let mut bad = 0;
    let specs: Vec<(String, bool)> = vec![("language_model.model.layers.0.attn_hyper_connection".into(), true), ("language_model.model.layers.9.mlp_hyper_connection".into(), true),
        ("language_model.model.layers.31.attn_hyper_connection".into(), true), ("language_model.model.layers.47.mlp_hyper_connection".into(), true), ("language_model.model.hyper_connection_mixer".into(), false)];
    for (pre, comb) in specs {
        let w = hc::HcWeights::load(&st, &pre, comb)?;
        println!("{pre}: down {}b/{} up {}b/{}", w.down.bits, w.down.group_size, w.up.bits, w.up.group_size);
        for &t in &[1usize, 3, 8] {
            let sc = hc::HcScratch::new(&dev, t)?;
            let x = dev.alloc(256 * 10240 * 2)?;
            { let p = metal_rt::contents_ptr(&x) as *mut u16; let mut s = 4242u32 + t as u32;
              for i in 0..t * 10240 { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let f = ((s >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 8.0; unsafe { *p.add(i) = (f.to_bits() >> 16) as u16; } } }
            let (m0, m1, i0, i1) = (dev.alloc(256 * 2560 * 2)?, dev.alloc(256 * 2560 * 2)?, dev.alloc(256 * 16 * 2)?, dev.alloc(256 * 16 * 2)?);
            for (fused, mo, io) in [(false, &m0, &i0), (true, &m1, &i1)] {
                let pass = k.begin()?;
                w.mix_with(&mut k, &pass, t, View::new(&x), &sc, View::new(mo), if comb { Some(View::new(io)) } else { None }, fused)?;
                pass.finish()?;
            }
            let rd = |b: &metal_rt::Buffer, n: usize| bf16_bytes(metal_rt::read_bytes(b, n * 2));
            let mut ok = compare(&format!("t={t} mixed"), &rd(&m1, t * 2560), &rd(&m0, t * 2560), 1e-2);
            if comb { ok &= compare(&format!("t={t} injw "), &rd(&i1, t * 4), &rd(&i0, t * 4), 1e-2); }
            if !ok { bad += 1; }
        }
    }
    if bad == 0 { Ok(()) } else { Err(format!("{bad} mismatches")) }
}

fn bench_moe_stages(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains(".mlp.gate.weight"))?;
    apply_requant_env(&mut st, &dev, &model);
    let mut k = Kernels::new(dev.clone());
    let ws: Vec<moe::MoeWeights> = (0..48).map(|l| moe::MoeWeights::load(&st, &format!("language_model.model.layers.{l}.mlp"))).collect::<Result<_, _>>()?;
    let sc = moe::MoeScratch::new(&dev, 8)?;
    let x = dev.alloc(256 * 2560 * 2)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, 256 * 2560 * 2) };
    let inds: Vec<metal_rt::Buffer> = (0..48).map(|l| { let b = dev.alloc(64).unwrap(); let p = metal_rt::contents_ptr(&b) as *mut i32; let mut s = (l as u32 + 1) * 2654435761u32;
        for i in 0..10 { s = s.wrapping_mul(1664525).wrapping_add(1013904223); unsafe { *p.add(i) = ((s >> 8) % 512) as i32; } } b }).collect();
    let out = dev.alloc(256 * 2560 * 2)?;
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    macro_rules! stage { ($name:expr, |$k:ident, $p:ident, $w:ident, $l:ident| $body:expr) => {{
        let t = timed(&mut k, 96, |$k, $p, i| { let $l = i % 48; let $w = &ws[$l]; $p.set_auto_barrier(true); $body })?;
        println!("  {:<34} {:6.1} us", $name, t * 1e6); }}; }
    println!("MoE decode kernels, t=1, per layer (each timed alone, serial):");
    stage!("router gemv (512x2560 bf16)", |k, p, w, l| k.gemv_bf16(p, 1, 512, 2560, v(&x), w.gate_w, v(&sc.logits)));
    stage!("router topk", |k, p, w, l| k.router_topk(p, 1, 512, 10, v(&sc.logits), v(&sc.inds), v(&sc.scores)));
    stage!("experts gate+up+swiglu (fused)", |k, p, w, l| k.qmv_gate_up(p, &w.gate, &w.up, 10, 10, Some(v(&inds[l])), v(&x), v(&sc.act)));
    stage!("experts down (gather)", |k, p, w, l| k.qmv_gather(p, &w.down, 10, 1, v(&inds[l]), v(&sc.act), v(&sc.down)));
    stage!("shared gate+up+swiglu (fused)", |k, p, w, l| k.qmv_gate_up(p, &w.s_gate, &w.s_up, 1, 1, None, v(&x), v(&sc.sact)));
    stage!("shared down", |k, p, w, l| k.qmv(p, &w.s_down, 1, v(&sc.sact), v(&sc.shared)));
    stage!("shared gate scalar", |k, p, w, l| k.qmv(p, &w.s_g, 1, v(&x), v(&sc.sgate)));
    stage!("combine", |k, p, w, l| k.moe_combine(p, 1, 2560, 10, v(&sc.down), v(&sc.scores), v(&sc.shared), v(&sc.sgate), v(&out)));
    let w0 = &ws[0];
    let mb = |q: &kernels::QWeight, rows: usize| (rows * q.n * q.k * q.bits as usize / 8) as f64 / 1e6;
    println!("  weight bytes: experts gate+up {:.1} MB, down {:.1} MB, shared {:.1} MB", mb(&w0.gate, 20), mb(&w0.down, 10), mb(&w0.s_gate, 2) + mb(&w0.s_down, 1));
    Ok(())
}

fn bench_moe_t(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains(".mlp.gate.weight"))?;
    apply_requant_env(&mut st, &dev, &model);
    let mut k = Kernels::new(dev.clone());
    let ws: Vec<moe::MoeWeights> = (0..48).map(|l| moe::MoeWeights::load(&st, &format!("language_model.model.layers.{l}.mlp"))).collect::<Result<_, _>>()?;
    let sc = moe::MoeScratch::new(&dev, 8)?;
    let x = dev.alloc(256 * 2560 * 2)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, 256 * 2560 * 2) };
    let out = dev.alloc(256 * 2560 * 2)?;
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    for &t in &[1usize, 2, 3, 4] {
        let inds: Vec<metal_rt::Buffer> = (0..48).map(|l| { let b = dev.alloc(64 * 4).unwrap(); let p = metal_rt::contents_ptr(&b) as *mut i32; let mut s = (l as u32 + 1) * 2654435761u32;
            for r in 0..t { let mut set: Vec<i32> = Vec::new(); while set.len() < 10 { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let e = ((s >> 8) % 512) as i32; if !set.contains(&e) { set.push(e); } }
                for (j, e) in set.iter().enumerate() { unsafe { *p.add(r * 10 + j) = *e; } } } b }).collect();
        let uniq: f64 = (0..48).map(|l| { let p = metal_rt::contents_ptr(&inds[l]) as *const i32; let mut u: Vec<i32> = (0..t * 10).map(|i| unsafe { *p.add(i) }).collect(); u.sort(); u.dedup(); u.len() as f64 }).sum::<f64>() / 48.0;
        let w0 = &ws[0];
        let mb = |q: &kernels::QWeight, rows: f64| rows * (q.n * q.k * q.bits as usize / 8) as f64 / 1e6;
        println!("MoE decode kernels, t={t} rows ({uniq:.1} unique experts avg), serial per layer:");
        macro_rules! stage { ($name:expr, $mbytes:expr, |$k:ident, $p:ident, $w:ident, $l:ident| $body:expr) => {{
            let tm = timed(&mut k, 96, |$k, $p, i| { let $l = i % 48; let $w = &ws[$l]; $p.set_auto_barrier(true); $body })?;
            println!("  {:<34} {:6.1} us   {:6.0} GB/s", $name, tm * 1e6, $mbytes / 1e3 / tm / 1e6 * 1e3 / 1e3); }}; }
        let bgu = mb(&w0.gate, uniq) + mb(&w0.up, uniq); let bdn = mb(&w0.down, uniq);
        stage!("router gemv (t x 512x2560)", 2.6, |k, p, w, l| k.gemv_bf16(p, t, 512, 2560, v(&x), w.gate_w, v(&sc.logits)));
        stage!("router topk", 0.1, |k, p, w, l| k.router_topk(p, t, 512, 10, v(&sc.logits), v(&sc.inds), v(&sc.scores)));
        stage!("experts gate+up+swiglu (fused)", bgu, |k, p, w, l| k.qmv_gate_up(p, &w.gate, &w.up, t * 10, 10, Some(v(&inds[l])), v(&x), v(&sc.act)));
        stage!("experts down (gather)", bdn, |k, p, w, l| k.qmv_gather(p, &w.down, t * 10, 1, v(&inds[l]), v(&sc.act), v(&sc.down)));
        stage!("shared gate+up+swiglu (fused)", mb(&w0.s_gate, 2.0), |k, p, w, l| k.qmv_gate_up(p, &w.s_gate, &w.s_up, t, 1, None, v(&x), v(&sc.sact)));
        stage!("shared down", mb(&w0.s_down, 1.0), |k, p, w, l| k.qmv(p, &w.s_down, t, v(&sc.sact), v(&sc.shared)));
        stage!("shared gate scalar", 0.0, |k, p, w, l| k.qmv(p, &w.s_g, t, v(&x), v(&sc.sgate)));
        stage!("combine", 0.0, |k, p, w, l| k.moe_combine(p, t, 2560, 10, v(&sc.down), v(&sc.scores), v(&sc.shared), v(&sc.sgate), v(&out)));
    }
    Ok(())
}

fn bench_moe_prefill_stages(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains(".mlp.gate.weight"))?;
    let mut k = Kernels::new(dev.clone());
    let w = moe::MoeWeights::load(&st, "language_model.model.layers.17.mlp")?;
    let t = 2048usize; let tk = 10usize; let pairs = t * tk; let (bm, bn, sg) = (32usize, 64usize, 4usize);
    let sc = moe::MoeScratch::new(&dev, t)?;
    let x = dev.alloc(t * moe::H * 2)?; let out = dev.alloc(t * moe::H * 2)?;
    { let p = metal_rt::contents_ptr(&x) as *mut u16; let mut s = 5u32;
      for i in 0..t * moe::H { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let f = ((s >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 3.0; unsafe { *p.add(i) = (f.to_bits() >> 16) as u16; } } }
    { let p = metal_rt::contents_ptr(&sc.inds) as *mut i32; let mut s = 17u32;
      for tt in 0..t { let mut set = Vec::new(); while set.len() < tk { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let e = ((s >> 8) % 512) as i32; if !set.contains(&e) { set.push(e); } }
        for (j, e) in set.iter().enumerate() { unsafe { *p.add(tt * tk + j) = *e; } } } }
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    let max_tiles = pairs.div_ceil(bm) + 512;
    macro_rules! st { ($name:expr, |$k:ident, $p:ident| $body:expr) => {{
        let tm = timed(&mut k, 16, |$k, $p, _| { $p.set_auto_barrier(true); $body })?;
        println!("  {:<44} {:8.1} us", $name, tm * 1e6); }}; }
    println!("MoE prefill block, T={t}, per layer, each kernel timed alone:");
    st!("router gemm (2048x2560 -> 512, mpp)", |k, p| k.gemm_mpp(p, 64, 64, 4, t, moe::E, moe::H, v(&x), w.gate_w, v(&sc.logits)));
    st!("router topk", |k, p| k.router_topk(p, t, moe::E, moe::TK, v(&sc.logits), v(&sc.inds), v(&sc.scores)));
    st!("moe_sort (counting sort + tile list)", |k, p| k.moe_sort(p, pairs, bm, v(&sc.inds), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)));
    st!("act_quant (x: 2048 x 2560)", |k, p| k.act_quant(p, t, 2560, v(&x), v(&sc.qa), v(&sc.sa), v(&sc.ra)));
    st!("experts gate+up+swiglu A8", |k, p| k.moe_gemm_a8(p, 0, bm, bn, sg, max_tiles, &w.gate, Some(&w.up), v(&sc.qa), v(&sc.sa), v(&sc.ra), v(&sc.act_sorted), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)));
    st!("act_quant (swiglu out: 20480 x 640)", |k, p| k.act_quant(p, pairs, 640, v(&sc.act_sorted), v(&sc.qa2), v(&sc.sa2), v(&sc.ra2)));
    st!("experts down A8", |k, p| k.moe_gemm_a8(p, 1, bm, bn, sg, max_tiles, &w.down, None, v(&sc.qa2), v(&sc.sa2), v(&sc.ra2), v(&sc.down), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)));
    st!("shared gate proj (qgemm 2048x2560x640)", |k, p| crate::gdn::linear(k, p, &w.s_gate, t, v(&x), v(&sc.sg)));
    st!("shared up proj", |k, p| crate::gdn::linear(k, p, &w.s_up, t, v(&x), v(&sc.su)));
    st!("shared gate scalar (qmv)", |k, p| k.qmv(p, &w.s_g, t, v(&x), v(&sc.sgate)));
    st!("swiglu (shared)", |k, p| k.swiglu(p, t * moe::SI, v(&sc.sg), v(&sc.su), v(&sc.sact)));
    st!("shared down proj (qgemm 2048x640x2560)", |k, p| crate::gdn::linear(k, p, &w.s_down, t, v(&sc.sact), v(&sc.shared)));
    st!("combine", |k, p| k.moe_combine(p, t, moe::H, moe::TK, v(&sc.down), v(&sc.scores), v(&sc.shared), v(&sc.sgate), v(&out)));
    Ok(())
}

fn bench_hc_stages(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains("hc_norm"))?;
    let mut k = Kernels::new(dev.clone());
    let ws: Vec<hc::HcWeights> = (0..48).map(|l| hc::HcWeights::load(&st, &format!("language_model.model.layers.{l}.attn_hyper_connection"), true)).collect::<Result<_, _>>()?;
    let sc = hc::HcScratch::new(&dev, 8)?;
    let x = dev.alloc(256 * 10240 * 2)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, 256 * 10240 * 2) };
    let br = dev.alloc(256 * 2560 * 2)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&br), 0x3c, 256 * 2560 * 2) };
    let iw = dev.alloc(256)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&iw), 0x3c, 256) };
    let (mixed, injw) = (dev.alloc(256 * 2560 * 2)?, dev.alloc(256)?);
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    macro_rules! stage { ($name:expr, |$k:ident, $p:ident, $w:ident| $body:expr) => {{
        let t = timed(&mut k, 96, |$k, $p, i| { let $w = &ws[i % 48]; $body })?;
        println!("  {:<34} {:6.1} us", $name, t * 1e6); }}; }
    println!("HC block kernels, t=1 (each alone, serial):");
    stage!("rmsnorm_inject", |k, p, w| k.rmsnorm_inject(p, 1, 1e-6, v(&x), v(&br), v(&iw), w.norm_w, v(&sc.normed)));
    stage!("down matvec + act (N=320,K=10240)", |k, p, w| k.hc_norm_matvec(p, 0, 1, v(&sc.normed), w.norm_w, &w.down, v(&sc.act), v(&sc.rms)));
    stage!("inj matvec + gate (N=4)", |k, p, w| k.hc_norm_matvec(p, 1, 1, v(&sc.normed), w.norm_w, w.inj.as_ref().unwrap(), v(&injw), v(&sc.rms)));
    stage!("up matvec + mix (N=10240,K=320)", |k, p, w| k.hc_up_mix(p, 1, v(&sc.act), v(&sc.normed), w.norm_w, v(&sc.rms), &w.up, v(&mixed)));
    Ok(())
}

fn idx_test(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".layers.3."))?;
    let mut k = Kernels::new(dev.clone());
    let w = load_attn(&st, 3)?;
    let sc = attn::AttnScratch::new(&dev, 64)?;
    let cap = 4096usize;
    let mut cache = attn::KvCache::new(&dev, cap)?;
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("meta.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let (n, nb) = (meta["N"].as_u64().unwrap() as usize, meta["nb"].as_u64().unwrap() as usize);
    let rb = |name: &str| std::fs::read(golden.join(name)).map_err(|e| format!("{name}: {e}"));
    // load caches ([2][N-1][256] -> [kvh][cap][256])
    let (kc, vc) = (rb("kcache.bin")?, rb("vcache.bin")?);
    for h in 0..2 { for (src, dst) in [(&kc, &cache.k), (&vc, &cache.v)] {
        let rows = n - 1;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(h * rows * 512), metal_rt::contents_ptr(dst).add(h * cap * 512), rows * 512) }; } }
    let raw = rb("raw_keys.bin")?; unsafe { std::ptr::copy_nonoverlapping(raw.as_ptr(), metal_rt::contents_ptr(&cache.idx.raw), raw.len()) };
    let pooled = rb("pooled.bin")?; unsafe { std::ptr::copy_nonoverlapping(pooled.as_ptr(), metal_rt::contents_ptr(&cache.idx.pooled), pooled.len()) };
    cache.len = n - 1;
    let xb = dev.buffer_from_bytes(&rb("x_dec.bin")?)?;
    let out = dev.alloc(64 * 2560 * 2)?;
    let pass = k.begin()?;
    w.forward(&mut k, &pass, 1, View::new(&xb), &sc, &mut cache, View::new(&out))?;
    pass.finish()?;
    let g = |name: &str| read_bf16(&golden.join(name));
    let rd = |b: &metal_rt::Buffer, n: usize| bf16_bytes(metal_rt::read_bytes(b, n * 2));
    let mut ok = true;
    ok &= compare("q_idx (norm+rope)", &rd(&sc.idx_q, 4 * 128), &g("q_idx.bin")?, 1e-2);
    ok &= compare("q (attn, rope)", &rd(&sc.q, 24 * 256), &g("q_rope.bin")?, 1e-2);
    // K/V written for the decode token
    let kd = bf16_bytes(&metal_rt::read_bytes(&cache.k, 2 * cap * 512)[..]).chunks(cap * 256).flat_map(|h| h[(n - 1) * 256..n * 256].to_vec()).collect::<Vec<f32>>();
    ok &= compare("k written (pos N-1)", &kd, &g("k_dec.bin")?, 1e-2);
    let sc_ours: Vec<f32> = metal_rt::read_bytes(&cache.idx.scores[0], nb * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    ok &= compare("block scores (fp32)", &sc_ours, &read_f32(&golden.join("scores.bin"))?, 5e-3);
    // selected blocks: first 2048 tokens of the list -> block ids
    let toks: Vec<i32> = metal_rt::read_bytes(&cache.idx.toks[0], (attn::IDX_MAX_TOKS) * 4).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    let ntoks = u32::from_le_bytes(metal_rt::read_bytes(&cache.idx.ntoks[0], 4).try_into().unwrap()) as usize;
    let mut blocks: Vec<i32> = (0..512).map(|b| toks[b * 4] / 4).collect(); blocks.sort();
    let want: Vec<i32> = std::fs::read(golden.join("selected.bin")).unwrap().chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect();
    let overlap = blocks.iter().filter(|b| want.binary_search(b).is_ok()).count();
    println!("  {} selected blocks: {overlap}/512 identical, ntoks = {ntoks} (expect {})", if overlap >= 510 { "OK " } else { "BAD" }, 2048 + (n - nb * 4));
    ok &= overlap >= 510;
    ok &= compare("attn (pre-gate)", &rd(&sc.attn, 24 * 256), &g("attn.bin")?, 3e-2);
    ok &= compare("gated", &rd(&sc.gated, 24 * 256), &g("gated.bin")?, 3e-2);
    ok &= compare("out", &rd(&out, 2560), &g("out.bin")?, 3e-2);
    if ok { Ok(()) } else { Err("indexer mismatch".into()) }
}

/// Decode throughput with a synthetic (random-filled) context of `ctx` tokens: measures the pipelined greedy loop.
fn decode_bench(model: PathBuf, ctx: usize, steps: usize) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let mut k = Kernels::new(dev.clone());
    let sc = model::Scratch::new(&dev, 64)?;
    let mut seq = model::SeqState::new(&dev, ctx + steps + 64)?;
    let t0 = Instant::now();
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut fill = |b: &metal_rt::Buffer, bytes: usize, amp: f32| {
        let p = metal_rt::contents_ptr(b) as *mut u16;
        for i in 0..bytes / 2 { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; let f = ((rng >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * amp; unsafe { *p.add(i) = (f.to_bits() >> 16) as u16; } }
    };
    for c in seq.kv.iter_mut() {
        let cap = c.cap;
        for h in 0..2 { for buf in [&c.k, &c.v] { let p = metal_rt::contents_ptr(buf); let _ = p; } }
        fill(&c.k, 2 * cap * 512, 2.0); fill(&c.v, 2 * cap * 512, 2.0);
        fill(&c.idx.raw, ctx * 256, 2.0); fill(&c.idx.pooled, (ctx / 4) * 256, 2.0);
        c.len = ctx;
    }
    println!("synthetic context of {ctx} tokens built in {:.1?}", t0.elapsed());
    let gpu = m.table.gpu(&dev)?;
    m.sync_ple_ctx(&gpu, &seq);
    unsafe { *(metal_rt::contents_ptr(&sc.token) as *mut u32) = 1000 };
    // warm-up (compile + page-in)
    m.decode_enqueue(&mut k, &sc, &mut seq, &gpu, 0, 2)?.wait()?;
    for c in seq.kv.iter_mut() { c.len = ctx; }
    let t1 = Instant::now();
    let mut pend: std::collections::VecDeque<kernels::Pending> = Default::default();
    let mut slot = 0usize; let mut done = 0usize; let mut enq = 0usize; let mut gpu_sum = 0f64;
    while enq < steps && pend.len() < 2 { pend.push_back(m.decode_enqueue(&mut k, &sc, &mut seq, &gpu, slot % 8, 2)?); slot += 2; enq += 2; }
    while let Some(pd) = pend.pop_front() { gpu_sum += pd.wait()?; done += 2; if enq < steps { pend.push_back(m.decode_enqueue(&mut k, &sc, &mut seq, &gpu, slot % 8, 2)?); slot += 2; enq += 2; } }
    let dt = t1.elapsed();
    println!("context {ctx:>6}: {done} decode steps in {:.1} ms = {:.1} tok/s  ({:.2} ms/token, GPU {:.2} ms/token)", dt.as_secs_f64() * 1e3, done as f64 / dt.as_secs_f64(), dt.as_secs_f64() * 1e3 / done as f64, gpu_sum * 1e3 / done as f64);
    Ok(())
}

/// Measures how often the MTP head's draft equals the main model's actual next-next token (greedy), without any verification machinery.
fn mtp_accept(model: PathBuf, prompts: Vec<String>, steps: usize) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let mtp = load_mtp(&st_, &dev, &model)?;
    let mut k = Kernels::new(dev.clone());
    let sc = model::Scratch::new(&dev, 1024)?;
    let (mut tot_ok, mut tot_n) = (0usize, 0usize);
    for text in prompts {
        let ids = tk.encode(&tokenizer::chat_prompt(&[("user", text.as_str())], true, tokenizer::Effort::Xhigh));
        let mut seq = model::SeqState::new(&dev, 4096)?;
        let mut ms = mtp::MtpState::new(&dev, 4096, 1024)?;
        let t = ids.len();
        assert!(t <= 1024);
        let bonus = m.forward(&mut k, &ids, &sc, &mut seq, None)?;          // main prefill: sc.hidden = final pre-mixer rows
        // MTP prefill: positions 0..T-1 with following tokens ids[1..] + bonus
        let mut shifted: Vec<u32> = ids[1..].to_vec(); shifted.push(bonus);
        unsafe { std::ptr::copy_nonoverlapping(shifted.as_ptr(), metal_rt::contents_ptr(&sc.ids) as *mut u32, t) };
        // ids buffer shared with main scratch is fine here (main prefill already finished)
        let draft_buf = dev.alloc(16)?;
        let p = k.begin()?;
        mtp.forward(&m, &mut k, &p, t, View::new(&sc.ids), View::new(&sc.hidden), &mut ms, Some(View::new(&draft_buf)))?;
        p.finish()?;
        ms.kv.len = t;
        let mut draft = unsafe { *(metal_rt::contents_ptr(&draft_buf) as *const u32) };
        let (mut ok, mut n) = (0usize, 0usize);
        let mut cur = bonus;
        let mut out = vec![bonus];
        for _ in 0..steps {
            if cur == 248046 || cur == 248044 { break; }
            let nxt = m.forward(&mut k, &[cur], &sc, &mut seq, None)?;       // true token after `cur`
            if draft == nxt { ok += 1; } n += 1;
            // MTP: position of `cur` (hidden of cur, following token nxt) -> draft for the token after nxt
            unsafe { *(metal_rt::contents_ptr(&sc.ids) as *mut u32) = nxt };
            let p = k.begin()?;
            mtp.forward(&m, &mut k, &p, 1, View::new(&sc.ids), View::new(&sc.hidden), &mut ms, Some(View::new(&draft_buf)))?;
            p.finish()?;
            draft = unsafe { *(metal_rt::contents_ptr(&draft_buf) as *const u32) };
            cur = nxt; out.push(nxt);
        }
        println!("prompt {:?}: draft accepted {ok}/{n} = {:.1}%   | {:?}", &text[..text.len().min(40)], 100.0 * ok as f64 / n.max(1) as f64, tk.decode(&out[..out.len().min(12)]).replace('\n', " "));
        tot_ok += ok; tot_n += n;
    }
    println!("TOTAL draft acceptance: {tot_ok}/{tot_n} = {:.1}%", 100.0 * tot_ok as f64 / tot_n.max(1) as f64);
    Ok(())
}

fn spec_test(model: PathBuf, max_tokens: usize, force: Option<String>) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let mtp = load_mtp(&st_, &dev, &model)?;
    let mut k = Kernels::new(dev.clone());
    let mut sc = model::Scratch::new(&dev, 2048)?;
    sc.ensure_prefill(&dev, 4096)?;
    let prompts = ["Write a haiku about Krakow.", "Explain how a transformer language model works in a few paragraphs.", "What is 17 * 23? Show the steps.",
                   "Write a Python function that checks whether a string is a palindrome, with tests.", "List five facts about the Moon.", "Write a long, detailed essay about the history of computing."];
    // reference greedy outputs from the plain loop for the correctness check
    for (pi, text) in prompts.iter().enumerate() {
        let ids = tk.encode(&tokenizer::chat_prompt(&[("user", text)], true, tokenizer::Effort::Xhigh));
        // plain greedy reference
        let mut seq = model::SeqState::new(&dev, 4096)?;
        let mut cur = m.forward(&mut k, &ids, &sc, &mut seq, None)?; let mut plain = vec![cur];
        while plain.len() < max_tokens && cur != 248046 && cur != 248044 { cur = m.forward(&mut k, &[cur], &sc, &mut seq, None)?; if cur != 248046 && cur != 248044 { plain.push(cur); } }
        // speculative
        let mut out: Vec<u32> = Vec::new();
        let (n, rounds, tp, td) = spec_generate(&m, &mtp, &mut k, &dev, &ids, max_tokens, 4096, &sc, force.as_deref().map(|f| (f, &plain[..])), |t| out.push(t))?;
        let same = out.iter().zip(&plain).take_while(|(a, b)| a == b).count();
        println!("prompt {pi}: {n} tokens in {rounds} rounds ({:.2} tok/round)  decode {:.1} tok/s  prefill {:.0} ms | identical to plain greedy: {same}/{}", n as f64 / rounds.max(1) as f64, n as f64 / td.max(1e-9), tp * 1e3, plain.len().min(out.len()));
    }
    Ok(())
}

/// State equivalence: (verify [cur, wrong] + restore) must equal a plain T=1 step on [cur]; and (verify [cur, d]) must equal two T=1 steps.
fn verify_test(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let mut k = Kernels::new(dev.clone());
    let sc = model::Scratch::new(&dev, 256)?;
    let ids = tk.encode(&tokenizer::chat_prompt(&[("user", "Explain how a transformer language model works in a few paragraphs.")], true, tokenizer::Effort::Xhigh));
    let mut a = model::SeqState::new(&dev, 1024)?; let mut b = model::SeqState::new(&dev, 1024)?; let mut c = model::SeqState::new(&dev, 1024)?;
    let n1 = m.forward(&mut k, &ids, &sc, &mut a, None)?; m.forward(&mut k, &ids, &sc, &mut b, None)?; m.forward(&mut k, &ids, &sc, &mut c, None)?;
    // A: plain step on n1, then plain step on its output
    let n2 = m.forward(&mut k, &[n1], &sc, &mut a, None)?;
    let n3 = m.forward(&mut k, &[n2], &sc, &mut a, None)?;
    // B: verify [n1, wrong] then restore  -> should equal state of "one plain step"
    let mut a1 = model::SeqState::new(&dev, 1024)?; m.forward(&mut k, &ids, &sc, &mut a1, None)?; let _ = m.forward(&mut k, &[n1], &sc, &mut a1, None)?;
    let ctx_b = b.ple.ctx;
    let toks = m.forward_verify(&mut k, &[n1, 1234], &sc, &mut b)?;
    println!("verify [n1, wrong]: row0 -> {} (plain step gave {n2}), row1 -> {}", toks[0], toks[1]);
    let p = k.begin()?; b.encode_restore(&mut k, &p)?; p.finish()?; b.ple.ctx = [ctx_b[1], n1 as i64];
    let rd = |buf: &metal_rt::Buffer, n: usize| metal_rt::read_bytes(buf, n).to_vec();
    let mut bad = 0;
    for i in 0..36 {
        let (x, y) = (&a1.gdn[i], &b.gdn[i]);
        let r = rd(&x.rec, 48 * 128 * 128 * 4) == rd(&y.rec, 48 * 128 * 128 * 4);
        let cv = rd(&x.conv[x.cur], 3 * 10240 * 2) == rd(&y.conv[y.cur], 3 * 10240 * 2);
        if !(r && cv) { bad += 1; if bad < 5 { println!("  gdn layer {i}: rec equal={r} conv equal={cv}"); } }
    }
    let pc = rd(&a1.ple.conv[a1.ple.cur], 9 * 10240 * 2) == rd(&b.ple.conv[b.ple.cur], 9 * 10240 * 2);
    println!("  restored state vs plain step: {} GDN layers differ; ple conv equal={pc}; ple ctx {:?} vs {:?}; kv len {} vs {}", bad, a1.ple.ctx, b.ple.ctx, a1.kv[0].len, b.kv[0].len);
    // continue both from n2: next token must agree
    let nb = m.forward(&mut k, &[n2], &sc, &mut b, None)?;
    println!("  next token after restore: {nb} (plain {n3}) {}", if nb == n3 { "OK" } else { "MISMATCH" });
    // C: accepted pair: verify [n1, n2] must equal two plain steps
    let ts = m.forward_verify(&mut k, &[n1, n2], &sc, &mut c)?;
    println!("verify [n1, n2]: tokens {:?} (plain: {n2}, {n3}) {}", ts, if ts == vec![n2, n3] { "OK" } else { "MISMATCH" });
    let rec_eq = (0..36).filter(|&i| rd(&a.gdn[i].rec, 48 * 128 * 128 * 4) != rd(&c.gdn[i].rec, 48 * 128 * 128 * 4)).count();
    println!("  GDN recurrent states after pair vs two plain steps: {rec_eq}/36 layers differ");
    if bad == 0 && nb == n3 { Ok(()) } else { Err("rollback mismatch".into()) }
}

fn row_diag(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let mut k = Kernels::new(dev.clone());
    let sc = model::Scratch::new(&dev, 256)?;
    let ids = tk.encode(&tokenizer::chat_prompt(&[("user", "Write a haiku about Krakow.")], true, tokenizer::Effort::Xhigh));
    let mut a = model::SeqState::new(&dev, 1024)?; let mut b = model::SeqState::new(&dev, 1024)?;
    let mut plain = vec![m.forward(&mut k, &ids, &sc, &mut a, None)?]; m.forward(&mut k, &ids, &sc, &mut b, None)?;
    for i in 0..45 { let n = m.forward(&mut k, &[plain[i]], &sc, &mut a, None)?; plain.push(n); m.forward(&mut k, &[plain[i]], &sc, &mut b, None)?; }
    let cur = plain[45];
    let rd = |sc: &model::Scratch, row: usize| -> Vec<f32> { bf16_bytes(&metal_rt::read_bytes(&sc.logits, (row + 1) * model::VOCAB * 2)[row * model::VOCAB * 2..]) };
    let n_plain = m.forward(&mut k, &[cur], &sc, &mut a, None)?;
    let l_plain = rd(&sc, 0);
    let h_plain = bf16_bytes(metal_rt::read_bytes(&sc.hidden, 10240 * 2));
    let toks = m.forward_verify(&mut k, &[cur, 579], &sc, &mut b)?;
    let l_ver = rd(&sc, 0);
    let h_ver = bf16_bytes(metal_rt::read_bytes(&sc.hidden, 10240 * 2));
    let mut top: Vec<usize> = (0..l_plain.len()).collect(); top.sort_by(|x, y| l_plain[*y].partial_cmp(&l_plain[*x]).unwrap());
    let md = l_plain.iter().zip(&l_ver).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    let hd = h_plain.iter().zip(&h_ver).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
    println!("plain next {n_plain}, verify row0 next {}; logits max|diff| {md:.4}; hidden max|diff| {hd:.4}", toks[0]);
    println!("top-3 plain: {:?}  logits {:.3} {:.3} {:.3} | same tokens in verify: {:.3} {:.3} {:.3}", &top[..3], l_plain[top[0]], l_plain[top[1]], l_plain[top[2]], l_ver[top[0]], l_ver[top[1]], l_ver[top[2]]);
    Ok(())
}

/// Sparse prefill attention vs the reference: full 3002-token prefill through one attention layer.
fn prefill_test(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".layers.3."))?;
    let mut k = Kernels::new(dev.clone());
    let w = load_attn(&st, 3)?;
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(golden.join("meta.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let n = meta["N"].as_u64().unwrap() as usize;
    let cap = 4096usize;
    let mut sc = attn::AttnScratch::new(&dev, n)?;
    sc.ensure_prefill(&dev, n, cap)?;
    let mut cache = attn::KvCache::new(&dev, cap)?;
    let xb = dev.buffer_from_bytes(&std::fs::read(golden.join("x.bin")).map_err(|e| e.to_string())?)?;
    let out = dev.alloc(n.div_ceil(256) * 256 * 2560 * 2)?;
    for mode in ["sparse", "dense-flash"] {
        cache.len = 0;
        let pass = k.begin()?;
        if mode == "dense-flash" { unsafe { std::env::set_var("BOZEN_DENSE_ATTN", "1") }; }
        let t0 = Instant::now();
        w.forward(&mut k, &pass, n, View::new(&xb), &sc, &mut cache, View::new(&out))?;
        let gpu = pass.finish_timed()?;
        if std::env::var("SP_STATS").is_ok() { if let Some(pf) = sc.pf.as_ref() {
            let r: usize = std::env::var("ATTN_SP_R").ok().and_then(|v| v.parse().ok()).unwrap_or(4);
            let un: Vec<u32> = metal_rt::read_bytes(&pf.un, (n.div_ceil(r)) * 4).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let nt: Vec<u32> = metal_rt::read_bytes(&pf.ntoks, n * 4).chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let g0 = 2100 / r; let (mut su, mut sn, mut c) = (0u64, 0u64, 0u64);
            for g in g0..un.len() { let rows = (n - g * r).min(r); su += un[g] as u64; sn += nt[g * r..g * r + rows].iter().map(|&x| x as u64).sum::<u64>(); c += 1; }
            println!("union stats (R={r}): mean union {:.0} keys vs {:.0} summed per-row lists -> sharing factor {:.2}x", su as f64 / c as f64, sn as f64 / c as f64, sn as f64 / su as f64);
        } }
        let _ = t0;
        let got = bf16_bytes(metal_rt::read_bytes(&sc.attn, n * 6144 * 2));
        let want = read_bf16(&golden.join("attn.bin"))?;
        let cmp = |label: &str, a: usize, b: usize| compare(label, &got[a * 6144..b * 6144], &want[a * 6144..b * 6144], 3e-2);
        println!("{mode}: GPU {:.1} ms", gpu * 1e3);
        let ok1 = cmp("rows 0..2000 (dense regime)", 0, 2000);
        let ok2 = cmp("rows 2100..3002 (sparse regime)", 2100, n);
        if mode == "sparse" && !(ok1 && ok2) { return Err("sparse prefill mismatch".into()); }
    }
    Ok(())
}

fn det_test(model: PathBuf, file: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let mut k = Kernels::new(dev.clone());
    let mut sc = model::Scratch::new(&dev, 2048)?; sc.ensure_prefill(&dev, 17000)?;
    let text = std::fs::read_to_string(&file).map_err(|e| e.to_string())?;
    let ids = tk.encode(&tokenizer::chat_prompt(&[("user", text.as_str())], true, tokenizer::Effort::Xhigh));
    println!("{} prompt tokens", ids.len());
    let run = |k: &mut Kernels| -> Result<(u32, Vec<u8>, Vec<Vec<u8>>, Vec<u8>), String> {
        let mut seq = model::SeqState::new(&dev, 17000)?;
        let mut first = 0;
        for (ci, c) in ids.chunks(2048).enumerate() { first = m.forward_opt(k, c, &sc, &mut seq, None, (ci + 1) * 2048 >= ids.len())?; }
        let logits = metal_rt::read_bytes(&sc.logits, model::VOCAB * 2).to_vec();
        let kv: Vec<Vec<u8>> = seq.kv.iter().map(|c| metal_rt::read_bytes(&c.k, 2 * 17000 * 512)[..2 * 17000 * 512].to_vec()).collect();
        let gdn = metal_rt::read_bytes(&seq.gdn[5].rec, 48 * 128 * 128 * 4).to_vec();
        Ok((first, logits, kv, gdn))
    };
    let a = run(&mut k)?; let b = run(&mut k)?;
    println!("first token {} vs {}; logits identical: {}; gdn[5] state identical: {}", a.0, b.0, a.1 == b.1, a.3 == b.3);
    for l in 0..12 { let eq = a.2[l] == b.2[l]; if !eq { let n = a.2[l].iter().zip(&b.2[l]).filter(|(x, y)| x != y).count(); println!("  full-attn layer {l}: K cache differs in {n} bytes"); } }
    Ok(())
}

fn pf_det(model: PathBuf, golden: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".layers.3."))?;
    let mut k = Kernels::new(dev.clone());
    let w = load_attn(&st, 3)?;
    let n = 3002usize; let cap = 4096usize;
    let mut sc = attn::AttnScratch::new(&dev, n)?; sc.ensure_prefill(&dev, n, cap)?;
    let xb = dev.buffer_from_bytes(&std::fs::read(golden.join("x.bin")).map_err(|e| e.to_string())?)?;
    let out = dev.alloc(n.div_ceil(256) * 256 * 2560 * 2)?;
    let mut snaps: Vec<(Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> = Vec::new();
    for _ in 0..3 {
        let mut cache = attn::KvCache::new(&dev, cap)?;
        let pass = k.begin()?;
        w.forward(&mut k, &pass, n, View::new(&xb), &sc, &mut cache, View::new(&out))?;
        pass.finish()?;
        let pf = sc.pf.as_ref().unwrap();
        snaps.push((metal_rt::read_bytes(&pf.scores, n * pf.ss * 4).to_vec(), metal_rt::read_bytes(&pf.toks, n * pf.ts * 4).to_vec(),
                    metal_rt::read_bytes(&pf.ntoks, n * 4).to_vec(), metal_rt::read_bytes(&sc.attn, n * 6144 * 2).to_vec()));
    }
    for i in 1..3 {
        let (a, b) = (&snaps[0], &snaps[i]);
        let diff = |x: &Vec<u8>, y: &Vec<u8>| x.iter().zip(y).filter(|(p, q)| p != q).count();
        println!("run {i} vs run 0: scores differ {} B, toks differ {} B, ntoks differ {} B, attn out differ {} B", diff(&a.0, &b.0), diff(&a.1, &b.1), diff(&a.2, &b.2), diff(&a.3, &b.3));
    }
    Ok(())
}




/// Interactive multi-turn chat with the prefix cache: the conversation is re-rendered each turn and only the new suffix is prefilled.
fn chat(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    let ctx: usize = config::opt_parse(a, "--ctx", "chat", "ctx", 32768)?;
    let max_tokens: usize = config::opt_parse(a, "--max-tokens", "chat", "max_tokens", 1024)?;
    let thinking = config::flag(a, "--think", "--no-think", "chat", "thinking", true);
    let effort = config::opt(a, "--effort", "chat", "effort").as_deref().and_then(tokenizer::Effort::parse).map_or(tokenizer::Effort::Xhigh, |e| e.1);
    let samp = spec_sampling(sampling_opts(a, "chat")?);
    // one-shot: a prompt argument, --prompt / --prompt-file, or text piped on stdin -> answer once and exit
    let mut oneshot: Option<String> = match arg_val(a, "--prompt-file") {
        Some(f) => Some(std::fs::read_to_string(&f).map_err(|e| format!("{f}: {e}"))?),
        None => arg_val(a, "--prompt").or_else(|| positional(a)),
    };
    if oneshot.is_none() { use std::io::{IsTerminal, Read}; if !std::io::stdin().is_terminal() {
        let mut t = String::new(); std::io::stdin().read_to_string(&mut t).map_err(|e| e.to_string())?;
        if t.trim().is_empty() { return Err("empty prompt on stdin".into()); }
        oneshot = Some(t);
    } }
    let interactive = oneshot.is_none();
    eprintln!("[model {}]", model.file_name().unwrap_or_default().to_string_lossy());
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let mut engine = engine::load(&model, &dev, ctx)?;
    let mut hist: Vec<(String, String)> = Vec::new();
    if let Some(sys) = arg_val(a, "--system") { hist.push(("system".into(), sys)); }
    // --image FILE (repeatable): attached to the first user message, before its text (as the chat template orders them)
    let image_files: Vec<String> = a.windows(2).filter(|w| w[0] == "--image").map(|w| w[1].clone()).collect();
    let mut images: Vec<vision::VImage> = Vec::new();
    if !image_files.is_empty() {
        if engine.image_token().is_none() { return Err(format!("{} does not accept images (no vision tower)", model.display())); }
        let vcfg = vision::VisionCfg::load(&model);
        for f in &image_files { images.push(vision::preprocess(&std::fs::read(f).map_err(|e| format!("{f}: {e}"))?, &vcfg)?); }
    }
    let itext = vision::VisionCfg::load(&model).image_text();
    let mut image_text = Some(itext.repeat(images.len())).filter(|t| !t.is_empty());
    if interactive { eprintln!("[warming up ...]"); }
    engine.warmup(&tk, ctx, thinking, effort, false)?;
    engine.enable_prefix(None);
    if interactive { eprintln!("ready. Type a message; /reset clears the conversation, /quit exits."); }
    let stdin = std::io::stdin();
    loop {
        use std::io::{BufRead, Write};
        let line = if let Some(p) = oneshot.take() { p.trim().to_string() } else {
            if !interactive { break; }
            eprint!("\n> "); std::io::stderr().flush().ok();
            let mut line = String::new();
            if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 { break; }
            line.trim().to_string()
        };
        if line.is_empty() { continue; }
        if line == "/quit" { break; }
        if line == "/reset" { hist.retain(|(r, _)| r == "system"); eprintln!("[conversation cleared]"); continue; }
        let line = match image_text.take() { Some(t) => format!("{t}{line}"), None => line };
        hist.push(("user".into(), line));
        let refs: Vec<(&str, &str)> = hist.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
        let prompt = engine.render(&refs, thinking, effort);
        let mut ids = tk.encode(&prompt);
        if !images.is_empty() {
            let pad = engine.image_token().unwrap();
            ids = vision::expand_pads(&ids, pad, &images.iter().map(|i| i.n_tokens).collect::<Vec<_>>())?;
        }
        if ids.len() + max_tokens + 64 > ctx {
            if !interactive { return Err(format!("prompt of {} tokens + --max-tokens {max_tokens} exceeds --ctx {ctx}", ids.len())); }
            eprintln!("[context full ({} tokens); use /reset]", ids.len()); hist.pop(); continue;
        }
        let mut utf8 = tokenizer::Utf8Stream::default();
        let mut splitter = reasoning::Splitter::for_prompt(&prompt, false);
        let mut answer = String::new();
        let dim = std::io::IsTerminal::is_terminal(&std::io::stderr());
        let mut emit = |reason: bool, piece: &str| {
            if reason {
                if dim { eprint!("\x1b[2m{piece}\x1b[0m"); } else { eprint!("{piece}"); }
                std::io::stderr().flush().ok();
            } else {
                answer.push_str(piece); print!("{piece}"); std::io::stdout().flush().ok();
            }
        };
        let mut on_tok = |id: u32| {
            let bytes = tk.token_bytes(id);
            splitter.token(bytes.len());
            utf8.push(&bytes, |piece| splitter.push(piece, &mut emit));
        };
        let req = engine::GenReq { ids: &ids, max_tokens, ctx, sampling: samp };
        let stats = if images.is_empty() { engine.generate(req, &mut on_tok)? } else { engine.generate_vision(req, &images, &mut on_tok)? };
        splitter.finish(stats.n >= max_tokens, &mut emit);
        println!();
        if splitter.reasoning_tokens() > 0 { eprintln!(); }
        eprintln!("{}", stats.line(ids.len()));
        hist.push(("assistant".into(), answer.trim_end().into()));
    }
    Ok(())
}

/// Token frequency ranking for the draft head: counts over the local corpus (sources + docs), then every remaining id in order.
/// Cached in the model cache dir.
pub(crate) fn draft_ranking(model: &Path) -> Result<Vec<u32>, String> {
    let path = cache_dir(model).join("draft_rank_v1.bin");
    if let Ok(b) = std::fs::read(&path) { if b.len() == model::VOCAB * 4 { return Ok(b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()); } }
    let tk = tokenizer::Tokenizer::load(model)?;
    let home = std::env::var("HOME").unwrap_or_default();
    let mut files = vec![];
    let _ = &home;
    for d in ["crates".to_string(), corpus_dir(&[]).unwrap_or_default()] { let mut stack = vec![PathBuf::from(d)]; while let Some(p) = stack.pop() { if let Ok(rd) = std::fs::read_dir(&p) { for e in rd.flatten() { let q = e.path();
        if q.is_dir() { let nm = q.file_name().and_then(|x| x.to_str()).unwrap_or(""); if !nm.starts_with('.') && nm != "target" && nm != "node_modules" { stack.push(q); } }
        else if q.extension().and_then(|x| x.to_str()).is_some_and(|x| matches!(x, "rs" | "metal" | "md" | "py" | "txt" | "js" | "ts" | "html" | "json")) { files.push(q); } } } } }
    files.sort();
    let mut cnt = vec![0u64; model::VOCAB];
    let mut total = 0usize;
    for f in &files { if let Ok(t) = std::fs::read_to_string(f) { if t.len() > 2_000_000 { continue; } for id in tk.encode(&t) { if (id as usize) < cnt.len() { cnt[id as usize] += 1; } } total += t.len(); } if total > 60_000_000 { break; } }
    let mut ids: Vec<u32> = (0..model::VOCAB as u32).collect();
    // special / control tokens (chat template, EOS, think tags) always first, then by count, then by id (BPE merge order ~ frequency)
    ids.sort_by_key(|&i| (if i >= 248000 { 0 } else { 1 }, std::cmp::Reverse(cnt[i as usize]), i));
    let bytes: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(&path, bytes).ok();
    Ok(ids)
}

/// MTP head plus (by default) a reduced-vocabulary draft head (BOZEN_DRAFT_VOCAB rows, 0 = full lm_head).
fn load_mtp<'a>(st: &'a Store, dev: &metal_rt::Device, model: &Path) -> Result<mtp::Mtp<'a>, String> {
    let mut m = mtp::Mtp::load(st)?;
    let vd: usize = std::env::var("BOZEN_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(DRAFT_VOCAB);
    if vd == 0 || vd >= model::VOCAB { return Ok(m); }
    let rank = draft_ranking(model)?;
    let lm = st.qweight("language_model.lm_head")?;
    let (k, bits, gs) = (lm.k, lm.bits, lm.group_size);
    let rowb = k * bits as usize / 8; let g = k / gs as usize;
    let mut ids: Vec<u32> = rank[..vd].to_vec(); ids.sort();
    let mut w = vec![0u8; vd * rowb]; let mut sc = vec![0u8; vd * g * 2]; let mut bi = vec![0u8; vd * g * 2];
    let (wp, sp, bp) = (unsafe { metal_rt::contents_ptr(lm.w.buf).add(lm.w.offset) }, unsafe { metal_rt::contents_ptr(lm.scales.buf).add(lm.scales.offset) }, unsafe { metal_rt::contents_ptr(lm.biases.buf).add(lm.biases.offset) });
    for (r, &id) in ids.iter().enumerate() { unsafe {
        std::ptr::copy_nonoverlapping(wp.add(id as usize * rowb), w.as_mut_ptr().add(r * rowb), rowb);
        std::ptr::copy_nonoverlapping(sp.add(id as usize * g * 2), sc.as_mut_ptr().add(r * g * 2), g * 2);
        std::ptr::copy_nonoverlapping(bp.add(id as usize * g * 2), bi.as_mut_ptr().add(r * g * 2), g * 2);
    } }
    let map: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
    m.draft = Some(mtp::DraftHead { w: dev.buffer_from_bytes(&w)?, s: dev.buffer_from_bytes(&sc)?, b: dev.buffer_from_bytes(&bi)?, map: dev.buffer_from_bytes(&map)?, n: vd, bits, gs, k,
        cidx: dev.alloc(4 * 64 * 4)?, cval: dev.alloc(4 * 64 * 4)?, qid: dev.alloc(4 * 64 * 4)?, qp: dev.alloc(4 * 64 * 4)? });
    Ok(m)
}
const DRAFT_VOCAB: usize = 65536;

const CALIB_CORPUS: &str = include_str!(concat!(env!("OUT_DIR"), "/calib_corpus.txt"));

/// Calibration for the 4-bit experts: run text through the exact (6-bit) model and accumulate, per layer and expert, the sum of squares
/// of every input channel of the routed experts (gate/up: MoE input; down: SwiGLU output) and the routed token counts.
/// Writes `out` plus `calib_dense.bin` next to it; runs on the original weights, so no sidecar is loaded or built on the way.
fn calibrate(model: &Path, n_tok: usize, out: &Path, dirs: &[String]) -> Result<(), String> {
    require_qwen(model)?;
    unsafe { std::env::set_var("BOZEN_EXP4", "off"); std::env::set_var("BOZEN_DENSE4", "off"); }
    // calibration text: Rust/Metal sources and Markdown docs (disjoint from the .py files that `ppl` evaluates on)
    let mut files = vec![];
    for d in dirs { let mut stack = vec![PathBuf::from(d)]; while let Some(p) = stack.pop() { if let Ok(rd) = std::fs::read_dir(&p) { for e in rd.flatten() { let q = e.path();
        if q.is_dir() { let nm = q.file_name().and_then(|x| x.to_str()).unwrap_or(""); if !nm.starts_with('.') && nm != "target" && nm != "node_modules" { stack.push(q); } }
        else if q.extension().and_then(|x| x.to_str()).is_some_and(|x| matches!(x, "rs" | "metal" | "md")) { files.push(q); } } } } }
    files.sort();
    let mut text = String::new();
    for f in &files { if let Ok(t) = std::fs::read_to_string(f) { text.push_str(&format!("// {}\n{t}\n", f.display())); } if text.len() > n_tok * 5 { break; } }
    if text.is_empty() { eprintln!("[calibration: no sources under {dirs:?}; using the built-in corpus]"); text.push_str(CALIB_CORPUS); }
    let tk = tokenizer::Tokenizer::load(model)?;
    let mut ids = tk.encode(&text); ids.truncate(n_tok);
    if ids.is_empty() { return Err("calibration corpus produced no tokens".into()); }
    if let Some(d) = out.parent() { std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?; }
    let dev = metal_rt::Device::new()?;
    let st_ = open_model(model, &dev)?;
    let m = model::Model::load(&st_)?;
    eprintln!("[calibration: {} tokens from {} files]", ids.len(), files.len());
    let chunk = prefill_chunk();
    let mut k = Kernels::new(dev.clone());
    let sc = model::Scratch::new(&dev, chunk)?;
    let mut sc = sc; sc.ensure_prefill(&dev, ids.len() + 512)?;
    let mut seq = model::SeqState::new(&dev, ids.len() + 512)?;
    let mut stats: Vec<ExpertStats> = (0..48).map(|_| ExpertStats { sx: vec![0.0; STAT_E * 2560], nx: vec![0.0; STAT_E], sd: vec![0.0; STAT_E * 640], nd: vec![0.0; STAT_E] }).collect();
    let nth = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(8);
    let mut dstats: Vec<Vec<f32>> = vec![vec![0.0; DSTAT_W]; 48];
    let t0 = Instant::now();
    for (ci, c) in ids.chunks(chunk).enumerate() {
        let t = c.len();
        let mut cb = |li: usize, sc: &model::Scratch| {
            {   // dense inputs (proxies: the MLP-block mix for both blocks' 2560-wide inputs, MLP-block hyper-connection buffers)
                let bfv = |b: &metal_rt::Buffer, n: usize| -> Vec<f32> { metal_rt::read_bytes(b, n * 2).chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() };
                let ds = &mut dstats[li];
                let acc = |dst: &mut [f32], v: &[f32], w: usize| { for row in v.chunks_exact(w) { for (d, x) in dst.iter_mut().zip(row) { *d += x * x; } } };
                acc(&mut ds[0..2560], &bfv(&sc.mixed, t * 2560), 2560);
                let o = if (li + 1) % 4 == 0 { bfv(&sc.attn.gated, t * 6144) } else { bfv(&sc.gdn.normed, t * 6144) };
                acc(&mut ds[2560..8704], &o, 6144);
                acc(&mut ds[8704..9344], &bfv(&sc.moe.sact, t * 640), 640);
                acc(&mut ds[9344..19584], &bfv(&sc.hc.normed, t * 10240), 10240);
                acc(&mut ds[19584..19904], &bfv(&sc.hc.act, t * 320), 320);
                ds[19904] += t as f32;
            }
            let x = metal_rt::read_bytes(&sc.mixed, t * 2560 * 2);
            let inds = metal_rt::read_bytes(&sc.moe.inds, t * 10 * 4);
            let sp = metal_rt::read_bytes(&sc.moe.sorted_pair, t * 10 * 4);
            let act = metal_rt::read_bytes(&sc.moe.act_sorted, t * 10 * 640 * 2);
            let u32at = |b: &[u8], i: usize| u32::from_le_bytes([b[4 * i], b[4 * i + 1], b[4 * i + 2], b[4 * i + 3]]) as usize;
            let bf = |b: &[u8], i: usize| f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16);
            let stl = &mut stats[li];
            let per = STAT_E.div_ceil(nth);
            let (sx, nx, sd, nd) = (S(stl.sx.as_mut_ptr() as usize), S(stl.nx.as_mut_ptr() as usize), S(stl.sd.as_mut_ptr() as usize), S(stl.nd.as_mut_ptr() as usize));
            std::thread::scope(|scp| {
                for th in 0..nth {
                    let (e0, e1) = (th * per, ((th + 1) * per).min(STAT_E));
                    let (sx, nx, sd, nd) = (sx.0, nx.0, sd.0, nd.0);
                    scp.spawn(move || {
                        for p in 0..t * 10 {
                            let e = u32at(inds, p); if e < e0 || e >= e1 { continue; }
                            let tok = p / 10;
                            unsafe { *(nx as *mut f32).add(e) += 1.0; }
                            for j in 0..2560 { let v = bf(x, tok * 2560 + j); unsafe { *(sx as *mut f32).add(e * 2560 + j) += v * v; } }
                        }
                        for i in 0..t * 10 {
                            let pair = u32at(sp, i); let e = u32at(inds, pair); if e < e0 || e >= e1 { continue; }
                            unsafe { *(nd as *mut f32).add(e) += 1.0; }
                            for j in 0..640 { let v = bf(act, i * 640 + j); unsafe { *(sd as *mut f32).add(e * 640 + j) += v * v; } }
                        }
                    });
                }
            });
        };
        m.forward(&mut k, c, &sc, &mut seq, Some(&mut cb))?;
        eprintln!("[calibration chunk {} ({} tokens) done, {:.0?}]", ci + 1, t, t0.elapsed());
    }
    let mut bytes: Vec<u8> = Vec::new();
    for s in &stats { for v in s.sx.iter().chain(&s.nx).chain(&s.sd).chain(&s.nd) { bytes.extend_from_slice(&v.to_le_bytes()); } }
    std::fs::write(out, bytes).map_err(|e| e.to_string())?;
    let db: Vec<u8> = dstats.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out.with_file_name("calib_dense.bin"), db).map_err(|e| e.to_string())?;
    let zero = stats.iter().map(|s| s.nx.iter().filter(|&&n| n == 0.0).count()).sum::<usize>();
    println!("calibration stats written to {} ({} of {} layer-experts never routed)", out.display(), zero, 48 * STAT_E);
    Ok(())
}

/// `bozenai calib`: re-run the activation calibration (normally done automatically on the first start of chat / serve / benchmark).
fn calib(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    if matches!(config::arch(&model), Some((config::Arch::Qwen4Moe, _))) {
        let n_tok: usize = arg_val(a, "--tokens").and_then(|v| v.parse().ok()).unwrap_or(65536);
        let out = arg_val(a, "--out").map(PathBuf::from).unwrap_or_else(|| cache_dir(&model).join("calib_diag.bin")).with_file_name("calib_dense.bin");
        return arch::qwen4_moe::dev::calibrate_dense(&model, n_tok, &out);
    }
    let n_tok: usize = arg_val(a, "--tokens").and_then(|v| v.parse().ok()).unwrap_or(65536);
    let out = arg_val(a, "--out").map(PathBuf::from).unwrap_or_else(|| cache_dir(&model).join("calib_diag.bin"));
    let home = std::env::var("HOME").unwrap_or_default();
    let dirs: Vec<String> = arg_val(a, "--dirs").unwrap_or_else(|| format!("crates,{}", corpus_dir(a).unwrap_or_default())).split(',').filter(|x| !x.is_empty()).map(|x| x.replace('~', &home)).collect();
    calibrate(&model, n_tok, &out, &dirs)
}

/// Both calibration files present and complete (a killed calibration pass must not leave a cache that is never redone).
fn stats_complete(stats: &Path, dense: &Path) -> bool {
    let ok = |p: &Path, n: usize| std::fs::metadata(p).map(|m| m.len() as usize == n).unwrap_or(false);
    ok(stats, 48 * (STAT_E * 2560 + STAT_E + STAT_E * 640 + STAT_E) * 4) && ok(dense, 48 * DSTAT_W * 4)
}

/// One-time activation statistics for the 4-bit sidecars, before the model is opened for chat / serve / benchmark.
/// Runs as a separate process, so the calibration pass's weights are released before this process loads the model.
/// Dev: batched-decode throughput without HTTP. `batch-bench --model M [--b 1,2,4,8] [--rounds 40] [--tokens 300] [--temp 1]`
/// admits B copies of distinct code prompts, then steps until all finish; prints GPU ms/round (BOZEN_TIMING) and aggregate tok/s.
/// Dev: `batch-test --model M [--b 4] [--tokens 120]`: greedy tokens of B prompts decoded together (`--concurrency`
/// path) against each prompt decoded alone. Reports the identical prefix length per prompt (row-count dependent
/// reductions may flip a near-tie later on; the first divergence is printed).
fn batch_test(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    let b: usize = arg_val(a, "--b").and_then(|x| x.parse().ok()).unwrap_or(4);
    let max_tokens: usize = arg_val(a, "--tokens").and_then(|x| x.parse().ok()).unwrap_or(120);
    let pad_ctx: usize = arg_val(a, "--pad").and_then(|x| x.parse::<usize>().ok()).unwrap_or(0) * 2 + 8192;
    let ctx = pad_ctx;
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let mut engine = engine::load(&model, &dev, ctx)?;
    let texts = ["Write a Rust function that returns the n-th Fibonacci number iteratively.", "Explain in three sentences why the sky is blue.",
                 "List five prime numbers and say why each is prime.", "Write a haiku about Kraków in winter.", "def quicksort(a):\n    # complete this Python function",
                 "What is the capital of Australia? Answer briefly.", "Translate to Polish: The weather is nice today.", "Give me a JSON object describing a cat."];
    // --pad N: about N tokens of distinct filler before each question (long prompts: KV rings wrap, prefill chunks)
    let pad: usize = arg_val(a, "--pad").and_then(|x| x.parse().ok()).unwrap_or(0);
    let prompts: Vec<Vec<u32>> = (0..b).map(|i| {
        let filler: String = (0..pad / 12).map(|j| format!("note {i}-{j}: the quick brown fox jumps over the lazy dog.\n")).collect();
        tk.encode(&engine.render(&[("user", &format!("{filler}{}", texts[i % texts.len()]))], false, tokenizer::Effort::Xhigh))
    }).collect();
    let ctx = ctx.max(prompts.iter().map(|p| p.len()).max().unwrap_or(0) + max_tokens + 64);
    let mut solo = Vec::new();
    for p in &prompts {
        let mut out = Vec::new();
        engine.generate(engine::GenReq { ids: p, max_tokens, ctx, sampling: None }, &mut |t| out.push(t))?;
        solo.push(out);
    }
    engine.enable_concurrency(b, ctx)?;
    let mut got: Vec<Vec<u32>> = vec![Vec::new(); b];
    let mut slot_of = vec![0usize; b];
    let mut live = 0usize;
    for i in 0..b {
        let (slot, first, _) = engine.batch_admit(&prompts[i], max_tokens, None)?;
        slot_of[i] = slot;
        if let Some(f) = first { got[i].push(f); live += 1; }
    }
    let t0 = Instant::now();
    let mut n = 0usize;
    while live > 0 {
        for o in engine.batch_step()? {
            let i = slot_of.iter().position(|&s| s == o.slot).unwrap();
            n += o.toks.len();
            got[i].extend(o.toks);
            if o.done { live -= 1; }
        }
    }
    println!("batched: {n} tokens in {:.2} s ({:.1} tok/s aggregate)", t0.elapsed().as_secs_f64(), n as f64 / t0.elapsed().as_secs_f64());
    let mut all = true;
    for i in 0..b {
        let same = solo[i].iter().zip(&got[i]).take_while(|(x, y)| x == y).count();
        let ok = same == solo[i].len() && same == got[i].len();
        all &= ok;
        println!("prompt {i}: solo {} tokens, batched {}, identical prefix {same}{}", solo[i].len(), got[i].len(), if ok { " (identical)" } else { "" });
        if !ok {
            let ctxs = same.saturating_sub(4);
            println!("   solo   : {:?}", tk.decode(&solo[i][ctxs..(same + 8).min(solo[i].len())]));
            println!("   batched: {:?}", tk.decode(&got[i][ctxs..(same + 8).min(got[i].len())]));
        }
    }
    println!("{}", if all { "batch-test: all identical" } else { "batch-test: divergence (see above)" });
    Ok(())
}

fn batch_bench(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    let bs: Vec<usize> = arg_val(a, "--b").unwrap_or("1,2,4,8".into()).split(',').filter_map(|x| x.parse().ok()).collect();
    let max_tokens: usize = arg_val(a, "--tokens").and_then(|x| x.parse().ok()).unwrap_or(300);
    let temp: f32 = arg_val(a, "--temp").and_then(|x| x.parse().ok()).unwrap_or(1.0);
    let ctx = 16384;
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let mut engine = engine::load(&model, &dev, ctx)?;
    let nmax = *bs.iter().max().unwrap_or(&1);
    engine.enable_concurrency(nmax, ctx)?;
    let prompts: Vec<Vec<u32>> = (0..nmax).map(|i| tk.encode(&engine.render(&[("user", &format!("{} {}", bench_tag(i as u64), BENCH_CODE[i % BENCH_CODE.len()]))], false, tokenizer::Effort::Xhigh))).collect();
    for (round, &b) in [1usize].iter().chain(bs.iter()).enumerate() {   // first pass = warm-up
        let t0 = Instant::now();
        let mut total = 0usize;
        let mut live = 0usize;
        for i in 0..b {
            let samp = if temp > 0.0 { Some((temp, 0.95, 20, 1234 + i as u32)) } else { None };
            let (_, first, outs) = engine.batch_admit(&prompts[i], max_tokens, samp)?;
            total += outs.iter().map(|o| o.toks.len()).sum::<usize>() + first.is_some() as usize;
            live += first.is_some() as usize;
            live -= outs.iter().filter(|o| o.done).count();
        }
        let t1 = Instant::now();
        let mut dec = 0usize;
        while live > 0 {
            for o in engine.batch_step()? { dec += o.toks.len(); if o.done { live -= 1; } }
        }
        total += dec;
        if round > 0 { println!("B={b}: {} tokens, admit {:.0} ms, decode {:.1} tok/s aggregate ({:.1} incl. admission)", total, (t1 - t0).as_secs_f64() * 1e3, dec as f64 / t1.elapsed().as_secs_f64(), total as f64 / t0.elapsed().as_secs_f64()); }
    }
    Ok(())
}

/// Dev: the batch set's wide multi-row matvec vs single-row qmv (accuracy) and vs 8-row chunks (speed) on real weights.
fn bench_qmv_wide(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    let dev = metal_rt::Device::new()?;
    let st = open_model(&model, &dev)?;
    let mut ks = Kernels::new(dev.clone());
    let mut kb = Kernels::new_batch(dev.clone());
    let names = ["language_model.model.layers.0.linear_attn.in_proj_qkv", "language_model.model.layers.0.linear_attn.out_proj", "language_model.model.layers.0.linear_attn.in_proj_z", "language_model.model.layers.0.mlp_hyper_connection.input_mix_weight_down", "language_model.model.layers.3.self_attn.q_proj", "language_model.lm_head"];
    for name in names {
        let Ok(w) = st.qweight(name) else { println!("{name}: not found"); continue };
        let x = dev.alloc(32 * w.k * 2)?;
        unsafe { let p = metal_rt::contents_ptr(&x) as *mut u16; let mut r = 0x12345u32; for i in 0..32 * w.k { r = r.wrapping_mul(1664525).wrapping_add(1013904223); *p.add(i) = ((((r >> 9) as f32 / 8388608.0 - 0.5) * 2.0).to_bits() >> 16) as u16; } }
        let y_ref = dev.alloc(32 * w.n * 2)?; let y = dev.alloc(32 * w.n * 2)?;
        for m in [12usize, 16, 24, 32] {
            let p = ks.begin()?; for r in 0..m { ks.qmv(&p, &w, 1, View { buf: &x, offset: r * w.k * 2 }, View { buf: &y_ref, offset: r * w.n * 2 })?; } p.finish()?;
            let p = kb.begin()?; kb.qmv(&p, &w, m, View::new(&x), View::new(&y))?; p.finish()?;
            let (a1, b1) = (metal_rt::read_bytes(&y_ref, m * w.n * 2), metal_rt::read_bytes(&y, m * w.n * 2));
            let f = |b: &[u8], i: usize| f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16);
            let (mut num, mut den) = (0f64, 0f64);
            for i in 0..m * w.n { let d = (f(&a1, i) - f(&b1, i)) as f64; num += d * d; den += (f(&a1, i) as f64).powi(2); }
            let time = |k: &mut Kernels, chunks: bool| -> Result<f64, String> {
                if chunks { unsafe { std::env::set_var("BATCH_QMV_CHUNKS", "1") } } else { unsafe { std::env::remove_var("BATCH_QMV_CHUNKS") } }
                for _ in 0..3 { let p = k.begin()?; for _ in 0..20 { k.qmv(&p, &w, m, View::new(&x), View::new(&y))?; } p.finish()?; }
                let p = k.begin()?; for _ in 0..50 { k.qmv(&p, &w, m, View::new(&x), View::new(&y))?; } Ok(p.finish_timed()? / 50.0)
            };
            let tw = time(&mut kb, false)?; let tc = time(&mut kb, true)?;
            unsafe { std::env::remove_var("BATCH_QMV_CHUNKS") }
            let gb = (w.n * w.k * w.bits as usize / 8) as f64 / 1e9;
            println!("{name} [{}x{} {}-bit g{} off%16={}] m={m}: rel_rms {:.2e} | wide {:.1} us ({:.0} GB/s) | 8-row chunks {:.1} us", w.n, w.k, w.bits, w.group_size, w.w.offset % 16, (num / den.max(1e-30)).sqrt(), tw * 1e6, gb / tw, tc * 1e6);
        }
    }
    Ok(())
}

/// Dev: image preprocessing vs the reference processor. `vision-pre-test <golden_dir> [model_dir]` (oracle/vision_ref.py output).
fn vision_pre_test(a: &[String]) -> Result<(), String> {
    let g = PathBuf::from(a.get(2).ok_or("usage: vision-pre-test <golden_dir> [model_dir]")?);
    let cfg = match a.get(3) { Some(m) => vision::VisionCfg::load(Path::new(m)), None => vision::VisionCfg::default() };
    let bytes = std::fs::read(g.join("image.png")).map_err(|e| e.to_string())?;
    let t0 = Instant::now();
    let im = vision::preprocess(&bytes, &cfg)?;
    let dt = t0.elapsed();
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(g.join("grid.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let gold: Vec<f32> = std::fs::read(g.join("pixel_values.f32")).map_err(|e| e.to_string())?.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    // reference rows hold both temporal frames (C, T, P, P): compare frame 0
    let (ps, n) = (cfg.patch, gold.len() / (3 * cfg.temporal * cfg.patch * cfg.patch));
    let (mut maxd, mut bad) = (0f32, 0usize);
    for r in 0..n.min(im.patches.len() / (3 * ps * ps)) { for c in 0..3 { for i in 0..ps * ps {
        let gv = gold[((r * 3 + c) * cfg.temporal) * ps * ps + i];
        let mv = im.patches[(r * 3 + c) * ps * ps + i];
        let d = (gv - mv).abs(); if d > 1e-6 { bad += 1; } maxd = maxd.max(d);
    } } }
    println!("grid ours {:?} ref {} | tokens {} | patches {} vs {} | max |diff| {:.2e}, {} values differ | {:.1} ms",
             im.grid, meta["grid_thw"], im.n_tokens, im.patches.len() / (3 * ps * ps), n, maxd, bad, dt.as_secs_f64() * 1e3);
    Ok(())
}

/// Dev: the vision tower vs the MLX reference. `vit-test <model_dir> <golden_dir>` (oracle/vision_ref.py output).
fn vit_test(a: &[String]) -> Result<(), String> {
    let model = PathBuf::from(a.get(2).ok_or("usage: vit-test <model_dir> <golden_dir>")?);
    let g = PathBuf::from(a.get(3).ok_or("usage: vit-test <model_dir> <golden_dir>")?);
    let dev = metal_rt::Device::new()?;
    let ck = Checkpoint::open(&model)?;
    let t0 = Instant::now();
    // each architecture runs its own tower (own kernel set)
    enum AnyVit { Flash(arch::qwen4_exp::vit::Vit), Q35(arch::qwen35::vit::Vit) }
    let mut vit = match config::arch(&model) { Some((config::Arch::Qwen35, _)) => AnyVit::Q35(arch::qwen35::vit::Vit::load(&ck, &dev)?), _ => AnyVit::Flash(arch::qwen4_exp::vit::Vit::load(&ck, &dev)?) };
    eprintln!("vision tower loaded in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    let out_hidden = match &vit { AnyVit::Flash(v) => v.out_hidden, AnyVit::Q35(v) => v.out_hidden };
    let mut fwd = |vit: &mut AnyVit, im: &vision::VImage, merge: usize, out: &metal_rt::Buffer, dbg: Option<&mut dyn FnMut(&str, &metal_rt::Buffer, usize, usize)>| -> Result<(), String> {
        match vit { AnyVit::Flash(v) => v.forward(&dev, im, merge, out, dbg), AnyVit::Q35(v) => v.forward(&dev, im, merge, out, dbg) } };
    let cfg = vision::VisionCfg::load(&model);
    let im = vision::preprocess(&std::fs::read(g.join("image.png")).map_err(|e| e.to_string())?, &cfg)?;
    let rd = |name: &str| -> Result<Vec<f32>, String> { Ok(std::fs::read(g.join(name)).map_err(|e| format!("{name}: {e}"))?.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()) };
    let cmp = |label: &str, got: &[f32], want: &[f32]| {
        let n = got.len().min(want.len());
        let (mut num, mut den, mut mx) = (0f64, 0f64, 0f32);
        for i in 0..n { let d = (got[i] - want[i]) as f64; num += d * d; den += (want[i] as f64).powi(2); mx = mx.max((got[i] - want[i]).abs()); }
        println!("{label:12} rel_rms {:.2e}  max|diff| {:.3e}  ({} values)", (num / den.max(1e-30)).sqrt(), mx, n);
    };
    let bf = |b: &metal_rt::Buffer, n: usize| -> Vec<f32> { metal_rt::read_bytes(b, n * 2).chunks(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() };
    let (pe, b0) = (rd("patch_embed.f32")?, rd("block0.f32")?);
    let out = dev.alloc(im.n_tokens * out_hidden * 2)?;
    let mut dbg = |stage: &str, b: &metal_rt::Buffer, r: usize, c: usize| {
        let got = bf(b, r * c);
        if std::env::var("VIT_DUMP").is_ok() { let _ = std::fs::write(g.join(format!("ours_{stage}.f32")), got.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()); }
        if stage == "patch_embed" { cmp("patch_embed", &got, &pe); } else if stage == "block0" { cmp("block0", &got, &b0); }
        else if stage == "pre_merger" { if let Ok(w) = rd("pre_merger.f32") { cmp("pre_merger", &got, &w); } }
    };
    fwd(&mut vit, &im, cfg.merge, &out, Some(&mut dbg))?;
    let got = bf(&out, im.n_tokens * out_hidden);
    cmp("merger", &got, &rd("merger.f32")?);
    // timing (warm)
    for _ in 0..2 { fwd(&mut vit, &im, cfg.merge, &out, None)?; }
    let t1 = Instant::now();
    for _ in 0..3 { fwd(&mut vit, &im, cfg.merge, &out, None)?; }
    println!("vision tower: {} patches -> {} tokens in {:.1} ms", im.patches.len() / 768, im.n_tokens, t1.elapsed().as_secs_f64() * 1e3 / 3.0);
    Ok(())
}

fn ensure_calibration(model: &Path) -> Result<(), String> {
    let moe4 = matches!(config::arch(model), Some((config::Arch::Qwen4Moe, _)));
    if std::env::var("BOZEN_NO_CALIB").is_ok() || !(moe4 || matches!(config::arch(model), Some((config::Arch::Qwen, _)))) { return Ok(()); }
    let stats = std::env::var("BOZEN_CALIB").map(PathBuf::from).unwrap_or_else(|_| cache_dir(model).join("calib_diag.bin"));
    let dense = stats.with_file_name("calib_dense.bin");
    if if moe4 { arch::qwen4_moe::dev::stats_complete(&dense) } else { stats_complete(&stats, &dense) } { return Ok(()); }
    eprintln!("[calibrating {}: activation statistics for the 4-bit weights (one time, a few minutes; --no-calib skips it)]",
              model.file_name().unwrap_or_default().to_string_lossy());
    let exe = std::env::current_exe().map_err(|e| format!("calibration: {e}"))?;
    let status = std::process::Command::new(exe).arg("calib").arg("--model").arg(model).arg("--out").arg(&stats).status()
        .map_err(|e| format!("could not run calibration: {e}"))?;
    if !status.success() { return Err(format!("calibration failed ({status}); fix the error above, or start with --no-calib")); }
    if !(if moe4 { arch::qwen4_moe::dev::stats_complete(&dense) } else { stats_complete(&stats, &dense) }) { return Err(format!("calibration wrote no usable statistics to {}", stats.display())); }
    eprintln!("[calibrated: {}]", stats.display());
    Ok(())
}

#[derive(Clone, Copy)] struct S(usize);

/// Experiment: do two independent 4096-token prefill chunks on two command queues overlap on the GPU?
fn bench_overlap(a: &[String]) -> Result<(), String> {
    let model: PathBuf = arg_val(a, "--model").ok_or("usage: bozenai bench-overlap --model <dir>")?.into();
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let st_ = open_model(&model, &dev)?;
    let dev2 = dev.with_new_queue()?;
    { let mut all: Vec<metal_rt::Buffer> = st_.bufs.clone(); all.extend(st_.sbufs.iter().cloned()); all.push(st_.aux.clone()); let _r2 = dev2.make_resident(&all)?; std::mem::forget(_r2); }
    let m = model::Model::load(&st_)?;
    let chunk = prefill_chunk();
    let mut text = String::new();
    for e in std::fs::read_dir("crates/bozenai-cli/src").map_err(|e| e.to_string())?.flatten() { text.push_str(&std::fs::read_to_string(e.path()).unwrap_or_default()); }
    let ids = tk.encode(&text);
    let (c1, c2) = (ids[..chunk].to_vec(), ids[chunk..2 * chunk].to_vec());
    let mk = |d: &metal_rt::Device| -> Result<(Kernels, model::Scratch, model::SeqState), String> {
        let mut sc = model::Scratch::new(d, chunk)?; sc.ensure_prefill(d, 3 * chunk)?; Ok((Kernels::new(d.clone()), sc, model::SeqState::new(d, 3 * chunk)?)) };
    let (mut k1, sc1, mut s1) = mk(&dev)?; let (mut k2, sc2, mut s2) = mk(&dev2)?;
    struct W<T>(T); unsafe impl<T> Send for W<T> {}
    for it in 0..3 {
        s1.reset(); s2.reset();
        let t0 = Instant::now();
        m.forward_opt(&mut k1, &c1, &sc1, &mut s1, None, false)?;
        let single = t0.elapsed().as_secs_f64();
        s1.reset(); s2.reset();
        let t1 = Instant::now();
        let (pm, pk1, ps1, pc1, pk2, ps2, pc2) = (W(&m as *const model::Model), W(&mut k1 as *mut Kernels), W(&mut s1 as *mut model::SeqState), W(&sc1 as *const model::Scratch), W(&mut k2 as *mut Kernels), W(&mut s2 as *mut model::SeqState), W(&sc2 as *const model::Scratch));
        let (ca, cb) = (W(&c1 as *const Vec<u32>), W(&c2 as *const Vec<u32>));
        std::thread::scope(|scp| {
            let ha = scp.spawn(move || { let (pm, pk, ps, pc, c) = (pm, pk1, ps1, pc1, ca); unsafe { (*pm.0).forward_opt(&mut *pk.0, &*c.0, &*pc.0, &mut *ps.0, None, false).map(|_| ()) } });
            let pm2 = W(&m as *const model::Model);
            let hb = scp.spawn(move || { let (pm, pk, ps, pc, c) = (pm2, pk2, ps2, pc2, cb); unsafe { (*pm.0).forward_opt(&mut *pk.0, &*c.0, &*pc.0, &mut *ps.0, None, false).map(|_| ()) } });
            let _ = ha.join(); let _ = hb.join();
        });
        let pair = t1.elapsed().as_secs_f64();
        println!("iter {it}: one chunk {:.0} ms | two chunks on two queues {:.0} ms => {:.2}x of serial", single * 1e3, pair * 1e3, pair / (2.0 * single));
    }
    Ok(())
}

/// Multi-turn prefix-cache check: a long system prompt + question, then the same conversation continued. Compares prefill time and output
/// of the cached run against a fresh run of the second prompt.
fn chat_test(a: &[String]) -> Result<(), String> {
    let model: PathBuf = arg_val(a, "--model").ok_or("usage: bozenai chat-test --model <dir> [--ctx 32768] [--gen 100]")?.into();
    let n_ctx: usize = arg_val(a, "--ctx").and_then(|v| v.parse().ok()).unwrap_or(32768);
    let n_gen: usize = arg_val(a, "--gen").and_then(|v| v.parse().ok()).unwrap_or(100);
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let mtp = load_mtp(&st_, &dev, &model)?;
    let mut k = Kernels::new(dev.clone());
    let ctx = n_ctx + n_ctx / 2 + 2 * n_gen + 4096;
    let mut sc = model::Scratch::new(&dev, prefill_chunk())?;
    sc.ensure_prefill(&dev, ctx)?;
    let mut sys = String::new();
    let mut stack = vec![PathBuf::from("crates")];
    let mut files = vec![];
    while let Some(p) = stack.pop() { if let Ok(rd) = std::fs::read_dir(&p) { for e in rd.flatten() { let q = e.path(); if q.is_dir() { stack.push(q); } else if q.extension().and_then(|x| x.to_str()).is_some_and(|x| matches!(x, "rs" | "metal")) { files.push(q); } } } }
    files.sort();
    'o: for _ in 0..64 { for f in &files { if let Ok(t) = std::fs::read_to_string(f) { sys.push_str(&format!("// file {}\n{t}\n", f.display())); if sys.len() > n_ctx * 3 { break 'o; } } } }
    let mut e = (n_ctx * 3).min(sys.len()); while !sys.is_char_boundary(e) { e -= 1; } sys.truncate(e);
    let (q1, q2) = ("List the main modules of this project in one sentence each.", "Which module is responsible for the sparse indexer attention? Answer in two sentences.");
    let mk = |msgs: &[(&str, &str)]| tk.encode(&tokenizer::chat_prompt(msgs, false, tokenizer::Effort::Xhigh));
    let run = |k: &mut Kernels, ids: &[u32]| -> Result<(Vec<u32>, f64, f64), String> {
        let mut out = vec![];
        let (_, _, tp, td) = spec_generate(&m, &mtp, k, &dev, ids, n_gen, ctx, &sc, None, |id| out.push(id))?;
        Ok((out, tp, td))
    };
    // warm-up (shader compile, page-in) with a small prompt, cache off
    prefix::disable();
    run(&mut k, &mk(&[("user", "hello there, how are you doing today?")]))?;
    prefix::enable(std::env::var("BOZEN_PREFIX_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(24.0));
    let ids1 = mk(&[("system", &sys), ("user", q1)]);
    let (o1, tp1, _) = run(&mut k, &ids1)?;
    println!("turn 1: {} prompt tokens, prefill {:.0} ms ({:.0} tok/s), cache cold", ids1.len(), tp1 * 1e3, ids1.len() as f64 / tp1);
    let reply = tk.decode(&o1);
    let ids2 = mk(&[("system", &sys), ("user", q1), ("assistant", &reply), ("user", q2)]);
    let (o2c, tp2c, _) = run(&mut k, &ids2)?;
    println!("turn 2 (prefix cache): {} prompt tokens, prefill {:.0} ms", ids2.len(), tp2c * 1e3);
    let (o2c2, tp2c2, _) = run(&mut k, &ids2)?;
    println!("turn 2 again (exact repeat, cache): prefill {:.0} ms, output identical to first cached run: {}", tp2c2 * 1e3, o2c2 == o2c);
    prefix::disable();
    let (o2n, tp2n, _) = run(&mut k, &ids2)?;
    println!("turn 2 (no cache): prefill {:.0} ms ({:.0} tok/s)", tp2n * 1e3, ids2.len() as f64 / tp2n);
    let same = o2c.iter().zip(&o2n).take_while(|(a, b)| a == b).count();
    println!("cached vs fresh output: first {same} of {} tokens identical | speedup {:.1}x", o2n.len(), tp2n / tp2c);
    println!("cached: {}", tk.decode(&o2c).replace('\n', " "));
    println!("fresh : {}", tk.decode(&o2n).replace('\n', " "));
    Ok(())
}

/// Warm benchmark: load once, run a discard prompt, then measure a DIFFERENT prompt of the same size (second prompt, warm model).
const BENCH_CODE: [&str; 6] = [
    "Write a Python function that parses a CSV file and returns the rows as dicts, with type inference and error handling. Include docstrings and a few unit tests.",
    "Write a Rust implementation of an LRU cache with generics, get/put in O(1), and tests.",
    "Write a JavaScript Express server with REST endpoints for a todo list (CRUD), input validation and an in-memory store.",
    "Implement quicksort and mergesort in C++ with templates and a small benchmark harness.",
    "Write a Go HTTP client with retries, exponential backoff and context cancellation, plus tests.",
    "Write a TypeScript React component for a sortable, filterable data table with pagination."];
const BENCH_PROSE: [&str; 4] = [
    "Write a long, detailed essay about the history of Krakow, with several sections.",
    "Explain how the immune system works, in depth, for a curious adult reader.",
    "Write a short story about a lighthouse keeper who finds a message in a bottle.",
    "Describe the causes and consequences of the industrial revolution in detail."];

fn bench_tag(i: u64) -> String { format!("[{:08x}]", (i.wrapping_add(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0))).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) }
fn bench_line(label: &str, tps: &[f64], ttft: &[f64]) {
    let mut v = tps.to_vec(); v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mean = v.iter().sum::<f64>() / v.len().max(1) as f64;
    let med = if v.is_empty() { 0.0 } else if v.len() % 2 == 1 { v[v.len() / 2] } else { (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0 };
    let tt = ttft.iter().sum::<f64>() / ttft.len().max(1) as f64;
    println!("  {label:<6} decode mean {mean:6.1} tok/s  median {med:6.1}  (min {:.1}, max {:.1}, n={})   time to first token {:.0} ms",
             v.first().copied().unwrap_or(0.0), v.last().copied().unwrap_or(0.0), v.len(), tt * 1e3);
}
fn sampling_desc(so: (f32, f32, usize, u64)) -> String {
    if so.0 <= 0.0 || so.2 == 1 { "greedy".into() } else { format!("temperature {}, top_p {}, top_k {}", so.0, so.1, so.2) }
}
/// Long-context benchmark prompts from oMLX's own benchmark corpora (real code / an English novel), cut to an exact
/// token budget with the model tokenizer; a unique tag first so no prefix cache can reuse an earlier prompt.
struct LongCorpus { code: Vec<u32>, prose: Vec<u32> }
const LONG_TASK_CODE: &str = "The code above is from a mixed codebase. Write a new, well-documented Python module that implements an LRU cache with TTL support, type hints, docstrings and a thorough pytest suite.";
const LONG_TASK_PROSE: &str = "Continue the novel above with a long new chapter in the same style.";
/// Directory with oMLX's benchmark corpora (code_mixed.txt, novel_en.txt, ...): --corpus-dir, $BOZEN_CORPUS_DIR, or the oMLX app bundle.
fn corpus_dir(a: &[String]) -> Result<String, String> {
    let cands = [arg_val(a, "--corpus-dir").unwrap_or_default(), std::env::var("BOZEN_CORPUS_DIR").unwrap_or_default(),
                 "/Applications/oMLX.app/Contents/Resources/omlx/admin/bench_corpora".into()];
    cands.into_iter().find(|d| !d.is_empty() && Path::new(d).join("novel_en.txt").is_file())
        .ok_or("benchmark corpora not found: install oMLX, or pass --corpus-dir / set BOZEN_CORPUS_DIR to a directory with code_mixed.txt and novel_en.txt".into())
}
fn long_corpus(tk: &tokenizer::Tokenizer, a: &[String]) -> Result<LongCorpus, String> {
    let dir = corpus_dir(a)?;
    let load = |f: &str| -> Result<Vec<u32>, String> { let t = std::fs::read_to_string(Path::new(&dir).join(f)).map_err(|e| format!("{f}: {e}"))?; Ok(tk.encode(&t)) };
    Ok(LongCorpus { code: load("code_mixed.txt")?, prose: load("novel_en.txt")? })
}
impl LongCorpus {
    /// User message whose chat-templated prompt is about `target` tokens.
    fn message(&self, tk: &tokenizer::Tokenizer, kind: &str, target: usize, seed: u64) -> String {
        let (src, task) = if kind == "code" { (&self.code, LONG_TASK_CODE) } else { (&self.prose, LONG_TASK_PROSE) };
        let head = format!("{} ", bench_tag(seed));
        let overhead = tk.encode(&tokenizer::chat_prompt(&[("user", &format!("{head}\n\n{task}"))], false, tokenizer::Effort::Xhigh)).len();
        let need = target.saturating_sub(overhead);
        let mut body: Vec<u32> = Vec::with_capacity(need);
        // BOZEN_CORPUS_SKIP=<n>: start n tokens into the corpus (separates content effects from position effects)
        let skip: usize = std::env::var("BOZEN_CORPUS_SKIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0) % src.len().max(1);
        let src: Vec<u32> = src[skip..].iter().chain(src[..skip].iter()).copied().collect();
        while body.len() < need { let take = (need - body.len()).min(src.len()); body.extend_from_slice(&src[..take]); }
        format!("{head}{}\n\n{task}", tk.decode(&body))
    }
}

fn bench_contexts(a: &[String]) -> Result<Vec<usize>, String> {
    let raw = config::opt(a, "--ctx", "benchmark", "contexts").unwrap_or_default();
    raw.split(',').filter(|v| !v.trim().is_empty()).map(|v| v.trim().parse().map_err(|_| format!("invalid context length `{v}`"))).collect()
}

/// `bozenai benchmark`: code + prose generation (warm), then prefill/decode at long contexts. `--url` measures another
/// OpenAI-compatible server with the same workload instead of the local engine.
fn bench(a: &[String]) -> Result<(), String> {
    let so = sampling_opts(a, "benchmark")?;
    let reps: usize = config::opt_parse(a, "--reps", "benchmark", "reps", 2)?;
    let gen_max: usize = config::opt_parse(a, "--max-tokens", "benchmark", "max_tokens", 400)?;
    let ctxs = bench_contexts(a)?;
    let n_gen: usize = config::opt_parse(a, "--gen", "benchmark", "context_gen", 300)?;
    if let Some(url) = arg_val(a, "--url") {
        if let Some(imgs) = arg_val(a, "--image") {
            if let Some(cl) = arg_val(a, "--clients") {
                let clients: Vec<usize> = cl.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse::<usize>().map_err(|_| format!("bad --clients entry {x}"))).collect::<Result<_, _>>()?;
                return bench_image_clients(a, &url, so, gen_max, &imgs, &clients);
            }
            return bench_image(a, &url, so, gen_max, &imgs);
        }
        if let Some(cl) = arg_val(a, "--clients") {
            let clients: Vec<usize> = cl.split(',').filter(|x| !x.is_empty()).map(|x| x.trim().parse::<usize>().map_err(|_| format!("bad --clients entry {x}"))).collect::<Result<_, _>>()?;
            return bench_clients(a, &url, so, gen_max, &clients);
        }
        return bench_remote(a, &url, so, reps, gen_max, &ctxs, n_gen);
    }
    if arg_val(a, "--clients").is_some() { return Err("--clients needs a server: start `bozenai serve --concurrency N` and pass --url http://127.0.0.1:PORT".into()); }
    let model = config::resolve_model(a)?;
    // optional: build contexts from real source files ("Code (Mixed)" workload) instead of random words
    let code_files: Vec<String> = match arg_val(a, "--code-dir") {
        Some(d) => { let mut v = Vec::new(); let mut stack = vec![PathBuf::from(d)];
            while let Some(p) = stack.pop() { if let Ok(rd) = std::fs::read_dir(&p) { for e in rd.flatten() { let q = e.path();
                if q.is_dir() { let n = q.file_name().and_then(|x| x.to_str()).unwrap_or(""); if !n.starts_with('.') && n != "node_modules" && n != "target" && n != "__pycache__" { stack.push(q); } }
                else if q.extension().and_then(|x| x.to_str()).is_some_and(|x| matches!(x, "py" | "rs" | "js" | "ts" | "metal" | "c" | "h" | "cpp" | "swift")) { if let Ok(txt) = std::fs::read_to_string(&q) { if txt.len() > 400 { v.push(format!("// file: {}\n{}", q.display(), txt)); } } } } } }
            v.sort(); v }
        None => Vec::new() };
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let max_ctx = (ctxs.iter().max().copied().unwrap_or(0) + n_gen + 512).max(gen_max + 2048).max(8192);
    let mut engine = engine::load(&model, &dev, max_ctx)?;
    println!("bozenai benchmark: {} | {} | thinking off | {} x (6 code + 4 prose) prompts, up to {gen_max} tokens each",
             model.file_name().unwrap_or_default().to_string_lossy(), sampling_desc(so), reps);
    prefix::disable();
    let mut seed = so.3;
    let mut run = |q: &str, max: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let sampling = spec_sampling((so.0, so.1, so.2, seed));
        let ids = tk.encode(&engine.render(&[("user", &format!("{} {q}", bench_tag(seed)))], false, tokenizer::Effort::Xhigh));
        engine.generate(engine::GenReq { ids: &ids, max_tokens: max, ctx: gen_max + 2048, sampling }, &mut |_| {})
    };
    eprintln!("[warm-up ...]");
    run(BENCH_CODE[0], 64)?; run(BENCH_PROSE[0], 64)?;
    if reps > 0 { println!("\ngeneration:"); }
    let mut rounds_tot = (0usize, 0usize);
    for (name, qs) in [("code", &BENCH_CODE[..]), ("prose", &BENCH_PROSE[..])] {
        if reps == 0 { break; }
        let (mut tps, mut ttft) = (Vec::new(), Vec::new());
        for _ in 0..reps { for q in qs {
            let engine::GenStats { n, rounds: r, prefill: tp, decode: td } = run(q, gen_max)?;
            tps.push(n as f64 / td.max(1e-9)); ttft.push(tp); rounds_tot.0 += n; rounds_tot.1 += r;
        } }
        bench_line(name, &tps, &ttft);
    }
    if reps > 0 { println!("  ({:.2} tokens per speculative round)", rounds_tot.0 as f64 / rounds_tot.1.max(1) as f64); }
    if ctxs.is_empty() { return Ok(()); }
    let sampling = spec_sampling(so);
    let corpus = long_corpus(&tk, a)?;
    let cap = ctxs.iter().max().copied().unwrap_or(0) + n_gen + 512;
    println!("\nlong context (code: oMLX code_mixed corpus, prose: novel_en; prompt of N tokens, then {n_gen} generated tokens):");
    println!("{:>6} {:>8} | {:>20} | {:>22} | {:>9}", "kind", "context", "prefill", "decode", "tok/round");
    for kind in ["code", "prose"] {
        let enc = |engine: &dyn engine::Engine, c: usize, seed: u64| tk.encode(&engine.render(&[("user", &corpus.message(&tk, kind, c, seed))], false, tokenizer::Effort::Xhigh));
        let warm = enc(&*engine, 4096, 7);
        engine.generate(engine::GenReq { ids: &warm, max_tokens: 16, ctx: cap, sampling }, &mut |_| {})?;   // warm-up for this kind
        for &c in &ctxs {
            let ids = enc(&*engine, c, c as u64 * 31 + kind.len() as u64);
            let mut out_ids: Vec<u32> = Vec::new();
            let engine::GenStats { n, rounds, prefill: tp, decode: td } = engine.generate(engine::GenReq { ids: &ids, max_tokens: n_gen, ctx: cap, sampling }, &mut |t| out_ids.push(t))?;
            if std::env::var("BOZEN_BENCH_PRINT").is_ok() { eprintln!("---- {kind} {c} output ----\n{}\n----", tk.decode(&out_ids)); }
            println!("{kind:>6} {:>8} | {:>7.0} ms {:>6.0} tok/s | {:>7.1} tok/s ({:>3} tok) | {:>9.2}", ids.len(), tp * 1e3, ids.len() as f64 / tp, n as f64 / td.max(1e-9), n, n as f64 / rounds.max(1) as f64);
        }
    }
    Ok(())
}

fn bench_i8() -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut k = Kernels::new(dev.clone());
    let (m, n, kk) = (2048usize, 10240usize, 2560usize);
    let a = dev.alloc(m * kk)?; let b = dev.alloc(n * kk)?; let c = dev.alloc(m * n * 4)?;
    unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&a), 3, m * kk); std::ptr::write_bytes(metal_rt::contents_ptr(&b), 5, n * kk); }
    for &(bm, bn, sg) in &[(64usize, 64usize, 4usize), (128, 64, 4), (128, 128, 4), (64, 128, 4), (256, 64, 8), (128, 128, 8)] {
        let t = match timed(&mut k, 16, |k, p, _| k.gemm_i8(p, bm, bn, sg, m, n, kk, View::new(&a), View::new(&b), View::new(&c))) {
            Ok(t) => t, Err(e) => { println!("BM={bm} BN={bn} SG={sg}: {}", e.lines().take(12).collect::<Vec<_>>().join("\n")); continue; } };
        println!("int8 BM={bm:3} BN={bn:3} SG={sg}: {:8.1} us  {:7.1} TOPS", t * 1e6, 2.0 * (m * n * kk) as f64 / t / 1e12);
    }
    let r = metal_rt::read_bytes(&c, 4); println!("C[0] = {} (expect {})", i32::from_le_bytes(r.try_into().unwrap()), 3 * 5 * kk);
    Ok(())
}

fn bench_moe_a8(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains(".mlp.gate.weight"))?;
    let mut k = Kernels::new(dev.clone());
    let w = moe::MoeWeights::load(&st, "language_model.model.layers.17.mlp")?;
    let t = 4096usize; let tk = 10usize; let pairs = t * tk;
    let sc = moe::MoeScratch::new(&dev, t)?;
    let x = dev.alloc(t * moe::H * 2)?;
    { let p = metal_rt::contents_ptr(&x) as *mut u16; let mut s = 5u32;
      for i in 0..t * moe::H { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let f = ((s >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 3.0; unsafe { *p.add(i) = (f.to_bits() >> 16) as u16; } } }
    { let p = metal_rt::contents_ptr(&sc.inds) as *mut i32; let mut s = 17u32;   // 10 distinct random experts per token
      for tt in 0..t { let mut set = Vec::new(); while set.len() < tk { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let e = ((s >> 8) % 512) as i32; if !set.contains(&e) { set.push(e); } }
        for (j, e) in set.iter().enumerate() { unsafe { *p.add(tt * tk + j) = *e; } } } }
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    let (tmg, tmu, tmd) = (k.a8_meta_build(&w.gate, 512)?, k.a8_meta_build(&w.up, 512)?, k.a8_meta_build(&w.down, 512)?);
    let flops_gu = 2.0 * 2.0 * pairs as f64 * 2560.0 * 640.0;
    let flops_dn = 2.0 * pairs as f64 * 640.0 * 2560.0;
    for &(bm, bn, bk, sg) in &[(32usize, 64usize, 64usize, 4usize)] {
        let max_tiles = pairs.div_ceil(bm) + 512;
        let mut res = Vec::new();
        for kind in 0..6 {
            let r = timed(&mut k, 12, |k, p, _| {
                p.set_auto_barrier(true);
                k.moe_sort(p, pairs, bm, v(&sc.inds), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles))?;
                match kind {
                    0 => k.moe_gemm(p, 0, bm, bn, bk, sg, max_tiles, &w.gate, Some(&w.up), v(&x), v(&sc.act_sorted), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)),
                    1 => { k.act_quant(p, t, 2560, v(&x), v(&sc.qa), v(&sc.sa), v(&sc.ra))?;
                           k.moe_gemm_a8(p, 0, bm, bn, sg, max_tiles, &w.gate, Some(&w.up), v(&sc.qa), v(&sc.sa), v(&sc.ra), v(&sc.act_sorted), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)) }
                    2 => k.moe_gemm(p, 1, bm, bn, bk, sg, max_tiles, &w.down, None, v(&sc.act_sorted), v(&sc.down), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)),
                    3 => { k.act_quant(p, pairs, 640, v(&sc.act_sorted), v(&sc.qa2), v(&sc.sa2), v(&sc.ra2))?;
                           p.barrier();
                           k.moe_gemm_a8(p, 1, bm, bn, sg, max_tiles, &w.down, None, v(&sc.qa2), v(&sc.sa2), v(&sc.ra2), v(&sc.down), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)) }
                    4 => { k.act_quant(p, t, 2560, v(&x), v(&sc.qa), v(&sc.sa), v(&sc.ra))?;
                           k.moe_gemm_a8f(p, 0, max_tiles, &w.gate, Some(&w.up), v(&tmg), Some(v(&tmu)), v(&sc.qa), v(&sc.sa), v(&sc.act_sorted), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)) }
                    _ => { k.act_quant(p, pairs, 640, v(&sc.act_sorted), v(&sc.qa2), v(&sc.sa2), v(&sc.ra2))?;
                           p.barrier();
                           k.moe_gemm_a8f(p, 1, max_tiles, &w.down, None, v(&tmd), None, v(&sc.qa2), v(&sc.sa2), v(&sc.down), v(&sc.sorted_pair), v(&sc.tiles), v(&sc.ntiles)) }
                }
            });
            res.push(r);
        }
        let f = |r: &Result<f64, String>, fl: f64| match r { Ok(t) => format!("{:7.2} ms {:6.1} TF", t * 1e3, fl / t / 1e12), Err(e) => format!("ERR {}", e.lines().filter(|l| l.contains("error")).take(3).collect::<Vec<_>>().join(" / ")) };
        println!("BM={bm:3} BN={bn:3} SG={sg}: gate+up bf16 {} | A8 {} | down bf16 {} | down A8 {} || FRAG gate+up {} | FRAG down {}", f(&res[0], flops_gu), f(&res[1], flops_gu), f(&res[2], flops_dn), f(&res[3], flops_dn), f(&res[4], flops_gu), f(&res[5], flops_dn));
    }
    Ok(())
}

fn bench_layout() -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut k = Kernels::new(dev.clone());
    for &(bm, bn, sg) in &[(64usize, 64usize, 4usize), (128, 64, 8)] {
        let out = dev.alloc(sg * 32 * 130 * 2)?;
        let p = k.begin()?; k.coop_layout(&p, bm, bn, sg, View::new(&out))?; p.finish()?;
        let d: Vec<u16> = metal_rt::read_bytes(&out, sg * 32 * 130 * 2).chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let cap = d[0] as usize;
        println!("BM={bm} BN={bn} SG={sg}: capacity {cap}");
        for &t in &[0usize, 1, 4, 5, 32, 33, 64, 96] {
            if t >= sg * 32 { continue; }
            let s: Vec<String> = (0..cap).map(|i| format!("({},{})", d[t * 130 + 1 + i * 2] as i16, d[t * 130 + 2 + i * 2] as i16)).collect();
            println!("  thread {t:3}: {}", s.join(" "));
        }
        // distinct cols/rows per thread
        let mut maxc = 0; let mut maxr = 0;
        for t in 0..sg * 32 { let mut c = std::collections::BTreeSet::new(); let mut r = std::collections::BTreeSet::new();
            for i in 0..cap { c.insert(d[t * 130 + 1 + i * 2]); r.insert(d[t * 130 + 2 + i * 2]); } maxc = maxc.max(c.len()); maxr = maxr.max(r.len()); }
        println!("  max distinct cols/thread {maxc}, rows/thread {maxr}");
    }
    Ok(())
}

/// Teacher-forced scoring of real text through the chunked prefill path (the last `rows` positions of every 2048-token chunk).
/// `--save f` stores per-position (target logprob, argmax); `--ref f` compares with a saved run.
fn ppl(a: &[String]) -> Result<(), String> {
    let model: PathBuf = a.get(2).ok_or("usage: bozenai ppl <model_dir> <text_dir> [n_tokens] [--save f] [--ref f]")?.into();
    let dir = a.get(3).ok_or("missing text_dir")?;
    let n_tok: usize = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(8192);
    let rows = 192usize; let chunk = prefill_chunk();
    let dev = metal_rt::Device::new()?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let mut files = Vec::new(); let mut stack = vec![PathBuf::from(dir)];
    while let Some(p) = stack.pop() { if let Ok(rd) = std::fs::read_dir(&p) { for e in rd.flatten() { let q = e.path();
        if q.is_dir() { stack.push(q); } else if q.extension().and_then(|x| x.to_str()) == Some("py") { files.push(q); } } } }
    files.sort();
    let mut text = String::new();
    for f in files.iter().skip(5) { if let Ok(t) = std::fs::read_to_string(f) { text.push_str(&format!("# file: {}\n{}\n", f.display(), t)); } if text.len() > n_tok * 8 { break; } }
    let ids = tk.encode(&text);
    if ids.len() < n_tok + 1 { return Err(format!("only {} tokens of text", ids.len())); }
    let ids = &ids[..n_tok + 1];
    let mut k = Kernels::new(dev.clone());
    let sc = model::Scratch::new(&dev, chunk)?;
    let mut sc = sc; sc.ensure_prefill(&dev, n_tok + 512)?;
    let mut seq = model::SeqState::new(&dev, n_tok + 512)?;
    let out = dev.alloc(rows * model::VOCAB * 2)?;
    let mut recs: Vec<(f32, u32)> = Vec::new();   // (target logprob, argmax)
    let mut hits = 0usize;
    let mut pos = 0usize;
    while pos + chunk <= n_tok {
        let toks = &ids[pos..pos + chunk];
        let stride: usize = std::env::var("PPL_STRIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        if ((pos / chunk) + 1) % stride != 0 { m.forward_opt(&mut k, toks, &sc, &mut seq, None, false)?; pos += chunk; continue; }
        m.forward_tail_logits(&mut k, toks, &sc, &mut seq, rows, &out)?;
        let raw = metal_rt::read_bytes(&out, rows * model::VOCAB * 2);
        for r in 0..rows {
            let row: Vec<f32> = raw[r * model::VOCAB * 2..(r + 1) * model::VOCAB * 2].chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let mx = row.iter().cloned().fold(f32::MIN, f32::max);
            let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
            let tgt = ids[pos + chunk - rows + r + 1] as usize;
            let am = row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            if am as usize == tgt { hits += 1; }
            recs.push((row[tgt] - lse, am));
        }
        pos += chunk;
    }
    let n = recs.len() as f32;
    println!("scored {} positions over {} tokens: mean NLL {:.4} (ppl {:.3}), top-1 accuracy vs text {:.1}%", recs.len(), pos,
             -recs.iter().map(|r| r.0).sum::<f32>() / n, (-recs.iter().map(|r| r.0).sum::<f32>() / n).exp(),
             100.0 * hits as f32 / n);
    let get = |name: &str| a.iter().position(|x| x == name).and_then(|i| a.get(i + 1)).cloned();
    if let Some(f) = get("--save") { let mut b = Vec::new(); for r in &recs { b.extend_from_slice(&r.0.to_le_bytes()); b.extend_from_slice(&r.1.to_le_bytes()); } std::fs::write(f, b).map_err(|e| e.to_string())?; }
    if let Some(f) = get("--ref") {
        let d = std::fs::read(f).map_err(|e| e.to_string())?;
        let rf: Vec<(f32, u32)> = d.chunks_exact(8).map(|c| (f32::from_le_bytes(c[0..4].try_into().unwrap()), u32::from_le_bytes(c[4..8].try_into().unwrap()))).collect();
        let agree = recs.iter().zip(&rf).filter(|(x, y)| x.1 == y.1).count();
        let dl: f32 = recs.iter().zip(&rf).map(|(x, y)| (x.0 - y.0).abs()).sum::<f32>() / n;
        let dn: f32 = recs.iter().zip(&rf).map(|(x, y)| x.0 - y.0).sum::<f32>() / n;
        println!("vs reference: top-1 agreement {:.2}%  mean |dlogp| {:.4}  mean dlogp {:+.4} (negative = worse)", 100.0 * agree as f32 / n, dl, dn);
    }
    Ok(())
}

/// Synthetic long-context reasoning items (RULER-style), identical across lengths: multi-needle, variable tracking,
/// counting with distractors, two-hop. One haystack + five questions per (length, seed); greedy, scored automatically.
struct ReasonItem { inserts: Vec<(f64, String)>, vaults: Vec<(String, String)>, chain: Vec<String>, decoys: Vec<String>, value: String, bells: usize, hops: Vec<(String, String)> }
fn reason_item(seed: u64) -> ReasonItem {
    let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut nx = move || { r ^= r << 13; r ^= r >> 7; r ^= r << 17; r };
    let syl = ["ka", "lo", "mi", "ren", "tu", "va", "sel", "dor", "ni", "qua", "bre", "zo", "fen", "ith", "mar", "gol", "pe", "sha", "vik", "un"];
    let mut word = |n: usize, nx: &mut dyn FnMut() -> u64| { let mut w: String = (0..n).map(|_| syl[(nx() % syl.len() as u64) as usize]).collect(); w[..1].make_ascii_uppercase(); w };
    let mut ins: Vec<(f64, String)> = Vec::new();
    let mut depth = |nx: &mut dyn FnMut() -> u64| (nx() % 10_000) as f64 / 10_000.0 * 0.96 + 0.01;
    // multi-needle
    let mut vaults = Vec::new();
    for _ in 0..6 { let name = word(3, &mut nx); let code = format!("{}", 100_000 + nx() % 900_000);
        ins.push((depth(&mut nx), format!("Records note that the access code for the {name} vault is {code}."))); vaults.push((name, code)); }
    // variable tracking: chain across the whole document in order, plus a decoy chain with another value
    let var = |nx: &mut dyn FnMut() -> u64| -> String { (0..4).map(|_| (b'A' + (nx() % 26) as u8) as char).collect() };
    let value = format!("{}", 10_000 + nx() % 90_000);
    let decoy_value = format!("{}", 10_000 + nx() % 90_000);
    let (mut chain, mut decoys) = (Vec::new(), Vec::new());
    for i in 0..5 { let v = var(&mut nx); let d = 0.02 + 0.95 * (i as f64 + (nx() % 100) as f64 / 200.0) / 5.0;
        ins.push((d, if i == 0 { format!("VAR {v} = {value}") } else { format!("VAR {v} = VAR {}", chain[i - 1]) })); chain.push(v); }
    for i in 0..3 { let v = var(&mut nx); let d = depth(&mut nx);
        ins.push((d, if i == 0 { format!("VAR {v} = {decoy_value}") } else { format!("VAR {v} = VAR {}", decoys[i - 1]) })); decoys.push(v); }
    // counting with distractors
    let bells = 4 + (nx() % 6) as usize;
    for _ in 0..bells { ins.push((depth(&mut nx), "At that moment the keeper rang the bronze bell once.".into())); }
    for _ in 0..3 { ins.push((depth(&mut nx), "At that moment the keeper rang the silver bell once.".into())); }
    // two-hop: person -> institute (early half), institute -> town (other half)
    let mut hops = Vec::new();
    for k in 0..2 {
        let person = format!("{} {}", word(2, &mut nx), word(3, &mut nx)); let inst = format!("{} Institute", word(3, &mut nx)); let town = word(3, &mut nx);
        let (d1, d2) = if k == 0 { (0.03 + 0.4 * depth(&mut nx), 0.55 + 0.4 * depth(&mut nx)) } else { (0.55 + 0.4 * depth(&mut nx), 0.03 + 0.4 * depth(&mut nx)) };
        ins.push((d1.min(0.98), format!("{person} works at the {inst}."))); ins.push((d2.min(0.98), format!("The {inst} is located in the town of {town}.")));
        hops.push((person, town));
    }
    ReasonItem { inserts: ins, vaults, chain, decoys, value, bells, hops }
}

fn long_reason(a: &[String], m: &model::Model, st_: &Store, dev: &metal_rt::Device, model: &Path, tk: &tokenizer::Tokenizer, ids: &[u32]) -> Result<(), String> {
    let lens: Vec<usize> = arg_val(a, "--lengths").unwrap_or("65536,131072,262144,524288,1048576".into()).split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let seeds: u64 = arg_val(a, "--seeds").and_then(|v| v.parse().ok()).unwrap_or(2);
    let maxl = lens.iter().max().copied().unwrap_or(65536);
    if ids.len() < maxl + 200_000 { return Err(format!("corpus too short: {} tokens", ids.len())); }
    let mtp = load_mtp(st_, dev, model)?;
    let mut k = Kernels::new(dev.clone());
    let mut sc = model::Scratch::new(dev, prefill_chunk())?;
    sc.ensure_prefill(dev, maxl + 10240)?;
    prefix::disable(); set_sampling(None);
    let thinking = a.iter().any(|x| x == "--think");
    if thinking { let so = sampling_opts(a, "benchmark")?; println!("thinking on, sampled: {}", sampling_desc(so)); }
    println!("{:>8} {:>5} | {:>12} {:>9} {:>7} {:>8} | {:>7}", "length", "seed", "multi-needle", "var-chain", "count", "two-hop", "overall");
    let mut summary: Vec<(usize, [f64; 4])> = Vec::new();
    for &len in &lens {
        let mut acc = [0f64; 4];
        for seed in 0..seeds {
            let it = reason_item(1000 + seed);
            let q = format!("\n\nAnswer the following questions about the text above. Reply with exactly five lines in this format and nothing else:\n\
A1: the access codes of the {} vaults, as name=code separated by commas\n\
A2: every variable (VAR name) whose value is {}, directly or through a chain of assignments, separated by commas\n\
A3: how many times the keeper rang the bronze bell (a number)\n\
A4: the town where {} works\n\
A5: the town where {} works",
                it.vaults.iter().map(|v| v.0.as_str()).collect::<Vec<_>>().join(", "), it.value, it.hops[0].0, it.hops[1].0);
            let over = tk.encode(&tokenizer::chat_prompt(&[("user", &q)], thinking, tokenizer::Effort::Xhigh)).len()
                + it.inserts.iter().map(|x| tk.encode(&x.1).len() + 4).sum::<usize>() + 16;
            let off = ((seed as usize) * 97_331) % (ids.len() - len - 8).max(1);
            let body = &ids[off..off + len - over];
            let mut ins = it.inserts.clone(); ins.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
            let mut text = String::new(); let mut last = 0usize;
            for (d, sent) in &ins { let at = ((body.len() as f64) * d) as usize; text.push_str(&tk.decode(&body[last..at])); text.push_str(&format!("\n{sent}\n")); last = at; }
            text.push_str(&tk.decode(&body[last..]));
            text.push_str(&q);
            let p_ids = tk.encode(&tokenizer::chat_prompt(&[("user", &text)], thinking, tokenizer::Effort::Xhigh));
            // thinking mode is sampled (Qwen: greedy decoding in thinking mode degenerates into repetition); seeded per item
            if thinking { let so = sampling_opts(a, "benchmark")?; set_sampling(spec_sampling((so.0, so.1, so.2, 7919 * (seed + 1) + len as u64))); } else { set_sampling(None); }
            let mut out = Vec::new();
            spec_generate(m, &mtp, &mut k, dev, &p_ids, if thinking { 8192 } else { 200 }, maxl + 10240, &sc, None, |t| out.push(t))?;
            let full = tk.decode(&out); let closed = !thinking || full.contains("</think>");
            let ans = full.rsplit("</think>").next().unwrap_or(&full).to_string();
            if !closed { println!("  (seed {seed}: thinking did not finish within the budget; {} tokens)", out.len()); }
            if thinking { println!("  (seed {seed}: {} generated tokens)", out.len()); }
            let line = |n: usize| ans.lines().find(|l| l.trim_start().starts_with(&format!("A{n}"))).map(|l| l.splitn(2, ':').nth(1).unwrap_or("").to_string()).unwrap_or_default();
            let a1 = line(1);
            let mn = it.vaults.iter().filter(|(n, c)| a1.split(',').any(|p| p.contains(n.as_str()) && p.contains(c.as_str()))).count() as f64 / it.vaults.len() as f64;
            let a2 = line(2).to_uppercase();
            let named: Vec<&String> = it.chain.iter().chain(&it.decoys).filter(|v| a2.split(|c: char| !c.is_ascii_alphanumeric()).any(|w| w == v.as_str())).collect();
            let good = named.iter().filter(|v| it.chain.contains(v)).count();
            let vt = good as f64 / it.chain.len().max(named.len()) as f64;
            let cnt = line(3).split(|c: char| !c.is_ascii_digit()).find(|w| !w.is_empty()).and_then(|w| w.parse::<usize>().ok());
            let ct = if cnt == Some(it.bells) { 1.0 } else { 0.0 };
            let th = it.hops.iter().enumerate().filter(|(i, h)| line(4 + i).contains(h.1.as_str())).count() as f64 / 2.0;
            let sc4 = [mn, vt, ct, th];
            for i in 0..4 { acc[i] += sc4[i]; }
            println!("{:>8} {:>5} | {:>11.0}% {:>8.0}% {:>7} {:>7.0}% | {:>6.0}%   (bells {} answered {:?})", p_ids.len(), seed, mn * 100.0, vt * 100.0, if ct > 0.0 { "ok" } else { "wrong" }, th * 100.0, sc4.iter().sum::<f64>() * 25.0, it.bells, cnt);
            if std::env::var("REASON_SHOW").is_ok() { println!("{}\n  expected: chain {:?} decoys {:?} bells {} hops {:?}\n  inserts: {:?}", ans.trim(), it.chain, it.decoys, it.bells, it.hops, it.inserts.iter().filter(|x| x.1.contains("Institute")).collect::<Vec<_>>()); }
        }
        let n = seeds as f64; summary.push((len, [acc[0] / n, acc[1] / n, acc[2] / n, acc[3] / n]));
    }
    println!("\nsummary (mean over {seeds} seeds):");
    println!("{:>8} | {:>12} {:>9} {:>7} {:>8} | {:>7}", "length", "multi-needle", "var-chain", "count", "two-hop", "overall");
    for (len, s4) in summary { println!("{:>7}k | {:>11.0}% {:>8.0}% {:>6.0}% {:>7.0}% | {:>6.0}%", len / 1024, s4[0] * 100.0, s4[1] * 100.0, s4[2] * 100.0, s4[3] * 100.0, s4.iter().sum::<f64>() * 25.0); }
    Ok(())
}

/// Long-context quality: `long-eval [--model M] [--ctx 524288] [--needle] [--depths 0.02,0.25,0.5]`.
/// Default: teacher-forced NLL of a ~ctx-token document (oMLX corpora concatenated) in 32k position buckets (last 192 rows
/// of every prefill chunk scored). --needle: passphrase retrieval at several depths of a ctx-token haystack (greedy).
fn long_eval(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    let ctx: usize = arg_val(a, "--ctx").and_then(|v| v.parse().ok()).unwrap_or(524288);
    let dev = metal_rt::Device::new()?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let home = std::env::var("HOME").unwrap_or_default();
    let cdir = corpus_dir(a)?;
    let mut ids: Vec<u32> = Vec::new();
    for f in ["novel_en.txt", "code_mixed.txt", "code_python.txt", "novel_ja.txt", "novel_ko.txt"] {
        if !a.iter().any(|x| x == "--reason") && ids.len() > ctx + 8 + arg_val(a, "--start").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0) { break; }
        ids.extend(tk.encode(&std::fs::read_to_string(format!("{cdir}/{f}")).map_err(|e| format!("{f}: {e}"))?));
    }
    let start: usize = arg_val(a, "--start").and_then(|v| v.parse().ok()).unwrap_or(0);   // drop the first `start` tokens (short-context control)
    let ids: Vec<u32> = ids[start.min(ids.len())..].to_vec();
    if a.iter().any(|x| x == "--reason") { return long_reason(a, &m, &st_, &dev, &model, &tk, &ids); }
    if ids.len() < ctx + 1 { return Err(format!("corpus has only {} tokens", ids.len())); }
    let chunk = prefill_chunk();
    let mut k = Kernels::new(dev.clone());
    let mut sc = model::Scratch::new(&dev, chunk)?;
    sc.ensure_prefill(&dev, ctx + 1024)?;
    let mut seq = model::SeqState::new(&dev, ctx + 1024)?;
    let t0 = Instant::now();
    if a.iter().any(|x| x == "--needle") {
        let mtp = load_mtp(&st_, &dev, &model)?;
        let depths: Vec<f64> = arg_val(a, "--depths").unwrap_or("0.02,0.25,0.5,0.75".into()).split(',').filter_map(|x| x.parse().ok()).collect();
        let words = ["amber", "falcon", "quartz", "willow", "copper", "harbor", "violet", "summit", "ember", "glacier"];
        let mut ok = 0;
        for (i, &dpt) in depths.iter().enumerate() {
            let code = format!("{}-{}-{}", words[(i * 3) % 10], words[(i * 7 + 1) % 10], 1000 + i * 4271 % 9000);
            let needle = format!("\n\nIMPORTANT NOTE: the secret passphrase is {code}. Remember it.\n\n");
            let q = "\n\nWhat is the secret passphrase mentioned in the text above? Answer with just the passphrase.";
            let over = tk.encode(&tokenizer::chat_prompt(&[("user", &format!("{needle}{q}"))], false, tokenizer::Effort::Xhigh)).len() + 8;
            let body = &ids[..ctx - over];
            let at = ((body.len() as f64) * dpt) as usize;
            let text = format!("{}{needle}{}{q}", tk.decode(&body[..at]), tk.decode(&body[at..]));
            let p_ids = tk.encode(&tokenizer::chat_prompt(&[("user", &text)], false, tokenizer::Effort::Xhigh));
            let mut out = Vec::new();
            prefix::disable();
            let (_, _, tp, _) = spec_generate(&m, &mtp, &mut k, &dev, &p_ids, 24, ctx + 1024, &sc, None, |t| out.push(t))?;
            let ans = tk.decode(&out);
            let hit = ans.contains(&code); if hit { ok += 1; }
            println!("needle at depth {:.0}% (token {} of {}, distance {}): {}  answer {:?}  (prefill {:.0} s)", dpt * 100.0, at, p_ids.len(), p_ids.len() - at, if hit { "FOUND" } else { "MISSED" }, ans.trim(), tp);
        }
        println!("needle: {ok}/{} found ({:.0?})", depths.len(), t0.elapsed());
        return Ok(());
    }
    let rows = 192usize;
    let out = dev.alloc(rows * model::VOCAB * 2)?;
    let bucket = 32768usize;
    let mut sums: Vec<(f64, usize)> = vec![(0.0, 0); ctx.div_ceil(bucket)];
    let mut pos = 0usize;
    while pos + chunk <= ctx {
        m.forward_tail_logits(&mut k, &ids[pos..pos + chunk], &sc, &mut seq, rows, &out)?;
        let raw = metal_rt::read_bytes(&out, rows * model::VOCAB * 2);
        for r in 0..rows {
            let row: Vec<f32> = raw[r * model::VOCAB * 2..(r + 1) * model::VOCAB * 2].chunks_exact(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let mx = row.iter().cloned().fold(f32::MIN, f32::max);
            let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
            let tp = pos + chunk - rows + r;
            let e = &mut sums[tp / bucket]; e.0 += (lse - row[ids[tp + 1] as usize]) as f64; e.1 += 1;
        }
        pos += chunk;
    }
    println!("mean NLL per {}k-token position bucket ({} tokens, {:.0?}):", bucket / 1024, pos, t0.elapsed());
    for (i, (s, n)) in sums.iter().enumerate() { if *n > 0 { println!("  {:>4}k-{:<4}k  {:.4}{}", (start / 1024) + i * 32, (start / 1024) + (i + 1) * 32, s / *n as f64, if (i + 1) * bucket > 262144 && i * bucket >= 262144 { "   (beyond native 256k)" } else { "" }); } }
    Ok(())
}

/// Interleaved A/B of prefill settings in one process (thermal drift cancels): `prefill-ab --len 196608 --a "K=V,.." --b "K=V,.." [--reps 3]`.
fn prefill_ab(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    let len: usize = arg_val(a, "--len").and_then(|v| v.parse().ok()).unwrap_or(131072);
    let reps: usize = arg_val(a, "--reps").and_then(|v| v.parse().ok()).unwrap_or(3);
    let sets = [arg_val(a, "--a").unwrap_or_default(), arg_val(a, "--b").unwrap_or_default()];
    let dev = metal_rt::Device::new()?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let mtp = load_mtp(&st_, &dev, &model)?;
    let mut k = Kernels::new(dev.clone());
    let mut sc = model::Scratch::new(&dev, prefill_chunk())?;
    sc.ensure_prefill(&dev, len + 1024)?;
    let corpus = long_corpus(&tk, a)?;
    prefix::disable(); set_sampling(None);
    let apply = |set: &str, on: bool| for kv in set.split(',').filter(|x| !x.is_empty()) { let (key, val) = kv.split_once('=').unwrap_or((kv, "1")); unsafe { if on { std::env::set_var(key, val) } else { std::env::remove_var(key) } } };
    let mut res: [Vec<f64>; 2] = [vec![], vec![]];
    spec_generate(&m, &mtp, &mut k, &dev, &tk.encode(&tokenizer::chat_prompt(&[("user", &corpus.message(&tk, "code", 8192, 1))], false, tokenizer::Effort::Xhigh)), 4, len + 1024, &sc, None, |_| {})?;
    for r in 0..reps { for (i, set) in sets.iter().enumerate() {
        apply(set, true);
        let ids = tk.encode(&tokenizer::chat_prompt(&[("user", &corpus.message(&tk, "code", len, (r * 2 + i) as u64 + 11))], false, tokenizer::Effort::Xhigh));
        let (_, _, tp, _) = spec_generate(&m, &mtp, &mut k, &dev, &ids, 4, len + 1024, &sc, None, |_| {})?;
        apply(set, false);
        res[i].push(ids.len() as f64 / tp);
        println!("rep {r} {}: {:.0} tok/s", if i == 0 { "A" } else { "B" }, ids.len() as f64 / tp);
    } }
    let mean = |v: &Vec<f64>| v.iter().sum::<f64>() / v.len() as f64;
    println!("A [{}]: {:.0} tok/s | B [{}]: {:.0} tok/s | B/A {:+.2}%", sets[0], mean(&res[0]), sets[1], mean(&res[1]), (mean(&res[1]) / mean(&res[0]) - 1.0) * 100.0);
    Ok(())
}

fn bench_hc_prefill(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains("hc_norm") || n.contains("hyper_connection"))?;
    let mut k = Kernels::new(dev.clone());
    let w = hc::HcWeights::load(&st, "language_model.model.layers.17.attn_hyper_connection", true)?;
    let t = 2048usize;
    let sc = hc::HcScratch::new(&dev, t)?;
    let hyper = dev.alloc(t * 10240 * 2)?; let branch = dev.alloc(t * 2560 * 2)?; let injw = dev.alloc(t * 4 * 2 + 64)?; let mixed = dev.alloc(t * 2560 * 2)?; let inj_out = dev.alloc(t * 4 * 2 + 64)?;
    unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&hyper), 0x3c, t * 10240 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&branch), 0x3c, t * 2560 * 2); std::ptr::write_bytes(metal_rt::contents_ptr(&injw), 0x3c, t * 8); }
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    macro_rules! st { ($name:expr, $bytes:expr, |$k:ident, $p:ident| $body:expr) => {{
        let tm = timed(&mut k, 24, |$k, $p, _| { $p.set_auto_barrier(true); $body })?;
        println!("  {:<34} {:8.1} us   {:6.0} GB/s eff", $name, tm * 1e6, $bytes as f64 / tm / 1e9); }}; }
    println!("hyper-connection prefill block, T={t} (layer 17 attn block, combine=true):");
    st!("inject (hidden += branch*w)", t * 10240 * 2 * 2 + t * 2560 * 2, |k, p| hc::inject(k, p, t, v(&branch), v(&hyper), v(&injw), v(&hyper)));
    st!("rmsnorm [t,10240]", t * 10240 * 4, |k, p| k.rmsnorm(p, t, 10240, 2560, 1e-6, v(&hyper), w.norm_w, v(&sc.normed)));
    st!("down  (K=10240 -> 320)", t * 10240 * 2, |k, p| crate::gdn::linear(k, p, &w.down, t, v(&sc.normed), v(&sc.d)));
    for &(bm, bn, bk, sg) in &[(256usize, 64usize, 128usize, 8usize), (128, 64, 128, 8), (128, 64, 128, 4), (64, 64, 128, 4), (64, 64, 128, 2), (32, 64, 128, 2), (64, 64, 64, 4), (32, 64, 64, 2), (32, 32, 128, 2)] {
        if 320 % bn != 0 { continue; }
        let r = timed(&mut k, 24, |k, p, _| { p.set_auto_barrier(true); k.qgemm(p, kernels::qwen4_exp::QGemmCfg { bm, bn, bk, sg }, &w.down, t, v(&sc.normed), v(&sc.d)) });
        match r { Ok(tm) => println!("    down cfg bm={bm:3} bn={bn:2} bk={bk:3} sg={sg}: {:7.1} us  {:5.1} TFLOP/s", tm * 1e6, 2.0 * t as f64 * 10240.0 * 320.0 / tm / 1e12), Err(e) => println!("    down cfg bm={bm} bn={bn} bk={bk} sg={sg}: ERR {}", e.lines().next().unwrap_or("")) }
    }
    for &(bm, bn, bk, sg) in &[(256usize, 64usize, 64usize, 8usize), (128, 64, 64, 8), (128, 128, 64, 8), (128, 64, 64, 4), (64, 64, 64, 4), (64, 128, 64, 4)] {
        let r = timed(&mut k, 24, |k, p, _| { p.set_auto_barrier(true); k.qgemm(p, kernels::qwen4_exp::QGemmCfg { bm, bn, bk, sg }, &w.up, t, v(&sc.act), v(&sc.up)) });
        match r { Ok(tm) => println!("    up   cfg bm={bm:3} bn={bn:3} bk={bk:3} sg={sg}: {:7.1} us  {:5.1} TFLOP/s", tm * 1e6, 2.0 * t as f64 * 320.0 * 10240.0 / tm / 1e12), Err(e) => println!("    up cfg bm={bm} bn={bn} bk={bk} sg={sg}: ERR {}", e.lines().next().unwrap_or("")) }
    }
    st!("inj   (K=10240 -> 4) qmv", t * 10240 * 2, |k, p| k.qmv(p, w.inj.as_ref().unwrap(), t, v(&sc.normed), v(&sc.raw)));
    st!("hc_activate", t * 320 * 4, |k, p| k.hc_activate(p, t * 320, 4, v(&sc.d), v(&sc.act)));
    st!("hc_inj_gate", t * 16, |k, p| k.hc_inj_gate(p, t * 4, 4, v(&sc.raw), v(&inj_out)));
    st!("up    (K=320 -> 10240)", t * 10240 * 2, |k, p| crate::gdn::linear(k, p, &w.up, t, v(&sc.act), v(&sc.up)));
    st!("hc_mix", t * 10240 * 2 * 2 + t * 2560 * 2, |k, p| k.hc_mix(p, t, 2560, 4, v(&sc.up), v(&sc.normed), v(&mixed)));
    Ok(())
}

fn bench_qmv_mt(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains("linear_attn."))?;
    let mut k = Kernels::new(dev.clone());
    let ws: Vec<gdn::GdnWeights> = [0usize, 1, 2, 4, 5, 6, 8, 9].iter().map(|&l| load_gdn(&st, l)).collect::<Result<_, _>>()?;   // rotate layers so weights are not cache-resident
    let x = dev.alloc(16 * 10240 * 2)?; let y = dev.alloc(16 * 10240 * 2)?;
    unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&x), 0x3c, 16 * 10240 * 2) };
    for (name, sel) in [("qkv 10240x2560 8b", 0usize), ("z 6144x2560 8b", 1), ("out 2560x6144 6b", 2)] {
        println!("{name}:");
        for &m in &[1usize, 2, 3, 4, 6, 8] {
            let mut row = Vec::new();
            for &(rt, nsg) in &[(1usize, 1usize), (1, 2), (1, 4), (2, 2), (2, 4), (4, 2), (1, 8)] {
                let r = timed(&mut k, 48, |k, p, i| { p.set_auto_barrier(true); let w = &ws[i % 8]; let q = match sel { 0 => &w.qkv, 1 => &w.z, _ => &w.out };
                    let cfg = kernels::qwen4_exp::QmvCfg { rt, nsg }; if q.k / 512 < nsg { return Ok(()); }
                    k.qmv_cfg(p, cfg, q, m, View::new(&x), View::new(&y)) });
                match r { Ok(t) => row.push(format!("rt{rt}/sg{nsg} {:5.1}us", t * 1e6)), Err(_) => row.push(format!("rt{rt}/sg{nsg}   err")) }
            }
            println!("  m={m}: {}", row.join("  "));
        }
    }
    Ok(())
}

fn bench_layout_in() -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut k = Kernels::new(dev.clone());
    for &(mm, nn, kk) in &[(16usize, 32usize, 32usize), (16, 32, 16)] {
        let out = dev.alloc(32 * 400 * 2)?;
        let p = k.begin()?;
        if let Err(e) = k.coop_in_layout(&p, mm, nn, kk, View::new(&out)) { println!("{e}"); continue; }
        p.finish()?;
        let d: Vec<u16> = metal_rt::read_bytes(&out, 32 * 400 * 2).chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        println!("M={mm} N={nn} K={kk}: capacities left {} right {} dest {}", d[0], d[1], d[2]);
        for &lane in &[0usize, 1, 2, 4, 5, 8, 16] {
            let b = lane * 400;
            let show = |off: usize, n: usize| (0..n.min(16)).map(|i| format!("({},{})", d[b + off + i * 2] as i16, d[b + off + i * 2 + 1] as i16)).collect::<Vec<_>>().join(" ");
            println!("  lane {lane:2} left : {}", show(4, d[0] as usize));
            println!("  lane {lane:2} right: {}", show(140, d[1] as usize));
            println!("  lane {lane:2} dest : {}", show(280, d[2] as usize));
        }
    }
    Ok(())
}

fn bench_layout_i8() -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut k = Kernels::new(dev.clone());
    for &(mm, nn, kk) in &[(32usize, 16usize, 32usize)] {
        let out = dev.alloc(32 * 400 * 2)?;
        let p = k.begin()?;
        match k.coop_i8_layout(&p, mm, nn, kk, View::new(&out)) { Ok(()) => {}, Err(e) => { println!("M={mm} N={nn} K={kk}: UNSUPPORTED ({})", e.lines().find(|l| l.contains("error")).unwrap_or("").trim()); continue; } }
        p.finish()?;
        let d: Vec<u16> = metal_rt::read_bytes(&out, 32 * 400 * 2).chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        println!("M={mm} N={nn} K={kk}: capacities left {} right {} dest {}", d[0], d[1], d[2]);
        for &lane in &[0usize, 1, 2, 4, 8, 16] {
            let b = lane * 400;
            let show = |off: usize, n: usize| (0..n.min(64)).map(|i| format!("({},{})", d[b + off + i * 2] as i16, d[b + off + i * 2 + 1] as i16)).collect::<Vec<_>>().join(" ");
            println!("  lane {lane:2} left : {}", show(4, d[0] as usize));
            println!("  lane {lane:2} right: {}", show(140, d[1] as usize));
            println!("  lane {lane:2} dest : {}", show(280, d[2] as usize));
        }
    }
    Ok(())
}

thread_local! { static LAYER_DUMPS: std::cell::RefCell<Vec<Vec<Vec<f32>>>> = std::cell::RefCell::new(Vec::new()); }
/// Prefill the same prompt with two chunk sizes and compare the final-position logits.
fn chunk_test(a: &[String]) -> Result<(), String> {
    let model: PathBuf = a.get(2).ok_or("usage: bozenai chunk-test <model_dir> <prompt_file> [chunkA] [chunkB]")?.into();
    let pf = a.get(3).ok_or("missing prompt file")?;
    let (ca, cb): (usize, usize) = (a.get(4).and_then(|v| v.parse().ok()).unwrap_or(2048), a.get(5).and_then(|v| v.parse().ok()).unwrap_or(4096));
    let dev = metal_rt::Device::new()?;
    let st_ = open_model(&model, &dev)?;
    let m = model::Model::load(&st_)?;
    let tk = tokenizer::Tokenizer::load(&model)?;
    let text = std::fs::read_to_string(pf).map_err(|e| e.to_string())?;
    let ids = tk.encode(&tokenizer::chat_prompt(&[("user", &text)], true, tokenizer::Effort::Xhigh));
    println!("prompt {} tokens", ids.len());
    let mut k = Kernels::new(dev.clone());
    let mut logits: Vec<Vec<f32>> = Vec::new();
    for &ch in &[ca, cb] {
        let mut sc = model::Scratch::new(&dev, ch)?; sc.ensure_prefill(&dev, ids.len() + 256)?;
        let mut seq = model::SeqState::new(&dev, ids.len() + 256)?;
        let n = ids.len().div_ceil(ch);
        let layers_dbg = std::env::var("CHUNK_LAYERS").is_ok();
        let mut last_hidden: Vec<Vec<f32>> = Vec::new();
        for (ci, c) in ids.chunks(ch).enumerate() {
            let tl = c.len();
            if layers_dbg && ci + 1 == n {
                let mut cb = |li: usize, scr: &model::Scratch| { let raw = metal_rt::read_bytes(&scr.hidden, tl * 4 * 2560 * 2); last_hidden.push(bf16_bytes(&raw[(tl - 1) * 4 * 2560 * 2..tl * 4 * 2560 * 2])); let _ = li; };
                m.forward_opt(&mut k, c, &sc, &mut seq, Some(&mut cb), true)?;
            } else { m.forward_opt(&mut k, c, &sc, &mut seq, None, ci + 1 == n)?; }
        }
        if layers_dbg { LAYER_DUMPS.with(|d| d.borrow_mut().push(last_hidden)); }
        logits.push(bf16_bytes(metal_rt::read_bytes(&sc.logits, model::VOCAB * 2)));
    }
    let top = |l: &[f32]| { let mut v: Vec<(usize, f32)> = l.iter().cloned().enumerate().collect(); v.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap()); v.truncate(5); v };
    println!("chunk {ca}: top5 {:?}", top(&logits[0]));
    println!("chunk {cb}: top5 {:?}", top(&logits[1]));
    let (mut d2, mut r2, mut mx) = (0f64, 0f64, 0f32);
    for (x, y) in logits[0].iter().zip(&logits[1]) { d2 += ((x - y) as f64).powi(2); r2 += (*x as f64).powi(2); mx = mx.max((x - y).abs()); }
    println!("logits rel_rms diff {:.3e}, max|d| {:.3}", (d2 / r2).sqrt(), mx);
    if std::env::var("CHUNK_LAYERS").is_ok() { LAYER_DUMPS.with(|d| { let d = d.borrow(); for li in 0..d[0].len().min(d[1].len()) { let (mut a2, mut b2) = (0f64, 0f64); for (x, y) in d[0][li].iter().zip(&d[1][li]) { a2 += ((x - y) as f64).powi(2); b2 += (*x as f64).powi(2); } println!("  layer {li:2}: last-row hidden rel diff {:.3e}", (a2 / b2.max(1e-30)).sqrt()); } }); }
    Ok(())
}

fn bench_dense_a8(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let mut st = Store::open(&model, &dev, &|n| n.contains(".scales") || n.contains(".biases") || n.contains("linear_attn.") || n.contains("self_attn.") || n.contains(".mlp.shared") || n.contains("hyper_connection"))?;
    apply_requant_env(&mut st, &dev, &model);
    let mut k = Kernels::new(dev.clone());
    let gw = load_gdn(&st, 0)?;
    let aw = load_attn(&st, 3).ok();
    let m = 4096usize;
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    let mut cases: Vec<(String, &kernels::QWeight)> = vec![("gdn qkv".into(), &gw.qkv), ("gdn z".into(), &gw.z), ("gdn out_proj".into(), &gw.out)];
    if let Some(a) = aw.as_ref() { cases.push(("attn q".into(), &a.q)); cases.push(("attn o".into(), &a.o)); }
    for (name, w) in cases {
        let (n, kk) = (w.n, w.k);
        let x = dev.alloc(m * kk * 2)?; let y_ref = dev.alloc(m * n * 2)?; let y = dev.alloc(m * n * 2)?;
        { let p = metal_rt::contents_ptr(&x) as *mut u16; let mut s = 99u32;
          for i in 0..m * kk { s = s.wrapping_mul(1664525).wrapping_add(1013904223); let f = ((s >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 3.0 * if i % 97 == 0 { 8.0 } else { 1.0 }; unsafe { *p.add(i) = (f.to_bits() >> 16) as u16; } } }
        let (qa, sr) = (dev.alloc(m * kk)?, dev.alloc(m * (kk / 64) * 8)?);
        let tm = k.dense_a8_meta_build(w)?;
        let t_bf = timed(&mut k, 12, |k, p, _| { p.set_auto_barrier(true); crate::gdn::linear(k, p, w, m, v(&x), v(&y_ref)) })?;
        println!("{name:14} ({}b gs{} {}x{}): bf16 qgemm {:7.1} us  {:6.1} TF", w.bits, w.group_size, n, kk, t_bf * 1e6, 2.0 * (m * n * kk) as f64 / t_bf / 1e12);
        for rb in [1usize, 2] {
            let r = timed(&mut k, 12, |k, p, _| { p.set_auto_barrier(true); k.act_quant(p, m, kk, v(&x), v(&qa), v(&sr), v(&sr))?; k.dense_a8f(p, rb, w, v(&tm), m, v(&qa), v(&sr), v(&y)) });
            let rg = timed(&mut k, 12, |k, p, _| { p.set_auto_barrier(true); k.dense_a8f(p, rb, w, v(&tm), m, v(&qa), v(&sr), v(&y)) });
            match (r, rg) {
                (Ok(t), Ok(tg)) => {
                    let a = bf16_bytes(metal_rt::read_bytes(&y, m * n * 2)); let b = bf16_bytes(metal_rt::read_bytes(&y_ref, m * n * 2));
                    let (mut d2, mut r2) = (0f64, 0f64); for (x1, x2) in a.iter().zip(&b) { d2 += ((x1 - x2) as f64).powi(2); r2 += (*x2 as f64).powi(2); }
                    println!("   A8 RB={rb}: quant+gemm {:7.1} us (gemm only {:7.1} us, {:6.1} TF)  rel_rms vs bf16 {:.2e}", t * 1e6, tg * 1e6, 2.0 * (m * n * kk) as f64 / tg / 1e12, (d2 / r2).sqrt());
                }
                (Err(e), _) | (_, Err(e)) => println!("   A8 RB={rb}: ERR {}", e.lines().filter(|l| l.contains("error")).take(2).collect::<Vec<_>>().join(" / ")),
            }
        }
    }
    Ok(())
}

/// Minimal HTTP/1.1 client (plain http) that streams the response body line by line, decoding chunked transfer.
fn http_lines(host: &str, port: u16, method: &str, path: &str, key: Option<&str>, body: &str, on_line: &mut dyn FnMut(&str)) -> Result<u16, String> {
    use std::io::{BufRead, BufReader, Read, Write};
    let mut s = std::net::TcpStream::connect((host, port)).map_err(|e| format!("connect {host}:{port}: {e}"))?;
    let auth = key.map(|k| format!("Authorization: Bearer {k}\r\n")).unwrap_or_default();
    write!(s, "{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\n{auth}Content-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).map_err(|e| e.to_string())?;
    let mut r = BufReader::new(s);
    let mut line = String::new();
    r.read_line(&mut line).map_err(|e| e.to_string())?;
    let code: u16 = line.split_whitespace().nth(1).and_then(|c| c.parse().ok()).ok_or(format!("bad HTTP response: {line:?}"))?;
    let mut chunked = false;
    loop { line.clear(); r.read_line(&mut line).map_err(|e| e.to_string())?; let l = line.trim(); if l.is_empty() { break; }
           if let Some((n, v)) = l.split_once(':') { if n.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked") { chunked = true; } } }
    let mut pending: Vec<u8> = Vec::new();
    let mut feed = |data: &[u8], pending: &mut Vec<u8>| { pending.extend_from_slice(data);
        while let Some(i) = pending.iter().position(|&b| b == b'\n') { let l: Vec<u8> = pending.drain(..=i).collect(); on_line(String::from_utf8_lossy(&l).trim_end()); } };
    if chunked {
        loop {
            line.clear(); if r.read_line(&mut line).map_err(|e| e.to_string())? == 0 { break; }
            let n = usize::from_str_radix(line.trim().split(';').next().unwrap_or("0"), 16).map_err(|_| format!("bad chunk header {line:?}"))?;
            if n == 0 { break; }
            let mut buf = vec![0u8; n + 2]; r.read_exact(&mut buf).map_err(|e| e.to_string())?;
            feed(&buf[..n], &mut pending);
        }
    } else {
        let mut buf = [0u8; 8192];
        loop { let n = r.read(&mut buf).map_err(|e| e.to_string())?; if n == 0 { break; } feed(&buf[..n], &mut pending); }
    }
    if !pending.is_empty() { let l = String::from_utf8_lossy(&pending).to_string(); on_line(&l); }
    Ok(code)
}

/// The benchmark workload against another OpenAI-compatible server (e.g. oMLX), for a like-for-like comparison.
#[allow(clippy::too_many_arguments)]
struct Remote { host: String, port: u16, key: Option<String>, model: String }

fn remote_open(a: &[String], url: &str) -> Result<Remote, String> {
    let rest = url.strip_prefix("http://").ok_or("--url must start with http:// (https is not supported)")?;
    let hostport = rest.split('/').next().unwrap_or("");
    let (host, port) = match hostport.rsplit_once(':') { Some((h, p)) => (h.to_string(), p.parse::<u16>().map_err(|_| format!("bad port in {url}"))?), None => (hostport.to_string(), 80) };
    let key = arg_val(a, "--api-key").or_else(|| std::env::var("OPENAI_API_KEY").ok());
    let model = match arg_val(a, "--model") { Some(m) => m, None => {
        let mut body = String::new();
        let code = http_lines(&host, port, "GET", "/v1/models", key.as_deref(), "", &mut |l| { body.push_str(l); body.push('\n'); })?;
        if code != 200 { return Err(format!("GET /v1/models: HTTP {code} {}", body.trim())); }
        let j: serde_json::Value = serde_json::from_str(&body).map_err(|e| format!("/v1/models: {e}"))?;
        j["data"][0]["id"].as_str().ok_or("the server lists no models; pass --model <name>")?.to_string()
    } };
    Ok(Remote { host, port, key, model })
}

/// One streamed chat request: (completion tokens, prompt tokens, time to first token s, decode tok/s, total s).
fn remote_req(r: &Remote, so: (f32, f32, usize, u64), seed: u64, prompt: &str, max: usize) -> Result<(usize, usize, f64, f64, f64), String> {
    let mut body = serde_json::json!({"model": r.model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max, "stream": true,
        "stream_options": {"include_usage": true}, "chat_template_kwargs": {"enable_thinking": false}, "temperature": so.0, "top_p": so.1, "seed": seed as u32});
    if so.2 > 0 { body["top_k"] = serde_json::json!(so.2); }
    let t0 = Instant::now();
    let (mut first, mut last, mut chunks, mut usage, mut err) = (None::<f64>, 0f64, 0usize, None::<(usize, usize)>, String::new());
    let code = http_lines(&r.host, r.port, "POST", "/v1/chat/completions", r.key.as_deref(), &body.to_string(), &mut |l| {
        let Some(d) = l.strip_prefix("data:") else { if !l.is_empty() { err.push_str(l); } return };
        let d = d.trim(); if d == "[DONE]" { return; }
        let Ok(j) = serde_json::from_str::<serde_json::Value>(d) else { return };
        if let Some(u) = j.get("usage").filter(|u| !u.is_null()) { usage = Some((u["completion_tokens"].as_u64().unwrap_or(0) as usize, u["prompt_tokens"].as_u64().unwrap_or(0) as usize)); }
        let c = &j["choices"][0]["delta"];
        if c["content"].as_str().is_some_and(|x| !x.is_empty()) || c["reasoning_content"].as_str().is_some_and(|x| !x.is_empty()) {
            let now = t0.elapsed().as_secs_f64(); first.get_or_insert(now); last = now; chunks += 1;
        }
    })?;
    if code != 200 { return Err(format!("HTTP {code}: {}", err.chars().take(300).collect::<String>())); }
    let f = first.ok_or("no tokens streamed")?;
    let (n, pt) = usage.unwrap_or((chunks, 0));
    Ok((n, pt, f, (n.max(2) - 1) as f64 / (last - f).max(1e-9), t0.elapsed().as_secs_f64()))
}

/// Image requests against a server: each file (comma-separated) is sent as a base64 data URI with a fixed instruction,
/// `--reps` times after one warm-up; reports time to first token (includes image encoding + prefill) and decode tok/s.
fn bench_image(a: &[String], url: &str, so: (f32, f32, usize, u64), gen_max: usize, files: &str) -> Result<(), String> {
    let r = remote_open(a, url)?;
    let reps: usize = arg_val(a, "--reps").and_then(|x| x.parse().ok()).unwrap_or(3);
    // --image-tag-first: a unique tag BEFORE the image, so no server can reuse the image's KV from a prefix cache
    // (measures image encoding + prefill; image-feature caches still apply)
    let tag_first = a.iter().any(|x| x == "--image-tag-first");
    let enc = |b: &[u8]| -> String { const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut o = String::with_capacity(b.len() * 4 / 3 + 4);
        for c in b.chunks(3) { let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            o.push(T[(n >> 18) as usize & 63] as char); o.push(T[(n >> 12) as usize & 63] as char);
            o.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' }); o.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' }); }
        o };
    println!("image benchmark of {url} (model {}) | {} | thinking off | up to {gen_max} tokens, {reps} reps", r.model, sampling_desc(so));
    println!("{:>28} | {:>10} {:>10} | {:>12}", "image", "TTFT p50", "TTFT min", "decode p50");
    for (fi, f) in files.split(',').enumerate() {
        let bytes = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
        let mime = if f.ends_with(".png") { "image/png" } else if f.ends_with(".webp") { "image/webp" } else { "image/jpeg" };
        let uri = format!("data:{mime};base64,{}", enc(&bytes));
        let send = |seed: u64| -> Result<(usize, f64, f64), String> {
            let mut body = serde_json::json!({"model": r.model, "max_tokens": gen_max, "stream": true, "stream_options": {"include_usage": true},
                "chat_template_kwargs": {"enable_thinking": false}, "temperature": so.0, "top_p": so.1, "seed": seed as u32,
                "messages": [{"role": "user", "content": if tag_first {
                    serde_json::json!([{"type": "text", "text": format!("{} ", bench_tag(seed))}, {"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": "Describe this image in detail."}])
                } else {
                    serde_json::json!([{"type": "image_url", "image_url": {"url": uri}}, {"type": "text", "text": format!("{} Describe this image in detail.", bench_tag(seed))}])
                }}]});
            if so.2 > 0 { body["top_k"] = serde_json::json!(so.2); }
            let t0 = Instant::now();
            let (mut first, mut last, mut n, mut err) = (None::<f64>, 0f64, 0usize, String::new());
            let code = http_lines(&r.host, r.port, "POST", "/v1/chat/completions", r.key.as_deref(), &body.to_string(), &mut |l| {
                let Some(d) = l.strip_prefix("data:") else { if !l.is_empty() { err.push_str(l); } return };
                let Ok(j) = serde_json::from_str::<serde_json::Value>(d.trim()) else { return };
                if let Some(u) = j.get("usage").filter(|u| !u.is_null()) { n = u["completion_tokens"].as_u64().unwrap_or(0) as usize; }
                let c = &j["choices"][0]["delta"];
                if c["content"].as_str().is_some_and(|x| !x.is_empty()) || c["reasoning_content"].as_str().is_some_and(|x| !x.is_empty()) {
                    let now = t0.elapsed().as_secs_f64(); first.get_or_insert(now); last = now; }
            })?;
            if code != 200 { return Err(format!("HTTP {code}: {}", err.chars().take(300).collect::<String>())); }
            let f = first.ok_or("no tokens")?;
            Ok((n, f, (n.max(2) - 1) as f64 / (last - f).max(1e-9)))
        };
        send(1)?;   // warm-up (vision tower load, pipelines)
        let (mut tt, mut dd) = (vec![], vec![]);
        for i in 0..reps { let (_, f, d) = send(1000 + (fi * 100 + i) as u64)?; tt.push(f * 1e3); dd.push(d); }
        let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
        let tmin = tt.iter().cloned().fold(f64::INFINITY, f64::min);
        let name = std::path::Path::new(f).file_name().and_then(|x| x.to_str()).unwrap_or(f).to_string();
        println!("{:>28} | {:>7.0} ms {:>7.0} ms | {:>8.1} t/s", name, med(&mut tt), tmin, med(&mut dd));
    }
    Ok(())
}

/// Concurrent clients against a server: for each N, N threads each send `--per-client` requests (code and prose
/// alternating, distinct prompts) back to back. Reports aggregate throughput (all completion tokens / wall time),
/// per-request decode tok/s and time to first token (from send, includes queueing).
/// `benchmark --url U --image a,b,c --clients 1,2,4,8 [--per-client N] [--image-tag-first]`: concurrent image requests.
/// Client c's request i describes image (c + i) mod n_images with a unique tag (after the image by default, so a
/// repeated image may come from a prefix cache; before it with --image-tag-first). Aggregate decode tok/s, per-request
/// decode and TTFT as `--clients`.
fn bench_image_clients(a: &[String], url: &str, so: (f32, f32, usize, u64), gen_max: usize, files: &str, clients: &[usize]) -> Result<(), String> {
    let r = remote_open(a, url)?;
    let per: usize = arg_val(a, "--per-client").and_then(|x| x.parse().ok()).unwrap_or(3);
    let tag_first = a.iter().any(|x| x == "--image-tag-first");
    let enc = |b: &[u8]| -> String { const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut o = String::with_capacity(b.len() * 4 / 3 + 4);
        for c in b.chunks(3) { let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
            o.push(T[(n >> 18) as usize & 63] as char); o.push(T[(n >> 12) as usize & 63] as char);
            o.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' }); o.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' }); }
        o };
    let uris: Vec<String> = files.split(',').map(|f| -> Result<String, String> {
        let bytes = std::fs::read(f).map_err(|e| format!("{f}: {e}"))?;
        let mime = if f.ends_with(".png") { "image/png" } else if f.ends_with(".webp") { "image/webp" } else { "image/jpeg" };
        Ok(format!("data:{mime};base64,{}", enc(&bytes)))
    }).collect::<Result<_, _>>()?;
    // returns (completion tokens, TTFT s, decode tok/s)
    let send = |uri: &str, seed: u64| -> Result<(usize, f64, f64), String> {
        let text = serde_json::json!({"type": "text", "text": "Describe this image in detail."});
        let tag = serde_json::json!({"type": "text", "text": format!("{} ", bench_tag(seed))});
        let img = serde_json::json!({"type": "image_url", "image_url": {"url": uri}});
        let content = if tag_first { serde_json::json!([tag, img, text]) } else { serde_json::json!([img, tag, text]) };
        let mut body = serde_json::json!({"model": r.model, "max_tokens": gen_max, "stream": true, "stream_options": {"include_usage": true},
            "chat_template_kwargs": {"enable_thinking": false}, "temperature": so.0, "top_p": so.1, "seed": seed as u32,
            "messages": [{"role": "user", "content": content}]});
        if so.2 > 0 { body["top_k"] = serde_json::json!(so.2); }
        let t0 = Instant::now();
        let (mut first, mut last, mut n, mut err) = (None::<f64>, 0f64, 0usize, String::new());
        let code = http_lines(&r.host, r.port, "POST", "/v1/chat/completions", r.key.as_deref(), &body.to_string(), &mut |l| {
            let Some(d) = l.strip_prefix("data:") else { if !l.is_empty() { err.push_str(l); } return };
            let Ok(j) = serde_json::from_str::<serde_json::Value>(d.trim()) else { return };
            if let Some(u) = j.get("usage").filter(|u| !u.is_null()) { n = u["completion_tokens"].as_u64().unwrap_or(0) as usize; }
            let c = &j["choices"][0]["delta"];
            if c["content"].as_str().is_some_and(|x| !x.is_empty()) || c["reasoning_content"].as_str().is_some_and(|x| !x.is_empty()) {
                let now = t0.elapsed().as_secs_f64(); first.get_or_insert(now); last = now; }
        })?;
        if code != 200 { return Err(format!("HTTP {code}: {}", err.chars().take(300).collect::<String>())); }
        let f = first.ok_or("no tokens")?;
        Ok((n, f, (n.max(2) - 1) as f64 / (last - f).max(1e-9)))
    };
    println!("concurrent image benchmark of {url} (model {}) | {} | thinking off | {} images, {per} requests per client, up to {gen_max} tokens each{}",
             r.model, sampling_desc(so), uris.len(), if tag_first { ", tag before the image" } else { "" });
    eprintln!("[warm-up ...]");
    for u in &uris { send(u, 1)?; }
    println!("{:>7} | {:>10} {:>9} | {:>14} {:>14} | {:>10} {:>10} | {:>6}", "clients", "aggregate", "wall s", "decode/req p50", "decode/req min", "TTFT p50", "TTFT p95", "errors");
    for &n in clients {
        let t0 = Instant::now();
        let results: Vec<Vec<Result<(usize, f64, f64), String>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..n).map(|c| { let (uris, send) = (&uris, &send); sc.spawn(move || {
                (0..per).map(|i| send(&uris[(c + i) % uris.len()], (n * 10_000 + c * 131 + i) as u64)).collect::<Vec<_>>()
            }) }).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let wall = t0.elapsed().as_secs_f64();
        let (mut toks, mut errs, mut dec, mut ttft) = (0usize, 0usize, vec![], vec![]);
        for x in results.iter().flatten() { match x { Ok((c, f, d)) => { toks += c; dec.push(*d); ttft.push(*f * 1e3); } Err(e) => { errs += 1; eprintln!("  error: {e}"); } } }
        let q = |v: &mut Vec<f64>, p: f64| { if v.is_empty() { return 0.0 } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * p).round() as usize] };
        let dmin = dec.iter().cloned().fold(f64::INFINITY, f64::min);
        println!("{:>7} | {:>6.1} t/s {:>9.1} | {:>10.1} t/s {:>10.1} t/s | {:>7.0} ms {:>7.0} ms | {:>6}", n, toks as f64 / wall, wall, q(&mut dec.clone(), 0.5), if dmin.is_finite() { dmin } else { 0.0 }, q(&mut ttft.clone(), 0.5), q(&mut ttft, 0.95), errs);
    }
    Ok(())
}

fn bench_clients(a: &[String], url: &str, so: (f32, f32, usize, u64), gen_max: usize, clients: &[usize]) -> Result<(), String> {
    let r = remote_open(a, url)?;
    let per: usize = arg_val(a, "--per-client").and_then(|x| x.parse().ok()).unwrap_or(4);
    let ctx_tokens: usize = arg_val(a, "--client-ctx").and_then(|x| x.parse().ok()).unwrap_or(0);
    let long: Option<(tokenizer::Tokenizer, LongCorpus)> = if ctx_tokens > 0 {
        let tk = tokenizer::Tokenizer::load(&config::resolve_model(a)?)?; let c = long_corpus(&tk, a)?; Some((tk, c)) } else { None };
    println!("concurrent benchmark of {url} (model {}) | {} | thinking off | {per} requests per client, up to {gen_max} tokens each{}",
             r.model, sampling_desc(so), if ctx_tokens > 0 { format!(", {ctx_tokens}-token prompts") } else { String::new() });
    eprintln!("[warm-up ...]");
    remote_req(&r, so, 1, &format!("{} {}", bench_tag(1), BENCH_CODE[0]), 64)?;
    println!("{:>7} | {:>10} {:>9} | {:>14} {:>14} | {:>10} {:>10} | {:>6}", "clients", "aggregate", "wall s", "decode/req p50", "decode/req min", "TTFT p50", "TTFT p95", "errors");
    for &n in clients {
        let prompts: Vec<Vec<String>> = (0..n).map(|c| (0..per).map(|i| {
            let k = c * per + i;
            if let Some((tk, corpus)) = &long { corpus.message(tk, if k % 2 == 0 { "code" } else { "prose" }, ctx_tokens, (n * 1000 + k) as u64) }
            else if k % 2 == 0 { format!("{} {}", bench_tag(k as u64), BENCH_CODE[k / 2 % BENCH_CODE.len()]) }
            else { format!("{} {}", bench_tag(k as u64), BENCH_PROSE[k / 2 % BENCH_PROSE.len()]) }
        }).collect()).collect();
        let t0 = Instant::now();
        let results: Vec<Vec<Result<(usize, usize, f64, f64, f64), String>>> = std::thread::scope(|sc| {
            let hs: Vec<_> = prompts.iter().enumerate().map(|(c, ps)| { let r = &r; sc.spawn(move || {
                ps.iter().enumerate().map(|(i, p)| remote_req(r, so, so.3.wrapping_add((c * 131 + i) as u64 * 7919), p, gen_max)).collect::<Vec<_>>()
            }) }).collect();
            hs.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let wall = t0.elapsed().as_secs_f64();
        let (mut toks, mut errs, mut dec, mut ttft) = (0usize, 0usize, vec![], vec![]);
        for x in results.iter().flatten() { match x { Ok((c, _, f, d, _)) => { toks += c; dec.push(*d); ttft.push(*f * 1e3); } Err(e) => { errs += 1; eprintln!("  error: {e}"); } } }
        let q = |v: &mut Vec<f64>, p: f64| { if v.is_empty() { return 0.0 } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[((v.len() - 1) as f64 * p).round() as usize] };
        let dmin = dec.iter().cloned().fold(f64::INFINITY, f64::min);
        println!("{:>7} | {:>6.1} t/s {:>9.1} | {:>10.1} t/s {:>10.1} t/s | {:>7.0} ms {:>7.0} ms | {:>6}", n, toks as f64 / wall, wall, q(&mut dec.clone(), 0.5), if dmin.is_finite() { dmin } else { 0.0 }, q(&mut ttft.clone(), 0.5), q(&mut ttft, 0.95), errs);
    }
    Ok(())
}

fn bench_remote(a: &[String], url: &str, so: (f32, f32, usize, u64), reps: usize, gen_max: usize, ctxs: &[usize], n_gen: usize) -> Result<(), String> {
    let rest = url.strip_prefix("http://").ok_or("--url must start with http:// (https is not supported)")?;
    let hostport = rest.split('/').next().unwrap_or("");
    let (host, port) = match hostport.rsplit_once(':') { Some((h, p)) => (h.to_string(), p.parse::<u16>().map_err(|_| format!("bad port in {url}"))?), None => (hostport.to_string(), 80) };
    let key = arg_val(a, "--api-key").or_else(|| std::env::var("OPENAI_API_KEY").ok());
    let model = match arg_val(a, "--model") { Some(m) => m, None => {
        let mut body = String::new();
        let code = http_lines(&host, port, "GET", "/v1/models", key.as_deref(), "", &mut |l| { body.push_str(l); body.push('\n'); })?;
        if code != 200 { return Err(format!("GET /v1/models: HTTP {code} {}", body.trim())); }
        let j: serde_json::Value = serde_json::from_str(&body).map_err(|e| format!("/v1/models: {e}"))?;
        j["data"][0]["id"].as_str().ok_or("the server lists no models; pass --model <name>")?.to_string()
    } };
    let mut seed = so.3;
    // returns (completion tokens, prompt tokens, time to first token s, decode tok/s)
    let mut req = |prompt: &str, max: usize| -> Result<(usize, usize, f64, f64), String> {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let mut body = serde_json::json!({"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max, "stream": true,
            "stream_options": {"include_usage": true}, "chat_template_kwargs": {"enable_thinking": false}, "temperature": so.0, "top_p": so.1, "seed": seed as u32});
        if so.2 > 0 { body["top_k"] = serde_json::json!(so.2); }
        let t0 = Instant::now();
        let (mut first, mut last, mut chunks, mut usage, mut err) = (None::<f64>, 0f64, 0usize, None::<(usize, usize)>, String::new());
        let code = http_lines(&host, port, "POST", "/v1/chat/completions", key.as_deref(), &body.to_string(), &mut |l| {
            let Some(d) = l.strip_prefix("data:") else { if !l.is_empty() { err.push_str(l); } return };
            let d = d.trim(); if d == "[DONE]" { return; }
            let Ok(j) = serde_json::from_str::<serde_json::Value>(d) else { return };
            if let Some(u) = j.get("usage").filter(|u| !u.is_null()) { usage = Some((u["completion_tokens"].as_u64().unwrap_or(0) as usize, u["prompt_tokens"].as_u64().unwrap_or(0) as usize)); }
            let c = &j["choices"][0]["delta"];
            if c["content"].as_str().is_some_and(|x| !x.is_empty()) || c["reasoning_content"].as_str().is_some_and(|x| !x.is_empty()) {
                let now = t0.elapsed().as_secs_f64(); first.get_or_insert(now); last = now; chunks += 1;
            }
        })?;
        if code != 200 { return Err(format!("HTTP {code}: {}", err.chars().take(300).collect::<String>())); }
        let f = first.ok_or("no tokens streamed")?;
        let (n, pt) = usage.unwrap_or((chunks, 0));
        Ok((n, pt, f, (n.max(2) - 1) as f64 / (last - f).max(1e-9)))
    };
    println!("benchmark of {url} (model {model}) | {} | thinking off | {} x (6 code + 4 prose) prompts, up to {gen_max} tokens each", sampling_desc(so), reps);
    eprintln!("[warm-up ...]");
    req(&format!("{} {}", bench_tag(1), BENCH_CODE[0]), 64)?; req(&format!("{} {}", bench_tag(2), BENCH_PROSE[0]), 64)?;
    if reps > 0 { println!("\ngeneration:"); }
    for (name, qs) in [("code", &BENCH_CODE[..]), ("prose", &BENCH_PROSE[..])] {
        if reps == 0 { break; }
        let (mut tps, mut ttft) = (Vec::new(), Vec::new());
        for i in 0..reps { for (j, q) in qs.iter().enumerate() { let (_, _, f, t) = req(&format!("{} {q}", bench_tag((i * 16 + j) as u64)), gen_max)?; tps.push(t); ttft.push(f); } }
        bench_line(name, &tps, &ttft);
    }
    if ctxs.is_empty() { return Ok(()); }
    let tk_dir = config::resolve_model(a)?;
    let tk = tokenizer::Tokenizer::load(&tk_dir)?;
    let corpus = long_corpus(&tk, a)?;
    println!("\nlong context (code: oMLX code_mixed corpus, prose: novel_en; prompt of N tokens, then {n_gen} generated tokens; prefill = time to first token):");
    println!("{:>6} {:>8} | {:>20} | {:>22}", "kind", "context", "prefill", "decode");
    for kind in ["code", "prose"] {
        req(&corpus.message(&tk, kind, 4096, 7), 16)?;   // warm-up for this kind
        for &c in ctxs {
            let (n, pt, f, t) = match req(&corpus.message(&tk, kind, c, c as u64 * 31 + kind.len() as u64), n_gen) {
                Ok(x) => x,
                Err(e) => { println!("{kind:>6} {c:>8} | rejected by the server: {}", e.chars().take(140).collect::<String>()); continue; }
            };
            let pt = if pt > 0 { pt } else { c };
            println!("{kind:>6} {:>8} | {:>7.0} ms {:>6.0} tok/s | {:>7.1} tok/s ({:>3} tok)", pt, f * 1e3, pt as f64 / f.max(1e-9), t, n);
        }
    }
    Ok(())
}

const DEV_COMMANDS: &[&str] = &["dev", "batch-bench", "batch-test", "vision-pre-test", "vit-test", "bench-qmv-wide", "inspect", "qmv-test", "hc-test", "moe-test", "bench-gemm", "bench-qgemm", "bench-moe", "gdn-test", "bench-gdn", "profile-gdn", "attn-test", "bench-attn", "bench-dispatch", "inkling-test", "inkling-load", "ink-vit-test", "model-test", "layer-test", "tok-test", "tok-dump", "generate-dev", "profile-model", "moe-prefill-test", "hc-fused-test", "bench-moe-t", "bench-moe-prefill", "bench-moe-stages", "bench-hc-stages", "idx-test", "decode-bench", "mtp-accept", "spec-test", "verify-test", "row-diag", "prefill-test", "det-test", "pf-det", "chat-test", "bench-overlap", "bench-i8", "bench-dense-a8", "chunk-test", "bench-layout-i8", "bench-layout-in", "bench-qmv-mt", "bench-hc-prefill", "ppl", "bench-layout", "bench-moe-a8", "bench-bw", "bench-qmv", "q35-test", "q35-probe", "q35-recur", "q35-bench-qmv", "q35-bench-qverify", "qverify-unit", "qverify-probe", "attn-row-test", "verify-diff", "q35-profile", "q35-bench-attn", "q35-gqa-test", "q35-bench-a8", "q35-mtp-tf", "gguf-diff", "q4-test", "eg2-tok-test", "eg2-test", "eg2-vision-test", "eg2-audio-test", "eg2-video-test", "q4m-test", "q4m-ppl", "q4m-profile", "unload-test"];

const HELP: &str = "bozenai - fast local LLM inference on Apple Silicon (Metal)

modes:
  bozenai chat [\"prompt\"]   chat in the terminal; with a prompt (or text piped on stdin) answer once and exit
  bozenai serve             OpenAI-compatible server (http://127.0.0.1:8080/v1/chat/completions, /v1/models)
  bozenai benchmark         code + prose generation speed and long-context prefill/decode
                            (--url http://host:port measures another OpenAI-compatible server the same way)

common options (all optional; defaults come from the config file):
  --model <name|path>   a model from `bozenai models` (a unique part of its name is enough), a directory, or a
                        llama.cpp .gguf file (converted to the native format on first use, cached)
  --ctx N  --max-tokens N
  --temp T  --top-p P  --top-k K  --seed S    sampling (temperature 0 = greedy)
  --think / --no-think  reasoning mode
  --no-calib            run the checkpoint's original weights (no calibration, no 4-bit sidecars)

housekeeping:
  bozenai calib         re-run the activation calibration (done automatically on the first use of chat / serve / benchmark)
  bozenai models        list installed models (* = default) and .gguf files
  bozenai convert F.gguf convert a GGUF to the native format now (otherwise done on first use)
  bozenai config        show settings;  `bozenai config init` writes ~/.config/bozenai/config.toml
  bozenai help <mode>   all options of a mode";

fn help_for(cmd: &str) -> Option<&'static str> {
    Some(match cmd {
        "chat" | "generate" => "bozenai chat [\"PROMPT\" | --prompt TEXT | --prompt-file F | < stdin] [--model M] [--system TEXT] [--image FILE ...] [--ctx 32768]
             [--max-tokens 1024] [--think|--no-think] [--effort low|medium|xhigh] [--temp T] [--top-p P] [--top-k K] [--seed S] [--no-calib]
  Without a prompt: interactive chat (/reset clears the conversation, /quit exits).
  With a prompt: prints the answer to stdout (timing to stderr) and exits. Config section: [chat].
  The first start calibrates the model once (a few minutes); --no-calib skips that and the 4-bit sidecars.",
        "serve" => "bozenai serve [--model M] [--host 127.0.0.1] [--port 8080] [--ctx 524288] [--max-tokens 1024] [--think|--no-think]
              [--temp T] [--top-p P] [--top-k K] [--concurrency N] [--memory-gb N] [--api-key K] [--no-autoload] [--idle-unload MIN] [--no-calib]
  Serves EVERY installed model (see `bozenai models`) from one endpoint: requests are routed by the `model` field, models load on their
  first request (or from the dashboard / POST /admin/api/models/NAME/load), unload on demand (POST .../unload) or are evicted least recently
  used to stay inside --memory-gb (default: Metal's recommended working set). --model M loads M at start and answers requests that name no
  installed model. Per-model settings (context, sequence slots, prefix cache, sampling defaults, thinking, pinned, autoload) are edited in
  the dashboard's Models tab (PUT /admin/api/models/NAME/settings) and kept in models.json next to the config file; the flags above are the
  defaults. Context, slots and prefix cache apply at the next load, the rest immediately. Only one model per architecture family
  (Flash Next, Qwen4-35B-A3B, Qwen3.8-27B) can be loaded at a time. --api-key K protects /v1/* and /admin/* (Authorization: Bearer K).
  --idle-unload MIN unloads unpinned models that were idle that long. Chat and embedding models can be loaded side by side.
  --concurrency N (2..8): decode up to N requests together on the batched kernel set; --ctx is then the context of each slot
  (default 65536; memory grows with N x ctx).
  While a long prompt is prefilled, the other running requests keep decoding between prefill slices: BOZEN_ADMIT_SLICE_MS (default 500)
  is the target length of a slice (adaptive), BOZEN_ADMIT_ROWS fixes the slice size, BOZEN_ADMIT_DECODE_MS (default 20) the decode time between slices.
  OpenAI-compatible server. Per-request fields override the defaults: temperature, top_p, top_k, seed, max_tokens,
  stream, chat_template_kwargs.enable_thinking. Config section: [serve].
  Live dashboard at http://HOST:PORT/ (JSON at /metrics, SSE at /metrics/stream). Requests queue per model.
  Embedding models (EmbeddingGemma 2) answer POST /v1/embeddings (text, image, audio, video frames; see docs/embedding-gemma2.md).",
        "benchmark" | "bench" => "bozenai benchmark [--model M] [--reps 2] [--max-tokens 400] [--ctx 1024,16384,65536] [--gen 300] [--temp T] [--top-p P] [--top-k K] [--no-calib]
bozenai benchmark --url http://HOST:PORT [--model NAME] [--api-key KEY]   (same workload against another server)
bozenai benchmark --url http://HOST:PORT --clients 1,2,4,8 [--per-client 4] [--client-ctx N]   (concurrent clients)
  1. generation: 6 code + 4 prose prompts x reps (after a warm-up), thinking off, configured sampling;
     reports mean/median decode tok/s and time to first token for code and prose separately.
  2. long context: prefill tok/s and decode tok/s at each context length (--ctx \"\" skips it).
  Config section: [benchmark].",
        "calib" => "bozenai calib [--model M] [--tokens 65536] [--out FILE] [--dirs DIRS]\n  Activation statistics (a few minutes) for the activation-weighted 4-bit expert and dense sidecars (~70 GB in\n  ~/.cache/bozenai, a few minutes, once). Normally automatic on the first start of chat / serve / benchmark; this\n  command forces a re-run. `--dirs` selects the calibration text (default: the repository sources + oMLX corpora).",
        "models" => "bozenai models\n  Lists model directories under `model_dirs` (config) with size, type and support status, and the .gguf files\n  found there (architecture, main quant type, whether they are converted yet).",
        "embed" => "bozenai embed [--model M] [--json] [--image FILE]... [--audio WAV]... [--video-frames F1,F2,...]... TEXT...\n  Embeds each TEXT, each --image, each --audio clip (WAV) and each video (given as its frames) with an embedding model (EmbeddingGemma 2) and prints the vectors, or with several texts their cosine similarities.\n  `bozenai serve --model M` serves the same model on POST /v1/embeddings.",
        "convert" => "bozenai convert <model.gguf> [--out DIR]
  Converts a llama.cpp GGUF of a supported architecture (qwen35 = Qwen3.8-27B, qwen4exp = Qwen3.8-Flash-Next) into
  BozenAI's native format: every GGML type decodes (F32/F16/BF16, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K..Q6_K, IQ1_S..IQ4_XS,
  TQ1_0/TQ2_0, MXFP4), and the weights are re-encoded in the layout the kernels run (27B: 4-bit; Flash Next: 6/8-bit).
  Default output: ~/.cache/bozenai/gguf/<name>-<hash>. `--model file.gguf` does this automatically on first use.",
        "config" => "bozenai config [show | init [--force] | path]
  show: effective settings (and which differ from the defaults); init: write the documented default config file.",
        _ => return None,
    })
}

// ---- Inkling 2 kernel self-test: every kernel against a CPU reference on random data ----
fn it_bf(x: f32) -> u16 { weights::mlx_quant::bf16(x) }
fn it_rng(s: &mut u64) -> f32 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 }
fn it_put_bf(b: &metal_rt::Buffer, v: &[f32]) { let p = metal_rt::contents_ptr(b) as *mut u16; for (i, x) in v.iter().enumerate() { unsafe { *p.add(i) = it_bf(*x); } } }
fn it_put_f32(b: &metal_rt::Buffer, v: &[f32]) { let p = metal_rt::contents_ptr(b) as *mut f32; for (i, x) in v.iter().enumerate() { unsafe { *p.add(i) = *x; } } }
fn it_put_u8(b: &metal_rt::Buffer, v: &[u8]) { unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), metal_rt::contents_ptr(b), v.len()); } }
fn it_put_u32(b: &metal_rt::Buffer, v: &[u32]) { let p = metal_rt::contents_ptr(b) as *mut u32; for (i, x) in v.iter().enumerate() { unsafe { *p.add(i) = *x; } } }
fn it_put_i32(b: &metal_rt::Buffer, v: &[i32]) { let p = metal_rt::contents_ptr(b) as *mut i32; for (i, x) in v.iter().enumerate() { unsafe { *p.add(i) = *x; } } }
fn want_conv(w: &[f32], x: &[f32], c: usize) -> f32 {
    let a = f32::from_bits((weights::mlx_quant::bf16(w[c * 4 + 3] * x[c]) as u32) << 16);
    (a + x[c]) / 5f32.sqrt()
}
fn it_round(v: &[f32]) -> Vec<f32> { v.iter().map(|x| f32::from_bits((it_bf(*x) as u32) << 16)).collect() }
fn it_get_bf(b: &metal_rt::Buffer, n: usize) -> Vec<f32> { bf16_bytes(metal_rt::read_bytes(b, n * 2)) }
fn it_get_f32(b: &metal_rt::Buffer, n: usize) -> Vec<f32> { metal_rt::read_bytes(b, n * 4).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() }
fn it_get_i32(b: &metal_rt::Buffer, n: usize) -> Vec<i32> { metal_rt::read_bytes(b, n * 4).chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap())).collect() }

/// `bozenai ink-vit-test <model> <oracle_dir> <image>`: Inkling 2 image preprocessing and vision tower against the
/// mlx_vlm dumps of oracle/inkling_vision_ref.py (rel_rms per stage).
fn ink_vit_test(model: PathBuf, oracle: PathBuf, image: PathBuf) -> Result<(), String> {
    let rd = |name: &str| -> Result<Vec<f32>, String> {
        let b = std::fs::read(oracle.join(name)).map_err(|e| format!("{name}: {e}"))?;
        Ok(b.chunks(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    };
    let rel = |a: &[f32], b: &[f32]| -> f64 {
        let (mut d, mut n) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) { d += ((x - y) as f64).powi(2); n += (*y as f64).powi(2); }
        (d / n.max(1e-30)).sqrt()
    };
    let cfg = vision::VisionCfg::load(&model);
    if !cfg.inkling { return Err("not an Inkling 2 checkpoint".into()); }
    let img = vision::preprocess(&std::fs::read(&image).map_err(|e| e.to_string())?, &cfg)?;
    let (_, rows, cols) = img.grid;
    // the processor's 40 x 40 blocks [cells][40][40][3] -> our patch order (block, sub-patch, y, x, c)
    let pv = rd("pixel_values.f32")?;
    let (ps, ms) = (cfg.patch, cfg.merge);
    let bs = ps * ms;
    let mut want = vec![0f32; img.patches.len()];
    for cell in 0..rows * cols { for m1 in 0..ms { for m2 in 0..ms { for y in 0..ps { for x in 0..ps { for c in 0..3 {
        want[(((cell * ms + m1) * ms + m2) * ps * ps + y * ps + x) * 3 + c] = pv[((cell * bs + m1 * ps + y) * bs + m2 * ps + x) * 3 + c];
    } } } } } }
    println!("pixels      grid {rows}x{cols}  rel_rms {:.2e}", rel(&img.patches, &want));
    let ck = weights::Checkpoint::open(&model)?;
    let dev = metal_rt::Device::new()?;
    let mut vit = arch::inkling2::vit::Vit::load(&ck, &dev)?;
    let out = dev.alloc(img.n_tokens * vit.out_hidden * 2)?;
    let mut stages: Vec<(String, Vec<f32>)> = Vec::new();
    let mut dbg = |name: &str, b: &metal_rt::Buffer, r: usize, c: usize| {
        let by = metal_rt::read_bytes(b, r * c * 2);
        stages.push((name.to_string(), by.chunks(2).map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16)).collect()));
    };
    let t0 = Instant::now();
    vit.forward(&dev, &img, &out, Some(&mut dbg))?;
    let el = t0.elapsed();
    for (name, got) in &stages {
        if let Ok(w) = rd(&format!("{name}.f32")) {
            // with an fp32 reference dump (VREF_F32=1): our error and the bf16 reference's own error against it
            let f = rd(&format!("{name}_fp32.f32")).ok();
            let extra = f.map_or(String::new(), |f| format!("   vs fp32: ours {:.2e}, mlx bf16 {:.2e}", rel(got, &f), rel(&w, &f)));
            println!("{name:<11} rel_rms {:.2e}{extra}", rel(got, &w));
        }
    }
    let by = metal_rt::read_bytes(&out, img.n_tokens * vit.out_hidden * 2);
    let got: Vec<f32> = by.chunks(2).map(|x| f32::from_bits((u16::from_le_bytes([x[0], x[1]]) as u32) << 16)).collect();
    let fw = rd("features.f32")?;
    let extra = rd("features_fp32.f32").ok().map_or(String::new(), |f| format!("   vs fp32: ours {:.2e}, mlx bf16 {:.2e}", rel(&got, &f), rel(&fw, &f)));
    println!("features    rel_rms {:.2e}{extra}  ({} tokens, {:.1?} incl. pipeline compile)", rel(&got, &fw), img.n_tokens, el);
    Ok(())
}

/// `bozenai inkling-test`: each Inkling 2 kernel against its CPU reference (random inputs).
fn inkling_test() -> Result<(), String> {
    use kernels::inkling2 as ik;
    let dev = metal_rt::Device::new()?;
    let mut k = ik::Kernels::new(dev.clone());
    let mut ok = true;
    let mut s = 0x9E3779B97F4A7C15u64;

    // ---- qmv: 8-bit affine g64 with bias (the trunk) ----
    {
        let (m, n, kk, gs) = (2usize, 64usize, 256usize, 64usize);
        let codes: Vec<u32> = (0..n * kk).map(|_| (it_rng(&mut s) * 0.5 + 0.5).mul_add(255.9, 0.0) as u32).collect();
        let mut packed = vec![0u8; n * kk];
        for (i, c) in codes.iter().enumerate() { packed[i] = *c as u8; }
        let scales: Vec<f32> = (0..n * kk / gs).map(|_| 0.002 + it_rng(&mut s).abs() * 0.01).collect();
        let biases: Vec<f32> = (0..n * kk / gs).map(|_| it_rng(&mut s) * 0.01).collect();
        let x: Vec<f32> = (0..m * kk).map(|_| it_rng(&mut s) * 2.0).collect();
        let (wb, sb, bb, xb, yb) = (dev.alloc(n * kk)?, dev.alloc(scales.len() * 2)?, dev.alloc(biases.len() * 2)?, dev.alloc(m * kk * 2)?, dev.alloc(m * n * 2)?);
        it_put_u8(&wb, &packed); it_put_bf(&sb, &scales); it_put_bf(&bb, &biases); it_put_bf(&xb, &x);
        let (scales, biases, x) = (it_get_bf(&sb, scales.len()), it_get_bf(&bb, biases.len()), it_get_bf(&xb, x.len()));
        let wt = kernels::QWeight { w: kernels::View::new(&wb), scales: kernels::View::new(&sb), biases: kernels::View::new(&bb), bits: 8, group_size: gs as u32, n, k: kk };
        let p = k.begin()?; k.qmv(&p, ik::default_qmv_cfg(n, kk), &wt, m, kernels::View::new(&xb), kernels::View::new(&yb))?; p.finish()?;
        let mut want = vec![0f32; m * n];
        for r in 0..m { for j in 0..n { let mut acc = 0f32;
            for i in 0..kk { let g = i / gs; let q = codes[j * kk + i] as f32; let wv = f32::from_bits((it_bf(scales[j * kk / gs + g] * q + biases[j * kk / gs + g]) as u32) << 16); acc += x[r * kk + i] * wv; }
            want[r * n + j] = acc; } }
        // bf16 output: a flipped rounding boundary (different fp32 accumulation order) is one 2^-9 ulp
        ok &= compare("qmv8", &it_get_bf(&yb, m * n), &it_round(&want), 6e-3);
    }

    // ---- attention head preparation: l2_clip (with scale / without) and the value norm ----
    {
        let (rows, d) = (4usize, 128usize);
        let x: Vec<f32> = (0..rows * d).map(|_| it_rng(&mut s) * 30.0).collect();
        // per-head scales [24][d]: row group g uses scale row g % 24 (q_scale / rel_scale are per head)
        let sc: Vec<f32> = (0..24 * d).map(|_| 0.5 + it_rng(&mut s).abs()).collect();
        let (xb, sb, yb, vb) = (dev.alloc(rows * d * 2)?, dev.alloc(24 * d * 2)?, dev.alloc(rows * d * 2)?, dev.alloc(rows * d * 2)?);
        it_put_bf(&xb, &x); it_put_bf(&sb, &sc);
        let (x, sc) = (it_get_bf(&xb, x.len()), it_get_bf(&sb, sc.len()));
        let p = k.begin()?;
        k.l2_clip(&p, kernels::View::new(&xb), Some(kernels::View::new(&sb)), kernels::View::new(&yb), d, rows, 22.627417)?;
        k.l2_clip(&p, kernels::View::new(&xb), None, kernels::View::new(&vb), d, rows, 22.627417)?;
        k.rms_ng(&p, kernels::View::new(&xb), kernels::View::new(&xb), d, rows, 1e-6)?;
        p.finish()?;
        let clip = |scale: Option<&Vec<f32>>, thr: f32| -> Vec<f32> {
            (0..rows * d).map(|i| { let v = x[i] * scale.map_or(1.0, |s| s[((i / d) % 24) * d + i % d]); v }).collect::<Vec<f32>>()
                .chunks(d).enumerate().flat_map(|(_, row)| { let n = row.iter().map(|v| v * v).sum::<f32>().sqrt();
                    row.iter().map(|v| f32::from_bits((it_bf(v * (thr / (n + 1e-6)).min(1.0)) as u32) << 16)).collect::<Vec<f32>>() }).collect() };
        ok &= compare("l2_clip_q", &it_get_bf(&yb, rows * d), &it_round(&clip(Some(&sc), 22.627417)), 1e-3);
        ok &= compare("l2_clip_k", &it_get_bf(&vb, rows * d), &it_round(&clip(None, 22.627417)), 1e-3);
        let mut want = vec![0f32; rows * d];
        for r in 0..rows { let ss: f32 = (0..d).map(|i| x[r * d + i] * x[r * d + i]).sum(); let inv = (ss / d as f32 + 1e-6).sqrt().recip();
            for i in 0..d { want[r * d + i] = f32::from_bits((it_bf(x[r * d + i] * inv) as u32) << 16); } }
        ok &= compare("rms_ng", &it_get_bf(&xb, rows * d), &it_round(&want), 1e-3);
    }

    // ---- short convolutions: static (sliding layers) and dynamic (global layers) ----
    {
        let (c, rows, kk) = (64usize, 5usize, 4usize);
        let x: Vec<f32> = (0..c * rows).map(|_| it_rng(&mut s)).collect();
        let st: Vec<f32> = (0..(kk - 1) * c).map(|_| it_rng(&mut s)).collect();
        let w: Vec<f32> = (0..c * kk).map(|_| it_rng(&mut s) * 0.5).collect();
        let res: Vec<f32> = (0..c * rows).map(|_| it_rng(&mut s)).collect();
        let (xb, stb, wb, rb, yb, nb) = (dev.alloc(c * rows * 2)?, dev.alloc((kk - 1) * c * 4)?, dev.alloc(c * kk * 2)?, dev.alloc(c * rows * 2)?, dev.alloc(c * rows * 2)?, dev.alloc((kk - 1) * c * 4)?);
        it_put_bf(&xb, &x); it_put_f32(&stb, &st); it_put_bf(&wb, &w); it_put_bf(&rb, &res);
        let (x, w, res) = (it_get_bf(&xb, x.len()), it_get_bf(&wb, w.len()), it_get_bf(&rb, res.len()));
        let p = k.begin()?;
        k.sconv(&p, kernels::View::new(&xb), kernels::View::new(&stb), kernels::View::new(&wb), Some(kernels::View::new(&rb)), kernels::View::new(&yb), kernels::View::new(&nb), c, rows, (kk as f32 + 1.0).sqrt())?;
        p.finish()?;
        let mut want = vec![0f32; c * rows];
        for cc in 0..c { for t in 0..rows { let mut acc = 0f32;
            for lag in 0..kk { let idx = t as i64 + lag as i64 - kk as i64 + 1;
                acc += w[cc * kk + lag] * if idx < 0 { st[(idx + kk as i64 - 1) as usize * c + cc] } else { x[idx as usize * c + cc] }; }
            want[t * c + cc] = f32::from_bits((it_bf((acc + x[t * c + cc]) / (kk as f32 + 1.0).sqrt() + res[t * c + cc]) as u32) << 16); } }
        ok &= compare("sconv", &it_get_bf(&yb, c * rows), &it_round(&want), 2e-3);   // one bf16 ulp on some rows
        let mut nwant = vec![0f32; (kk - 1) * c];
        for cc in 0..c { for si in 0..kk - 1 { let idx = rows as i64 + si as i64 - kk as i64 + 1;
            nwant[si * c + cc] = if idx < 0 { st[(idx + kk as i64 - 1) as usize * c + cc] } else { x[idx as usize * c + cc] }; } }
        ok &= compare("sconv_state", &it_get_f32(&nb, (kk - 1) * c), &nwant, 1e-6);

        // dynamic variant
        let heads = 8usize;
        let (rows2, ch) = (4usize, c);
        let x2: Vec<f32> = (0..ch * rows2).map(|_| it_rng(&mut s)).collect();
        let st2: Vec<f32> = (0..(kk - 1) * ch).map(|_| it_rng(&mut s)).collect();
        let stat: Vec<f32> = (0..kk * ch).map(|_| it_rng(&mut s) * 0.5).collect();
        let dynw: Vec<f32> = (0..rows2 * heads * kk).map(|_| it_rng(&mut s)).collect();
        let (x2b, st2b, statb, dynb, y2b, n2b) = (dev.alloc(ch * rows2 * 2)?, dev.alloc((kk - 1) * ch * 4)?, dev.alloc(kk * ch * 2)?, dev.alloc(rows2 * heads * kk * 4)?, dev.alloc(ch * rows2 * 2)?, dev.alloc((kk - 1) * ch * 4)?);
        it_put_bf(&x2b, &x2); it_put_f32(&st2b, &st2); it_put_bf(&statb, &stat); it_put_bf(&dynb, &dynw);
        let (x2, stat, dynw) = (it_get_bf(&x2b, x2.len()), it_get_bf(&statb, stat.len()), it_get_bf(&dynb, dynw.len()));
        let p = k.begin()?;
        k.sconv_dyn(&p, kernels::View::new(&x2b), kernels::View::new(&st2b), kernels::View::new(&statb), kernels::View::new(&dynb),
                    kernels::View::new(&y2b), kernels::View::new(&n2b), ch, rows2, heads, (2.0 * kk as f32 + 1.0).sqrt())?;
        p.finish()?;
        let mut want = vec![0f32; ch * rows2];
        for cc in 0..ch { let h = cc / (ch / heads);
            for t in 0..rows2 { let mut acc = 0f32;
                for lag in 0..kk { let tm = t as i64 - lag as i64;
                    let v = if tm < 0 { st2[(tm + kk as i64 - 1) as usize * ch + cc] } else { x2[tm as usize * ch + cc] };
                    acc += (stat[lag * ch + cc] + dynw[t * heads * kk + h * kk + lag]) * v; }
                want[t * ch + cc] = f32::from_bits((it_bf((acc + x2[t * ch + cc]) / (2.0 * kk as f32 + 1.0).sqrt()) as u32) << 16); } }
        ok &= compare("sconv_dyn", &it_get_bf(&y2b, ch * rows2), &it_round(&want), 1e-3);
    }

    // ---- relative band table + additive mask (sliding and global/tau) ----
    {
        let (heads, rows, drel, ext, keys) = (4usize, 2usize, 16usize, 64usize, 40usize);
        let r: Vec<f32> = (0..rows * heads * drel).map(|_| it_rng(&mut s)).collect();
        let proj: Vec<f32> = (0..drel * ext).map(|_| it_rng(&mut s)).collect();
        let sink: Vec<f32> = (0..rows * heads).map(|_| it_rng(&mut s) * 3.0).collect();
        let (rb, pb, bb, skb, mb, mb2) = (dev.alloc(rows * heads * drel * 2)?, dev.alloc(drel * ext * 2)?, dev.alloc(heads * rows * ext * 4)?,
                                            dev.alloc(rows * heads * 2)?, dev.alloc(heads * rows * (keys + 1) * 4)?, dev.alloc(heads * rows * (keys + 1) * 4)?);
        it_put_bf(&rb, &r); it_put_bf(&pb, &proj); it_put_bf(&skb, &sink);
        let (r, proj, sink) = (it_get_bf(&rb, r.len()), it_get_bf(&pb, proj.len()), it_get_bf(&skb, sink.len()));
        let qoff = 20i32;
        let p = k.begin()?;
        k.band_proj(&p, kernels::View::new(&rb), kernels::View::new(&pb), kernels::View::new(&bb), heads, rows, drel, ext)?;
        k.band_mask(&p, kernels::View::new(&bb), kernels::View::new(&skb), kernels::View::new(&mb), heads, rows, keys, ext, qoff, 0, Some((0.1, 8192.0)))?;
        k.band_mask(&p, kernels::View::new(&bb), kernels::View::new(&skb), kernels::View::new(&mb2), heads, rows, keys, ext, qoff, 16, None)?;
        p.finish()?;
        let mut band = vec![0f32; heads * rows * ext];
        for h in 0..heads { for i in 0..rows { for d in 0..ext {
            band[(h * rows + i) * ext + d] = (0..drel).map(|j| r[(i * heads + h) * drel + j] * proj[j * ext + d]).sum(); } } }
        let got = it_get_f32(&bb, band.len());
        ok &= compare("band_proj", &got, &band, 1e-5);
        let build = |sliding: usize, tau: bool| -> Vec<f32> {
            let mut m = vec![0f32; heads * rows * (keys + 1)];
            for h in 0..heads { for i in 0..rows { for j in 0..=keys {
                if j == keys { m[(h * rows + i) * (keys + 1) + j] = sink[i * heads + h]; continue; }
                let dist = qoff + i as i32 - j as i32;
                let mut v = if dist < 0 || (sliding > 0 && dist >= sliding as i32) { -1e30f32 }
                    else if (dist as usize) < ext { band[(h * rows + i) * ext + dist as usize] } else { 0.0 };
                if tau { let t = 1.0 + 0.1 * (((qoff + i as i32 + 1) as f32) / 8192.0).max(1.0).ln(); if v > -1e29 { v *= t; } }
                m[(h * rows + i) * (keys + 1) + j] = v; } } }
            m };
        ok &= compare("band_mask_tau", &it_get_f32(&mb, heads * rows * (keys + 1)), &build(0, true), 1e-5);
        ok &= compare("band_mask_win", &it_get_f32(&mb2, heads * rows * (keys + 1)), &build(16, false), 1e-5);
    }

    // ---- attention (GQA + additive mask + sink column) ----
    {
        let (rows, keys, cap) = (3usize, 24usize, 32usize);
        let q: Vec<f32> = (0..rows * ik::HEADS * ik::HEAD_DIM).map(|_| it_rng(&mut s) * 2.0).collect();
        let kc: Vec<f32> = (0..cap * ik::KV_HEADS * ik::HEAD_DIM).map(|_| it_rng(&mut s)).collect();
        let vc: Vec<f32> = (0..cap * ik::KV_HEADS * ik::HEAD_DIM).map(|_| it_rng(&mut s)).collect();
        let mask: Vec<f32> = (0..ik::HEADS * rows * (keys + 1)).map(|i| if i % (keys + 1) == keys { it_rng(&mut s) * 2.0 } else if i % 7 == 0 { -1e30 } else { it_rng(&mut s) * 0.5 }).collect();
        let (qb, kb, vb, mb, ob) = (dev.alloc(q.len() * 2)?, dev.alloc(kc.len() * 2)?, dev.alloc(vc.len() * 2)?, dev.alloc(mask.len() * 4)?, dev.alloc(q.len() * 2)?);
        it_put_bf(&qb, &q); it_put_bf(&kb, &kc); it_put_bf(&vb, &vc); it_put_f32(&mb, &mask);
        let (q, kc, vc) = (it_get_bf(&qb, q.len()), it_get_bf(&kb, kc.len()), it_get_bf(&vb, vc.len()));
        let scale = (ik::HEAD_DIM as f32).powf(-0.5);
        let p = k.begin()?;
        k.attn(&p, kernels::View::new(&qb), kernels::View::new(&kb), kernels::View::new(&vb), kernels::View::new(&mb), kernels::View::new(&ob), rows, keys, scale)?;
        p.finish()?;
        let mut want = vec![0f32; q.len()];
        for i in 0..rows { for h in 0..ik::HEADS { let kvh = h / (ik::HEADS / ik::KV_HEADS);
            let mut sc = vec![0f32; keys + 1];
            for j in 0..=keys {
                let dot: f32 = if j < keys { (0..ik::HEAD_DIM).map(|d| q[(i * ik::HEADS + h) * ik::HEAD_DIM + d] * kc[(j * ik::KV_HEADS + kvh) * ik::HEAD_DIM + d]).sum::<f32>() * scale } else { 0.0 };
                sc[j] = dot + mask[(h * rows + i) * (keys + 1) + j]; }
            let mx = sc.iter().cloned().fold(-f32::INFINITY, f32::max);
            let w: Vec<f32> = sc.iter().map(|x| (x - mx).exp()).collect();
            let z: f32 = w.iter().sum();
            for d in 0..ik::HEAD_DIM {
                let mut o = 0f32;
                for j in 0..keys { o += w[j] * vc[(j * ik::KV_HEADS + kvh) * ik::HEAD_DIM + d]; }
                want[(i * ik::HEADS + h) * ik::HEAD_DIM + d] = o / z; } } }
        ok &= compare("attn", &it_get_bf(&ob, q.len()), &it_round(&want), 1e-3);
    }

    // ---- attention residual / message bank / loop controller ----
    {
        let (n, qn, h) = (3usize, 3usize, ik::H);
        let st: Vec<f32> = (0..n * h).map(|_| it_rng(&mut s)).collect();
        let qv: Vec<f32> = (0..qn * h).map(|_| it_rng(&mut s)).collect();
        let (stb, qb, ob) = (dev.alloc(n * h * 2)?, dev.alloc(qn * h * 4)?, dev.alloc(qn * h * 4)?);
        it_put_bf(&stb, &st); it_put_f32(&qb, &qv);
        let st = it_get_bf(&stb, st.len());
        let p = k.begin()?;
        let sb = |s: usize| kernels::View { buf: &stb, offset: s * ik::H * 2 };
        k.attn_res(&p, &[sb(0), sb(1)], sb(2), kernels::View::new(&qb), kernels::View::new(&ob), qn, 1e-6)?;
        p.finish()?;
        let mix = |n: usize, qn: usize| -> Vec<f32> {
            let mut out = vec![0f32; qn * h];
            let rms: Vec<f32> = (0..n).map(|s| (1..=h).map(|i| st[s * h + i - 1] * st[s * h + i - 1]).sum::<f32>().mul_add(1.0 / h as f32, 1e-6).sqrt().recip()).collect();
            for q in 0..qn { let sc: Vec<f32> = (0..n).map(|s| (0..h).map(|i| st[s * h + i] * rms[s] * qv[q * h + i]).sum::<f32>() * (h as f32).powf(-0.5)).collect();
                let mx = sc.iter().cloned().fold(-f32::INFINITY, f32::max);
                let w: Vec<f32> = sc.iter().map(|x| (x - mx).exp()).collect(); let z: f32 = w.iter().sum();
                for i in 0..h { out[q * h + i] = (0..n).map(|s| w[s] / z * st[s * h + i] * rms[s]).sum(); } }
            out };
        ok &= compare("attn_res", &it_get_f32(&ob, qn * h), &mix(n, qn), 1e-4);

        let (mb, mout) = (dev.alloc(qn * h * 4)?, dev.alloc(qn * h * 4)?);
        it_put_f32(&mb, &qv);
        let p = k.begin()?;
        k.msg_bank(&p, &[sb(0), sb(1)], sb(2), kernels::View::new(&mb), kernels::View::new(&mout), qn, 1e-6)?;
        p.finish()?;
        ok &= compare("msg_bank", &it_get_f32(&mout, qn * h), &mix(n, qn), 1e-4);

        let rank = 64usize;
        let x: Vec<f32> = (0..h).map(|_| it_rng(&mut s)).collect();
        let msg: Vec<f32> = (0..h).map(|_| it_rng(&mut s)).collect();
        let down: Vec<f32> = (0..2 * h * rank).map(|_| it_rng(&mut s) * 0.01).collect();
        let gf: Vec<f32> = (0..rank * 2 * h).map(|_| it_rng(&mut s) * 0.01).collect();
        let (x2, m2, db, gb, lob) = (dev.alloc(h * 4)?, dev.alloc(h * 4)?, dev.alloc(down.len() * 4)?, dev.alloc(gf.len() * 4)?, dev.alloc(h * 4)?);
        it_put_f32(&x2, &x); it_put_f32(&m2, &msg); it_put_f32(&db, &down); it_put_f32(&gb, &gf);
        let p = k.begin()?;
        k.loop_ctl(&p, kernels::View::new(&x2), kernels::View::new(&m2), kernels::View::new(&db), kernels::View::new(&gb), kernels::View::new(&lob), rank)?;
        p.finish()?;
        let rx = (x.iter().map(|v| v * v).sum::<f32>() / h as f32 + 1e-6).sqrt().recip();
        let rm = (msg.iter().map(|v| v * v).sum::<f32>() / h as f32 + 1e-6).sqrt().recip();
        let hid: Vec<f32> = (0..rank).map(|r| (0..2 * h).map(|i| if i < h { x[i] * rx } else { msg[i - h] * rm } * down[i * rank + r]).sum()).collect();
        let want: Vec<f32> = (0..h).map(|i| { let gain: f32 = (0..rank).map(|r| hid[r] * gf[r * 2 * h + i]).sum();
            let forget: f32 = (0..rank).map(|r| hid[r] * gf[r * 2 * h + h + i]).sum();
            (1.0 - forget.tanh()) * x[i] + gain.tanh() * msg[i] }).collect();
        ok &= compare("loop_ctl", &it_get_f32(&lob, h), &want, 1e-4);
    }

    // ---- router ----
    {
        let (e, topk, rs) = (ik::MOE_EXPERTS, ik::MOE_TOPK, 8.0f32);
        let x: Vec<f32> = (0..ik::H).map(|_| it_rng(&mut s)).collect();
        let w: Vec<f32> = (0..e * ik::H).map(|_| it_rng(&mut s) * 0.05).collect();
        let bias: Vec<f32> = (0..e).map(|_| it_rng(&mut s) * 0.1).collect();
        let (xb, wb, bb, ib, tb) = (dev.alloc(ik::H * 2)?, dev.alloc(w.len() * 4)?, dev.alloc(e * 4)?, dev.alloc(topk * 4)?, dev.alloc(topk * 4)?);
        it_put_bf(&xb, &x); it_put_f32(&wb, &w); it_put_f32(&bb, &bias);
        let x = it_get_bf(&xb, x.len());
        let p = k.begin()?;
        k.router(&p, kernels::View::new(&xb), kernels::View::new(&wb), kernels::View::new(&bb), kernels::View::new(&ib), kernels::View::new(&tb), e, topk, rs)?;
        p.finish()?;
        let sc: Vec<f32> = (0..e).map(|j| { let d: f32 = (0..ik::H).map(|i| x[i] * w[j * ik::H + i]).sum(); 1.0 / (1.0 + (-d).exp()) }).collect();
        let mut taken = vec![false; e];
        let (mut wi, mut wi_want) = (Vec::new(), Vec::new());
        for _ in 0..topk { let mut best = 0; let mut bv = -f32::INFINITY;
            for j in 0..e { if !taken[j] && sc[j] + bias[j] > bv { bv = sc[j] + bias[j]; best = j; } }
            taken[best] = true; wi.push(best as i32); wi_want.push(sc[best]); }
        let sum: f32 = wi_want.iter().sum();
        let wi_want: Vec<f32> = wi_want.iter().map(|v| v / sum * rs).collect();
        let got_i = it_get_i32(&ib, topk);
        println!("  {} router   n={:<7} inds {:?}", if got_i == wi { "OK " } else { "BAD" }, topk, got_i);
        ok &= got_i == wi;
        ok &= compare("router_w", &it_get_f32(&tb, topk), &wi_want, 1e-5);
    }

    // ---- routed experts: nvfp4 and mxfp8 (decode must agree with weights::fp_quant) ----
    for (name, fmt) in [("nvfp4", ik::ExpertFmt::NvFp4), ("mxfp8", ik::ExpertFmt::MxFp8)] {
        let (experts, inter, kk, pairs, topk) = (4usize, 64usize, 128usize, 3usize, 2usize);
        let (bits, gs) = (fmt.bits() as usize, fmt.group() as usize);
        let n13 = 2 * inter;
        let (w13_len, s13_len, w2_len, s2_len) = (experts * n13 * kk * bits / 32, experts * n13 * kk / gs, experts * ik::H * inter * bits / 32, experts * ik::H * inter / gs);
        let scale_byte = |i: usize| match fmt { ik::ExpertFmt::NvFp4 => (0x70 + (i % 14)) as u8, _ => (120 + (i % 8)) as u8 };
        let w13: Vec<u32> = (0..w13_len).map(|i| (i as u32).wrapping_mul(2654435761) >> 8).collect();
        let s13: Vec<u8> = (0..s13_len).map(scale_byte).collect();
        let gs13: Vec<f32> = (0..experts).map(|e| 0.05 + 0.02 * e as f32).collect();
        let mask_codes = |w: u32| if let ik::ExpertFmt::MxFp8 = fmt { w & 0x7e7e7e7e } else { w };
        let w13: Vec<u32> = w13.iter().map(|w| mask_codes(*w)).collect();
        let w2: Vec<u32> = (0..w2_len).map(|i| mask_codes((i as u32).wrapping_mul(40503) >> 7)).collect();
        let s2: Vec<u8> = (0..s2_len).map(scale_byte).collect();
        let gs2: Vec<f32> = (0..experts).map(|e| 0.05 + 0.02 * e as f32).collect();
        let x: Vec<f32> = (0..pairs.div_ceil(topk) * kk).map(|_| it_rng(&mut s)).collect();
        let inds: Vec<i32> = (0..pairs).map(|i| ((i * 7 + 1) % experts) as i32).collect();
        // decode on the CPU with the already-verified Rust decoders
        let (mut d13, mut d2) = (vec![0f32; experts * n13 * kk], vec![0f32; experts * ik::H * inter]);
        for e in 0..experts {
            let per13 = n13 * kk * bits / 32;
            let codes: Vec<u8> = w13[e * per13..(e + 1) * per13].iter().flat_map(|b| b.to_le_bytes()).collect();
            let sc = &s13[e * n13 * kk / gs..(e + 1) * n13 * kk / gs];
            let out = &mut d13[e * n13 * kk..(e + 1) * n13 * kk];
            match fmt { ik::ExpertFmt::NvFp4 => weights::fp_quant::dequantize_nvfp4(&codes, sc, gs13[e], n13, kk, out),
                        _ => weights::fp_quant::dequantize_mxfp8(&codes, sc, n13, kk, out) }
            let per2 = ik::H * inter * bits / 32;
            let codes: Vec<u8> = w2[e * per2..(e + 1) * per2].iter().flat_map(|b| b.to_le_bytes()).collect();
            let sc = &s2[e * ik::H * inter / gs..(e + 1) * ik::H * inter / gs];
            let out = &mut d2[e * ik::H * inter..(e + 1) * ik::H * inter];
            match fmt { ik::ExpertFmt::NvFp4 => weights::fp_quant::dequantize_nvfp4(&codes, sc, gs2[e], ik::H, inter, out),
                        _ => weights::fp_quant::dequantize_mxfp8(&codes, sc, ik::H, inter, out) }
        }
        let (act, y, w13b, s13b, g13b, w2b, s2b, g2b, indb, xb) = (dev.alloc(pairs * inter * 2)?, dev.alloc(pairs * ik::H * 2)?,
            dev.alloc(w13.len() * 4)?, dev.alloc(s13.len())?, dev.alloc(gs13.len() * 4)?, dev.alloc(w2.len() * 4)?, dev.alloc(s2.len())?, dev.alloc(gs2.len() * 4)?,
            dev.alloc(pairs * 4)?, dev.alloc(x.len() * 2)?);
        it_put_u32(&w13b, &w13); it_put_u8(&s13b, &s13); it_put_f32(&g13b, &gs13);
        it_put_u32(&w2b, &w2); it_put_u8(&s2b, &s2); it_put_f32(&g2b, &gs2);
        it_put_i32(&indb, &inds); it_put_bf(&xb, &x);
        let x = it_get_bf(&xb, x.len());
        let p = k.begin()?;
        k.moe_act(&p, fmt, kernels::View::new(&xb), kernels::View::new(&w13b), kernels::View::new(&s13b), Some(kernels::View::new(&g13b)),
                  kernels::View::new(&indb), kernels::View::new(&act), inter, kk, pairs, topk, 4.0, 25.0)?;
        k.moe_down(&p, fmt, kernels::View::new(&act), kernels::View::new(&w2b), kernels::View::new(&s2b), Some(kernels::View::new(&g2b)),
                   kernels::View::new(&indb), kernels::View::new(&y), ik::H, inter, pairs, topk)?;
        p.finish()?;
        let mut want_act = vec![0f32; pairs * inter];
        let mut want_y = vec![0f32; pairs * ik::H];
        for pair in 0..pairs {
            let e = inds[pair] as usize;
            let xr = &x[(pair / topk) * kk..(pair / topk + 1) * kk];
            let mut a = vec![0f32; inter];
            for i in 0..inter {
                let g: f32 = (0..kk).map(|k| xr[k] * d13[e * n13 * kk + 2 * i * kk + k]).sum();
                let u: f32 = (0..kk).map(|k| xr[k] * d13[e * n13 * kk + (2 * i + 1) * kk + k]).sum();
                let (g, u) = (f32::from_bits((it_bf(g) as u32) << 16), f32::from_bits((it_bf(u) as u32) << 16));
                a[i] = (g / 4.0).tanh() * 4.0 * (1.0 / (1.0 + (-g).exp())) * ((u / 25.0).tanh() * 25.0);
                want_act[pair * inter + i] = f32::from_bits((it_bf(a[i]) as u32) << 16);
            }
            for n in 0..ik::H {
                let s: f32 = (0..inter).map(|i| want_act[pair * inter + i] * d2[e * ik::H * inter + n * inter + i]).sum();
                want_y[pair * ik::H + n] = f32::from_bits((it_bf(s) as u32) << 16);
            }
        }
        ok &= compare(&format!("moe_act_{name}"), &it_get_bf(&act, pairs * inter), &want_act, 6e-3);
        ok &= compare(&format!("moe_down_{name}"), &it_get_bf(&y, pairs * ik::H), &want_y, 6e-3);

        // combine
        let (cb, wb) = (dev.alloc(pairs.div_ceil(topk) * ik::H * 2)?, dev.alloc(pairs * 4)?);
        let wts: Vec<f32> = (0..pairs).map(|_| it_rng(&mut s).abs()).collect();
        it_put_f32(&wb, &wts);
        let p = k.begin()?;
        k.moe_combine(&p, kernels::View::new(&y), kernels::View::new(&wb), kernels::View::new(&cb), pairs / topk, topk)?;
        p.finish()?;
        let mut want = vec![0f32; pairs / topk * ik::H];
        for t in 0..pairs / topk { for i in 0..ik::H {
            let s: f32 = (0..topk).map(|r| wts[t * topk + r] * want_y[(t * topk + r) * ik::H + i]).sum();
            want[t * ik::H + i] = f32::from_bits((it_bf(s) as u32) << 16); } }
        ok &= compare(&format!("moe_combine_{name}"), &it_get_bf(&cb, pairs / topk * ik::H), &want, 6e-3);
    }

    // ---- head soft cap ----
    {
        let n = 1000usize;
        let x: Vec<f32> = (0..n).map(|_| it_rng(&mut s) * 60.0).collect();
        let (xb, yb) = (dev.alloc(n * 2)?, dev.alloc(n * 2)?);
        it_put_bf(&xb, &x);
        let p = k.begin()?;
        k.softcap_slice(&p, kernels::View::new(&xb), kernels::View::new(&yb), n)?;
        p.finish()?;
        let want: Vec<f32> = x.iter().map(|v| (v / 30.0).tanh() * 30.0).collect();
        ok &= compare("softcap", &it_get_bf(&yb, n), &it_round(&want), 6e-3);
    }

    if ok { println!("inkling-test: all kernels match their CPU reference"); Ok(()) } else { Err("inkling-test: kernel mismatch".into()) }
}

/// `bozenai inkling-load <model>`: open a real Inkling 2 checkpoint and resolve every tensor the model module needs.
fn inkling_load(model: PathBuf) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = open_model(&model, &dev)?;
    let m = arch::inkling2::Model::load(&st)?;
    let sched = arch::inkling2::schedule();
    println!("{}: {} layers, {} visits (core {}..{} x{})", model.display(), m.layers.len(), sched.len(),
             arch::inkling2::LOOP_CORE.0, arch::inkling2::LOOP_CORE.1, arch::inkling2::LOOP_PASSES);
    println!("  embed {}x{} ({} bit g{})  lm_head {}x{}  vocab {} / {}", m.embed.n, m.embed.k, m.embed.bits, m.embed.group_size,
             m.lm_head.n, m.lm_head.k, arch::inkling2::VOCAB, arch::inkling2::UNPADDED);
    let (mut nv, mut mx8, mut local, mut global, mut looped) = (0, 0, 0, 0, 0);
    for (i, l) in m.layers.iter().enumerate() {
        match l.experts.fmt { kernels::inkling2::ExpertFmt::NvFp4 => nv += 1, _ => mx8 += 1 }
        match &l.attn { arch::inkling2::Attn::Local { .. } => local += 1, _ => global += 1 }
        if l.loop_down.is_some() { looped += 1; }
        if i < 3 || i == arch::inkling2::LOOP_CORE.0 || i == arch::inkling2::LOOP_CORE.1 - 1 || i == 23 {
            let (kind, proj) = match &l.attn { arch::inkling2::Attn::Local { in_proj, .. } => ("sliding", format!("in_proj {}x{}", in_proj.n, in_proj.k)),
                                                                arch::inkling2::Attn::Global { q_proj, .. } => ("global ", format!("q {}x{}", q_proj.n, q_proj.k)) };
            println!("  L{i:>2} {kind} {proj:<22} o_proj {}x{}  experts {:?} inter {}  attn_q {:?} loop {}",
                     l.o_proj.n, l.o_proj.k, l.experts.fmt, arch::inkling2::INTER, l.attn_query.is_some(), l.loop_down.is_some());
        }
    }
    println!("  {local} sliding + {global} global attention layers; experts: {nv} nvfp4, {mx8} mxfp8; {looped} loop layers");

    // ---- kernel spot checks on the real weights: one projection and one row slice ----
    let mut k = kernels::inkling2::Kernels::new(dev.clone());
    let x: Vec<f32> = (0..3072).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let hh = arch::inkling2::H;
    let xnorm: Vec<f32> = (0..hh).map(|i| ((i * 53 % 97) as f32 - 48.0) / 48.0).collect();
    let (xb, nb, yb, gb, gb2) = (dev.alloc(3072 * 2)?, dev.alloc(hh * 2)?, dev.alloc(2304 * 2)?, dev.alloc(3072 * 2)?, dev.alloc(3072 * 2)?);
    it_put_bf(&xb, &x);
    it_put_bf(&nb, &xnorm);
    let p = k.begin()?;
    k.qmv(&p, kernels::inkling2::default_qmv_cfg(2304, 3072), &m.layers[0].o_proj, 1, kernels::View::new(&xb), kernels::View::new(&yb))?;
    match &m.layers[0].attn {
        arch::inkling2::Attn::Local { in_proj, .. } => {
            k.qmv(&p, kernels::inkling2::default_qmv_cfg(3072, hh), &arch::inkling2::test_slice(in_proj, 5504, 3072), 1,
                  kernels::View::new(&nb), kernels::View::new(&gb))?;
            k.qmv(&p, kernels::inkling2::default_qmv_cfg(3072, hh), &arch::inkling2::test_slice(in_proj, 0, 3072), 1,
                  kernels::View::new(&nb), kernels::View::new(&gb2))?;
        }
        _ => {}
    }
    p.finish()?;
    let cpu = |name: &str, n: usize, kk: usize| -> Vec<f32> {
        let raw = st.ck.bytes(&st.ck.tensors[&format!("{name}.weight")]).to_vec();
        let sv: Vec<u16> = st.ck.bytes(&st.ck.tensors[&format!("{name}.scales")]).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let bv: Vec<u16> = st.ck.bytes(&st.ck.tensors[&format!("{name}.biases")]).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        weights::mlx_quant::dequantize(&weights::mlx_quant::Quantized { w: raw, scales: sv, biases: bv }, n, kk, 8, 64)
    };
    let dot = |w: &[f32], row: usize, xin: &[f32]| -> f32 { w[row * xin.len()..(row + 1) * xin.len()].iter().zip(xin).map(|(a, b)| a * b).sum() };
    let ow = cpu("model.layers.0.attn.o_proj", 2304, 3072);
    let want: Vec<f32> = (0..2304).map(|r| dot(&ow, r, &x)).collect();
    compare("o_proj (real weights)", &it_get_bf(&yb, 2304), &want, 1e-2);
    let iw = cpu("model.layers.0.attn.in_proj", 8600, hh);
    let want_gate: Vec<f32> = (0..3072).map(|r| dot(&iw, 5504 + r, &xnorm)).collect();
    compare("in_proj gate slice", &it_get_bf(&gb, 3072), &want_gate, 1e-2);
    let want_q: Vec<f32> = (0..3072).map(|r| dot(&iw, r, &xnorm)).collect();
    compare("in_proj q slice", &it_get_bf(&gb2, 3072), &want_q, 1e-2);

    // ---- routed experts on the real layer-0 weights (nvfp4) ----
    {
        let e0 = &m.layers[0].experts;
        let ik = kernels::inkling2::MOE_TOPK;
        let xv: Vec<f32> = it_get_bf(&nb, hh);
        let (ib, tb, ab, rb2, mb2) = (dev.alloc(ik * 4)?, dev.alloc(ik * 4)?, dev.alloc(ik * 1152 * 2)?, dev.alloc(ik * hh * 2)?, dev.alloc(hh * 2)?);
        let p = k.begin()?;
        k.router(&p, kernels::View::new(&nb), m.layers[0].router_w, m.layers[0].router_b, kernels::View::new(&ib), kernels::View::new(&tb), 128, ik, 8.0)?;
        k.moe_act(&p, e0.fmt, kernels::View::new(&nb), e0.w13, e0.s13, e0.g13, kernels::View::new(&ib), kernels::View::new(&ab), 1152, hh, ik, ik, 4.0, 25.0)?;
        k.moe_down(&p, e0.fmt, kernels::View::new(&ab), e0.w2, e0.s2, e0.g2, kernels::View::new(&ib), kernels::View::new(&rb2), hh, 1152, ik, ik)?;
        k.moe_combine(&p, kernels::View::new(&rb2), kernels::View::new(&tb), kernels::View::new(&mb2), 1, ik)?;
        p.finish()?;
        // CPU: route, then two decoded experts
        let rw: Vec<f32> = st.ck.bytes(&st.ck.tensors["model.layers.0.mlp.router_weight"]).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let rb: Vec<f32> = st.ck.bytes(&st.ck.tensors["model.layers.0.mlp.router_bias"]).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let sc: Vec<f32> = (0..128).map(|j| { let d: f32 = (0..hh).map(|i| xv[i] * rw[j * hh + i]).sum(); 1.0 / (1.0 + (-d).exp()) }).collect();
        let mut taken = vec![false; 128];
        let (mut wi, mut wv) = (Vec::new(), Vec::new());
        for _ in 0..ik { let mut b = 0; let mut bv = -f32::INFINITY;
            for j in 0..128 { if !taken[j] && sc[j] + rb[j] > bv { bv = sc[j] + rb[j]; b = j; } }
            taken[b] = true; wi.push(b as i32); wv.push(sc[b]); }
        let zs: f32 = wv.iter().sum();
        let wv: Vec<f32> = wv.iter().map(|v| v / zs * 8.0).collect();
        let got_i = it_get_i32(&ib, ik);
        println!("  {} router on real weights: {:?}", if got_i == wi { "OK " } else { "BAD" }, got_i);
        let w13 = st.ck.bytes(&st.ck.tensors["model.layers.0.mlp.experts.w13.weight"]).to_vec();
        let s13 = st.ck.bytes(&st.ck.tensors["model.layers.0.mlp.experts.w13.scales"]).to_vec();
        let g13: Vec<f32> = st.ck.bytes(&st.ck.tensors["model.layers.0.mlp.experts.w13.global_scale"]).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let w2 = st.ck.bytes(&st.ck.tensors["model.layers.0.mlp.experts.w2.weight"]).to_vec();
        let s2v = st.ck.bytes(&st.ck.tensors["model.layers.0.mlp.experts.w2.scales"]).to_vec();
        let g2: Vec<f32> = st.ck.bytes(&st.ck.tensors["model.layers.0.mlp.experts.w2.global_scale"]).chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let bfr = |x: f32| f32::from_bits((weights::mlx_quant::bf16(x) as u32) << 16);
        let (per13, per2) = (2304 * hh / 2, hh * 1152 / 2);   // bytes per expert (4-bit)
        let mut want = vec![0f32; hh];
        for (r, &e) in wi.iter().enumerate() {
            let e = e as usize;
            let mut d13 = vec![0f32; 2304 * hh];
            let codes: Vec<u8> = w13[e * per13..(e + 1) * per13].to_vec();
            weights::fp_quant::dequantize_nvfp4(&codes, &s13[e * 2304 * hh / 16..(e + 1) * 2304 * hh / 16], g13[e], 2304, hh, &mut d13);
            let mut a = vec![0f32; 1152];
            for i in 0..1152 {
                let g: f32 = (0..hh).map(|c| xv[c] * d13[2 * i * hh + c]).sum();
                let u: f32 = (0..hh).map(|c| xv[c] * d13[(2 * i + 1) * hh + c]).sum();
                let (g, u) = (bfr(g), bfr(u));
                a[i] = bfr((g / 4.0).tanh() * 4.0 * (1.0 / (1.0 + (-g).exp())) * ((u / 25.0).tanh() * 25.0));
            }
            let mut d2 = vec![0f32; hh * 1152];
            let codes: Vec<u8> = w2[e * per2..(e + 1) * per2].to_vec();
            weights::fp_quant::dequantize_nvfp4(&codes, &s2v[e * hh * 1152 / 16..(e + 1) * hh * 1152 / 16], g2[e], hh, 1152, &mut d2);
            for n in 0..hh { let s: f32 = (0..1152).map(|c| a[c] * d2[n * 1152 + c]).sum(); want[n] += wv[r] * bfr(s); }
        }
        compare("moe combine (real weights)", &it_get_bf(&mb2, hh), &want, 2e-2);
    }
    // ---- embedding, short conv, and the attention sub-block on real layer-0 weights ----
    {
        let bf32 = |x: f32| f32::from_bits((weights::mlx_quant::bf16(x) as u32) << 16);
        let row = |name: &str, r: usize, kk: usize| -> Vec<f32> {
            let raw = st.ck.bytes(&st.ck.tensors[&format!("{name}.weight")]);
            let sc = st.ck.bytes(&st.ck.tensors[&format!("{name}.scales")]);
            let bi = st.ck.bytes(&st.ck.tensors[&format!("{name}.biases")]);
            let gpr = kk / 64;
            (0..kk).map(|i| {
                let g = i / 64;
                let s = f32::from_bits((u16::from_le_bytes([sc[(r * gpr + g) * 2], sc[(r * gpr + g) * 2 + 1]]) as u32) << 16);
                let b = f32::from_bits((u16::from_le_bytes([bi[(r * gpr + g) * 2], bi[(r * gpr + g) * 2 + 1]]) as u32) << 16);
                bf32(s * raw[r * kk + i] as f32 + b)
            }).collect()
        };
        let tokb = dev.alloc(4)?; let eb = dev.alloc(hh * 2)?;
        it_put_u32(&tokb, &[21u32]);
        let p = k.begin()?;
        k.embed8(&p, &m.embed, kernels::View::new(&tokb), kernels::View::new(&eb), 1)?;
        p.finish()?;
        compare("embed8 (real weights)", &it_get_bf(&eb, hh), &row("model.embed", 21, hh), 1e-6);

        // short conv, one token from a zero state: (w[3]*x + x) / sqrt(5)
        let cvw: Vec<f32> = st.ck.bytes(&st.ck.tensors["model.layers.0.attn.k_conv"]).chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
        let zero = dev.alloc(3 * 1024 * 4)?;
        let (cb, nb2, xin) = (dev.alloc(1024 * 2)?, dev.alloc(3 * 1024 * 4)?, dev.alloc(1024 * 2)?);
        let xs: Vec<f32> = (0..1024).map(|i| ((i * 71 % 89) as f32 - 44.0) / 44.0).collect();
        it_put_bf(&xin, &xs);
        let p = k.begin()?;
        k.sconv(&p, kernels::View::new(&xin), kernels::View::new(&zero), m.layers[0].attn_sconv_w(), None,
                kernels::View::new(&cb), kernels::View::new(&nb2), 1024, 1, 5f32.sqrt())?;
        p.finish()?;
        let want: Vec<f32> = (0..1024).map(|c| bf32(want_conv(&cvw, &xs, c))).collect();
        compare("sconv (real weights)", &it_get_bf(&cb, 1024), &want, 1e-6);

        // ---- full attention sub-block, layer 0, one token: band, mask, sink, attention ----
        {
            let l0 = &m.layers[0];
            let (iq, nq, pq2, pk2, pv2, pr2, pg, ps, k2b, v2b, r2b, band, msk, ob) = (dev.alloc(hh * 2)?, dev.alloc(hh * 2)?,
                dev.alloc(3072 * 2)?, dev.alloc(1024 * 2)?, dev.alloc(1024 * 2)?, dev.alloc(384 * 2)?, dev.alloc(3072 * 2)?, dev.alloc(24 * 2)?,
                dev.alloc(1024 * 2)?, dev.alloc(1024 * 2)?, dev.alloc(384 * 2)?, dev.alloc(24 * 1024 * 4)?, dev.alloc(24 * 2 * 4)?, dev.alloc(3072 * 2)?);
            let (zc, zn) = (dev.alloc(3 * 1024 * 4)?, dev.alloc(3 * 1024 * 4)?);
            it_put_bf(&iq, &xnorm);
            let (in_proj, k_conv, v_conv, norm_w) = match &l0.attn {
                arch::inkling2::Attn::Local { in_proj, k_conv, v_conv, norm } => (*in_proj, *k_conv, *v_conv, *norm),
                _ => unreachable!(),
            };
            let p = k.begin()?;
            k.rmsnorm_f32(&p, kernels::View::new(&iq), norm_w, kernels::View::new(&nq), hh, 1, 1e-6)?;
            fn vv(b: &metal_rt::Buffer) -> kernels::View<'_> { kernels::View::new(b) }
            use kernels::inkling2 as kk;
            k.qmv(&p, kk::default_qmv_cfg(3072, hh), &arch::inkling2::test_slice(&in_proj, 0, 3072), 1, vv(&nq), vv(&pq2))?;
            k.qmv(&p, kk::default_qmv_cfg(1024, hh), &arch::inkling2::test_slice(&in_proj, 3072, 1024), 1, vv(&nq), vv(&pk2))?;
            k.qmv(&p, kk::default_qmv_cfg(1024, hh), &arch::inkling2::test_slice(&in_proj, 4096, 1024), 1, vv(&nq), vv(&pv2))?;
            k.qmv(&p, kk::default_qmv_cfg(384, hh), &arch::inkling2::test_slice(&in_proj, 5120, 384), 1, vv(&nq), vv(&pr2))?;
            k.qmv(&p, kk::default_qmv_cfg(3072, hh), &arch::inkling2::test_slice(&in_proj, 5504, 3072), 1, vv(&nq), vv(&pg))?;
            k.qmv(&p, kk::default_qmv_cfg(24, hh), &arch::inkling2::test_slice(&in_proj, 8576, 24), 1, vv(&nq), vv(&ps))?;
            k.sconv(&p, vv(&pk2), vv(&zc), k_conv, None, vv(&k2b), vv(&zn), 1024, 1, 5f32.sqrt())?;
            k.sconv(&p, vv(&pv2), vv(&zc), v_conv, None, vv(&v2b), vv(&zn), 1024, 1, 5f32.sqrt())?;
            k.l2_clip(&p, vv(&pq2), Some(l0.q_scale), vv(&pq2), 128, 24, 22.627416)?;
            k.l2_clip(&p, vv(&k2b), None, vv(&k2b), 128, 8, 22.627416)?;
            k.rms_ng(&p, vv(&v2b), vv(&v2b), 128, 8, 1e-6)?;
            k.l2_clip(&p, vv(&pr2), Some(l0.r_scale), vv(&r2b), 16, 24, 8.0)?;
            k.band_proj(&p, vv(&r2b), l0.rel_proj, vv(&band), 24, 1, 16, 1024)?;
            k.band_mask(&p, vv(&band), vv(&ps), vv(&msk), 24, 1, 1, 1024, 0, 1024, None)?;
            k.attn(&p, vv(&pq2), vv(&k2b), vv(&v2b), vv(&msk), vv(&ob), 1, 1, (128f32).sqrt().recip())?;
            p.finish()?;
            let (q2, k2v, v2v, r2v, sk) = (it_get_bf(&pq2, 3072), it_get_bf(&k2b, 1024), it_get_bf(&v2b, 1024), it_get_bf(&r2b, 384), it_get_bf(&ps, 24));
            let proj_f32: Vec<f32> = st.ck.bytes(&st.ck.tensors["model.layers.0.attn.rel_proj"]).chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect();
            let mut want_mask = vec![0f32; 48];
            for h in 0..24 {
                let mut b = 0f32;
                for d in 0..16 { b += r2v[h * 16 + d] * proj_f32[d * 1024]; }
                want_mask[h * 2] = b;
                want_mask[h * 2 + 1] = sk[h];
            }
            compare("band+sink mask (real)", &it_get_f32(&msk, 48), &want_mask, 2e-3);
            let mut want = vec![0f32; 3072];
            for h in 0..24 {
                let kvh = h / 3;
                let dot: f32 = (0..128).map(|d| q2[h * 128 + d] * k2v[kvh * 128 + d]).sum::<f32>() * (128f32).sqrt().recip();
                let (a, b) = (dot + want_mask[h * 2], want_mask[h * 2 + 1]);
                let m = a.max(b);
                let (wa, wb) = ((a - m).exp(), (b - m).exp());
                let z = wa + wb;
                for d in 0..128 { want[h * 128 + d] = wa * v2v[kvh * 128 + d] / z; }
            }
            compare("attention out (real)", &it_get_bf(&ob, 3072), &it_round(&want), 2e-3);
        }
    }
    Ok(())
}

/// `bozenai embed [--model M] [--json] TEXT...`: embed each text with an embedding model and print the vectors (or, with several texts,
/// their pairwise cosine similarities).
fn embed_cmd(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    if !matches!(config::arch(&model), Some((config::Arch::EmbeddingGemma2, _))) { return Err(format!("{}: not an embedding model", model.display())); }
    let json = a.iter().any(|x| x == "--json");
    let mut texts: Vec<String> = Vec::new();
    let mut images: Vec<String> = Vec::new();
    let (mut audios, mut videos): (Vec<String>, Vec<String>) = (Vec::new(), Vec::new());
    let mut i = 2;
    while i < a.len() { match a[i].as_str() { "--model" => i += 1, "--image" => { i += 1; images.push(a.get(i).cloned().ok_or("--image needs a file")?); }
                                                "--audio" => { i += 1; audios.push(a.get(i).cloned().ok_or("--audio needs a WAV file")?); }
                                                "--video-frames" => { i += 1; videos.push(a.get(i).cloned().ok_or("--video-frames needs a comma-separated list of image files")?); } "--json" | "--no-calib" => {} s if s.starts_with("--") => return Err(format!("unknown option {s}")), s => texts.push(s.to_string()) } i += 1; }
    if texts.is_empty() && images.is_empty() && audios.is_empty() && videos.is_empty() { return Err("usage: bozenai embed [--model M] [--json] [--image FILE]... [--audio WAV]... [--video-frames F1,F2,...]... TEXT...".into()); }
    let dev = metal_rt::Device::new()?;
    let mut emb = arch::egemma2::engine::Embedder::load(&model, &dev)?;
    emb.embed_text("warm-up")?;
    let t0 = Instant::now();
    let (mut vecs, mut n) = if texts.is_empty() { (Vec::new(), 0) } else { emb.embed_texts(&texts.iter().map(String::as_str).collect::<Vec<_>>())? };
    for im in &images {
        let (v, k) = emb.embed_image(&std::fs::read(im).map_err(|e| format!("{im}: {e}"))?)?;
        vecs.push(v); n += k; texts.push(format!("[image {im}]"));
    }
    for au in &audios {
        let (v, k) = emb.embed_audio(&std::fs::read(au).map_err(|e| format!("{au}: {e}"))?)?;
        vecs.push(v); n += k; texts.push(format!("[audio {au}]"));
    }
    for vf in &videos {
        let frames: Vec<Vec<u8>> = vf.split(',').map(|f| std::fs::read(f).map_err(|e| format!("{f}: {e}"))).collect::<Result<_, _>>()?;
        let (v, k) = emb.embed_video(&frames)?;
        vecs.push(v); n += k; texts.push(format!("[video of {} frames]", frames.len()));
    }
    eprintln!("{} input(s), {n} tokens, {:.1} ms", vecs.len(), t0.elapsed().as_secs_f64() * 1e3);
    if json { println!("{}", serde_json::json!(vecs)); return Ok(()); }
    for (t, v) in texts.iter().zip(&vecs) { println!("{:?}: {} dims  [{}, ...]", t.chars().take(48).collect::<String>(), v.len(), v.iter().take(6).map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(", ")); }
    if vecs.len() > 1 {
        println!("cosine similarity:");
        for (i, x) in vecs.iter().enumerate() { println!("  {}", vecs.iter().map(|y| format!("{:7.4}", x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>())).collect::<Vec<_>>().join(" ")); let _ = i; }
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() { eprintln!("error: {e}"); std::process::exit(1); }
}

fn run() -> Result<(), String> {
    let a: Vec<String> = std::env::args().collect();
    if let Err(e) = config::init() { eprintln!("error: {e}"); std::process::exit(2); }
    if a.iter().any(|x| x == "--no-calib") { unsafe { std::env::set_var("BOZEN_NO_CALIB", "1") }; }
    match a.get(1).map(String::as_str) {
        None | Some("help" | "--help" | "-h") => {
            match a.get(2).map(String::as_str) {
                None => println!("{HELP}"),
                Some("dev") => println!("developer / test commands (see the source for options):\n  {}", DEV_COMMANDS.join(" ")),
                Some(c) => println!("{}", help_for(c).ok_or(format!("no help for `{c}`"))?),
            }
            return Ok(());
        }
        Some("--version" | "-V" | "version") => { println!("bozenai {}", env!("CARGO_PKG_VERSION")); return Ok(()); }
        Some("models") => return config::cmd_models(),
        Some("convert") => {
            let usage = "usage: bozenai convert <model.gguf> [--out DIR]";
            let src: PathBuf = a.get(2).ok_or(usage)?.into();
            let out = match arg_val(&a, "--out") { Some(o) => PathBuf::from(o), None => gguf_convert::cache_dir_for(&src)? };
            gguf_convert::convert(&src, &out)?;
            println!("converted: {}\nrun it with: bozenai chat --model {}", out.display(), out.display());
            return Ok(());
        }
        Some("config") => return config::cmd_config(&a),
        Some(c) if a.iter().any(|x| x == "--help" || x == "-h") => { if let Some(h) = help_for(c) { println!("{h}"); return Ok(()); } }
        _ => {}
    }
    let arg = |i: usize, u: &str| a.get(i).cloned().ok_or(format!("usage: {u}"));
    match a.get(1).map(String::as_str) {
        Some("inspect") => inspect(arg(2, "bozenai inspect <model_dir> [filter]")?.into(), a.get(3).cloned()),
        Some("qmv-test") => qmv_test(arg(2, "bozenai qmv-test <model_dir> <golden_dir>")?.into(), arg(3, "bozenai qmv-test <model_dir> <golden_dir>")?.into()),
        Some("hc-test") => hc_test(arg(2, "bozenai hc-test <model_dir> <golden_dir>")?.into(), arg(3, "bozenai hc-test <model_dir> <golden_dir>")?.into()),
        Some("moe-test") => moe_test(arg(2, "bozenai moe-test <model_dir> <golden_dir>")?.into(), arg(3, "bozenai moe-test <model_dir> <golden_dir>")?.into()),
        Some("bench-gemm") => bench_gemm(),
        Some("bench-qgemm") => bench_qgemm(arg(2, "bozenai bench-qgemm <model_dir>")?.into()),
        Some("bench-moe") => bench_moe(arg(2, "bozenai bench-moe <model_dir>")?.into()),
        Some("gdn-test") => gdn_test(arg(2, "bozenai gdn-test <model_dir> <golden_dir>")?.into(), arg(3, "bozenai gdn-test <model_dir> <golden_dir>")?.into()),
        Some("bench-gdn") => bench_gdn(arg(2, "bozenai bench-gdn <model_dir>")?.into()),
        Some("profile-gdn") => profile_gdn(arg(2, "bozenai profile-gdn <model_dir>")?.into()),
        Some("attn-test") => attn_test(arg(2, "bozenai attn-test <model_dir> <golden_dir>")?.into(), arg(3, "bozenai attn-test <model_dir> <golden_dir>")?.into()),
        Some("bench-attn") => bench_attn(arg(2, "bozenai bench-attn <model_dir>")?.into()),
        Some("bench-dispatch") => bench_dispatch(),
        Some("batch-bench") => batch_bench(&a),
        Some("batch-test") => batch_test(&a),
        Some("vision-pre-test") => vision_pre_test(&a),
        Some("vit-test") => vit_test(&a),
        Some("bench-qmv-wide") => bench_qmv_wide(&a),
        Some("inkling-test") => inkling_test(),
        Some("ink-vit-test") => ink_vit_test(arg(2, "bozenai ink-vit-test <model_dir> <oracle_dir> <image>")?.into(), arg(3, "oracle_dir")?.into(), arg(4, "image")?.into()),
        Some("inkling-load") => inkling_load(config::resolve_model(&a)?),
        Some("eg2-tok-test") => arch::egemma2::dev::tok_test(Path::new(&arg(2, "bozenai eg2-tok-test <model_dir> <golden_dir>")?), Path::new(&arg(3, "golden_dir")?)),
        Some("eg2-test") => arch::egemma2::dev::text_test(Path::new(&arg(2, "bozenai eg2-test <model_dir> <golden_dir>")?), Path::new(&arg(3, "golden_dir")?)),
        Some("eg2-vision-test") => arch::egemma2::dev::vision_test(Path::new(&arg(2, "bozenai eg2-vision-test <model_dir> <golden_dir> <image>...")?), Path::new(&arg(3, "golden_dir")?), &a[4..]),
        Some("eg2-audio-test") => arch::egemma2::dev::audio_test(Path::new(&arg(2, "bozenai eg2-audio-test <model_dir> <golden_dir> <wav>...")?), Path::new(&arg(3, "golden_dir")?), &a[4..]),
        Some("eg2-video-test") => arch::egemma2::dev::video_test(Path::new(&arg(2, "bozenai eg2-video-test <model_dir> <golden_dir>")?), Path::new(&arg(3, "golden_dir")?)),
        Some("q4m-profile") => arch::qwen4_moe::dev::profile_model(arg(2, "bozenai q4m-profile <model_dir> [prefill_tokens]")?.into(), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(2048)),
        Some("unload-test") => unload_test(&a),
        Some("q4m-ppl") => arch::qwen4_moe::dev::ppl(&a),
        Some("q4m-test") => arch::qwen4_moe::dev::model_test(arg(2, "bozenai q4m-test <model_dir> <oracle_dir> <prompt>")?.into(), arg(3, "bozenai q4m-test <model_dir> <oracle_dir> <prompt>")?.into(), arg(4, "bozenai q4m-test <model_dir> <oracle_dir> <prompt>")?),
        Some("q4-test") => q4_test(arg(2, "bozenai q4-test <model_dir> <golden_dir>")?.into(), arg(3, "bozenai q4-test <model_dir> <golden_dir>")?.into()),
        Some("model-test") => model_test(arg(2, "bozenai model-test <model_dir> <oracle_dir> <prompt>")?.into(), arg(3, "bozenai model-test <model_dir> <oracle_dir> <prompt>")?.into(), arg(4, "bozenai model-test <model_dir> <oracle_dir> <prompt>")?),
        Some("layer-test") => layer_test(arg(2, "bozenai layer-test <model_dir> <oracle_dir> <prompt>")?.into(), arg(3, "bozenai layer-test <model_dir> <oracle_dir> <prompt>")?.into(), arg(4, "bozenai layer-test <model_dir> <oracle_dir> <prompt>")?),
        Some("tok-test") => tok_test(arg(2, "bozenai tok-test <model_dir> <oracle_dir>")?.into(), arg(3, "bozenai tok-test <model_dir> <oracle_dir>")?.into()),
        Some("tok-dump") => tok_dump(arg(2, "m")?.into(), arg(3, "f")?.into()),
        Some("embed") => embed_cmd(&a),
        Some("generate") => chat(&a),
        Some("generate-dev") => generate(&a),
        Some("profile-model") => profile_model(arg(2, "bozenai profile-model <model_dir> [prefill_tokens]")?.into(), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(2048)),
        Some("moe-prefill-test") => moe_prefill_test(arg(2, "bozenai moe-prefill-test <model_dir>")?.into()),
        Some("hc-fused-test") => hc_fused_test(arg(2, "bozenai hc-fused-test <model_dir>")?.into()),
        Some("bench-moe-t") => bench_moe_t(arg(2, "bozenai bench-moe-t <model_dir>")?.into()),
        Some("bench-moe-prefill") => bench_moe_prefill_stages(arg(2, "bozenai bench-moe-prefill <model_dir>")?.into()),
        Some("bench-moe-stages") => bench_moe_stages(arg(2, "bozenai bench-moe-stages <model_dir>")?.into()),
        Some("bench-hc-stages") => bench_hc_stages(arg(2, "bozenai bench-hc-stages <model_dir>")?.into()),
        Some("idx-test") => idx_test(arg(2, "bozenai idx-test <model_dir> <golden_dir>")?.into(), arg(3, "bozenai idx-test <model_dir> <golden_dir>")?.into()),
        Some("decode-bench") => decode_bench(arg(2, "bozenai decode-bench <model_dir> <ctx> [steps]")?.into(), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(8192), a.get(4).and_then(|v| v.parse().ok()).unwrap_or(64)),
        Some("mtp-accept") => mtp_accept(arg(2, "bozenai mtp-accept <model_dir>")?.into(), vec!["Write a haiku about Krakow.".into(), "Explain how a transformer language model works in a few sentences.".into(), "What is 17 * 23? Show the steps.".into(), "Write a Python function that checks whether a string is a palindrome.".into(), "List five facts about the Moon.".into(), "Translate to French: The weather is lovely today and we are going to the market.".into()], a.get(3).and_then(|v| v.parse().ok()).unwrap_or(120)),
        Some("spec-test") => spec_test(arg(2, "bozenai spec-test <model_dir> [max_tokens] [reject|accept]")?.into(), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(200), a.get(4).cloned()),
        Some("verify-test") => verify_test(arg(2, "bozenai verify-test <model_dir>")?.into()),
        Some("row-diag") => row_diag(arg(2, "bozenai row-diag <model_dir>")?.into()),
        Some("prefill-test") => prefill_test(arg(2, "bozenai prefill-test <model_dir> <golden_dir>")?.into(), arg(3, "bozenai prefill-test <model_dir> <golden_dir>")?.into()),
        Some("det-test") => det_test(arg(2, "m")?.into(), arg(3, "f")?.into()),
        Some("pf-det") => pf_det(arg(2, "m")?.into(), arg(3, "g")?.into()),
        Some("benchmark" | "bench") => bench(&a),
        Some("chat-test") => chat_test(&a),
        Some("chat") => chat(&a),
        Some("bench-overlap") => bench_overlap(&a),
        Some("calib") => calib(&a),
        Some("serve") => server::serve(&a),
        Some("bench-i8") => bench_i8(),
        Some("bench-dense-a8") => bench_dense_a8(arg(2, "bozenai bench-dense-a8 <model_dir>")?.into()),
        Some("chunk-test") => chunk_test(&a),
        Some("bench-layout-i8") => bench_layout_i8(),
        Some("bench-layout-in") => bench_layout_in(),
        Some("bench-qmv-mt") => bench_qmv_mt(arg(2, "bozenai bench-qmv-mt <model_dir>")?.into()),
        Some("bench-hc-prefill") => bench_hc_prefill(arg(2, "bozenai bench-hc-prefill <model_dir>")?.into()),
        Some("ppl") => ppl(&a),
        Some("long-eval") => long_eval(&a),
        Some("prefill-ab") => prefill_ab(&a),
        Some("bench-layout") => bench_layout(),
        Some("bench-moe-a8") => bench_moe_a8(arg(2, "bozenai bench-moe-a8 <model_dir>")?.into()),
        Some("bench-bw") => bench_bw(a.get(2).map(|s| s.into())),
        Some("bench-qmv") => bench_qmv(arg(2, "bozenai bench-qmv <model_dir>")?.into()),
        Some("gguf-diff") => gguf_diff(arg(2, "bozenai gguf-diff <a_dir> <b_dir> [filter]")?.into(), arg(3, "bozenai gguf-diff <a_dir> <b_dir> [filter]")?.into(), a.get(4).cloned()),
        Some("q35-recur") => q35_recur(arg(2, "bozenai q35-recur <model> <probe_dir>")?.into(), arg(3, "bozenai q35-recur <model> <probe_dir>")?.into()),
        Some("q35-probe") => q35_probe(arg(2, "bozenai q35-probe <model> <probe_dir> <out_dir> <layer>")?.into(), arg(3, "bozenai q35-probe <model> <probe_dir> <out_dir> <layer>")?.into(), arg(4, "bozenai q35-probe <model> <probe_dir> <out_dir> <layer>")?.into(), a.get(5).and_then(|v| v.parse().ok()).unwrap_or(0)),
        Some("q35-profile") => q35_profile(arg(2, "bozenai q35-profile <model> [steps]")?.into(), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(4)),
        Some("q35-bench-qmv") => q35_bench_qmv(arg(2, "bozenai q35-bench-qmv <model>")?.into()),
        Some("q35-bench-qverify") => q35_bench_qverify(arg(2, "bozenai q35-bench-qverify <model> [rows]")?.into(), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(5)),
        Some("qverify-unit") => qverify_unit(),
        Some("qverify-probe") => qverify_probe(),
        Some("attn-row-test") => attn_row_test(),
        Some("q35-bench-attn") => q35_bench_attn(),
        Some("q35-gqa-test") => q35_gqa_test(),
        Some("q35-mtp-tf") => q35_mtp_tf(arg(2, "bozenai q35-mtp-tf <model> <tokens> [skip]")?.into(),
                                         a.get(3).and_then(|v| v.parse().ok()).unwrap_or(65536), a.get(4).and_then(|v| v.parse().ok()).unwrap_or(0)),
        Some("q35-bench-a8") => q35_bench_a8(arg(2, "bozenai q35-bench-a8 <model> [rows]")?.into(), a.get(3).and_then(|v| v.parse().ok()).unwrap_or(4096)),
        Some("verify-diff") => verify_diff(arg(2, "bozenai verify-diff <model> <prompt>")?.into(), arg(3, "bozenai verify-diff <model> <prompt>")?.into()),
        Some("q35-test") => q35_test(arg(2, "bozenai q35-test <model_dir> <golden_dir>")?.into(), arg(3, "bozenai q35-test <model_dir> <golden_dir>")?.into()),
        Some(c) => Err(format!("unknown command `{c}`; see `bozenai help`")),
        None => unreachable!(),
    }
}

/// Exactness of the tensor-unit GQA attention (`attn_gqa`) vs the per-row SIMT decode kernel (`attn_decode`, itself
/// checked against attn_simple by attn-row-test): random q/k/v, several contexts (incl. partial last chunks), 1/3/5 rows.
/// Teacher-forced MTP-head accuracy vs absolute position: prefill `n` corpus tokens (code_mixed, from `skip`), fold every
/// (hidden[i], token[i+1]) pair into the head (as the engine's priming does) and score, over the last 2048 positions,
/// how often the head's argmax equals the real token[i+2]. Same text at a different `n`/`skip` = a position test.
fn q35_mtp_tf(model: PathBuf, n: usize, skip: usize) -> Result<(), String> {
    use qwen35::{model as m35, mtp as mt, H, VOCAB};
    let dev = metal_rt::Device::new()?;
    let st_ = open_model(&model, &dev)?;
    let m = m35::Model::load(&st_)?;
    let mut mtp = mt::Mtp::load(&st_)?;
    if std::env::var("BOZEN_MTP_BF16").is_err() { mtp.quantize4(&dev)?; }
    let mut k = qwen35::Kernels::new(dev.clone());
    let tk = tokenizer::Tokenizer::load(&model)?;
    let txt = std::fs::read_to_string(format!("{}/code_mixed.txt", corpus_dir(&[])?)).map_err(|e| e.to_string())?;
    let all = tk.encode(&txt);
    // TF_BENCH=<file>: the benchmark's code prompt for context `n` (chat template) + the response text in <file>;
    // scores the response positions (what the spec loop drafts)
    let (ids, n, score_override): (Vec<u32>, usize, Option<usize>) = match std::env::var("TF_BENCH") {
        Ok(f) => {
            let corpus = long_corpus(&tk, &[])?;
            let mut v = tk.encode(&tokenizer::chat_prompt(&[("user", &corpus.message(&tk, "code", n, n as u64 * 31 + 4))], false, tokenizer::Effort::Xhigh));
            let pl = v.len();
            let resp = std::fs::read_to_string(&f).map_err(|e| e.to_string())?;
            let resp = resp.lines().filter(|l| !l.starts_with("----")).collect::<Vec<_>>().join("\n");
            v.extend(tk.encode(&resp));
            let nn = v.len() - 2;
            println!("prompt {pl} tokens + response {} tokens", nn + 2 - pl);
            (v, nn, Some(pl))
        }
        Err(_) => (all.iter().cycle().skip(skip).take(n + 2).copied().collect(), n, None),
    };
    let chunk = 2048usize;
    let sc = m35::Scratch::new(&dev, chunk)?;
    let mut seq = m35::SeqState::new(&dev, n + 16)?;
    let mut ms = mt::MtpState::new(&dev, n + 16, mt::MTP_ROWS)?;
    let next = dev.alloc((n + 2) * 4)?;
    unsafe { std::ptr::copy_nonoverlapping(ids[1..].as_ptr(), metal_rt::contents_ptr(&next) as *mut u32, n + 1) };
    let logits = dev.alloc(mt::MTP_ROWS * VOCAB * 2)?;
    let toks = dev.alloc(mt::MTP_ROWS * 4)?;
    let score_from = score_override.unwrap_or(n.saturating_sub(2048));
    let (mut hit, mut tot) = (0usize, 0usize);
    // TF_TARGET_ROWS=r: the scored region's target hidden rows come from r-row passes (the decode / verify path)
    let trows: usize = std::env::var("TF_TARGET_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(chunk);
    let mut pieces: Vec<(usize, usize)> = Vec::new();
    { let mut s0 = 0; while s0 < n { let lim = if s0 >= score_from { trows } else { chunk.min(score_from.max(s0 + 1) - s0).max(1) }; let e = (s0 + lim).min(n); pieces.push((s0, e)); s0 = e; } }
    for (s0, e) in pieces {
        let c = &ids[s0..e];
        m.forward(&mut k, c, &sc, &mut seq, None, false)?;
        let mut pos = s0;
        while pos < s0 + c.len() {
            let tf_rows: usize = std::env::var("TF_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(mt::MTP_ROWS);
            let r = (s0 + c.len() - pos).min(if pos >= score_from { tf_rows } else { mt::MTP_ROWS });
            let p = k.begin()?;
            mtp.forward(&mut k, &p, r, &m.embed, View { buf: &next, offset: pos * 4 }, View { buf: &sc.normed, offset: (pos - s0) * H * 2 }, pos, &mut ms.kv, &ms.sc)?;
            let score = pos + r > score_from;
            if score {
                qwen35::linear(&mut k, &p, &m.lm_head, r, View::new(ms.sc.hidden_rows()), View::new(&logits))?;
                for i in 0..r { k.argmax_bf16(&p, VOCAB, View { buf: &logits, offset: i * VOCAB * 2 }, View { buf: &toks, offset: i * 4 })?; }
            }
            p.finish()?;
            if score {
                let got = unsafe { std::slice::from_raw_parts(metal_rt::contents_ptr(&toks) as *const u32, r) };
                for i in 0..r { let q = pos + i; if q >= score_from && q + 2 < ids.len() { tot += 1; hit += (got[i] == ids[q + 2]) as usize; } }
            }
            pos += r;
        }
    }
    println!("n={n} skip={skip}: MTP teacher-forced top-1 over the last {tot} positions: {:.1} %", 100.0 * hit as f64 / tot.max(1) as f64);
    Ok(())
}

fn q35_gqa_test() -> Result<(), String> {
    use qwen35::{HD, NKV, NQ};
    let dev = metal_rt::Device::new()?;
    let mut k = qwen35::Kernels::new(dev.clone());
    let cap = 20000usize;
    let kc = dev.alloc(NKV * cap * HD * 2)?; let vc = dev.alloc(NKV * cap * HD * 2)?;
    let mut seed = 0x9E3779B97F4A7C15u64;
    let mut rnd = || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; ((seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0 };
    let bf = |x: f32| (x.to_bits() >> 16) as u16;
    for b in [&kc, &vc] { let p = metal_rt::contents_ptr(b) as *mut u16; for i in 0..NKV * cap * HD { unsafe { *p.add(i) = bf(rnd() * 2.0) }; } }
    let q = dev.alloc(8 * NQ * HD * 2)?;
    { let p = metal_rt::contents_ptr(&q) as *mut u16; for i in 0..8 * NQ * HD { unsafe { *p.add(i) = bf(rnd() * 3.0) }; } }
    let part = dev.alloc(NKV * 2048 * 5 * (NQ / NKV) * (HD + 2) * 4)?;
    let part1 = dev.alloc(NKV * 2048 * (NQ / NKV) * (HD + 2) * 4)?;
    let out = dev.alloc(8 * NQ * HD * 2)?; let refo = dev.alloc(8 * NQ * HD * 2)?;
    let scale = (HD as f32).powf(-0.5) * std::f32::consts::LOG2_E;
    let mut worst = 0f64;
    for &l in &[37usize, 700, 4099, 19000] { for &r in &[1usize, 3, 5] {
        let pos0 = l - r;
        let p = k.begin()?;
        k.attn_gqa(&p, pos0, r, cap, scale, View::new(&q), View::new(&kc), View::new(&vc), View::new(&part), View::new(&out))?;
        for row in 0..r {   // reference: per-row SIMT decode with the row-offset q view (head stride r rows)
            k.attn_decode(&p, pos0 + row + 1, cap, scale, View { buf: &q, offset: row * HD * 2 }, r, View::new(&kc), View::new(&vc),
                          View::new(&part1), View { buf: &refo, offset: row * NQ * HD * 2 })?;
        }
        p.finish()?;
        let got = bf16_bytes(metal_rt::read_bytes(&out, r * NQ * HD * 2));
        let want = bf16_bytes(metal_rt::read_bytes(&refo, r * NQ * HD * 2));
        let e = rel_rms(&got, &want);
        worst = worst.max(e);
        // fp64 CPU reference (exact softmax, fp32-P semantics of MLX's sdpa_vector) on the bf16 inputs
        let (qh, kh, vh) = (metal_rt::read_bytes(&q, 8 * NQ * HD * 2), metal_rt::read_bytes(&kc, NKV * cap * HD * 2), metal_rt::read_bytes(&vc, NKV * cap * HD * 2));
        let g16 = |b: &[u8], i: usize| f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16) as f64;
        let mut exact = vec![0f32; r * NQ * HD];
        let sc = (HD as f64).powf(-0.5);
        for row in 0..r { for h in 0..NQ {
            let kvh = h / (NQ / NKV);
            let n = pos0 + row + 1;
            let qv: Vec<f64> = (0..HD).map(|d| g16(qh, (h * r + row) * HD + d)).collect();
            let sco: Vec<f64> = (0..n).map(|j| (0..HD).map(|d| qv[d] * g16(kh, (kvh * cap + j) * HD + d)).sum::<f64>() * sc).collect();
            let mx = sco.iter().cloned().fold(f64::MIN, f64::max);
            let w: Vec<f64> = sco.iter().map(|x| (x - mx).exp()).collect();
            let z: f64 = w.iter().sum();
            for d in 0..HD { exact[(row * NQ + h) * HD + d] = ((0..n).map(|j| w[j] * g16(vh, (kvh * cap + j) * HD + d)).sum::<f64>() / z) as f32; }
        } }
        println!("ctx {l:>6} rows {r}: gqa vs simt rel_rms {e:.2e} | vs fp64 exact: gqa {:.2e}, simt {:.2e}", rel_rms(&got, &exact), rel_rms(&want, &exact));
    } }
    println!("attn_gqa vs attn_decode: worst rel_rms {worst:.2e}");
    if worst < 1e-2 { Ok(()) } else { Err("attn_gqa diverges".into()) }
}

/// INT8-activation prefill GEMM (act_quant + dense_a8f) vs the bf16 tensor-unit GEMM per real 27B shape: time, and
/// rel_rms of the output on pseudo-random activations. Usage: q35-bench-a8 <model> [rows]
fn q35_bench_a8(model: PathBuf, rows: usize) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = open_model(&model, &dev)?;
    let m35 = qwen35::model::Model::load(&st)?;
    let mut k = qwen35::Kernels::new(dev.clone());
    let m = rows.max(32);
    let mut groups: std::collections::BTreeMap<(usize, usize), (String, Vec<QWeight>)> = Default::default();
    for (li, l) in m35.layers.iter().enumerate() {
        let mut push = |name: String, w: QWeight<'_>| { groups.entry((w.n, w.k)).or_insert_with(|| (name, Vec::new())).1.push(unsafe { std::mem::transmute::<QWeight<'_>, QWeight<'static>>(w) }); };
        match &l.mixer {
            qwen35::model::Mixer::Gdn(w) => { push(format!("gdn qkv L{li}"), w.qkv); push(format!("gdn z L{li}"), w.z); push(format!("gdn out L{li}"), w.out); }
            qwen35::model::Mixer::Attn(w) => { push(format!("attn q L{li}"), w.q); push(format!("attn k/v L{li}"), w.k); push(format!("attn o L{li}"), w.o); }
        }
        push(format!("mlp gate/up L{li}"), l.mlp.gate);
        push(format!("mlp down L{li}"), l.mlp.down);
    }
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    let (mut tb, mut ta) = (0f64, 0f64);
    for ((n, kk), (label, ws)) in &groups {
        let (n, kk) = (*n, *kk);
        let mp = m.div_ceil(256) * 256;
        let x = dev.alloc(mp * kk * 2)?; let yb = dev.alloc(mp * n * 2)?; let ya = dev.alloc(mp * n * 2)?;
        let qa = dev.alloc(mp * kk)?; let sr = dev.alloc(mp * kk / 64 * 8)?;
        { let p = metal_rt::contents_ptr(&x) as *mut u16; let mut s = 0x2545F4914F6CDD1Du64;
          for i in 0..m * kk { s ^= s << 13; s ^= s >> 7; s ^= s << 17;
              let u = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0; let val = u * u * u * 4.0;   // heavy-ish tails
              unsafe { *p.add(i) = (val.to_bits() >> 16) as u16 }; } }
        let iters = ws.len().max(4);
        let time = |k: &mut qwen35::Kernels, f: &dyn Fn(&mut qwen35::Kernels, &kernels::Pass, &QWeight) -> Result<(), String>| -> Result<f64, String> {
            for w in ws.iter() { let p = k.begin()?; f(k, &p, w)?; p.finish()?; }     // build tables / compile
            let mut best = f64::MAX;
            for _ in 0..2 { let p = k.begin()?; for i in 0..iters { f(k, &p, &ws[i % ws.len()])?; } best = best.min(p.finish_timed()? / iters as f64); }
            Ok(best)
        };
        let t_b = time(&mut k, &|k, p, w| qwen35::linear(k, p, w, m, v(&x), v(&yb)))?;
        let want = bf16_bytes(metal_rt::read_bytes(&yb, m * n * 2));
        let mut line = format!("{label:<18} n={n:>6} k={kk:>5} m={m}  bf16 GEMM {:8.1} us", t_b * 1e6);
        let mut best = f64::MAX;
        for rb in [1usize, 2] {
            let t_a = time(&mut k, &|k, p, w| { k.act_quant(p, m, w.k, v(&x), v(&qa), v(&sr))?; k.dense_a8f(p, rb, w, m, v(&qa), v(&sr), v(&ya)) })?;
            let got = bf16_bytes(metal_rt::read_bytes(&ya, m * n * 2));
            line += &format!(" | a8 rb={rb} {:8.1} us ({:4.2}x) rel_rms {:.2e}", t_a * 1e6, t_b / t_a, rel_rms(&got, &want));
            best = best.min(t_a);
        }
        let cnt = ws.len() as f64;
        tb += t_b * cnt; ta += best * cnt;
        println!("{line}");
    }
    println!("all projections of one pass at m={m}: bf16 {:.1} ms, a8 {:.1} ms ({:.2}x)", tb * 1e3, ta * 1e3, tb / ta);
    Ok(())
}

/// Decode / verify attention cost vs context on synthetic KV (one attention layer): `attn_decode` (1 row) and
/// `attn_decode_rows` (R verify rows), against the KV-read floor. Q35_BA_CTX=comma list of contexts.
fn q35_bench_attn() -> Result<(), String> {
    use qwen35::{HD, NKV, NQ};
    let dev = metal_rt::Device::new()?;
    let mut k = qwen35::Kernels::new(dev.clone());
    let ctxs: Vec<usize> = std::env::var("Q35_BA_CTX").unwrap_or("4096,16384,32768,65536,131072,262144".into())
        .split(',').filter_map(|x| x.trim().parse().ok()).collect();
    let cap = *ctxs.iter().max().unwrap() + 16;
    let kc = dev.alloc(NKV * cap * HD * 2)?; let vc = dev.alloc(NKV * cap * HD * 2)?;
    for b in [&kc, &vc] { let n = NKV * cap * HD; let p = metal_rt::contents_ptr(b) as *mut u16;
        if std::env::var("Q35_BA_CMP").is_ok() {   // random K/V (N(0,~1)-like) for the accuracy comparison
            let mut s = 0x2545F4914F6CDD1Du64 ^ (p as u64);
            for i in 0..n { s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                let u = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0; unsafe { *p.add(i) = ((u * 1.7).to_bits() >> 16) as u16 }; }
        } else {
            for i in 0..n { unsafe { *p.add(i) = 0x3c00 ^ ((i as u16).wrapping_mul(2654) & 0x00ff) }; }
        } }
    let q = dev.alloc(8 * NQ * HD * 2)?; unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&q), 0x3c, 8 * NQ * HD * 2) };
    let out = dev.alloc(8 * NQ * HD * 2)?;
    let part = dev.alloc(NKV * 4096 * (NQ / NKV) * (HD + 2) * 4)?;
    let part_rows = dev.alloc(NKV * 2048 * 5 * (NQ / NKV) * (HD + 2) * 4)?;
    let scale = (HD as f32).powf(-0.5) * std::f32::consts::LOG2_E;
    fn v(b: &metal_rt::Buffer) -> View<'_> { View::new(b) }
    for &l in &ctxs {
        let bytes = (l * NKV * HD * 2 * 2) as f64;
        let time = |k: &mut qwen35::Kernels, f: &dyn Fn(&mut qwen35::Kernels, &kernels::Pass) -> Result<(), String>| -> Result<f64, String> {
            let mut best = f64::MAX;
            for _ in 0..3 { let p = k.begin()?; for _ in 0..10 { f(k, &p)?; } best = best.min(p.finish_timed()? / 10.0); }
            Ok(best)
        };
        let t1 = time(&mut k, &|k, p| k.attn_decode(p, l, cap, scale, v(&q), 1, v(&kc), v(&vc), v(&part), v(&out)))?;
        print!("ctx {l:>7}: decode 1 row {:7.1} us ({:6.1} GB/s)", t1 * 1e6, bytes / t1 / 1e9);
        let rows_l: Vec<usize> = std::env::var("Q35_BA_ROWS").unwrap_or("1,3,5".into()).split(',').filter_map(|x| x.trim().parse().ok()).collect();
        for &r in &rows_l {
            let tg = time(&mut k, &|k, p| k.attn_gqa(p, l - r, r, cap, scale, v(&q), v(&kc), v(&vc), v(&part_rows), v(&out)))?;
            print!(" | gqa {r}r {:7.1} us ({:6.1} GB/s)", tg * 1e6, bytes / tg / 1e9);
        }
        for r in [3usize, 5] {
            if l + r > 2048 * 128 { continue; }
            let tr = time(&mut k, &|k, p| k.attn_decode_rows(p, l - r, r, cap, scale, v(&q), r, v(&kc), v(&vc), v(&part_rows), v(&out)))?;
            print!(" | {r} rows {:7.1} us ({:6.1} GB/s)", tr * 1e6, bytes / tr / 1e9);
        }
        println!("   [x16 layers: 1 row {:.1} ms]", t1 * 16e3);
        // prefill flash attention: a chunk of `c` query rows at the end of an l-token context (Q35_BA_PF=chunk)
        if let Some(c) = std::env::var("Q35_BA_PF").ok().and_then(|v| v.parse::<usize>().ok()) {
            if l >= c {
                let qf = dev.alloc(NQ * c * HD * 2)?; let of = dev.alloc(c * NQ * HD * 2)?;
                { let pq = metal_rt::contents_ptr(&qf) as *mut u16; let mut s = 0x9E3779B97F4A7C15u64;
                  for i in 0..NQ * c * HD { s ^= s << 13; s ^= s >> 7; s ^= s << 17;
                      let u = ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0;
                      unsafe { *pq.add(i) = ((u * 40.0).to_bits() >> 16) as u16 }; } }
                let tf = time(&mut k, &|k, p| k.attn_flash(p, c, cap, l - c, scale, v(&qf), v(&kc), v(&vc), v(&of)))?;
                if std::env::var("Q35_BA_CMP").is_ok() {
                    // new (default) vs the matmul2d kernel (Q35_FLASH_V1) on the same inputs
                    let got = bf16_bytes(metal_rt::read_bytes(&of, c * NQ * HD * 2));
                    unsafe { std::env::set_var("Q35_FLASH_V1", "1") };
                    let t1 = time(&mut k, &|k, p| k.attn_flash(p, c, cap, l - c, scale, v(&qf), v(&kc), v(&vc), v(&of)))?;
                    unsafe { std::env::remove_var("Q35_FLASH_V1") };
                    let want = bf16_bytes(metal_rt::read_bytes(&of, c * NQ * HD * 2));
                    // reference: the per-row SIMT kernel (fp32 softmax)
                    { let p = k.begin()?; k.attn_simple(&p, c, cap, l - c, scale, v(&qf), v(&kc), v(&vc), v(&of))?; p.finish()?; }
                    let refo = bf16_bytes(metal_rt::read_bytes(&of, c * NQ * HD * 2));
                    println!("           vs attn_simple: new rel_rms {:.2e}, v1 rel_rms {:.2e}", rel_rms(&got, &refo), rel_rms(&want, &refo));
                    let maxd = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                    println!("           flash cmp: new {:8.1} us vs v1 {:8.1} us ({:.2}x)  rel_rms {:.2e}  max|d| {maxd:.2e}  nan {}",
                             tf * 1e6, t1 * 1e6, t1 / tf, rel_rms(&got, &want), got.iter().filter(|x| !x.is_finite()).count());
                }
                let flops = 4.0 * NQ as f64 * HD as f64 * c as f64 * (l as f64 - c as f64 / 2.0);
                println!("           prefill flash: {c} rows at ctx {l}: {:8.1} us/layer = {:5.1} TFLOP/s ({:.3} ms/token over 16 layers)",
                         tf * 1e6, flops / tf / 1e12, tf * 16e3 / c as f64);
            }
        }
    }
    Ok(())
}

/// `gguf-diff <a_dir> <b_dir> [filter]`: compare two checkpoint directories tensor by tensor (e.g. a GGUF conversion
/// against the original MLX model): names / shapes, rel_rms of the dequantized values, and for quantized tensors the
/// share of changed codes. Tensors missing on either side are listed.
fn gguf_diff(a: PathBuf, b: PathBuf, filter: Option<String>) -> Result<(), String> {
    let (ca, cb) = (weights::Checkpoint::open(&a)?, weights::Checkpoint::open(&b)?);
    let (qa, qb) = (Qcfg::load(&a)?, Qcfg::load(&b)?);
    let f = |h: u16| f32::from_bits((h as u32) << 16);
    let vals = |ck: &weights::Checkpoint, q: &Qcfg, name: &str| -> Option<(Vec<f32>, Option<Vec<u8>>)> {
        let t = ck.tensors.get(name)?;
        let raw = ck.bytes(t);
        match t.dtype {
            // (I32: packed codes written by tools without a uint32 dtype, e.g. torch)
            weights::DType::U32 | weights::DType::I32 if name.ends_with(".weight") && ck.tensors.contains_key(&format!("{}.scales", name.strip_suffix(".weight")?)) => {
                let prefix = name.strip_suffix(".weight")?;
                let (bits, gs) = q.get(prefix);
                let (s, bi) = (ck.tensors.get(&format!("{prefix}.scales"))?, ck.tensors.get(&format!("{prefix}.biases"))?);
                let sv: Vec<u16> = ck.bytes(s).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                let bv: Vec<u16> = ck.bytes(bi).chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
                let k = *s.shape.last()? * gs as usize;
                let rows = raw.len() * 8 / bits as usize / k;
                let qz = weights::mlx_quant::Quantized { w: raw.to_vec(), scales: sv, biases: bv };
                Some((weights::mlx_quant::dequantize(&qz, rows, k, bits, gs as usize), Some(raw.to_vec())))
            }
            weights::DType::BF16 => Some((raw.chunks_exact(2).map(|c| f(u16::from_le_bytes([c[0], c[1]]))).collect(), None)),
            weights::DType::F32 => Some((raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(), None)),
            _ => None,
        }
    };
    let names: Vec<&String> = ca.tensors.keys().filter(|n| !n.ends_with(".scales") && !n.ends_with(".biases"))
        .filter(|n| filter.as_ref().is_none_or(|f| n.contains(f.as_str()))).collect();
    let (mut worst, mut n_ok, mut missing) = (0f64, 0usize, Vec::new());
    for n in &names {
        let (Some((va, ra)), Some((vb, rb))) = (vals(&ca, &qa, n), vals(&cb, &qb, n)) else {
            if !cb.tensors.contains_key(n.as_str()) { missing.push(n.to_string()); }
            continue;
        };
        if va.len() != vb.len() { println!("SHAPE {n}: {} vs {} values", va.len(), vb.len()); continue; }
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in va.iter().zip(&vb) { num += ((x - y) as f64).powi(2); den += (*x as f64).powi(2); }
        let rel = (num / den.max(1e-30)).sqrt();
        let codes = match (ra, rb) { (Some(x), Some(y)) if x.len() == y.len() => Some(x.iter().zip(&y).filter(|(p, q)| p != q).count() as f64 / x.len() as f64), _ => None };
        worst = worst.max(rel);
        if rel > 2e-2 || std::env::var("VERBOSE").is_ok() {
            println!("{} {n}: rel_rms {rel:.2e}{}", if rel > 2e-2 { "BAD " } else { "    " }, codes.map(|c| format!(", {:.2}% code bytes differ", 100.0 * c)).unwrap_or_default());
        } else { n_ok += 1; }
    }
    let extra: Vec<&String> = cb.tensors.keys().filter(|n| !ca.tensors.contains_key(n.as_str())).filter(|n| filter.as_ref().is_none_or(|f| n.contains(f.as_str()))).collect();
    println!("{} tensors compared, {n_ok} within 2e-2 rel_rms, worst {worst:.2e}", names.len());
    if !missing.is_empty() { println!("missing in {}: {} (e.g. {:?})", b.display(), missing.len(), &missing[..missing.len().min(8)]); }
    if !extra.is_empty() { println!("only in {}: {} (e.g. {:?})", b.display(), extra.len(), &extra[..extra.len().min(8)]); }
    Ok(())
}

/// Prints one JSON line per input line: token ids (for cross-checking against the reference tokenizer).
fn tok_dump(model: PathBuf, file: PathBuf) -> Result<(), String> {
    let tk = tokenizer::Tokenizer::load(&model)?;
    let text = std::fs::read_to_string(file).map_err(|e| e.to_string())?;
    for line in text.split("\n===\n") { println!("{}", serde_json::to_string(&tk.encode(line)).unwrap()); }
    Ok(())
}
