//! Developer checks of the Qwen4-35B-A3B port against the reference dump (`oracle/dump_reference.py` run on the checkpoint).
use std::path::Path;

/// `bozenai q4m-test <model_dir> <oracle_dir> <prompt>`: per-layer, logits and greedy-continuation parity with MLX.
pub fn model_test(model: std::path::PathBuf, oracle: std::path::PathBuf, name: String) -> Result<(), String> {
    let dev = metal_rt::Device::new()?;
    let st = crate::open_model(&model, &dev)?;
    let m = super::model::Model::load(&st)?;
    let mut k = kernels::qwen4_moe::Kernels::new(dev.clone());
    let meta: serde_json::Value = serde_json::from_slice(&std::fs::read(oracle.join(&name).join("meta.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let ids: Vec<u32> = meta["ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let want: Vec<u32> = meta["greedy_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let t = ids.len();
    println!("prompt '{name}': {t} tokens");
    let sc = super::model::Scratch::new(&dev, t.max(64))?;
    let mut seq = super::model::SeqState::new(&dev, 4096)?;
    let t0 = std::time::Instant::now();
    let dir = oracle.join(&name);
    let mut worst = 0f64;
    let first = {
        let mut cb = |li: usize, sc: &super::model::Scratch| {
            let (shape, want) = match crate::read_npy_f32(&dir.join(format!("layer_{li:02}.npy"))) { Ok(x) => x, Err(e) => { println!("layer {li}: {e}"); return; } };
            let got = crate::bf16_bytes(metal_rt::read_bytes(&sc.hidden, t * 4 * 2048 * 2));
            let (mut se, mut sr) = (0f64, 0f64);
            for (g, w) in got.iter().zip(&want) { se += ((g - w) as f64).powi(2); sr += (*w as f64).powi(2); }
            let rel = (se / sr.max(1e-30)).sqrt(); worst = worst.max(rel);
            if li % 4 == 0 || li == 39 || rel > 0.05 { println!("  layer {li:2} {:?} rel_rms={rel:.3e}", shape); }
        };
        m.forward(&mut k, &ids, &sc, &mut seq, Some(&mut cb))?
    };
    println!("prefill (debug mode, per-layer passes) {:.2?}; worst layer rel_rms = {worst:.3e}", t0.elapsed());
    // logits vs oracle
    let logits = crate::bf16_bytes(metal_rt::read_bytes(&sc.logits, super::model::VOCAB * 2));
    let (_, ref_logits) = crate::read_npy_f32(&dir.join("logits_last.npy"))?;
    crate::compare("logits", &logits, &ref_logits, 5e-2);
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


/// `bozenai q4m-ppl <model_dir> <ids.json> [--ref ref.bin]`: teacher-forced log-probabilities of a token sequence (made by
/// `oracle/dump_nll_reference.py`), compared with the MLX reference: mean NLL, top-1 agreement, mean |dlogp|.
pub fn ppl(a: &[String]) -> Result<(), String> {
    let model: std::path::PathBuf = a.get(2).ok_or("usage: bozenai q4m-ppl <model_dir> <ids.json> [--ref ref.bin]")?.into();
    let ids: Vec<u32> = serde_json::from_slice::<Vec<u32>>(&std::fs::read(a.get(3).ok_or("missing ids.json")?).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    let rows = 192usize;
    let n_tok = (ids.len() - 1) / rows * rows;
    let dev = metal_rt::Device::new()?;
    let st = crate::open_model(&model, &dev)?;
    let m = super::model::Model::load(&st)?;
    let mut k = kernels::qwen4_moe::Kernels::new(dev.clone());
    let mut sc = super::model::Scratch::new(&dev, rows)?;
    sc.ensure_prefill(&dev, n_tok + 512)?;
    let mut seq = super::model::SeqState::new(&dev, n_tok + 512)?;
    let out = dev.alloc(rows * super::model::VOCAB * 2)?;
    let mut recs: Vec<(f32, u32)> = Vec::new();
    for pos in (0..n_tok).step_by(rows) {
        m.forward_tail_logits(&mut k, &ids[pos..pos + rows], &sc, &mut seq, rows, &out)?;
        let raw = metal_rt::read_bytes(&out, rows * super::model::VOCAB * 2);
        for r in 0..rows {
            let row: Vec<f32> = raw[r * super::model::VOCAB * 2..(r + 1) * super::model::VOCAB * 2].chunks_exact(2).map(|c| crate::bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
            let mx = row.iter().cloned().fold(f32::MIN, f32::max);
            let lse = mx + row.iter().map(|x| (x - mx).exp()).sum::<f32>().ln();
            let tgt = ids[pos + r + 1] as usize;
            let am = row.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as u32;
            recs.push((row[tgt] - lse, am));
        }
    }
    let n = recs.len() as f32;
    let nll = -recs.iter().map(|r| r.0).sum::<f32>() / n;
    println!("scored {} positions: mean NLL {nll:.4} (ppl {:.3})", recs.len(), nll.exp());
    if let Some(f) = a.iter().position(|x| x == "--ref").and_then(|i| a.get(i + 1)) {
        let d = std::fs::read(f).map_err(|e| e.to_string())?;
        let rf: Vec<(f32, u32)> = d.chunks_exact(8).map(|c| (f32::from_le_bytes(c[0..4].try_into().unwrap()), u32::from_le_bytes(c[4..8].try_into().unwrap()))).collect();
        let agree = recs.iter().zip(&rf).filter(|(x, y)| x.1 == y.1).count();
        let dl: f32 = recs.iter().zip(&rf).map(|(x, y)| (x.0 - y.0).abs()).sum::<f32>() / n;
        let dn: f32 = recs.iter().zip(&rf).map(|(x, y)| x.0 - y.0).sum::<f32>() / n;
        let rnll = -rf.iter().take(recs.len()).map(|r| r.0).sum::<f32>() / n;
        println!("reference mean NLL {rnll:.4}; top-1 agreement {:.2}%  mean |dlogp| {dl:.4}  mean dlogp {dn:+.4} (negative = worse)", 100.0 * agree as f32 / n);
    }
    Ok(())
}

/// `bozenai q4m-profile <model_dir> [prefill_tokens]`: per-stage GPU time of a prefill chunk and of one decode step.
pub fn profile_model(model: std::path::PathBuf, prefill: usize) -> Result<(), String> {
    let pre: usize = std::env::var("PROFILE_PRE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);   // tokens of prior context before the profiled chunk
    let dev = metal_rt::Device::new()?;
    let st_ = crate::open_model(&model, &dev)?;
    let m = super::model::Model::load(&st_)?;
    let mut k = kernels::qwen4_moe::Kernels::new(dev.clone());
    let mut sc = super::model::Scratch::new(&dev, prefill.max(64))?;
    sc.ensure_prefill(&dev, prefill + pre + 512)?;
    let mut seq = super::model::SeqState::new(&dev, prefill + pre + 512)?;
    let mut rng = 12345u32;
    let mut toks: Vec<u32> = (0..prefill + pre).map(|_| { rng = rng.wrapping_mul(1664525).wrapping_add(1013904223); 1000 + (rng >> 8) % 100000 }).collect();
    if let Ok(dir) = std::env::var("PROFILE_CODE") {   // real source text instead of random ids (realistic MoE routing)
        let tk = crate::tokenizer::Tokenizer::load(&model)?;
        let mut files = Vec::new(); let mut stack = vec![std::path::PathBuf::from(dir)];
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
    let run_pre = |m: &super::model::Model, k: &mut kernels::qwen4_moe::Kernels, seq: &mut super::model::SeqState| -> Result<(), String> { for c in toks[..pre].chunks(prefill.max(64)) { m.forward_opt(k, c, &sc, seq, None, false)?; } Ok(()) };
    run_pre(&m, &mut k, &mut seq)?; m.forward(&mut k, &toks[pre..], &sc, &mut seq, None)?; seq.reset();
    for _ in 0..3 { seq.reset(); m.forward(&mut k, &toks[pre..], &sc, &mut seq, None)?; }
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
    { seq.reset(); run_pre(&m, &mut k, &mut seq)?; m.forward(&mut k, &toks[pre..], &sc, &mut seq, None)?;
      let c0 = kernels::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed);
      let t0 = std::time::Instant::now(); m.forward_opt(&mut k, &[1234], &sc, &mut seq, None, true)?;
      println!("one decode step: {} dispatches, wall {:.2} ms", kernels::DISPATCHES.load(std::sync::atomic::Ordering::Relaxed) - c0, t0.elapsed().as_secs_f64() * 1e3); }
    super::model::STAGE_DISP.lock().unwrap().clear();
    println!("=== DECODE (1 token, context {prefill}): per-stage GPU time");
    seq.reset(); run_pre(&m, &mut k, &mut seq)?; m.forward(&mut k, &toks[pre..], &sc, &mut seq, None)?;
    let mut best: Option<std::collections::BTreeMap<String, f64>> = None;
    let dt: usize = std::env::var("BOZEN_PROFILE_T").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    for i in 0..5 { let tk_: Vec<u32> = (0..dt as u32).map(|j| 1000 + i + j * 37).collect(); let r = m.profile(&mut k, &tk_, &sc, &mut seq)?; if best.as_ref().is_none_or(|b| r.values().sum::<f64>() < b.values().sum::<f64>()) { best = Some(r); } }
    let r = best.unwrap(); let tot: f64 = r.values().sum();
    let mut rows: Vec<_> = r.iter().collect(); rows.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap());
    for (k_, v) in rows { println!("  {k_:<18} {:9.3} ms  {:5.1}%", v * 1e3, v / tot * 100.0); }
    println!("  {:<18} {:9.3} ms  => {:.1} tok/s (sum of stage GPU times; excludes CPU/launch gaps)", "TOTAL", tot * 1e3, 1.0 / tot);
    { let n = super::model::STAGE_DISP.lock().unwrap(); let runs = 6.0; println!("dispatches per decode step by stage: {}", n.iter().map(|(k, v)| format!("{k}={:.0}", *v as f64 / runs)).collect::<Vec<_>>().join(", ")); }
    Ok(())
}

/// Per-layer dense calibration statistics: [mix 2048 | out-proj input 4096 | shared-down input 512 | hc normed 8192 | hc act 256 | count].
pub const DSTAT_W: usize = 2048 + 4096 + 512 + 8192 + 256 + 1;
pub const LAYERS: usize = super::model::LAYERS;

pub fn stats_complete(path: &Path) -> bool { std::fs::metadata(path).map(|m| m.len() as usize == LAYERS * DSTAT_W * 4).unwrap_or(false) }

pub fn load_dense_stats(path: &Path) -> Option<Vec<Vec<f32>>> {
    let b = std::fs::read(path).ok()?;
    if b.len() != LAYERS * DSTAT_W * 4 { return None; }
    let f: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    Some(f.chunks_exact(DSTAT_W).map(|x| x.to_vec()).collect())
}

/// Dense tensors of layer `l` by category with the slice of the statistics that weights their input channels.
pub fn dense_targets(l: usize, cats: &str) -> Vec<(String, std::ops::Range<usize>)> {
    let pre = format!("language_model.model.layers.{l}");
    let mut v = vec![];
    let attn = (l + 1) % 4 == 0;
    let has_ = |c: &str| cats.split(',').any(|x| x == c);
    if !attn {
        let g = has_("gdn");
        if g || has_("gdnqkv") { v.push((format!("{pre}.linear_attn.in_proj_qkv"), 0..2048)); }
        if g || has_("gdnz") { v.push((format!("{pre}.linear_attn.in_proj_z"), 0..2048)); }
        if g || has_("gdnab") { for n in ["in_proj_a", "in_proj_b"] { v.push((format!("{pre}.linear_attn.{n}"), 0..2048)); } }
        if g || has_("gdnout") { v.push((format!("{pre}.linear_attn.out_proj"), 2048..6144)); }
    }
    if cats.split(',').any(|x| x == "attn") && attn { for n in ["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"] { v.push((format!("{pre}.self_attn.{n}"), 0..2048)); } v.push((format!("{pre}.self_attn.o_proj"), 2048..6144)); }
    if cats.split(',').any(|x| x == "shared") { for n in ["gate_proj", "up_proj"] { v.push((format!("{pre}.mlp.shared_expert.{n}"), 0..2048)); } v.push((format!("{pre}.mlp.shared_expert.down_proj"), 6144..6656)); }
    let has = |c: &str| cats.split(',').any(|x| x == c);
    let hc_all = has("hc");
    for b in ["attn_hyper_connection", "mlp_hyper_connection"] {
        if hc_all || has("hcdown") { v.push((format!("{pre}.{b}.input_mix_weight_down"), 6656..14848)); }
        if hc_all || has("hcinj") { v.push((format!("{pre}.{b}.block_inject_weight"), 6656..14848)); }
        if hc_all || has("hcup") { v.push((format!("{pre}.{b}.input_mix_weight_up"), 14848..15104)); }
    }
    v
}

/// `bozenai calib` for this architecture: run calibration text through the exact (8-bit dense) model and accumulate, per layer, the sum of
/// squares of the inputs of the dense projections (the MLP block's buffers stand in for both blocks of a layer, as for Flash Next).
/// Writes `calib_dense.bin` into `out_dir`.
pub fn calibrate_dense(model: &Path, n_tok: usize, out: &Path) -> Result<(), String> {
    unsafe { std::env::set_var("BOZEN_DENSE4", "off"); std::env::remove_var("BOZEN_REQD"); }
    let tk = crate::tokenizer::Tokenizer::load(model)?;
    let mut ids = tk.encode(crate::CALIB_CORPUS); ids.truncate(n_tok);
    if ids.is_empty() { return Err("calibration corpus produced no tokens".into()); }
    let dev = metal_rt::Device::new()?;
    let st = crate::open_model(model, &dev)?;
    let m = super::model::Model::load(&st)?;
    eprintln!("[calibration: {} tokens]", ids.len());
    let chunk = super::model::prefill_chunk().min(4096);
    let mut k = kernels::qwen4_moe::Kernels::new(dev.clone());
    let mut sc = super::model::Scratch::new(&dev, chunk)?;
    sc.ensure_prefill(&dev, ids.len() + 512)?;
    let mut seq = super::model::SeqState::new(&dev, ids.len() + 512)?;
    let mut dstats: Vec<Vec<f32>> = vec![vec![0.0; DSTAT_W]; LAYERS];
    let t0 = std::time::Instant::now();
    for (ci, c) in ids.chunks(chunk).enumerate() {
        let t = c.len();
        let mut cb = |li: usize, sc: &super::model::Scratch| {
            let bfv = |b: &metal_rt::Buffer, n: usize| -> Vec<f32> { metal_rt::read_bytes(b, n * 2).chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect() };
            let ds = &mut dstats[li];
            let acc = |dst: &mut [f32], v: &[f32], w: usize| { for row in v.chunks_exact(w) { for (d, x) in dst.iter_mut().zip(row) { *d += x * x; } } };
            acc(&mut ds[0..2048], &bfv(&sc.mixed, t * 2048), 2048);
            let o = if (li + 1) % 4 == 0 { bfv(&sc.attn.gated, t * 4096) } else { bfv(&sc.gdn.normed, t * 4096) };
            acc(&mut ds[2048..6144], &o, 4096);
            acc(&mut ds[6144..6656], &bfv(&sc.moe.sact, t * 512), 512);
            acc(&mut ds[6656..14848], &bfv(&sc.hc.normed, t * 8192), 8192);
            acc(&mut ds[14848..15104], &bfv(&sc.hc.act, t * 256), 256);
            ds[15104] += t as f32;
        };
        m.forward(&mut k, c, &sc, &mut seq, Some(&mut cb))?;
        eprintln!("[calibration chunk {} ({} tokens) done, {:.0?}]", ci + 1, t, t0.elapsed());
    }
    if let Some(dir) = out.parent() { std::fs::create_dir_all(dir).map_err(|e| e.to_string())?; }
    let db: Vec<u8> = dstats.iter().flatten().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(out, db).map_err(|e| e.to_string())?;
    println!("dense calibration statistics written to {}", out.display());
    Ok(())
}
