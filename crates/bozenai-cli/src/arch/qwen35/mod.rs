//! Qwen3.8-27B (`qwen3_5` text model): 64 dense layers, 48 gated-delta-net + 16 full-attention, SwiGLU MLP, 4-bit g64 weights.
pub mod attn;
pub mod batch;
pub mod prefix;
pub mod vit;
pub mod gdn;
pub mod gguf;
pub mod mlp;
pub mod model;
pub mod mtp;
pub mod spec;

use crate::engine::GenStats;
use crate::Sampler;
pub use kernels::qwen35::Kernels;
use kernels::View;
use metal_rt::{Buffer, Device};
use std::time::Instant;

pub(crate) use crate::Store;

pub const H: usize = 5120;
pub const LAYERS: usize = 64;
pub const INTER: usize = 17408;
pub const VOCAB: usize = 248320;
/// Ordering of the full-attention layers: every 4th layer (indices 3, 7, ...).
pub const ATTN_INTERVAL: usize = 4;
pub const HD: usize = 256;
pub const NQ: usize = 24;
pub const NKV: usize = 4;
pub const HK: usize = 16;
pub const HV: usize = 48;
pub const DK: usize = 128;
pub const KEY_DIM: usize = HK * DK;            // 2048
pub const VAL_DIM: usize = HV * DK;            // 6144
pub const CONV_DIM: usize = 2 * KEY_DIM + VAL_DIM; // 10240
pub const EPS: f32 = 1e-6;
pub const ROPE_THETA: f32 = 1e7;
pub const EOS: [u32; 2] = [248046, 248044];

pub fn is_attn(l: usize) -> bool { (l + 1) % ATTN_INTERVAL == 0 }

/// Activation rows are padded to this multiple so the GEMM tile never reads past a buffer.
pub const PAD: usize = 256;
/// From this many rows a quantized projection is GEMM-bound (weights read once for the whole chunk), below it the
/// matvec keeps the latency advantage. Measured crossover on the 27B is between 8 and 32 tokens.
pub const GEMM_MIN_T: usize = 32;

/// From this many query rows prefill uses the tensor-unit flash attention (below it the per-row kernel is cheaper).
pub const FLASH_MIN_T: usize = 16;   // verify rows (t < 16) stay on the per-row kernel until the chunked multi-row one exists

/// Quantized projection: tensor-unit GEMM for prefill-sized batches, matvec otherwise.
pub fn linear(k: &mut Kernels, p: &kernels::Pass, w: &kernels::QWeight, t: usize, x: View, y: View) -> Result<(), String> {
    // tile override for sweeps: Q35_GEMM=bm,bn,bk,sg
    let over = |var: &str| std::env::var(var).ok().and_then(|v| {
        let n: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        (n.len() == 4 && w.n % n[1] == 0 && w.k % n[2] == 0 && n[2] % 32 == 0).then(|| kernels::qwen35::QGemmCfg { bm: n[0], bn: n[1], bk: n[2], sg: n[3] })
    });
    // speculative verify (2..31 rows): sweep knob for the short-tile GEMM. The grid must stay wide (small `bn`), which is
    // what the first attempt got wrong (bn=64 + bm=16 -> 272 threadgroups -> 2.5x slower than the matvec).
    // the concurrency kernel set: batched verify rows (> 8) go to the tile GEMM like prefill (weights read once for all rows)
    // (the vision set too: image requests prefill short text tails after a cached image prefix)
    let gemm_min = if k.is_batch() || k.is_vision() { batch_gemm_min() } else { GEMM_MIN_T };
    if t >= 2 && t < gemm_min {
        if let Some(cfg) = over("Q35_GEMM_SMALL") { return k.qgemm(p, cfg, w, t, x, y); }
        // tile-repacked native-int4 NAX kernel (oMLX's small-row design, `Kernels::pack_verify` copies): its cost is
        // flat in the row count (gate/up 60 us at 2..5 rows, 830 GB/s), so it wins from 4 rows on the big shapes and
        // at 5 rows everywhere; the multi-row matvec keeps 2..3 rows (q35-bench-qverify QN=1 QN_PACKED=1).
        if qvnax_route(w, t) && k.qvnax_group(p, std::slice::from_ref(w), false, t, x, &[y])? { return Ok(()); }
        // staged NAX kernel (MLX qmm_t_nax_staged_impl design): the SIMT lanes unpack each weight once and the tensor
        // units do the multiply. Measured: its cost is flat in t, the multi-row matvec scales with t, so it only wins
        // from the full 5-row verify round on (31 -> 36 ms crossover at t=4); below that the matvec is faster.
        // Q35_NO_QVERIFY=1 falls back to the matvec (A/B), Q35_QVERIFY=bm,bn,bk[,splits] sweeps the tile.
        if w.bits == 4 && w.group_size == 64 && w.n >= 512 && w.n % 64 == 0 && w.k % 64 == 0
            && t == model::VERIFY_ROWS && std::env::var("Q35_NO_QVERIFY").is_err() {
            // tile: bm x bn per threadgroup, bk = 64 K-step; split-K multiplies the threadgroup count so enough
            // weight fetch is in flight to cover the DRAM latency (~0.5-1 KB per threadgroup per step otherwise)
            let over = std::env::var("Q35_QVERIFY").ok().and_then(|v| {
                let n: Vec<usize> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
                (n.len() == 3 || n.len() == 4).then(|| (n[0], n[1], n[2], *n.get(3).unwrap_or(&0)))
            });
            let (bm, bn, bk, forced) = over.unwrap_or((64, 32, 64, 0));
            let splits = if forced > 0 { forced } else {
                // two goals: >= ~640 threadgroups in flight AND <= ~64 serial K-steps per threadgroup (one step
                // costs ~350 ns of latency-bound staging, so 272 steps alone would cap the GEMM at ~350 GB/s)
                let nsteps = w.k / bk;
                let want = (640usize / (w.n / bn).clamp(1, 640)).max(nsteps / 64).min(nsteps);
                (1..=8).rev().find(|&s| s <= want && w.k % (bk * s) == 0).unwrap_or(1)
            };
            return k.qverify(p, bm, bn, bk, splits, w, t, x, y);
        }
    }
    if t >= gemm_min {
        if let Some(cfg) = over("Q35_GEMM") { return k.qgemm(p, cfg, w, t, x, y); }
        let bk = if w.k % 128 == 0 { 128 } else if w.k % 64 == 0 { 64 } else { 0 };
        // register-fragment NAX GEMM (MLX's qmm_t_nax_tgp design, `qmm_tgp`), 64x32x64 tile of 2x1 simdgroups with the
        // software-pipelined weight path: bit-identical to qgemm, 1.01-1.12x on every shape incl. down (K = 17408) at
        // 2048 rows, 1.05-2.2x at 32..512 rows vs qverify / qgemm (q35-bench-qverify QT=1). Q35_NO_QTGP=1 = off.
        if w.bits == 4 && w.group_size == 64 && w.k % 64 == 0 && w.n % 32 == 0
            && std::env::var("Q35_NO_QTGP").is_err() {
            // full prefill chunks: a 128-row tile (4x1 simdgroups) halves the weight dequant per output row:
            // +2-3 % at 2048 rows (gate/up 3.24 -> 3.13 ms), 0.97-1.01x at 512-1024 rows -> only from 1536 rows
            if t >= 1536 && std::env::var("Q35_NO_QT128").is_err() { return k.qmm_tgp(p, 128, 32, 64, 4, 1, w, t, x, y); }
            // batched decode rows: a 32-row tile of 2 simdgroups (Q35B_TILE=bm,wm overrides)
            // (measured on the 27B: 32 x 2 is -11 % per round at 32 rows and -5 % at 16 vs the 64-row tile)
            if (k.is_batch() || k.is_vision()) && t <= 32 {
                let (bm, wm) = std::env::var("Q35B_TILE").ok().and_then(|v| { let a: Vec<usize> = v.split(',').filter_map(|x| x.parse().ok()).collect(); (a.len() == 2).then(|| (a[0], a[1])) }).unwrap_or((32, 2));
                return k.qmm_tgp(p, bm, 32, 64, wm, 1, w, t, x, y);
            }
            // batched decode rows (<= 64): the staged NAX kernel when Q35B_DENSE=qverify (A/B)
            if k.is_batch() && t <= 64 && w.n >= 512 && w.n % 64 == 0 && std::env::var("Q35B_DENSE").map(|v| v == "qverify").unwrap_or(false) {
                return k.qverify(p, 64, 64, 64, 1, w, t, x, y);
            }
            return k.qmm_tgp(p, 64, 32, 64, 2, 1, w, t, x, y);
        }
        // tuned on the 27B (a 6k-token sweep): 256x64x256 with 8 simdgroups; bk=128 costs 5 %, bn=128 costs 2x (the
        // dequantized weight tile is re-read per m-tile), sg=4 costs 2.3x
        // tile height by row count: a short prompt padded to a 256-row tile computes up to 8x the needed rows
        // (measured, whole prefill: 62 rows 174 ms with bm=256 -> 98 ms with bm=64; 953 rows 554 ms with 256, 609 with 128)
        let bm = if t <= 64 { 64 } else if t <= 128 { 128 } else { 256 };
        // 32..=64 rows (short prompts, MTP prefill): the staged NAX kernel beats the GEMM on every big shape
        // (q35-bench-qverify, 32 rows: 1.1-1.8x; 62 rows: MLP gate/up 154 vs 223 us, down 309 vs 355 us)
        if t <= 64 && w.bits == 4 && w.group_size == 64 && w.n >= 512 && w.n % 64 == 0 && w.k % 64 == 0
            && std::env::var("Q35_NO_QVERIFY").is_err() {
            return k.qverify(p, 64, 64, 64, 1, w, t, x, y);
        }
        // tiny-N projections (GDN in_proj_b / in_proj_a, N = 48): a 32x48 GEMM tile gives ~2 threadgroups per
        // short prompt (160 us at 62 rows); the per-row matvec reads the 123 KB matrix from cache instead
        let smalln_max: usize = std::env::var("Q35_SMALLN_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        if w.n < 512 && t <= smalln_max { return k.qmv(p, w, t, x, y); }
        if bk > 0 && w.n % 64 == 0 { let bk = if w.k % 256 == 0 { 256 } else { bk }; return k.qgemm(p, kernels::qwen35::QGemmCfg { bm, bn: 64, bk, sg: 8 }, w, t, x, y); }
        if bk > 0 && w.n % 48 == 0 { return k.qgemm(p, kernels::qwen35::QGemmCfg { bm: 32, bn: 48, bk, sg: 2 }, w, t, x, y); }
    }
    k.qmv(p, w, t, x, y)
}

/// Rows from which the concurrency kernel set uses the tile GEMM (`Q35B_GEMM_MIN`, default 9; below it the multi-row matvecs).
pub fn batch_gemm_min() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("Q35B_GEMM_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(9)) }

/// Whether a `t`-row projection goes to the tile-repacked NAX kernel (if a packed copy exists). Q35_NO_QVNAX=1 disables,
/// Q35_QVNAX_MIN_T=<n> moves the row threshold.
pub fn qvnax_route(w: &kernels::QWeight, t: usize) -> bool {
    use std::sync::OnceLock;
    static CFG: OnceLock<(bool, usize)> = OnceLock::new();
    let (off, min_t) = *CFG.get_or_init(|| (std::env::var("Q35_NO_QVNAX").is_ok(),
        std::env::var("Q35_QVNAX_MIN_T").ok().and_then(|v| v.parse().ok()).unwrap_or(4)));
    !off && t <= 8 && Kernels::qvnax_fits(w) && ((t >= min_t && w.n >= 4096) || (t >= 3 && w.n >= 65536))
}

fn v(b: &Buffer) -> View<'_> { View::new(b) }

thread_local! { static VIS: std::cell::RefCell<Option<std::rc::Rc<model::VisEmbed>>> = const { std::cell::RefCell::new(None) }; }
/// Image features for the next `generate` call on this thread (consumed by it).
pub fn set_vision(v: Option<std::rc::Rc<model::VisEmbed>>) { VIS.with(|c| *c.borrow_mut() = v); }
thread_local! { static PC_KEY: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) }; }
/// Prefix-cache key of the next `generate` call (vision: image-aware); None = the token ids.
pub fn set_prefix_key(k: Option<Vec<u32>>) { PC_KEY.with(|c| *c.borrow_mut() = k); }

/// Plain greedy/sampled generation (no speculative decoding yet).
pub fn generate(m: &model::Model, k: &mut Kernels, dev: &Device, sc: &model::Scratch,
                ids: &[u32], max_tokens: usize, ctx: usize, sampler: &mut Sampler,
                mtp: Option<&mtp::Mtp>, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
    let chunk = sc.max_t.min(ctx.max(1));
    // KV / MTP caches sized to this request (prompt + generation + verify-row slack, at most the configured context):
    // allocating the full context per request cost ~300 ms at --ctx 262144 (a 1k-token prompt: 1,241 vs 1,952 tok/s)
    let ctx = (ids.len() + max_tokens + 64).min(ctx).max(ids.len());
    let mut st = model::SeqState::new(dev, ctx)?;
    st.vis = VIS.with(|c| c.borrow_mut().take());
    let t0 = Instant::now();
    let mut cur = 0u32;
    // speculation decided up front: its MTP head is primed with the prompt chunk by chunk during the prefill
    let spec_max: usize = std::env::var("BOZEN_SPEC_MAX_CTX").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let spec_on = ids.len() + max_tokens <= spec_max && mtp.is_some() && std::env::var("BOZEN_NO_SPEC").is_err()
        && max_tokens > 8 && !ids.is_empty();
    let prime = spec_on && std::env::var("BOZEN_NO_MTP_PRIME").is_err();
    let mut ms = if prime { Some(mtp::MtpState::new(dev, ctx + 8, ids.len().min(chunk))?) } else { None };
    let next = if prime {
        let b = dev.alloc(ids.len().max(1) * 4)?;
        unsafe { std::ptr::copy_nonoverlapping(ids[1..].as_ptr(), metal_rt::contents_ptr(&b) as *mut u32, ids.len() - 1) };
        Some(b)
    } else { None };
    // prompt-prefix cache (enabled by serve/chat): restore the longest cached prefix, prefill only the rest. Speculative
    // requests only (the MTP head's cache is part of the entry).
    let pc_key: Option<Vec<u32>> = PC_KEY.with(|c| c.borrow_mut().take());
    let use_pc = prefix::enabled() && (ms.is_some() || !spec_on) && ids.len() > 1;
    let key: Vec<u32> = pc_key.unwrap_or_else(|| ids.to_vec());
    let (mut start, mut snaps): (usize, Vec<std::sync::Arc<prefix::StateSnap>>) = (0, vec![]);
    if use_pc {
        if let Some((ei, s, inh)) = prefix::lookup(&key) {
            prefix::restore(ei, &s, &mut st, ms.as_mut().map(|m| &mut m.kv));
            start = s.b; snaps = inh;
            crate::engine::LAST_CACHED.store(start, std::sync::atomic::Ordering::Relaxed);
            if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[prefix cache: reused {start} of {} prompt tokens]", ids.len()); }
        }
    }
    // segment bounds from `start`; vision: an extra boundary right after the last image pad (before <|vision_end|>,
    // whose successor — the new text — would fail the MTP next-token check of a boundary placed after it)
    let mut bounds: Vec<(usize, usize)> = Vec::new();
    let img_end = st.vis.as_ref().and_then(|v| v.abs.last()).map(|&l| l + 1).filter(|&b| use_pc && b > start && b < ids.len());
    { let mut pos = start; while pos < ids.len() { let mut end = (pos + chunk).min(ids.len()); if let Some(b) = img_end { if b > pos && b < end { end = b; } } bounds.push((pos, end)); pos = end; } }
    let t_pf0 = Instant::now();
    if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[27b prefill setup (state alloc + cache restore) {:.1} ms, segments {:?}]", t0.elapsed().as_secs_f64() * 1e3, bounds); }
    for &(pos, end) in &bounds {
        let c = &ids[pos..end];
        let last = end == ids.len();
        cur = m.forward(k, c, sc, &mut st, None, last)?;
        if let (Some(ms), Some(nb)) = (ms.as_mut(), next.as_ref()) {
            spec::prime_mtp(mtp.unwrap(), k, m, sc, ms, View::new(nb), ids.len(), pos, c.len())?;
        }
        if use_pc { snaps.push(std::sync::Arc::new(prefix::snap_state(&st, end))); }
    }
    if sampler.temp > 0.0 { cur = sampler.sample(metal_rt::read_bytes(&sc.logits, VOCAB * 2)); }
    if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[27b prefill segments {:.1} ms]", t_pf0.elapsed().as_secs_f64() * 1e3); }
    let prefill = t0.elapsed();
    let (mut n_gen, mut n_round) = (0usize, 0usize);
    // greedy + MTP head: speculative rounds (exact: verification is the plain forward)
    // speculative decoding wins while the verify pass is not KV-bound: re-measured with the multi-row verify
    // attention (KV read once per round): +2 % at 14k, still a 10 % loss at 32k — the gate stays at 16k
    // speculation context cap: none by default. With the tensor-unit GQA attention (extra verify rows ~free) speculation
    // wins at every context measured (code, 200 tokens: 16k 47.3 -> 77.3 tok/s, 64k 39.0 -> 60.0); the old 16k cap
    // came from the SIMT verify attention, whose cost scaled with the row count. BOZEN_SPEC_MAX_CTX=<n> restores a cap.
    if spec_on {
        // the prompt prefill above already filled `st` (and primed the MTP head); the spec loop continues from it
        let smp = (sampler.temp > 0.0).then_some(&mut *sampler);
        // the last prefill chunk starts here (its final-norm rows are what `sc.normed` still holds)
        let last_start = bounds.last().map(|b| b.0).unwrap_or(0);
        // MTP cache copy for the prefix cache: taken now, the speculative loop consumes the head state
        let mtp_host = if use_pc && ms.is_some() {
            { let p = k.begin()?; p.finish()?; }   // the queue is serial: the MTP priming passes are done
            Some(prefix::mtp_to_host(&ms.as_ref().unwrap().kv))
        } else { None };
        let primed = if prime { ms.take() } else { None };
        let (n, r, pf, dec) = spec::spec_generate(m, mtp.unwrap(), k, dev, sc, &mut st, ids, cur, max_tokens, ctx, smp, primed, last_start, emit)?;
        if let Some(mk) = mtp_host { prefix::insert(&key, cur, &st, mk, snaps); }
        return Ok(GenStats { n, rounds: r, prefill: prefill.as_secs_f64() + pf, decode: dec });
    }
    let t1 = Instant::now();
    // greedy: pipeline the steps — the token ring lives in sc.ids (8 slots), so the CPU never stalls the GPU
    if sampler.temp <= 0.0 && std::env::var("BOZEN_NO_PIPELINE").is_err() {
        let slot_tok = |slot: usize| unsafe { *(metal_rt::contents_ptr(&sc.ids) as *const u32).add(slot) };
        let set_slot = |slot: usize, v: u32| unsafe { *(metal_rt::contents_ptr(&sc.ids) as *mut u32).add(slot) = v };
        set_slot(0, cur);                       // the prefill left the first generated token in sc.token
        if !EOS.contains(&cur) { emit(cur); n_gen += 1; }
        let mut slot = 0usize;
        'outer: while n_gen < max_tokens && !EOS.contains(&cur) {
            let group = 2.min(max_tokens - n_gen).max(1);
            m.decode_enqueue(k, sc, &mut st, slot, group)?;
            for i in 0..group {
                let t = slot_tok((slot + i + 1) % 8);
                n_round += 1;
                if EOS.contains(&t) { cur = t; break 'outer; }
                emit(t); n_gen += 1;
                cur = t;
                if n_gen >= max_tokens { break 'outer; }
            }
            slot = (slot + group) % 8;
        }
    } else {
        while n_gen < max_tokens && !EOS.contains(&cur) {
            emit(cur);
            n_gen += 1;
            n_round += 1;
            if n_gen >= max_tokens { break; }
            cur = m.forward(k, &[cur], sc, &mut st, None, true)?;
            if sampler.temp > 0.0 { cur = sampler.sample(metal_rt::read_bytes(&sc.logits, VOCAB * 2)); }
        }
    }
    Ok(GenStats { n: n_gen, rounds: n_round, prefill: prefill.as_secs_f64(), decode: t1.elapsed().as_secs_f64() })
}
