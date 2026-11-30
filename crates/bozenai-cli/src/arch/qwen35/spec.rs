//! Speculative decoding with the MTP head: draft `depth` tokens, verify them in one multi-row target pass, keep the
//! longest matching prefix.
//!
//! Greedy verification is exact by construction; sampled verification uses the standard rejection test (accept a draft
//! `d` with probability `min(1, p(d)/q(d))`, otherwise sample from `max(0, p-q)`), so the output distribution is exactly
//! the target's truncated sampling distribution — the same one the plain sampled loop draws from.
use super::model::{Model, Scratch, SeqState, VERIFY_ROWS};
use super::mtp::{Mtp, MtpState, MTP_PREFILL};
use super::*;
use crate::Sampler;
use kernels::qwen35::Kernels;
use kernels::View;
use metal_rt::Device;

/// Drafts per round (the config's `block_size` is 3; oMLX adapts up to 4).
pub fn depth() -> usize {
    std::env::var("BOZEN_SPEC_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(3).clamp(1, VERIFY_ROWS - 1)
}

fn logits_row(sc: &Scratch, row: usize) -> &[u8] {
    let all = metal_rt::read_bytes(&sc.logits, VERIFY_ROWS * VOCAB * 2);
    &all[row * VOCAB * 2..(row + 1) * VOCAB * 2]
}

/// One speculative generate loop. `sampler` = None means greedy (bit-exact greedy verification); Some means sampled
/// drafting and rejection sampling. `first` is the token the prefill produced and `sc.normed` holds the prompt's
/// final-norm hidden rows, which seed the head.
#[allow(clippy::too_many_arguments)]
/// Rows of the spec loop's seed pass (the last prompt positions it folds into the MTP head itself). Its hidden rows
/// are read from `sc.normed`, which holds only the LAST prefill chunk (starting at `last_start`) — the window must not
/// reach before it (it did: offset t - 64 rows into a 2048-row buffer = an out-of-bounds read for every prompt over one
/// chunk, 64 garbage keys in the head's attention for the whole generation; that was the 128k acceptance collapse).
/// With priming (`primed`) every earlier position is already folded, so the seed is the final pair alone.
pub fn seed_rows(t: usize, last_start: usize, primed: bool) -> usize {
    if primed { 1 } else { t.min(MTP_PREFILL).min(t - last_start).max(1) }
}

/// MTP-head prompt priming (oMLX `prompt_priming.py`): fold the prompt chunk just prefilled (positions s..s+n, their
/// final-norm hidden rows in `sc.normed`) into the head's KV cache, each position paired with the token that follows
/// it (`next[pos]` = ids[pos + 1]). Every position but the last is folded here; the spec loop's seed pass folds the
/// last one (paired with the first generated token). Without it the
/// head's attention sees only the last 64 prompt positions: depth-1 acceptance fell from 79 % (4k) to 53 % (128k).
pub fn prime_mtp(mtp: &Mtp, k: &mut Kernels, m: &Model, sc: &Scratch, ms: &mut MtpState, next: View, t: usize, s: usize, n: usize) -> Result<(), String> {
    let hi = (s + n).min(t - seed_rows(t, 0, true));
    if hi <= s { return Ok(()); }
    let p = k.begin()?;
    let mut pos = s;
    while pos < hi {
        let r = (hi - pos).min(ms.sc.rows);
        mtp.forward(k, &p, r, &m.embed, View { buf: next.buf, offset: next.offset + pos * 4 },
                    View { buf: &sc.normed, offset: (pos - s) * H * 2 }, pos, &mut ms.kv, &ms.sc)?;
        pos += r;
    }
    // no host wait: the next prefill chunk's command buffer is ordered after this one on the same queue (tracked
    // buffers), so the head pass overlaps the CPU encoding of the next chunk
    if std::env::var("BOZEN_PRIME_TIME").is_ok() { eprintln!("[prime {s}..{hi}: {:.1} ms]", p.finish_timed()? * 1e3); return Ok(()); }
    let _ = p.commit();
    Ok(())
}

/// `ms`: an MTP state already primed with the prompt (`prime_mtp`, positions below the seed window), or None.
pub fn spec_generate(m: &Model, mtp: &Mtp, k: &mut Kernels, dev: &Device, sc: &Scratch, st: &mut SeqState,
                     ids: &[u32], first: u32, max_tokens: usize, ctx: usize, mut sampler: Option<&mut Sampler>,
                     ms: Option<MtpState>, last_start: usize, emit: &mut dyn FnMut(u32)) -> Result<(usize, usize, f64, f64), String> {
    let primed = ms.is_some();
    let fused_ok = sampler.as_deref().map_or(true, |s| s.top_k >= 1 && s.top_k <= 64);
    if fused_ok && std::env::var("BOZEN_SPEC_V1").is_err() && std::env::var("Q35_CPU_DIST").is_err() {
        return spec_generate_fused(m, mtp, k, dev, sc, st, ids, first, max_tokens, ctx, sampler, ms, last_start, emit);
    }
    let mut ms = match ms { Some(ms) => ms, None => MtpState::new(dev, ctx + 8, MTP_PREFILL)? };
    let depth = depth();
    // adaptive depth (qwen4_exp's rule): start at 2 and open up to `depth` while >= 2 of the drafts keep getting
    // accepted. Measured on the 27B: depth 2 and 3 are within noise of each other, 4 is a loss (the chained drafts
    // degrade faster than the extra verify row costs).
    // Depth controller (oMLX's rule): pick the depth d maximizing expected tokens per round time,
    //   E(d) = 1 + a1 + a1*a2 + ... + a1*..*ad,   t(d) = EMA of the measured wall time of rounds at depth d,
    // with a_i the EMA of the conditional acceptance of draft position i (given the previous ones were accepted).
    // Measured on the reference workload: prose wants 2 drafts, code 3; a fixed depth lost up to 5 % either way.
    // BOZEN_SPEC_DEPTH=<n> pins the depth (no adaptation).
    let pinned = std::env::var("BOZEN_SPEC_DEPTH").is_ok();
    let max_depth = if pinned { depth } else { VERIFY_ROWS - 1 };
    let mut acc_ema = [0.84f64, 0.78, 0.80, 0.80, 0.80];
    let mut t_ema = [0f64; VERIFY_ROWS];
    for d in 1..VERIFY_ROWS { t_ema[d] = 0.019 + 0.0045 * d as f64; }   // priors (s): ~23.5 / 28 / 32.5 / 37 ms at depth 1..4
    let choose = |acc: &[f64; 5], t: &[f64; VERIFY_ROWS]| -> usize {
        let (mut best, mut bd, mut e, mut prod) = (0f64, 2usize, 1f64, 1f64);
        for d in 1..=max_depth { prod *= acc[d - 1]; e += prod; let r = e / t[d]; if r > best { best = r; bd = d; } }
        bd
    };
    let mut cur_depth = if pinned { depth } else { 3usize.min(max_depth) };
    let mut round_no = 0usize;
    let sampled = sampler.is_some();
    let (mut n_gen, mut rounds) = (0usize, 0usize);
    let t0 = std::time::Instant::now();
    let mut cur = first;
    let onehot = std::env::var("BOZEN_SPEC_ONEHOT").is_ok();
    // GPU top-k candidates (top_k <= 64): the CPU builds p and q from 64 (id, logit) pairs instead of scanning the
    // 248k-entry vocabulary per row (~5 scans per round). Identical distributions (unit test dist_from_candidates_*).
    // Q35_CPU_DIST=1 = old full scans.
    let gk = sampler.as_deref().map(|s| s.top_k).filter(|&kk| kk >= 1 && kk <= 64 && std::env::var("Q35_CPU_DIST").is_err());
    let (vci, vcv, mci, mcv) = (dev.alloc(VERIFY_ROWS * 64 * 4)?, dev.alloc(VERIFY_ROWS * 64 * 4)?, dev.alloc(64 * 4)?, dev.alloc(64 * 4)?);
    let cand = |b: &metal_rt::Buffer, row: usize| -> (&[u32], &[f32]) {
        unsafe { (std::slice::from_raw_parts((metal_rt::contents_ptr(b) as *const u32).add(row * 64), 64),
                  std::slice::from_raw_parts((metal_rt::contents_ptr(b) as *const f32).add(row * 64), 64)) }
    };
    let head_draft = |s: &mut Sampler, ms: &MtpState| -> (u32, Vec<(u32, f32)>) {
        let q = if gk.is_some() { let (i, _) = cand(&mci, 0); let (_, v) = cand(&mcv, 0); s.dist_cands(i, v) }
                else { s.dist(metal_rt::read_bytes(ms.sc.logits(), VOCAB * 2)) };
        (s.pick(&q), q)
    };
    let mtopk = gk.filter(|_| !onehot).map(|kk| (&mci, &mcv, kk));
    // ---- MTP prefill: the last min(prompt, MTP_PREFILL) positions, each paired with the token that follows it
    let t = ids.len();
    let n0 = seed_rows(t, last_start, primed);
    let mut shift: Vec<u32> = ids[t - n0 + 1..].to_vec();
    shift.push(cur);
    if shift.len() < n0 { shift.insert(0, ids[0]); }
    let pre = dev.alloc(n0 * 4)?;
    unsafe { std::ptr::copy_nonoverlapping(shift.as_ptr(), metal_rt::contents_ptr(&pre) as *mut u32, n0) };
    {
        let p = k.begin()?;
        mtp.forward(k, &p, n0, &m.embed, View::new(&pre), View { buf: &sc.normed, offset: (t - n0 - last_start) * H * 2 }, t - n0, &mut ms.kv, &ms.sc)?;
        k.qmv(&p, &m.lm_head, 1, View::new(&ms.sc.out), View::new(ms.sc.logits()))?;
        k.argmax_bf16(&p, VOCAB, View::new(ms.sc.logits()), View::new(ms.sc.token()))?;
        if let Some(kk) = gk { k.logits_topk(&p, 1, VOCAB, kk, View::new(ms.sc.logits()), View::new(&mci), View::new(&mcv))?; }
        p.finish()?;
    }
    // Under sampling the draft is SAMPLED from the head's own truncated distribution q (same temp/top-k/top-p as the
    // target), and verified with `min(1, p/q)` + residual `max(0, p - q)` — exact, and it accepts `1 - TV(p, q)`
    // instead of the one-hot draft's `p(argmax)` (oMLX's scheme). BOZEN_SPEC_ONEHOT=1 keeps the argmax draft (q one-hot).
    // (The old "one-hot accepts better, 0.8 vs 0.67" measurement predates the verify-attention row bug fix.)
    let mut seed = ms.sc.read_token();
    let mut seed_q: Vec<(u32, f32)> = Vec::new();
    if let (Some(s), false) = (sampler.as_deref_mut(), onehot) { (seed, seed_q) = head_draft(s, &ms); }
    let prefill = t0.elapsed();
    let t1 = std::time::Instant::now();
    if !EOS.contains(&cur) { emit(cur); n_gen += 1; }
    let (mut t_draft, mut t_verify, mut t_roll, mut t_commit) = (0f64, 0f64, 0f64, 0f64);
    let (mut n_acc, mut n_prop) = (0usize, 0usize);
    let mut per_depth = [[0usize; 2]; VERIFY_ROWS];   // [accepted, examined] per draft position (oMLX's depth[dN=a/b])
    'outer: while n_gen < max_tokens && !EOS.contains(&cur) {
        let c0 = std::time::Instant::now();
        // probe a neighbouring depth now and then so its time / acceptance estimates stay current
        round_no += 1;
        let probing = !pinned && round_no % 16 == 0;
        let base_depth = cur_depth;
        if probing { cur_depth = if base_depth < max_depth && round_no % 32 == 0 { base_depth + 1 } else if base_depth > 1 { base_depth - 1 } else { base_depth + 1 }; }
        // ---- draft (the seed is the first draft; each further one is one MTP row)
        let saved = ms.kv.len;
        let mut drafts: Vec<u32> = Vec::with_capacity(cur_depth);
        let mut qs: Vec<Vec<(u32, f32)>> = Vec::with_capacity(cur_depth);
        drafts.push(seed);
        qs.push(std::mem::take(&mut seed_q));
        for _ in 1..cur_depth {
            seed = mtp.step_ex(k, &m.embed, &m.lm_head, seed, &mut ms, mtopk)?;
            let mut q = Vec::new();
            if let (Some(s), false) = (sampler.as_deref_mut(), onehot) { (seed, q) = head_draft(s, &ms); }
            drafts.push(seed);
            qs.push(q);
        }
        t_draft += c0.elapsed().as_secs_f64();
        let c1 = std::time::Instant::now();
        // ---- verify (one target pass over 1 + depth rows)
        let mut rows = Vec::with_capacity(cur_depth + 1);
        rows.push(cur);
        rows.extend_from_slice(&drafts);
        let y = m.forward_verify_ex(k, &rows, sc, st, gk.map(|kk| (&vci, &vcv, kk)))?;
        rounds += 1;
        t_verify += c1.elapsed().as_secs_f64();
        if std::env::var("BOZEN_SPEC_DEBUG").is_ok() { eprintln!("round {rounds}: cur={cur} drafts={drafts:?} y={y:?}"); }
        // ---- accept the longest prefix that survives the test; `next` is the token for the position after it
        let mut a = 0usize;
        let mut next;
        let mut rejected = false;
        if let Some(s) = sampler.as_deref_mut() {
            loop {
                let p = if gk.is_some() { let (i, _) = cand(&vci, a); let (_, v) = cand(&vcv, a); s.dist_cands(i, v) }
                        else { s.dist(logits_row(sc, a)) };
                if a == cur_depth { next = s.pick(&p); break; }             // all drafts accepted -> bonus draw
                let d = drafts[a];
                let u = s.next_uniform();
                if qs[a].is_empty() {                                        // one-hot q: accept with p(d)
                    if u <= Sampler::prob_of(&p, d) { a += 1; continue; }
                    next = s.pick(&s.without(&p, d));                        // reject: draw p without that token
                } else {                                                     // sampled q: accept with min(1, p/q)
                    if u * Sampler::prob_of(&qs[a], d) <= Sampler::prob_of(&p, d) { a += 1; continue; }
                    next = s.pick(&s.residual(&p, &qs[a]));                  // reject: draw max(0, p - q)
                }
                rejected = true;
                break;
            }
        } else {
            while a < cur_depth && drafts[a] == y[a] { a += 1; }
            next = y[a];
        }
        if std::env::var("BOZEN_SPEC_DEBUG").is_ok() { eprintln!("  accepted {a}/{cur_depth}{} next={next}", if rejected { " (residual)" } else { "" }); }
        n_acc += a; n_prop += cur_depth;
        for i in 0..=a.min(cur_depth - 1) { per_depth[i][1] += 1; if i < a { per_depth[i][0] += 1; } }
        // update the controller: conditional acceptance of each examined draft position, and this depth's round time
        // (measured up to here; emitting / rollback / commit are added below via t_round)
        for i in 0..=a.min(cur_depth - 1) { let hit = (i < a) as u8 as f64; acc_ema[i] += (hit - acc_ema[i]) * 0.08; }
        let depth_this_round = cur_depth;
        // ---- emit the accepted drafts
        for i in 0..a {
            let tok = drafts[i];
            if EOS.contains(&tok) { cur = tok; break 'outer; }
            emit(tok); n_gen += 1;
            if n_gen >= max_tokens { break 'outer; }
        }
        // ---- roll the target state back to the accepted rows (a + 1 of them)
        if a < cur_depth {
            let c2 = std::time::Instant::now();
            let pos = st.kv[0].len;
            let p = k.begin()?;
            st.rollback(k, &p, a, pos - (cur_depth - a))?;
            p.finish()?;
            t_roll += c2.elapsed().as_secs_f64();
        }
        // ---- MTP: drop the draft rows, commit the accepted ones (that also yields the next seed)
        let mut commit: Vec<u32> = drafts[..a].to_vec();
        commit.push(next);
        unsafe { std::ptr::copy_nonoverlapping(commit.as_ptr(), metal_rt::contents_ptr(&ms.sc.ids) as *mut u32, commit.len()) };
        ms.kv.len = saved;
        let c3 = std::time::Instant::now();
        {
            let p = k.begin()?;
            mtp.forward(k, &p, commit.len(), &m.embed, View::new(&ms.sc.ids), View::new(&sc.normed), saved, &mut ms.kv, &ms.sc)?;
            k.qmv(&p, &m.lm_head, 1, View::new(&ms.sc.out), View::new(ms.sc.logits()))?;
            if let Some((ci, cv, kk)) = mtopk { k.logits_topk(&p, 1, VOCAB, kk, View::new(ms.sc.logits()), View::new(ci), View::new(cv))?; }
            k.argmax_bf16(&p, VOCAB, View::new(ms.sc.logits()), View::new(ms.sc.token()))?;
            p.finish()?;
        }
        seed = ms.sc.read_token();
        if let (Some(s), false) = (sampler.as_deref_mut(), onehot) { (seed, seed_q) = head_draft(s, &ms); }
        t_commit += c3.elapsed().as_secs_f64();
        if !pinned {
            let dt = c0.elapsed().as_secs_f64();
            t_ema[depth_this_round] += (dt - t_ema[depth_this_round]) * 0.1;
            cur_depth = choose(&acc_ema, &t_ema);
            let _ = base_depth;
        }
        cur = next;
        if n_gen >= max_tokens { break; }
        if EOS.contains(&cur) { emit(cur); n_gen += 1; break; }
        emit(cur); n_gen += 1;
    }
    if std::env::var("BOZEN_TIMING").is_ok() {
        let n = rounds.max(1) as f64;
        let pd: Vec<String> = per_depth.iter().enumerate().filter(|(_, d)| d[1] > 0).map(|(i, d)| format!("d{}={}/{}", i + 1, d[0], d[1])).collect();
        eprintln!("[spec: {rounds} rounds, {:.2} tok/round, accept {n_acc}/{n_prop} ({:.1}%) [{}] | per round: draft {:.1} ms, verify {:.1} ms, rollback {:.1} ms, commit {:.1} ms]",
                  n_gen as f64 / n, 100.0 * n_acc as f64 / n_prop.max(1) as f64, pd.join(" "),
                  t_draft / n * 1e3, t_verify / n * 1e3, t_roll / n * 1e3, t_commit / n * 1e3);
    }
    Ok((n_gen, rounds, prefill.as_secs_f64(), t1.elapsed().as_secs_f64()))
}

/// The speculative loop with ONE command buffer and ONE host wait per round. The CPU knows the accepted count of the
/// previous round when it encodes the next one, so positions stay host-side; everything else runs on the GPU:
///   [rollback of the stateful layers to row a (if a draft was rejected)]
///   [MTP commit over the a+1 accepted rows -> lm_head -> top-k -> sampled first draft (+ its q) -> ids[1]]
///   [depth-1 chained MTP steps, each reading its token from ids[j] and writing the next draft to ids[j+1]]
///   [verify over ids[0..=depth] -> per-row top-k candidates]
/// then the host reads drafts, q and candidates and runs the same exact acceptance test as the per-step loop.
/// Drafts are sampled on the GPU (`draft_pick`) from exactly the q it records, so exactness is unchanged.
#[allow(clippy::too_many_arguments)]
fn spec_generate_fused(m: &Model, mtp: &Mtp, k: &mut Kernels, dev: &Device, sc: &Scratch, st: &mut SeqState,
                       ids: &[u32], first: u32, max_tokens: usize, ctx: usize, mut sampler: Option<&mut Sampler>,
                       ms: Option<MtpState>, last_start: usize, emit: &mut dyn FnMut(u32)) -> Result<(usize, usize, f64, f64), String> {
    let primed = ms.is_some();
    let mut ms = match ms { Some(ms) => ms, None => MtpState::new(dev, ctx + 8, MTP_PREFILL)? };
    let depth = depth();
    let pinned = std::env::var("BOZEN_SPEC_DEPTH").is_ok();
    let max_depth = if pinned { depth } else { VERIFY_ROWS - 1 };
    let mut acc_ema = [0.84f64, 0.78, 0.80, 0.80, 0.80];
    let mut t_ema = [0f64; VERIFY_ROWS];
    for d in 1..VERIFY_ROWS { t_ema[d] = 0.019 + 0.0045 * d as f64; }
    let choose = |acc: &[f64; 5], t: &[f64; VERIFY_ROWS]| -> usize {
        let (mut best, mut bd, mut e, mut prod) = (0f64, 2usize, 1f64, 1f64);
        for d in 1..=max_depth { prod *= acc[d - 1]; e += prod; let r = e / t[d]; if r > best { best = r; bd = d; } }
        bd
    };
    let mut cur_depth = if pinned { depth } else { 3usize.min(max_depth) };
    let onehot = std::env::var("BOZEN_SPEC_ONEHOT").is_ok();
    // sampling parameters of the drafts (= the target's); None -> argmax drafts (greedy, or the one-hot mode)
    let dsamp = sampler.as_deref().filter(|_| !onehot).map(|s| (s.top_k, s.temp, s.top_p, (s.rng as u32) ^ 0x5bd1_e995));
    let tk = sampler.as_deref().map(|s| s.top_k);
    let (vci, vcv, mci, mcv) = (dev.alloc(VERIFY_ROWS * 64 * 4)?, dev.alloc(VERIFY_ROWS * 64 * 4)?, dev.alloc(64 * 4)?, dev.alloc(64 * 4)?);
    let (qid, qp) = (dev.alloc(VERIFY_ROWS * 64 * 4)?, dev.alloc(VERIFY_ROWS * 64 * 4)?);
    let u32s = |b: &metal_rt::Buffer, off: usize, n: usize| -> Vec<u32> { unsafe { std::slice::from_raw_parts((metal_rt::contents_ptr(b) as *const u32).add(off), n).to_vec() } };
    let f32s = |b: &metal_rt::Buffer, off: usize, n: usize| -> Vec<f32> { unsafe { std::slice::from_raw_parts((metal_rt::contents_ptr(b) as *const f32).add(off), n).to_vec() } };
    let set_id = |slot: usize, tok: u32| unsafe { *(metal_rt::contents_ptr(&sc.ids) as *mut u32).add(slot) = tok };
    // after an MTP pass (its last output row in ms.sc.out): lm_head -> next draft into ids[slot + 1] (+ q into slot)
    // drafts score against the reduced-vocabulary head when present (Q35_FULL_DRAFT_HEAD=1 = full lm_head)
    let dv = mtp.draft.as_ref().filter(|_| std::env::var("Q35_FULL_DRAFT_HEAD").is_err());
    let head = |k: &mut Kernels, p: &kernels::Pass, ms: &MtpState, slot: usize, ctr: u32| -> Result<(), String> {
        let (lw, nv) = match dv { Some(d) => (d.qw(), d.n), None => (m.lm_head, VOCAB) };
        let map = dv.map(|d| View::new(&d.map));
        k.qmv(p, &lw, 1, View::new(&ms.sc.out), View::new(ms.sc.logits()))?;
        let out = View { buf: &sc.ids, offset: (slot + 1) * 4 };
        match dsamp {
            Some((kk, temp, top_p, seed)) => {
                k.logits_topk(p, 1, nv, kk, View::new(ms.sc.logits()), View::new(&mci), View::new(&mcv))?;
                k.draft_pick(p, kk, temp, top_p, seed, ctr, View::new(&mci), View::new(&mcv), out,
                             View { buf: &qid, offset: slot * 256 }, View { buf: &qp, offset: slot * 256 }, map)
            }
            None => match map {
                Some(mp) => { k.logits_topk(p, 1, nv, 1, View::new(ms.sc.logits()), View::new(&mci), View::new(&mcv))?; k.cand_map(p, View::new(&mci), mp, out) }
                None => k.argmax_bf16(p, VOCAB, View::new(ms.sc.logits()), out),
            },
        }
    };
    let (mut n_gen, mut rounds) = (0usize, 0usize);
    let t0 = std::time::Instant::now();
    let mut cur = first;
    // ---- MTP prefill over the last min(prompt, MTP_PREFILL) positions -> first draft in ids[1]
    let t = ids.len();
    let n0 = seed_rows(t, last_start, primed);
    let mut shift: Vec<u32> = ids[t - n0 + 1..].to_vec();
    shift.push(cur);
    if shift.len() < n0 { shift.insert(0, ids[0]); }
    let pre = dev.alloc(n0 * 4)?;
    unsafe { std::ptr::copy_nonoverlapping(shift.as_ptr(), metal_rt::contents_ptr(&pre) as *mut u32, n0) };
    {
        let p = k.begin()?;
        mtp.forward(k, &p, n0, &m.embed, View::new(&pre), View { buf: &sc.normed, offset: (t - n0 - last_start) * H * 2 }, t - n0, &mut ms.kv, &ms.sc)?;
        head(k, &p, &ms, 0, 1)?;
        p.finish()?;
    }
    let prefill = t0.elapsed();
    let t1 = std::time::Instant::now();
    if !EOS.contains(&cur) { emit(cur); n_gen += 1; }
    let (mut n_acc, mut n_prop, mut t_round) = (0usize, 0usize, 0f64);
    let mut per_depth = [[0usize; 2]; VERIFY_ROWS];
    // what the next round's command buffer must do first: (accepted a, depth of that round, commit tokens, MTP kv
    // length before that round's drafts)
    let mut pending: Option<(usize, usize, Vec<u32>, usize)> = None;
    let mut round_no = 0usize;
    'outer: while n_gen < max_tokens && !EOS.contains(&cur) {
        let c0 = std::time::Instant::now();
        round_no += 1;
        if !pinned && round_no % 16 == 0 {
            let b = cur_depth;
            cur_depth = if b < max_depth && round_no % 32 == 0 { b + 1 } else if b > 1 { b - 1 } else { b + 1 };
        }
        set_id(0, cur);
        let p = k.begin()?;
        let ctr0 = (round_no as u32) * 8;
        if let Some((a, pd, commit, saved)) = pending.take() {
            if a < pd { let pos = st.kv[0].len; st.rollback(k, &p, a, pos - (pd - a))?; }
            unsafe { std::ptr::copy_nonoverlapping(commit.as_ptr(), metal_rt::contents_ptr(&ms.sc.ids) as *mut u32, commit.len()) };
            ms.kv.len = saved;
            mtp.forward(k, &p, commit.len(), &m.embed, View::new(&ms.sc.ids), View::new(&sc.normed), saved, &mut ms.kv, &ms.sc)?;
            head(k, &p, &ms, 0, ctr0)?;
        }
        let saved = ms.kv.len;
        for j in 1..cur_depth {
            let pos = ms.kv.len;
            mtp.forward(k, &p, 1, &m.embed, View { buf: &sc.ids, offset: j * 4 }, View::new(&ms.sc.out), pos, &mut ms.kv, &ms.sc)?;
            head(k, &p, &ms, j, ctr0 + j as u32)?;
        }
        m.encode_verify(k, &p, cur_depth + 1, sc, st, tk.map(|kk| (&vci, &vcv, kk)))?;
        p.finish()?;
        rounds += 1;
        let drafts = u32s(&sc.ids, 1, cur_depth);
        let y = m.verify_tokens(cur_depth + 1, sc, tk.map(|_| &vci));
        if std::env::var("BOZEN_SPEC_DEBUG").is_ok() { eprintln!("round {rounds}: cur={cur} drafts={drafts:?} y={y:?}"); }
        // ---- exact acceptance (same test as the per-step loop)
        let mut a = 0usize;
        let next;
        if let Some(s) = sampler.as_deref_mut() {
            loop {
                let (ci, cv) = (u32s(&vci, a * 64, 64), f32s(&vcv, a * 64, 64));
                let pdist = s.dist_cands(&ci, &cv);
                if a == cur_depth { next = s.pick(&pdist); break; }
                let d = drafts[a];
                let u = s.next_uniform();
                if dsamp.is_none() {                                        // argmax draft: q one-hot
                    if u <= Sampler::prob_of(&pdist, d) { a += 1; continue; }
                    next = s.pick(&s.without(&pdist, d));
                } else {
                    let (qi, qv) = (u32s(&qid, a * 64, 64), f32s(&qp, a * 64, 64));
                    let q: Vec<(u32, f32)> = qi.iter().zip(&qv).filter(|(i, _)| **i != u32::MAX).map(|(i, v)| (*i, *v)).collect();
                    if std::env::var("BOZEN_SPEC_DEBUG").map(|v| v == "2").unwrap_or(false) {
                        let top = |v: &[(u32, f32)]| v.iter().cloned().fold((0u32, -1f32), |b, x| if x.1 > b.1 { x } else { b });
                        eprintln!("  r{rounds} a{a}: draft {d} q={:.3} p={:.3} | target top {:?} | head top {:?}", Sampler::prob_of(&q, d), Sampler::prob_of(&pdist, d), top(&pdist), top(&q));
                    }
                    if u * Sampler::prob_of(&q, d) <= Sampler::prob_of(&pdist, d) { a += 1; continue; }
                    next = s.pick(&s.residual(&pdist, &q));
                }
                break;
            }
        } else {
            while a < cur_depth && drafts[a] == y[a] { a += 1; }
            next = y[a];
        }
        n_acc += a; n_prop += cur_depth;
        for i in 0..=a.min(cur_depth - 1) {
            per_depth[i][1] += 1; if i < a { per_depth[i][0] += 1; }
            acc_ema[i] += ((i < a) as u8 as f64 - acc_ema[i]) * 0.08;
        }
        for i in 0..a {
            let tok = drafts[i];
            if EOS.contains(&tok) { cur = tok; break 'outer; }
            emit(tok); n_gen += 1;
            if n_gen >= max_tokens { break 'outer; }
        }
        let mut commit: Vec<u32> = drafts[..a].to_vec();
        commit.push(next);
        pending = Some((a, cur_depth, commit, saved));
        let dt = c0.elapsed().as_secs_f64();
        t_round += dt;
        if !pinned { t_ema[cur_depth] += (dt - t_ema[cur_depth]) * 0.1; cur_depth = choose(&acc_ema, &t_ema); }
        cur = next;
        if n_gen >= max_tokens { break; }
        if EOS.contains(&cur) { emit(cur); n_gen += 1; break; }
        emit(cur); n_gen += 1;
    }
    if std::env::var("BOZEN_TIMING").is_ok() {
        let n = rounds.max(1) as f64;
        let pd: Vec<String> = per_depth.iter().enumerate().filter(|(_, d)| d[1] > 0).map(|(i, d)| format!("d{}={}/{}", i + 1, d[0], d[1])).collect();
        eprintln!("[spec (fused): {rounds} rounds, {:.2} tok/round, accept {n_acc}/{n_prop} ({:.1}%) [{}] | {:.1} ms per round]",
                  n_gen as f64 / n, 100.0 * n_acc as f64 / n_prop.max(1) as f64, pd.join(" "), t_round / n * 1e3);
    }
    Ok((n_gen, rounds, prefill.as_secs_f64(), t1.elapsed().as_secs_f64()))
}

#[cfg(test)]
mod tests {
    use crate::Sampler;

    /// The shipped scheme: a greedy (one-hot) draft accepted with probability p(draft), else a draw from p without it.
    /// P(final = t) = p(t) for every t, so the output distribution is exactly the target's.
    #[test]
    fn greedy_draft_rejection_reproduces_the_target() {
        let want = [0.50f64, 0.30, 0.15, 0.05];
        let p: Vec<(u32, f32)> = want.iter().enumerate().map(|(i, x)| (i as u32, *x as f32)).collect();
        let mut s = Sampler { temp: 1.0, top_k: 64, top_p: 1.0, rng: 0x2545F4914F6CDD1D };
        let draft = p[0].0;                                  // the head proposes the argmax, always
        let residual = s.without(&p, draft);
        assert!((residual.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
        let n = 400_000;
        let mut hits = [0f64; 4];
        for _ in 0..n {
            let u = s.next_uniform();
            let tok = if u <= Sampler::prob_of(&p, draft) { draft } else { s.pick(&residual) };
            hits[tok as usize] += 1.0;
        }
        for i in 0..4 {
            let got = hits[i] / n as f64;
            assert!((got - want[i]).abs() < 0.01, "token {i}: got {got:.4}, want {:.4}", want[i]);
        }
    }

    /// The general scheme: a draft sampled from q, accepted with min(1, p/q), else a draw from max(0, p - q).
    /// P(final = t) = p(t) for every t, including tokens q has no mass on and q mass outside p's support.
    #[test]
    fn sampled_draft_rejection_reproduces_the_target() {
        let want = [0.50f64, 0.30, 0.15, 0.05, 0.0];
        let p: Vec<(u32, f32)> = want[..4].iter().enumerate().map(|(i, x)| (i as u32, *x as f32)).collect();
        let q: Vec<(u32, f32)> = vec![(0, 0.25), (1, 0.45), (3, 0.10), (4, 0.20)];   // misses 2, has mass on 4 (not in p)
        let mut s = Sampler { temp: 1.0, top_k: 64, top_p: 1.0, rng: 0x2545F4914F6CDD1D };
        let res = s.residual(&p, &q);
        assert!((res.iter().map(|x| x.1).sum::<f32>() - 1.0).abs() < 1e-6);
        let n = 600_000;
        let mut hits = [0f64; 5];
        for _ in 0..n {
            let d = s.pick(&q);
            let u = s.next_uniform();
            let tok = if u * Sampler::prob_of(&q, d) <= Sampler::prob_of(&p, d) { d } else { s.pick(&res) };
            hits[tok as usize] += 1.0;
        }
        for i in 0..5 {
            let got = hits[i] / n as f64;
            assert!((got - want[i]).abs() < 0.006, "token {i}: got {got:.4}, want {:.4}", want[i]);
        }
    }

    /// The GPU-candidate path builds exactly the distribution of the full-vocabulary scan (incl. ties).
    #[test]
    fn dist_from_candidates_matches_full_scan() {
        let s = Sampler { temp: 0.8, top_k: 20, top_p: 0.95, rng: 1 };
        let mut logits: Vec<f32> = (0..5000u32).map(|i| ((i.wrapping_mul(2654435761) >> 7) % 1000) as f32 / 97.0).collect();
        logits[17] = logits[4999]; logits[3000] = 12.5; logits[3001] = 12.5;         // ties among the top values
        let bf: Vec<u8> = logits.iter().flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes()).collect();
        let want = s.dist(&bf);
        // emulate logits_topk: bf16 values, sorted descending, ties lower index first
        let mut c: Vec<(f32, u32)> = (0..5000u32).map(|i| (f32::from_bits(((u16::from_le_bytes([bf[2 * i as usize], bf[2 * i as usize + 1]])) as u32) << 16), i)).collect();
        c.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        let ids: Vec<u32> = c[..64].iter().map(|x| x.1).collect();
        let vals: Vec<f32> = c[..64].iter().map(|x| x.0).collect();
        let got = s.dist_cands(&ids, &vals);
        assert_eq!(got.len(), want.len());
        for (g, w) in got.iter().zip(&want) { assert_eq!(g.0, w.0); assert!((g.1 - w.1).abs() < 1e-6); }
    }

    /// A draft the target's nucleus does not contain is never accepted.
    #[test]
    fn out_of_nucleus_draft_is_rejected() {
        let p: Vec<(u32, f32)> = vec![(5, 0.8), (7, 0.2)];
        assert_eq!(Sampler::prob_of(&p, 99), 0.0);
        assert!(0.0f32 >= 0.0 && 0.5 > Sampler::prob_of(&p, 99));           // u > 0 == p(d) -> reject
        let s = Sampler { temp: 1.0, top_k: 64, top_p: 1.0, rng: 1 };
        let r = s.without(&p, 99);                                          // absent -> unchanged
        assert_eq!(Sampler::prob_of(&r, 5), 0.8);
    }
}
