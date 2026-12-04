use super::{attn, model, mtp, spec};
use crate::Sampler;
use super::model::prefill_chunk;
use super::prefix;
use kernels::{View, qwen4_moe::Kernels};
use std::time::Instant;

/// Greedy speculative decoding (MTP draft + 2-row verification). Returns generated token ids (excluding the prompt) and stats.
thread_local! { static SAMPLING: std::cell::Cell<Option<(f32, f32, u32, u32)>> = const { std::cell::Cell::new(None) }; }
/// Sampling for the next spec_generate calls on this thread: (temperature, top_p, top_k <= 64, seed); None = greedy.
pub(crate) fn set_sampling(s: Option<(f32, f32, u32, u32)>) { SAMPLING.with(|c| c.set(s)); }
thread_local! { static VIS: std::cell::RefCell<Option<std::rc::Rc<model::VisEmbed>>> = const { std::cell::RefCell::new(None) }; }
/// Image features for the next spec_generate call on this thread (consumed by it); vision requests skip the prefix cache.
pub(crate) fn set_vision(v: Option<std::rc::Rc<model::VisEmbed>>) { VIS.with(|c| *c.borrow_mut() = v); }
thread_local! { static PC_KEY: std::cell::RefCell<Option<Vec<u32>>> = const { std::cell::RefCell::new(None) }; }
/// Prefix-cache key of the next spec_generate call (vision requests: image pads replaced by image-hash pseudo-ids, so two
/// different images of the same size can never share cached KV). None = the token ids themselves.
pub(crate) fn set_prefix_key(k: Option<Vec<u32>>) { PC_KEY.with(|c| *c.borrow_mut() = k); }
/// Drop the pooled per-thread sequence state (its GPU buffers) when an engine of this architecture is unloaded.
pub fn release_pooled_state() { STATE_POOL.with(|p| *p.borrow_mut() = None); }

thread_local! { static STATE_POOL: std::cell::RefCell<Option<(usize, model::SeqState, mtp::MtpState)>> = const { std::cell::RefCell::new(None) }; }
pub(crate) fn spec_generate(m: &model::Model, mtp: &mtp::Mtp, k: &mut Kernels, dev: &metal_rt::Device, ids: &[u32], max_tokens: usize, ctx: usize, sc: &model::Scratch, force: Option<(&str, &[u32])>, mut on_token: impl FnMut(u32))
    -> Result<(usize, usize, f64, f64), String> {
    // sequence + MTP state are reused across calls with the same capacity (allocating and zeroing ~1 GB of KV per request costs ~0.1 s)
    let (mut seq, mut ms) = match STATE_POOL.with(|p| p.borrow_mut().take()) {
        Some((c, mut s, mut m)) if c == ctx => { s.reset(); m.reset(); (s, m) }
        _ => (model::SeqState::new(dev, ctx)?, mtp::MtpState::new(dev, ctx, sc.max_t)?),
    };
    struct PoolGuard { st: Option<(usize, model::SeqState, mtp::MtpState)> }
    impl Drop for PoolGuard { fn drop(&mut self) { if let Some(x) = self.st.take() { STATE_POOL.with(|p| *p.borrow_mut() = Some(x)); } } }
    let mut pool = PoolGuard { st: Some((ctx, seq, ms)) };
    let (mut seq, mut ms) = { let x = pool.st.as_mut().unwrap(); (&mut x.1, &mut x.2) };
    let draft_buf = dev.alloc(16)?;
    let mids = dev.alloc(sc.max_t.max(2048) * 4 + 64)?;
    // ---- prefill: main + MTP, chunked
    let chunk = sc.max_t.min(prefill_chunk());
    let t0 = Instant::now();
    let mut bonus = 0u32;
    seq.vis = VIS.with(|c| c.borrow_mut().take());
    let pc_key: Option<Vec<u32>> = PC_KEY.with(|c| c.borrow_mut().take());
    // vision requests use the prefix cache only with an image-aware key
    let use_pc = prefix::enabled() && (seq.vis.is_none() || pc_key.is_some());
    let key: &[u32] = pc_key.as_deref().unwrap_or(ids);
    let (mut start, mut snaps): (usize, Vec<std::sync::Arc<prefix::StateSnap>>) = (0, vec![]);
    if use_pc {
        if let Some((ei, s, inh)) = prefix::lookup(key) {
            prefix::restore(ei, &s, &mut seq, &mut ms.kv);
            start = s.b; snaps = inh;
            crate::engine::LAST_CACHED.store(start, std::sync::atomic::Ordering::Relaxed);
            if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[prefix cache: reused {} of {} prompt tokens]", start, ids.len()); }
        }
    }
    // extra segment boundaries at message ends (<|im_end|>), >= 256 tokens apart, so later prompts can reuse shared conversation prefixes
    // (opt-in) extra boundaries at message ends; by default snapshots are taken at every segment end, which is cheaper than an extra
    // short forward pass, and a later prompt that diverges inside a segment re-prefills from the previous snapshot
    let mut forced: Vec<usize> = vec![];
    // vision requests: a snapshot right after the last image pad (before its <|vision_end|>), so a follow-up with the same
    // image(s) and different text resumes after the image. (Not after <|vision_end|>: a boundary b is only reusable when
    // token b matches — the MTP cache at b-1 was built with it — and the token after <|vision_end|> is the new text.)
    if use_pc { if let Some(&last) = seq.vis.as_ref().and_then(|v| v.abs.last()) { if last + 1 < ids.len() && last + 1 > start { forced.push(last + 1); } } }
    if use_pc && std::env::var("BOZEN_PC_MSG_BOUNDARIES").is_ok() {
        let mut lastb = start;
        for (i, &t) in ids.iter().enumerate() { if t == 248046 && i + 1 > lastb + 256 && i + 1 < ids.len() { forced.push(i + 1); lastb = i + 1; } }
    }
    // even segment sizes: n segments of <= chunk tokens (a short tail segment costs almost a full weight pass)
    let rem = ids.len() - start;
    let nseg = rem.div_ceil(chunk).max(1);
    let seg = rem.div_ceil(nseg).div_ceil(64) * 64;
    let chunk = seg.min(chunk);
    let mut last_rows = 1usize;
    let mut bounds: Vec<(usize, usize)> = Vec::new();
    { let mut pos = start; while pos < ids.len() {
        let mut end = (pos + chunk).min(ids.len());
        if let Some(&f) = forced.iter().find(|&&f| f > pos && f < end) { end = f; }
        bounds.push((pos, end)); pos = end; } }
    let pipelined = std::env::var("BOZEN_NO_PF_PIPE").is_err();
    for (bi, &(pos, end)) in bounds.iter().enumerate() {
        let c = &ids[pos..end];
        let last = end == ids.len();
        if last { last_rows = c.len(); }
        if !last && pipelined {
            // one command buffer for the chunk + its MTP rows; the next chunk's PLE rows are gathered on the CPU meanwhile
            let tc = Instant::now();
            let p = m.encode_chunk(k, c, sc, &mut seq)?;
            let shifted: Vec<u32> = ids[pos + 1..=end].to_vec();
            unsafe { std::ptr::copy_nonoverlapping(shifted.as_ptr(), metal_rt::contents_ptr(&mids) as *mut u32, shifted.len()) };
            mtp.forward(m, k, &p, c.len(), View::new(&mids), View::new(&sc.hidden), &mut ms, None)?;
            let pend = p.commit();
            let t_enc = tc.elapsed();
            if let Some(&(np, ne)) = bounds.get(bi + 1) { m.prefetch_ple(&ids[np..ne], &mut seq); }
            let t_pf = tc.elapsed();
            let gpu = pend.wait()?;
            if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[chunk {pos}..{end}: encode {:.1} ms, PLE prefetch done at {:.1} ms, GPU {:.1} ms, wall {:.1} ms]", t_enc.as_secs_f64() * 1e3, t_pf.as_secs_f64() * 1e3, gpu * 1e3, tc.elapsed().as_secs_f64() * 1e3); }
            if use_pc {
                let ts = Instant::now();
                snaps.push(std::sync::Arc::new(prefix::snap_state(&seq, end)));
                if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[prefix snapshot at {end}: {:.1} ms]", ts.elapsed().as_secs_f64() * 1e3); }
            }
            continue;
        }
        bonus = m.forward_opt(k, c, sc, &mut seq, None, last)?;
        if last { if let Some((temp, top_p, top_k, seed)) = SAMPLING.with(|c| c.get()) {
            let mut smp = Sampler { temp, top_k: top_k as usize, top_p, rng: (seed as u64) << 1 | 1 };
            bonus = smp.sample(metal_rt::read_bytes(&sc.logits, model::VOCAB * 2));
        } }
        let mut shifted: Vec<u32> = ids[pos + 1..end].to_vec();
        shifted.push(if last { bonus } else { ids[end] });
        unsafe { std::ptr::copy_nonoverlapping(shifted.as_ptr(), metal_rt::contents_ptr(&mids) as *mut u32, shifted.len()) };
        let p = k.begin()?;
        mtp.forward(m, k, &p, c.len(), View::new(&mids), View::new(&sc.hidden), &mut ms, if last { Some(View::new(&draft_buf)) } else { None })?;
        p.finish()?;
        if use_pc {
            let ts = Instant::now();
            snaps.push(std::sync::Arc::new(prefix::snap_state(&seq, end)));
            if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[prefix snapshot at {end}: {:.1} ms]", ts.elapsed().as_secs_f64() * 1e3); }
        }
    }
    // store the finished prefill when this call returns (after generation), so the first token is not delayed by the host copy
    struct InsertGuard<'g> { ids: &'g [u32], next: u32, seq: *const model::SeqState, kv: *const attn::KvCache, snaps: Vec<std::sync::Arc<prefix::StateSnap>> }
    impl Drop for InsertGuard<'_> { fn drop(&mut self) { prefix::insert(self.ids, self.next, unsafe { &*self.seq }, unsafe { &*self.kv }, std::mem::take(&mut self.snaps)); } }
    let _guard = if use_pc { Some(InsertGuard { ids: key, next: bonus, seq: &*seq as *const _, kv: &ms.kv as *const _, snaps: std::mem::take(&mut snaps) }) } else { None };
    let mut draft = unsafe { *(metal_rt::contents_ptr(&draft_buf) as *const u32) };
    let t_prefill = t0.elapsed().as_secs_f64();
    // ---- generalized loop: verify 1 + depth rows per round, chained MTP drafts (BOZEN_SPEC_DEPTH = 1..3)
    let fixed_depth = std::env::var("BOZEN_SPEC_DEPTH").ok().and_then(|v| v.parse::<usize>().ok());
    // adaptive depth (default): start at 2, switch to 3 while recent rounds accept >= 2 drafts most of the time (code, repetitive text)
    let adapt = fixed_depth.is_none() && std::env::var("BOZEN_SPEC_ADAPT").map(|v| v != "0").unwrap_or(true);
    if let Some(depth) = Some(if adapt { 3 } else { fixed_depth.unwrap_or(2) }).filter(|d| (1..=3).contains(d)) {   // BOZEN_SPEC_DEPTH=0 -> legacy 2-row loop
        let eos_ids: [u32; 2] = if std::env::var("BOZEN_IGNORE_EOS").is_ok() { [u32::MAX, u32::MAX - 1] } else { [248046, 248044] };
        let rows = depth + 1;
        let gpu = m.table.gpu(dev)?;
        let sp = spec::SpecCtrl::new(dev)?;
        let samp = SAMPLING.with(|c| c.get());
        sp.sample.set(samp);
        // sampled drafts from the draft head's distribution q (any q keeps the output distribution exact)
        // draft temperature = target temperature (matched q measured best: +4% code, +2% prose vs a sharper 0.6)
        let dtemp: f32 = std::env::var("BOZEN_DRAFT_TEMP").ok().and_then(|v| v.parse().ok()).unwrap_or(samp.map(|x| x.0).unwrap_or(1.0));
        let qdraft = samp.is_some() && mtp.draft.is_some() && dtemp > 0.0 && std::env::var("BOZEN_GREEDY_DRAFTS").is_err();
        mtp.dsample.set(if qdraft { samp.map(|(_, tp, tk, seed)| (dtemp, tp, tk, seed ^ 0x5bd1e995)) } else { None });
        sp.qdraft.set(qdraft);
        seq.set_save_mid_n(true, depth);
        // initial chained drafts d2..d_depth: single-row MTP steps from the prefill's last hidden row
        let mut drafts = vec![draft];
        for j in 1..depth {
            unsafe { *(metal_rt::contents_ptr(&mids) as *mut u32) = drafts[j - 1]; }
            let hb = ms.sc.hidden.clone();
            let hin = View { buf: &hb, offset: if j == 1 { (last_rows - 1) * 4 * 2048 * 2 } else { 0 } };
            let p = k.begin()?;
            mtp.forward(m, k, &p, 1, View::new(&mids), hin, &mut ms, Some(View::new(&draft_buf)))?;
            p.finish()?;
            drafts.push(unsafe { *(metal_rt::contents_ptr(&draft_buf) as *const u32) });
        }
        sp.init_n(ids.len(), bonus, &drafts, seq.ple.ctx);
        if qdraft { sp.init_q_onehot(&drafts); }   // the initial drafts are greedy: q is one-hot
        if let Some(ms_) = std::env::var("BOZEN_GAP_MS").ok().and_then(|v| v.parse::<u64>().ok()) { std::thread::sleep(std::time::Duration::from_millis(ms_)); }
        let t1 = Instant::now();   // decode window starts after setup (tables, state, initial drafts)
        if eos_ids.contains(&bonus) { return Ok((0, 0, t_prefill, 0.0)); }
        on_token(bonus);
        let (mut n_out, mut rounds, mut accepted) = (1usize, 0usize, 0usize);
        let pdepth = 3usize;
        let group: usize = std::env::var("BOZEN_SPEC_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 4);
        let mut pend: std::collections::VecDeque<(kernels::Pending, usize, usize, usize)> = Default::default();
        let mut cur_depth = if adapt { 2 } else { depth };
        let mut ema = 0.5f64;
        let mut ema1 = 0.6f64;
        let (d1_lo, d1_hi): (f64, f64) = (std::env::var("BOZEN_D1_LO").ok().and_then(|v| v.parse().ok()).unwrap_or(0.3), std::env::var("BOZEN_D1_HI").ok().and_then(|v| v.parse().ok()).unwrap_or(0.8));
        let (mut enq, mut stop) = (0usize, n_out >= max_tokens);
        let mut gpu_sum = 0f64;
        let mut hist = [0usize; 4];
        let mut t_stop: Option<Instant> = None;
        assert!(ids.len() + max_tokens + rows * group * (pdepth + 2) + 8 < ctx, "context capacity too small");
        'run: while !stop || !pend.is_empty() {
            while !stop && pend.len() < pdepth {
                let in_flight: usize = pend.iter().map(|x| x.2).sum();
                let pos_upper = ids.len() + n_out - 1 + rows * in_flight + rows;
                let te = Instant::now();
                if adapt {
                    // depth 1 (2 verify rows) when the second draft is rarely accepted (prose: fewer distinct experts to read per round),
                    // depth 3 when two drafts are accepted most of the time (code, repetitive text)
                    if cur_depth == 2 && ema >= 0.72 { cur_depth = 3; } else if cur_depth == 3 && ema < 0.55 { cur_depth = 2; }
                    else if cur_depth == 2 && ema < d1_lo { cur_depth = 1; } else if cur_depth == 1 && ema1 >= d1_hi { cur_depth = 2; ema = 0.5; }
                }
                pend.push_back((m.spec_rounds_n(k, sc, &mut seq, mtp, &ms, &gpu, &sp, pos_upper / 4 + 2, cur_depth, group)?, enq, group, cur_depth)); enq += group;
                if std::env::var("BOZEN_TRACE").is_ok() { eprintln!("  encode cb (rounds {}..{}) took {:.1} ms (at {:.1} ms)", enq - group, enq, te.elapsed().as_secs_f64() * 1e3, t1.elapsed().as_secs_f64() * 1e3); }
            }
            let Some((pd, r0, cnt, rd)) = pend.pop_front() else { break };
            let tw0 = t1.elapsed().as_secs_f64();
            let gw = pd.wait()?; gpu_sum += gw;
            if std::env::var("BOZEN_SPEC_DEBUG").is_ok() && r0 < 6 { unsafe {
                let st = metal_rt::contents_ptr(&sp.state) as *const u32; let id = metal_rt::contents_ptr(&sp.sid) as *const u32; let q = metal_rt::contents_ptr(&sp.sq) as *const f32;
                eprintln!("dbg r{r0}: state {:?} slot1 {:?}/{:?} slot2 {:?}/{:?}", (0..4).map(|i| *st.add(i)).collect::<Vec<_>>(), (0..3).map(|j| *id.add(64 + j)).collect::<Vec<_>>(), (0..3).map(|j| *q.add(64 + j)).collect::<Vec<_>>(), (0..3).map(|j| *id.add(128 + j)).collect::<Vec<_>>(), (0..3).map(|j| *q.add(128 + j)).collect::<Vec<_>>());
                for r in r0..r0 + cnt { let (a, t) = sp.entry_n(r, rd + 1); eprintln!("   round {r}: a={a} toks {t:?}"); }
                if let Some(d) = &mtp.draft { let cv = metal_rt::contents_ptr(&d.cval) as *const f32; let ci = metal_rt::contents_ptr(&d.cidx) as *const u32; let qp = metal_rt::contents_ptr(&d.qp) as *const f32; let qi = metal_rt::contents_ptr(&d.qid) as *const u32;
                    eprintln!("   draft row0 cval {:?} cidx {:?} qid {:?} qp {:?}", (0..5).map(|j| *cv.add(j)).collect::<Vec<_>>(), (0..5).map(|j| *ci.add(j)).collect::<Vec<_>>(), (0..5).map(|j| *qi.add(j)).collect::<Vec<_>>(), (0..5).map(|j| *qp.add(j)).chain((60..64).map(|j| *qp.add(j))).collect::<Vec<_>>()); }
                { let cv = metal_rt::contents_ptr(&sp.cval) as *const f32; let ci = metal_rt::contents_ptr(&sp.cidx) as *const u32; eprintln!("   target row0 cval {:?} cidx {:?}", (0..5).map(|j| *cv.add(j)).collect::<Vec<_>>(), (0..5).map(|j| *ci.add(j)).collect::<Vec<_>>());
                  for row in 0..rd + 1 { let lg = metal_rt::read_bytes(&sc.logits, (row + 1) * model::VOCAB * 2); let mut v: Vec<(f32, usize)> = (0..model::VOCAB).map(|i| (f32::from_bits((u16::from_le_bytes([lg[(row * model::VOCAB + i) * 2], lg[(row * model::VOCAB + i) * 2 + 1]]) as u32) << 16), i)).collect();
                    v.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); let mx = v[0].0; let z: f32 = v.iter().map(|x| (x.0 - mx).exp()).sum();
                    eprintln!("   cpu row{row} top5 {:?} p_top(full softmax) {:.3} | gpu {:?}", v[..5].iter().map(|x| x.1).collect::<Vec<_>>(), 1.0 / z, (0..5).map(|j| *ci.add(row * 64 + j)).collect::<Vec<_>>()); } }
            } }
            if std::env::var("BOZEN_TRACE").is_ok() { eprintln!("  cb rounds {r0}..{}: waited from {:.1} ms to {:.1} ms, GPU {:.1} ms", r0 + cnt, tw0 * 1e3, t1.elapsed().as_secs_f64() * 1e3, gw * 1e3); }
            if stop { continue; }
            let _ = &t_stop;
            for r in r0..r0 + cnt {
                let (a, toks) = sp.entry_n(r, rd + 1);
                rounds += 1; accepted += a; hist[a] += 1;
                ema1 += (if a >= 1 { 1.0 } else { 0.0 } - ema1) / 12.0;
                if rd >= 2 { ema += (if a >= 2 { 1.0 } else { 0.0 } - ema) / 12.0; }
                for t in toks {
                    if eos_ids.contains(&t) { stop = true; if t_stop.is_none() { t_stop = Some(Instant::now()); } continue 'run; }
                    on_token(t); n_out += 1;
                    if n_out >= max_tokens { stop = true; if t_stop.is_none() { t_stop = Some(Instant::now()); } continue 'run; }
                }
            }
        }
        if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[spec depth {depth}: {rounds} rounds, accepted-draft histogram {:?}, {:.2} tokens/round, {:.2} ms/round wall, {:.2} ms/round GPU]", &hist[..rows], n_out as f64 / rounds.max(1) as f64, t_stop.unwrap_or_else(Instant::now).duration_since(t1).as_secs_f64() / rounds.max(1) as f64 * 1e3, gpu_sum / enq.max(1) as f64 * 1e3); }
        let t_dec = t_stop.unwrap_or_else(Instant::now).duration_since(t1).as_secs_f64();
        return Ok((n_out, rounds, t_prefill, t_dec));
    }
    // ---- decode rounds: GPU-resident loop (default): rounds are encoded ahead; accept/rollback/draft all happen on the GPU
    if std::env::var("BOZEN_SPEC_SYNC").is_err() {
        const EOS: [u32; 2] = [248046, 248044];
        let t1 = Instant::now();
        let gpu = m.table.gpu(dev)?;
        let sp = spec::SpecCtrl::new(dev)?;
        seq.set_save_mid(true);
        sp.init(ids.len(), bonus, draft, seq.ple.ctx);
        if EOS.contains(&bonus) { return Ok((0, 0, t_prefill, 0.0)); }
        on_token(bonus);
        let (mut n_out, mut rounds, mut accepted) = (1usize, 0usize, 0usize);
        let depth = 3usize;
        let group: usize = std::env::var("BOZEN_SPEC_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 4);
        let mut pend: std::collections::VecDeque<(kernels::Pending, usize, usize)> = Default::default();   // (cb, first round index, rounds)
        let (mut enq, mut stop) = (0usize, n_out >= max_tokens);
        let mut gpu_sum = 0f64;
        assert!(ids.len() + max_tokens + 2 * group * (depth + 2) + 8 < ctx, "context capacity too small");
        'run: while !stop || !pend.is_empty() {
            while !stop && pend.len() < depth {
                let in_flight: usize = pend.iter().map(|x| x.2).sum();
                let pos_upper = ids.len() + n_out - 1 + 2 * in_flight + 2;
                pend.push_back((m.spec_rounds(k, sc, &mut seq, mtp, &ms, &gpu, &sp, pos_upper / 4 + 2, group)?, enq, group)); enq += group;
            }
            let Some((pd, r0, cnt)) = pend.pop_front() else { break };
            gpu_sum += pd.wait()?;
            if stop { continue; }
            for r in r0..r0 + cnt {
                let (n2, n3, acc) = sp.entry(r);
                rounds += 1;
                if EOS.contains(&n2) { stop = true; continue 'run; }
                on_token(n2); n_out += 1;
                if n_out >= max_tokens { stop = true; continue 'run; }
                if acc { accepted += 1; if EOS.contains(&n3) { stop = true; continue 'run; } on_token(n3); n_out += 1; if n_out >= max_tokens { stop = true; continue 'run; } }
            }
        }
        if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[spec(gpu loop): {rounds} rounds, accepted {accepted}, {:.2} tokens/round, {:.2} ms/round wall, {:.2} ms/round GPU]", n_out as f64 / rounds.max(1) as f64, t1.elapsed().as_secs_f64() / rounds.max(1) as f64 * 1e3, gpu_sum / enq.max(1) as f64 * 1e3); }
        return Ok((n_out, rounds, t_prefill, t1.elapsed().as_secs_f64()));
    }
    // ---- decode rounds
    let t1 = Instant::now();
    let (mut cur, mut n_out, mut rounds, mut accepted) = (bonus, 0usize, 0usize, 0usize);
    let (mut t_ver, mut t_mtp) = (0f64, 0f64);
    const EOS: [u32; 2] = [248046, 248044];
    if EOS.contains(&cur) { return Ok((0, 0, t_prefill, 0.0)); }
    on_token(cur); n_out += 1;
    while n_out < max_tokens {
        let ctx_before = seq.ple.ctx;
        if let Some((mode, plain)) = force {
            // test hooks: replace the draft by a guaranteed-wrong token or by the true next-next token
            draft = if mode == "reject" { 7 } else { plain.get(n_out).copied().unwrap_or(7) };
        }
        let tv = Instant::now();
        let toks = m.forward_verify(k, &[cur, draft], sc, &mut seq)?;
        t_ver += tv.elapsed().as_secs_f64();
        let tm = Instant::now();
        let (n2, n3) = (toks[0], toks[1]);
        let accept = n2 == draft;
        rounds += 1;
        if std::env::var("BOZEN_SPEC_LOG").is_ok() { eprintln!("round {rounds}: emitted so far {n_out}, cur {cur}, draft {draft}, n2 {n2}, n3 {n3}, accept {accept}"); }
        let p = k.begin()?;
        let nxt;
        if accept {
            accepted += 1;
            unsafe { let q = metal_rt::contents_ptr(&mids) as *mut u32; *q = n2; *q.add(1) = n3; }
            mtp.forward(m, k, &p, 2, View::new(&mids), View::new(&sc.hidden), &mut ms, Some(View::new(&draft_buf)))?;
            nxt = n3;
        } else {
            seq.encode_restore(k, &p)?;
            seq.ple.ctx = [ctx_before[1], cur as i64];
            unsafe { *(metal_rt::contents_ptr(&mids) as *mut u32) = n2; }
            p.barrier();
            mtp.forward(m, k, &p, 1, View::new(&mids), View::new(&sc.hidden), &mut ms, Some(View::new(&draft_buf)))?;
            nxt = n2;
        }
        p.finish()?;
        t_mtp += tm.elapsed().as_secs_f64();
        draft = unsafe { *(metal_rt::contents_ptr(&draft_buf) as *const u32) };
        // emit
        if EOS.contains(&n2) { break; }
        on_token(n2); n_out += 1;
        if accept { if EOS.contains(&n3) || n_out >= max_tokens { break; } on_token(n3); n_out += 1; }
        cur = nxt;
    }
    if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[spec: {rounds} rounds, accepted {accepted}; per round: verify {:.2} ms, restore+MTP {:.2} ms, total {:.2} ms]", t_ver / rounds as f64 * 1e3, t_mtp / rounds as f64 * 1e3, t1.elapsed().as_secs_f64() / rounds as f64 * 1e3); }
    Ok((n_out, rounds, t_prefill, t1.elapsed().as_secs_f64()))
}

