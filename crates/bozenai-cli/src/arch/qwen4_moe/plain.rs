use super::model;
use crate::Sampler;
use super::model::prefill_chunk;
use crate::engine::GenStats;
use kernels::qwen4_moe::Kernels;
use metal_rt::Device;
use std::time::Instant;

pub fn generate(m: &model::Model, k: &mut Kernels, dev: &Device, sc: &model::Scratch,
                ids: &[u32], max_tokens: usize, ctx: usize, sampler: &mut Sampler,
                emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
    let chunk = prefill_chunk();
    let mut seq = model::SeqState::new(dev, ctx)?;
    // ---- warm-up: compiles every pipeline variant the run will use and pages in weights (reported separately)
    if std::env::var("BOZEN_NO_WARMUP").is_err() {
        let tw = Instant::now();
        let dummy: Vec<u32> = ids.iter().take(ids.len().min(chunk)).cloned().collect();
        m.forward_opt(k, &dummy, sc, &mut seq, None, true)?;
        let _ = m.forward(k, &[dummy[0]], sc, &mut seq, None)?;
        if sampler.temp <= 0.0 {
            let gpu = m.table.gpu(dev)?; m.sync_ple_ctx(&gpu, &seq);
            m.decode_enqueue(k, sc, &mut seq, &gpu, 0, 2)?.wait()?;   // compiles the pipelined-decode kernels
        }
        seq.reset();
        eprintln!("[warm-up (shader compile + weight page-in): {:.2?}]", tw.elapsed());
    }
    // ---- prefill (chunked)
    let t0 = Instant::now();
    let mut first = 0u32;
    for (ci, c) in ids.chunks(chunk).enumerate() {
        let last = (ci + 1) * chunk >= ids.len();
        first = m.forward_opt(k, c, sc, &mut seq, None, last)?;
    }
    if sampler.temp > 0.0 { first = sampler.sample(metal_rt::read_bytes(&sc.logits, model::VOCAB * 2)); }
    let t_prefill = t0.elapsed();
    // ---- decode
    let (mut cur, mut n_gen) = (first, 0usize);
    let t1 = Instant::now();
    if sampler.temp <= 0.0 && std::env::var("BOZEN_NO_PIPELINE").is_err() {
        // Greedy decode, pipelined: step i+1 is encoded while the GPU still runs step i. Tokens flow GPU->GPU through a ring.
        let gpu = m.table.gpu(dev)?;
        m.sync_ple_ctx(&gpu, &seq);
        if cur != 248046 && cur != 248044 { emit(cur); n_gen += 1; }
        if !(cur == 248046 || cur == 248044) && n_gen < max_tokens {
            // the prefill left the first generated token in ring slot 0 (argmax out)
            let group: usize = std::env::var("BOZEN_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(2).clamp(1, 3);
            let mut pending: std::collections::VecDeque<(kernels::Pending, usize, usize)> = std::collections::VecDeque::new();
            let mut slot = 0usize; let mut enq = 0usize;
            let want = max_tokens - n_gen;
            let enqueue = |k: &mut Kernels, seq: &mut model::SeqState, pending: &mut std::collections::VecDeque<(kernels::Pending, usize, usize)>, slot: &mut usize, enq: &mut usize| -> Result<(), String> {
                let n = group.min(want - *enq);
                pending.push_back((m.decode_enqueue(k, sc, seq, &gpu, *slot % 8, n)?, *slot, n));
                *slot += n; *enq += n; Ok(())
            };
            while enq < want && pending.len() < 2 { enqueue(k, &mut seq, &mut pending, &mut slot, &mut enq)?; }
            let (mut gpu_sum, mut gpu_n) = (0f64, 0usize);
            'outer: while let Some((pend, first_slot, n)) = pending.pop_front() {
                gpu_sum += pend.wait()?; gpu_n += n;
                for i in 0..n {
                    let tokv = unsafe { *(metal_rt::contents_ptr(&sc.token) as *const u32).add((first_slot + i + 1) % 8) };
                    if tokv == 248046 || tokv == 248044 { break 'outer; }
                    emit(tokv); n_gen += 1;
                    if n_gen >= max_tokens { break 'outer; }
                }
                if enq < want { enqueue(k, &mut seq, &mut pending, &mut slot, &mut enq)?; }
            }
            for (p, _, _) in pending { let _ = p.wait(); }
            if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[pipelined: mean GPU time per step {:.2} ms over {gpu_n} steps]", gpu_sum / gpu_n.max(1) as f64 * 1e3); }
        }
    } else {
    while n_gen < max_tokens {
        if cur == 248046 || cur == 248044 { break; }
        emit(cur);
        n_gen += 1;
        if n_gen >= max_tokens { break; }
        cur = m.forward(k, &[cur], sc, &mut seq, None)?;
        if sampler.temp > 0.0 { cur = sampler.sample(metal_rt::read_bytes(&sc.logits, model::VOCAB * 2)); }
    }
    }
    let t_dec = t1.elapsed();
    Ok(GenStats { n: n_gen, rounds: n_gen, prefill: t_prefill.as_secs_f64(), decode: t_dec.as_secs_f64() })
}
