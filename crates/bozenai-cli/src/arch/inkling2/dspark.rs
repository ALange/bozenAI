//! DSpark block drafter for Inkling 2 (`mtp.safetensors`, `mtp_config`), after oMLX's `patches/inkling2/dspark.py` and
//! `speculative/dflash/drafter.py`.
//!
//! Context: for every committed position the target's taps (the partials entering visits 5 / 23 / 41 and the final-norm
//! output) are mixed per draft layer with softmax(`fuse_weight`[layer]), RMS-normalized with that layer's `dflare_norm`,
//! projected by `k_proj_ctx` / `v_proj_ctx` (keys: `k_norm_ctx` + RoPE at the position) and written to a per-layer ring;
//! only the newest 1023 positions are attended. Block: the anchor (the newest committed token, not yet run through the
//! target) plus 7 rows of `mask_embed`, three dense layers attending the ring and each other in both directions, RoPE at
//! anchor position + row. Proposals: target `lm_head(norm(h))` of the mask rows plus an RNN Markov head (state [256],
//! input [state | markov_w1[prev] | draft row | mixed newest context row] -> rnn_proj -> gated update; vocabulary bias =
//! latent . (lm_head . hidden_out)^T + lm_head . bias, folded once at load), soft cap, greedy pick, left to right.
//! The draft projections run as 8-bit affine (g64) like oMLX's; proposals only steer speculation, the target verifies.
use super::{Model, Scratch, H, UNPADDED, VOCAB};
use crate::Store;
use kernels::inkling2::{self as ik, Kernels};
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub const BLOCK: usize = 8;
const RING: usize = 1024;
const WINDOW: usize = 1023;
const THETA: f32 = 1e6;
const DI: usize = 9216;
const NS: usize = 8;
const LAYERS: usize = 3;
const SOFTCAP: f32 = 30.0;

fn v(b: &Buffer) -> View<'_> { View::new(b) }

/// An owned 8-bit affine (g64) weight in the MLX layout the qmv kernels read.
#[derive(Clone)]
pub struct Q8 { w: Buffer, s: Buffer, b: Buffer, n: usize, k: usize }
impl Q8 {
    fn q(&self) -> QWeight<'_> { QWeight { w: v(&self.w), scales: v(&self.s), biases: v(&self.b), bits: 8, group_size: 64, n: self.n, k: self.k } }
}

fn bf16_to_f32(b: u16) -> f32 { f32::from_bits((b as u32) << 16) }
fn f32_to_bf16(f: f32) -> u16 { let b = f.to_bits(); ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16 }

fn upload<T: Copy>(dev: &Device, data: &[T]) -> Result<Buffer, String> {
    let n = std::mem::size_of_val(data);
    let buf = dev.alloc(n.max(16))?;
    unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, metal_rt::contents_ptr(&buf), n) };
    Ok(buf)
}

/// bf16 [n][k] -> 8-bit affine, groups of 64 (scale = (max - min) / 255, bias = min, both rounded to bf16 first).
fn quant8(dev: &Device, src: &[u8], n: usize, k: usize) -> Result<Q8, String> {
    assert_eq!(src.len(), n * k * 2);
    let g = k / 64;
    let mut w = vec![0u32; n * k / 4];
    let mut sc = vec![0u16; n * g];
    let mut bi = vec![0u16; n * g];
    let rows_per = n.div_ceil(16);
    std::thread::scope(|s| {
        for ((wc, (scc, bic)), r0) in w.chunks_mut(rows_per * k / 4).zip(sc.chunks_mut(rows_per * g).zip(bi.chunks_mut(rows_per * g))).zip((0..n).step_by(rows_per)) {
            s.spawn(move || {
                for lr in 0..wc.len() / (k / 4) {
                    let row = r0 + lr;
                    for gi in 0..g {
                        let vals: Vec<f32> = (0..64).map(|j| { let o = (row * k + gi * 64 + j) * 2; bf16_to_f32(u16::from_le_bytes([src[o], src[o + 1]])) }).collect();
                        let (mn, mx) = vals.iter().fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
                        let sb = f32_to_bf16(((mx - mn) / 255.0).max(1e-12));
                        let bb = f32_to_bf16(mn);
                        let (sf, bf) = (bf16_to_f32(sb), bf16_to_f32(bb));
                        scc[lr * g + gi] = sb; bic[lr * g + gi] = bb;
                        for (j, &x) in vals.iter().enumerate() {
                            let q = ((x - bf) / sf).round().clamp(0.0, 255.0) as u32;
                            wc[lr * (k / 4) + (gi * 64 + j) / 4] |= q << (8 * (j % 4));
                        }
                    }
                }
            });
        }
    });
    Ok(Q8 { w: upload(dev, &w)?, s: upload(dev, &sc)?, b: upload(dev, &bi)?, n, k })
}

/// Token ids by draft priority: special tokens (>= 200000, chat markers / end of turn) first, then by frequency in the
/// benchmark corpora (English prose + mixed code) under this tokenizer, then by id (BPE merge order). Cached per model.
fn ranking(st: &Store) -> Vec<u32> {
    let path = crate::cache_dir(&st.model_dir).join("ink_draft_rank_v1.bin");
    if let Ok(b) = std::fs::read(&path) { if b.len() == UNPADDED * 4 { return b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(); } }
    let mut cnt = vec![0u64; UNPADDED];
    if let (Ok(tk), Ok(dir)) = (crate::tokenizer::Tokenizer::load(&st.model_dir), crate::corpus_dir(&[])) {
        for f in ["novel_en.txt", "code_mixed.txt"] {
            if let Ok(t) = std::fs::read_to_string(std::path::Path::new(&dir).join(f)) {
                for id in tk.encode(&t) { if (id as usize) < UNPADDED { cnt[id as usize] += 1; } }
            }
        }
    }
    let mut ids: Vec<u32> = (0..UNPADDED as u32).collect();
    ids.sort_by_key(|&i| (if i >= 200000 { 0 } else { 1 }, std::cmp::Reverse(cnt[i as usize]), i));
    let _ = std::fs::create_dir_all(path.parent().unwrap());
    let _ = std::fs::write(&path, ids.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
    ids
}

#[derive(Clone)]
struct DLayer<'a> {
    q: Q8, k: Q8, v: Q8, o: Q8, kc: Q8, vc: Q8, gate: Q8, up: Q8, down: Q8,
    in_norm: View<'a>, post_norm: View<'a>, q_norm: View<'a>, k_norm: View<'a>, k_norm_ctx: View<'a>,
}

pub struct DSpark<'a> {
    layers: Vec<DLayer<'a>>,
    norm: View<'a>, mask_embed: View<'a>,
    /// [4][H] bf16 mix norms (3 layers + Markov head), [4][4] f32 tap weights (softmax of `fuse_weight`, bf16-rounded)
    mixw: Buffer, alpha: Buffer,
    rnn_w: View<'a>, rnn_b: View<'a>, w1: View<'a>,
    /// [257][nv] bf16: rows 0..256 = (lm_head . hidden_out)^T, row 256 = lm_head . hidden_out.bias (draft vocabulary)
    fold: Buffer,
    /// draft vocabulary: `nv` rows of the target lm_head (a reduced copy + its row -> token id map, or the full head)
    nv: usize, head: Option<Q8>, vmap: Option<Buffer>,
    ring_k: Vec<Buffer>, ring_v: Vec<Buffer>,
    ids: Buffer, h: Buffer, xn: Buffer, pq: Buffer, pk: Buffer, pv: Buffer, q: Buffer, bk: Buffer,
    att: Buffer, o: Buffer, g: Buffer, u: Buffer, a: Buffer, mlp: Buffer,
    mix: Buffer, ck: Buffer, cv: Buffer, part: Buffer, dhid: Buffer, dlog: Buffer,
    state: Buffer, zeros: Buffer, proj: Buffer, parts: Buffer, pub tokens: Buffer,
    /// mix row of the newest committed position for the Markov head ([H] bf16)
    rowsf: Buffer,
    /// sampled drafts: step logits [V] f32, top-k candidates, the exact draft distribution per step ([8][64] ids / probs)
    qlog: Buffer, cidx: Buffer, cval: Buffer, qid: Buffer, qp: Buffer, cid: Buffer,
    /// positions written to the ring so far (= the anchor's position)
    pub fed: usize,
}

fn at(b: &Buffer, row: usize, w: usize) -> View<'_> { View { buf: b, offset: row * w * 2 } }

/// Multi-row product of the drafter: the tensor-unit GEMM from 17 rows (aligned 8-bit), the multi-row matvec below.
fn dmm(k: &mut Kernels, p: &Pass, w: &QWeight, m: usize, x: View, y: View) -> Result<(), String> {
    if m > ik::MAX_ROWS && w.bits == 8 && w.w.offset % 16 == 0 && w.k % 64 == 0 && std::env::var("BOZEN_INKB_DRAFT_NO_GEMM").is_err() { return k.qgemm(p, w, m, x, y); }
    k.qmv(p, ik::default_qmv_cfg(w.n, w.k), w, m, x, y)
}

/// Staging rows of the batched drafter (`--concurrency`): `rows` = sequences x BLOCK.
pub struct DStage {
    pub rows: usize,
    h: Buffer, xn: Buffer, pq: Buffer, pk: Buffer, pv: Buffer, q: Buffer, bk: Buffer, att: Buffer, o: Buffer,
    g: Buffer, u: Buffer, a: Buffer, mlp: Buffer, dhid: Buffer, dlog: Buffer, mix: Buffer, ck: Buffer, cv: Buffer,
}
impl DStage {
    pub fn new(dev: &Device, seqs: usize, nv: usize) -> Result<Self, String> {
        let r = seqs * BLOCK;
        let al = |n: usize| dev.alloc(n);
        Ok(Self { rows: r, h: al(r * H * 2)?, xn: al(r * H * 2)?, pq: al(r * 3072 * 2)?, pk: al(r * 1024 * 2)?, pv: al(r * 1024 * 2)?,
                  q: al(r * 3072 * 2)?, bk: al(r * 1024 * 2)?, att: al(r * 3072 * 2)?, o: al(r * H * 2)?, g: al(r * DI * 2)?, u: al(r * DI * 2)?,
                  a: al(r * DI * 2)?, mlp: al(r * H * 2)?, dhid: al(seqs * BLOCK * H * 2)?, dlog: al(seqs * BLOCK * nv * 2)?,
                  mix: al(3 * r * H * 2)?, ck: al(r * 1024 * 2)?, cv: al(r * 1024 * 2)? })
    }
}

impl<'a> DSpark<'a> {
    pub fn nv(&self) -> usize { self.nv }
    pub fn available(st: &Store) -> bool { st.ck.tensors.contains_key("markov_head.markov_w1.weight") && st.ck.tensors.contains_key("fuse_weight") }

    pub fn load(st: &'a Store, model: &Model<'a>, k: &mut Kernels, dev: &Device) -> Result<Self, String> {
        let t0 = std::time::Instant::now();
        let raw = |name: &str| -> Result<&[u8], String> { Ok(st.ck.bytes(st.ck.tensors.get(name).ok_or(format!("missing {name}"))?)) };
        let q8 = |name: String, n: usize, kk: usize| -> Result<Q8, String> { quant8(dev, raw(&name)?, n, kk) };
        let mut layers = Vec::new();
        for l in 0..LAYERS {
            let a = format!("layers.{l}.self_attn");
            let m = format!("layers.{l}.mlp");
            layers.push(DLayer {
                q: q8(format!("{a}.q_proj.weight"), 3072, H)?, k: q8(format!("{a}.k_proj.weight"), 1024, H)?,
                v: q8(format!("{a}.v_proj.weight"), 1024, H)?, o: q8(format!("{a}.o_proj.weight"), H, 3072)?,
                kc: q8(format!("{a}.k_proj_ctx.weight"), 1024, H)?, vc: q8(format!("{a}.v_proj_ctx.weight"), 1024, H)?,
                gate: q8(format!("{m}.gate_proj.weight"), DI, H)?, up: q8(format!("{m}.up_proj.weight"), DI, H)?,
                down: q8(format!("{m}.down_proj.weight"), H, DI)?,
                in_norm: st.view(&format!("layers.{l}.input_layernorm.weight"))?,
                post_norm: st.view(&format!("layers.{l}.post_attention_layernorm.weight"))?,
                q_norm: st.view(&format!("{a}.q_norm.weight"))?, k_norm: st.view(&format!("{a}.k_norm.weight"))?,
                k_norm_ctx: st.view(&format!("{a}.k_norm_ctx.weight"))?,
            });
        }
        // tap weights: softmax over each fuse_weight row in f32, rounded to bf16 (oMLX `bind`)
        let fw: Vec<f32> = raw("fuse_weight")?.chunks(2).map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect();
        let mut alpha = vec![0f32; 16];
        for r in 0..4 {
            let row = &fw[r * 4..r * 4 + 4];
            let mx = row.iter().cloned().fold(f32::MIN, f32::max);
            let e: Vec<f32> = row.iter().map(|x| (x - mx).exp()).collect();
            let s: f32 = e.iter().sum();
            for i in 0..4 { alpha[r * 4 + i] = bf16_to_f32(f32_to_bf16(e[i] / s)); }
        }
        let mut mixw = Vec::with_capacity(4 * H * 2);
        for l in 0..LAYERS { mixw.extend_from_slice(raw(&format!("layers.{l}.dflare_norm.weight"))?); }
        mixw.extend_from_slice(raw("markov_head.dflare_norm.weight")?);
        // Markov fold: x rows = hidden_out^T ([256][H]) and its bias, through the target lm_head (one multi-row qmv)
        let ho = raw("markov_head.hidden_out.weight")?;   // [H][256]
        let hb = raw("markov_head.hidden_out.bias")?;     // [H]
        let mut xr = vec![0u8; 257 * H * 2];
        for r in 0..256 { for hh in 0..H { let o = (hh * 256 + r) * 2; xr[(r * H + hh) * 2] = ho[o]; xr[(r * H + hh) * 2 + 1] = ho[o + 1]; } }
        xr[256 * H * 2..].copy_from_slice(hb);
        let xb = upload(dev, &xr)?;
        // draft vocabulary (BOZEN_INK_DRAFT_VOCAB rows, default 65536; 0 = the full head): the most frequent tokens
        let want: usize = std::env::var("BOZEN_INK_DRAFT_VOCAB").ok().and_then(|v| v.parse().ok()).unwrap_or(65536);
        let (nv, head, vmap) = if want > 0 && want < UNPADDED {
            let rank = ranking(st);
            let mut ids: Vec<u32> = rank[..want].to_vec();
            ids.sort_unstable();
            let (tw, ts, tb) = (raw("lm_head.weight")?, raw("lm_head.scales")?, raw("lm_head.biases")?);
            let (wr, sr) = (H, H / 64 * 2);   // bytes per row: 8-bit codes, bf16 scales / biases
            let (mut w, mut sc, mut bi) = (Vec::with_capacity(want * wr), Vec::with_capacity(want * sr), Vec::with_capacity(want * sr));
            for &id in &ids {
                let r = id as usize;
                w.extend_from_slice(&tw[r * wr..(r + 1) * wr]); sc.extend_from_slice(&ts[r * sr..(r + 1) * sr]); bi.extend_from_slice(&tb[r * sr..(r + 1) * sr]);
            }
            (want, Some(Q8 { w: upload(dev, &w)?, s: upload(dev, &sc)?, b: upload(dev, &bi)?, n: want, k: H }), Some(upload(dev, &ids)?))
        } else { (VOCAB, None, None) };
        let fold = dev.alloc(257 * nv * 2)?;
        {
            let p = k.begin()?;
            match &head { Some(h) => k.qmv(&p, ik::default_qmv_cfg(nv, H), &h.q(), 257, v(&xb), v(&fold))?,
                          None => k.qmv(&p, ik::default_qmv_cfg(VOCAB, H), &model.lm_head, 257, v(&xb), v(&fold))? }
            p.finish()?;
        }
        let al = |n: usize| dev.alloc(n);
        let r = ik::MAX_ROWS;
        let s = Self {
            layers, norm: st.view("norm.weight")?, mask_embed: st.view("mask_embed")?,
            mixw: upload(dev, &mixw)?, alpha: upload(dev, &alpha)?,
            rnn_w: st.view("markov_head.rnn_proj.weight")?, rnn_b: st.view("markov_head.rnn_proj.bias")?,
            w1: st.view("markov_head.markov_w1.weight")?, fold, nv, head, vmap,
            ring_k: (0..LAYERS).map(|_| al(RING * 1024 * 2)).collect::<Result<_, _>>()?,
            ring_v: (0..LAYERS).map(|_| al(RING * 1024 * 2)).collect::<Result<_, _>>()?,
            ids: al(64)?, h: al(BLOCK * H * 2)?, xn: al(BLOCK * H * 2)?, pq: al(BLOCK * 3072 * 2)?, pk: al(BLOCK * 1024 * 2)?,
            pv: al(BLOCK * 1024 * 2)?, q: al(BLOCK * 3072 * 2)?, bk: al(BLOCK * 1024 * 2)?, att: al(BLOCK * 3072 * 2)?,
            o: al(BLOCK * H * 2)?, g: al(BLOCK * DI * 2)?, u: al(BLOCK * DI * 2)?, a: al(BLOCK * DI * 2)?, mlp: al(BLOCK * H * 2)?,
            mix: al(4 * ik::MAX_ROWS * H * 2)?, ck: al(r * 1024 * 2)?, cv: al(r * 1024 * 2)?, part: al(BLOCK * 24 * NS * 130 * 4)?,
            dhid: al(BLOCK * H * 2)?, dlog: al(BLOCK * nv * 2)?,
            state: al(256 * 2)?, zeros: al(256 * 2)?, proj: al(768 * 2)?, parts: al(VOCAB.div_ceil(1024) * 8)?, tokens: al(64)?,
            rowsf: al(H * 2)?, qlog: al(VOCAB * 4)?, cidx: al(64 * 4)?, cval: al(64 * 4)?, qid: al(BLOCK * 64 * 4)?, qp: al(BLOCK * 64 * 4)?, cid: al(VOCAB.div_ceil(1024) * 32 * 4)?, fed: 0,
        };
        eprintln!("[DSpark drafter: 3 layers (8-bit), draft vocabulary {}, Markov fold {:.0} MB, loaded in {:.1?}]", s.nv, (257 * s.nv * 2) as f64 / 1e6, t0.elapsed());
        Ok(s)
    }

    /// A drafter for another sequence (`--concurrency` slots): the weights, tap weights and the Markov fold / draft
    /// head are shared, the context ring and all per-draft buffers are its own.
    pub fn fork(&self, dev: &Device) -> Result<Self, String> {
        let al = |n: usize| dev.alloc(n);
        let r = ik::MAX_ROWS;
        let nv = self.nv;
        Ok(Self {
            layers: self.layers.clone(), norm: self.norm, mask_embed: self.mask_embed, mixw: self.mixw.clone(), alpha: self.alpha.clone(),
            rnn_w: self.rnn_w, rnn_b: self.rnn_b, w1: self.w1, fold: self.fold.clone(), nv, head: self.head.clone(), vmap: self.vmap.clone(),
            ring_k: (0..LAYERS).map(|_| al(RING * 1024 * 2)).collect::<Result<_, _>>()?,
            ring_v: (0..LAYERS).map(|_| al(RING * 1024 * 2)).collect::<Result<_, _>>()?,
            ids: al(64)?, h: al(BLOCK * H * 2)?, xn: al(BLOCK * H * 2)?, pq: al(BLOCK * 3072 * 2)?, pk: al(BLOCK * 1024 * 2)?,
            pv: al(BLOCK * 1024 * 2)?, q: al(BLOCK * 3072 * 2)?, bk: al(BLOCK * 1024 * 2)?, att: al(BLOCK * 3072 * 2)?,
            o: al(BLOCK * H * 2)?, g: al(BLOCK * DI * 2)?, u: al(BLOCK * DI * 2)?, a: al(BLOCK * DI * 2)?, mlp: al(BLOCK * H * 2)?,
            mix: al(4 * ik::MAX_ROWS * H * 2)?, ck: al(r * 1024 * 2)?, cv: al(r * 1024 * 2)?, part: al(BLOCK * 24 * NS * 130 * 4)?,
            dhid: al(BLOCK * H * 2)?, dlog: al(BLOCK * nv * 2)?,
            state: al(256 * 2)?, zeros: al(256 * 2)?, proj: al(768 * 2)?, parts: al(VOCAB.div_ceil(1024) * 8)?, tokens: al(64)?,
            rowsf: al(H * 2)?, qlog: al(VOCAB * 4)?, cidx: al(64 * 4)?, cval: al(64 * 4)?, qid: al(BLOCK * 64 * 4)?, qp: al(BLOCK * 64 * 4)?, cid: al(VOCAB.div_ceil(1024) * 32 * 4)?, fed: 0,
        })
    }

    /// `context` for several drafters at once (one per sequence; rows row0 .. row0 + n of `sc` each), every stage of all
    /// drafters in one dependency level.
    pub fn context_multi(ds: &mut [&mut DSpark<'a>], k: &mut Kernels, p: &Pass, sc: &Scratch, rows: &[(usize, usize)]) -> Result<(), String> {
        if ds.is_empty() { return Ok(()); }
        p.concurrent("ds_ctx");
        for (d, &(row0, n)) in ds.iter().zip(rows) {
            assert!(n >= 1 && n <= ik::MAX_ROWS);
            k.ds_mix(p, v(&sc.taps), v(&sc.fin), v(&d.alpha), v(&d.mixw), v(&d.mix), ik::PREFILL_ROWS, row0, n)?;
        }
        p.barrier();
        for l in 0..LAYERS {
            for (d, &(_, n)) in ds.iter().zip(rows) {
                let dl = &d.layers[l];
                let mixl = View { buf: &d.mix, offset: l * n * H * 2 };
                k.qmv(p, ik::default_qmv_cfg(1024, H), &dl.kc.q(), n, mixl, v(&d.ck))?;
                k.qmv(p, ik::default_qmv_cfg(1024, H), &dl.vc.q(), n, mixl, v(&d.cv))?;
            }
            p.barrier();
            for (d, &(_, n)) in ds.iter().zip(rows) {
                let dl = &d.layers[l];
                k.ds_prep(p, v(&d.ck), Some(dl.k_norm_ctx), v(&d.ring_k[l]), 8, n, d.fed, true, RING, THETA)?;
                k.ds_prep(p, v(&d.cv), None, v(&d.ring_v[l]), 8, n, d.fed, false, RING, THETA)?;
            }
            p.barrier();
        }
        for (d, &(_, n)) in ds.iter_mut().zip(rows) {
            k.copy8(p, View { buf: &d.mix, offset: (3 * n + n - 1) * H * 2 }, v(&d.rowsf), H * 2)?;
            d.fed += n;
        }
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }

    /// `draft` for several drafters at once (same depth), stage by stage across the drafters.
    pub fn draft_multi(ds: &mut [&mut DSpark<'a>], k: &mut Kernels, p: &Pass, model: &Model<'_>, anchors: &[u32], depth: usize,
                       samp: &[Option<(f32, f32, usize, u32)>]) -> Result<(), String> {
        assert!(depth >= 1 && depth < BLOCK);
        if ds.is_empty() { return Ok(()); }
        p.concurrent("ds_draft");
        for (d, &a) in ds.iter().zip(anchors) {
            unsafe { *(metal_rt::contents_ptr(&d.ids) as *mut u32) = a };
            k.embed8(p, &model.embed, v(&d.ids), v(&d.xn), 1)?;
            k.copy8(p, v(&d.zeros), v(&d.state), 256 * 2)?;
        }
        p.barrier();
        for d in ds.iter() {
            k.rmsnorm(p, v(&d.xn), model.embed_norm, v(&d.h), H, 1, ik::RMS_EPS)?;
            for r in 1..BLOCK { k.copy8(p, d.mask_embed, View { buf: &d.h, offset: r * H * 2 }, H * 2)?; }
        }
        p.barrier();
        for l in 0..LAYERS {
            for d in ds.iter() { k.rmsnorm(p, v(&d.h), d.layers[l].in_norm, v(&d.xn), H, BLOCK, ik::RMS_EPS)?; }
            p.barrier();
            for d in ds.iter() {
                let dl = &d.layers[l];
                k.qmv(p, ik::default_qmv_cfg(3072, H), &dl.q.q(), BLOCK, v(&d.xn), v(&d.pq))?;
                k.qmv(p, ik::default_qmv_cfg(1024, H), &dl.k.q(), BLOCK, v(&d.xn), v(&d.pk))?;
                k.qmv(p, ik::default_qmv_cfg(1024, H), &dl.v.q(), BLOCK, v(&d.xn), v(&d.pv))?;
            }
            p.barrier();
            for d in ds.iter() {
                let dl = &d.layers[l];
                k.ds_prep(p, v(&d.pq), Some(dl.q_norm), v(&d.q), 24, BLOCK, d.fed, true, 0, THETA)?;
                k.ds_prep(p, v(&d.pk), Some(dl.k_norm), v(&d.bk), 8, BLOCK, d.fed, true, 0, THETA)?;
            }
            p.barrier();
            for d in ds.iter() {
                let nring = d.fed.min(WINDOW);
                k.ds_attn(p, v(&d.q), v(&d.ring_k[l]), v(&d.ring_v[l]), v(&d.bk), v(&d.pv), v(&d.part), v(&d.att), nring, d.fed - nring, RING, NS)?;
            }
            p.barrier();
            for d in ds.iter() { k.qmv(p, ik::default_qmv_cfg(H, 3072), &d.layers[l].o.q(), BLOCK, v(&d.att), v(&d.o))?; }
            p.barrier();
            for d in ds.iter() { k.ds_add(p, v(&d.h), v(&d.o), v(&d.h), BLOCK * H)?; }
            p.barrier();
            for d in ds.iter() { k.rmsnorm(p, v(&d.h), d.layers[l].post_norm, v(&d.xn), H, BLOCK, ik::RMS_EPS)?; }
            p.barrier();
            for d in ds.iter() {
                let dl = &d.layers[l];
                k.qmv(p, ik::default_qmv_cfg(DI, H), &dl.gate.q(), BLOCK, v(&d.xn), v(&d.g))?;
                k.qmv(p, ik::default_qmv_cfg(DI, H), &dl.up.q(), BLOCK, v(&d.xn), v(&d.u))?;
            }
            p.barrier();
            for d in ds.iter() { k.ds_silu_mul(p, v(&d.g), v(&d.u), v(&d.a), BLOCK * DI)?; }
            p.barrier();
            for d in ds.iter() { k.qmv(p, ik::default_qmv_cfg(H, DI), &d.layers[l].down.q(), BLOCK, v(&d.a), v(&d.mlp))?; }
            p.barrier();
            for d in ds.iter() { k.ds_add(p, v(&d.h), v(&d.mlp), v(&d.h), BLOCK * H)?; }
            p.barrier();
        }
        for d in ds.iter() { k.rmsnorm(p, View { buf: &d.h, offset: H * 2 }, d.norm, v(&d.dhid), H, depth, ik::RMS_EPS)?; }
        p.barrier();
        for d in ds.iter() {
            match &d.head { Some(h) => k.qmv(p, ik::default_qmv_cfg(d.nv, H), &h.q(), depth, v(&d.dhid), v(&d.dlog))?,
                            None => k.qmv(p, ik::default_qmv_cfg(VOCAB, H), &model.lm_head, depth, v(&d.dhid), v(&d.dlog))? }
        }
        p.barrier();
        for step in 0..depth {
            for ((d, &a), sm) in ds.iter().zip(anchors).zip(samp) {
                k.mk_step(p, v(&d.state), d.w1, v(&d.dhid), v(&d.rowsf), d.rnn_w, d.rnn_b, v(&d.parts), v(&d.tokens),
                          v(&d.proj), v(&d.fold), View { buf: &d.dlog, offset: step * d.nv * 2 },
                          sm.map(|(t, tp, kk, seed)| (t, tp, kk, seed, v(&d.qlog), v(&d.cidx), v(&d.cval), v(&d.qid), v(&d.qp), v(&d.cid))),
                          a, step, SOFTCAP, d.nv, d.vmap.as_ref().map(|b| v(b)))?;
            }
            p.barrier();
        }
        for (d, sm) in ds.iter().zip(samp) { if sm.is_none() { k.mk_final(p, v(&d.parts), v(&d.tokens), depth - 1, d.nv)?; } }
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }

    /// `context_multi` with the context projections of all drafters as one multi-row product (`st` staging rows).
    pub fn context_batched(ds: &mut [&mut DSpark<'a>], st: &DStage, k: &mut Kernels, p: &Pass, sc: &Scratch, rows: &[(usize, usize)]) -> Result<(), String> {
        if ds.is_empty() { return Ok(()); }
        let tot: usize = rows.iter().map(|r| r.1).sum();
        assert!(tot <= st.rows);
        let mut offs = Vec::with_capacity(rows.len());
        let mut acc = 0;
        for &(_, n) in rows { offs.push(acc); acc += n; }
        p.concurrent("ds_ctxb");
        for (d, &(row0, n)) in ds.iter().zip(rows) {
            assert!(n >= 1 && n <= ik::MAX_ROWS);
            k.ds_mix(p, v(&sc.taps), v(&sc.fin), v(&d.alpha), v(&d.mixw), v(&d.mix), ik::PREFILL_ROWS, row0, n)?;
        }
        p.barrier();
        // layer-major staging: mix rows of layer l of every drafter contiguous ([3][tot][H])
        for ((d, &(_, n)), &o) in ds.iter().zip(rows).zip(&offs) {
            for l in 0..LAYERS { k.copy8(p, View { buf: &d.mix, offset: l * n * H * 2 }, View { buf: &st.mix, offset: (l * tot + o) * H * 2 }, n * H * 2)?; }
            k.copy8(p, View { buf: &d.mix, offset: (3 * n + n - 1) * H * 2 }, v(&d.rowsf), H * 2)?;
        }
        p.barrier();
        let lay = &ds[0].layers;
        for l in 0..LAYERS {
            let x = View { buf: &st.mix, offset: l * tot * H * 2 };
            dmm(k, p, &lay[l].kc.q(), tot, x, v(&st.ck))?;
            dmm(k, p, &lay[l].vc.q(), tot, x, v(&st.cv))?;
            p.barrier();
            for ((d, &(_, n)), &o) in ds.iter().zip(rows).zip(&offs) {
                k.ds_prep(p, View { buf: &st.ck, offset: o * 1024 * 2 }, Some(lay[l].k_norm_ctx), v(&d.ring_k[l]), 8, n, d.fed, true, RING, THETA)?;
                k.ds_prep(p, View { buf: &st.cv, offset: o * 1024 * 2 }, None, v(&d.ring_v[l]), 8, n, d.fed, false, RING, THETA)?;
            }
            p.barrier();
        }
        for (d, &(_, n)) in ds.iter_mut().zip(rows) { d.fed += n; }
        p.set_auto_barrier(true);
        Ok(())
    }

    /// `draft_multi` with every row-independent step (norms, the three layers' projections and MLPs, the draft head) as
    /// one multi-row product over the blocks of all drafters (`st` staging rows); RoPE prep, ring attention and the
    /// Markov steps per drafter.
    pub fn draft_batched(ds: &mut [&mut DSpark<'a>], st: &DStage, k: &mut Kernels, p: &Pass, model: &Model<'_>, anchors: &[u32], depth: usize,
                         samp: &[Option<(f32, f32, usize, u32)>]) -> Result<(), String> {
        assert!(depth >= 1 && depth < BLOCK);
        let nb = ds.len();
        if nb == 0 { return Ok(()); }
        let r = nb * BLOCK;
        assert!(r <= st.rows);
        p.concurrent("ds_draftb");
        for (i, (d, &a)) in ds.iter().zip(anchors).enumerate() {
            unsafe { *(metal_rt::contents_ptr(&d.ids) as *mut u32) = a };
            k.embed8(p, &model.embed, v(&d.ids), at(&st.xn, i * BLOCK, H), 1)?;
            k.copy8(p, v(&d.zeros), v(&d.state), 256 * 2)?;
        }
        p.barrier();
        let mask_embed = ds[0].mask_embed;
        for i in 0..nb {
            k.rmsnorm(p, at(&st.xn, i * BLOCK, H), model.embed_norm, at(&st.h, i * BLOCK, H), H, 1, ik::RMS_EPS)?;
            for rr in 1..BLOCK { k.copy8(p, mask_embed, at(&st.h, i * BLOCK + rr, H), H * 2)?; }
        }
        p.barrier();
        let lay = ds[0].layers.clone();
        for dl in &lay {
            k.rmsnorm(p, v(&st.h), dl.in_norm, v(&st.xn), H, r, ik::RMS_EPS)?;
            p.barrier();
            dmm(k, p, &dl.q.q(), r, v(&st.xn), v(&st.pq))?;
            dmm(k, p, &dl.k.q(), r, v(&st.xn), v(&st.pk))?;
            dmm(k, p, &dl.v.q(), r, v(&st.xn), v(&st.pv))?;
            p.barrier();
            for (i, d) in ds.iter().enumerate() {
                k.ds_prep(p, at(&st.pq, i * BLOCK, 3072), Some(dl.q_norm), at(&st.q, i * BLOCK, 3072), 24, BLOCK, d.fed, true, 0, THETA)?;
                k.ds_prep(p, at(&st.pk, i * BLOCK, 1024), Some(dl.k_norm), at(&st.bk, i * BLOCK, 1024), 8, BLOCK, d.fed, true, 0, THETA)?;
            }
            p.barrier();
            let l = lay.iter().position(|x| std::ptr::eq(x, dl)).unwrap();
            for (i, d) in ds.iter().enumerate() {
                let nring = d.fed.min(WINDOW);
                k.ds_attn(p, at(&st.q, i * BLOCK, 3072), v(&d.ring_k[l]), v(&d.ring_v[l]), at(&st.bk, i * BLOCK, 1024), at(&st.pv, i * BLOCK, 1024),
                          v(&d.part), at(&st.att, i * BLOCK, 3072), nring, d.fed - nring, RING, NS)?;
            }
            p.barrier();
            dmm(k, p, &dl.o.q(), r, v(&st.att), v(&st.o))?;
            p.barrier();
            k.ds_add(p, v(&st.h), v(&st.o), v(&st.h), r * H)?;
            p.barrier();
            k.rmsnorm(p, v(&st.h), dl.post_norm, v(&st.xn), H, r, ik::RMS_EPS)?;
            p.barrier();
            dmm(k, p, &dl.gate.q(), r, v(&st.xn), v(&st.g))?;
            dmm(k, p, &dl.up.q(), r, v(&st.xn), v(&st.u))?;
            p.barrier();
            k.ds_silu_mul(p, v(&st.g), v(&st.u), v(&st.a), r * DI)?;
            p.barrier();
            dmm(k, p, &dl.down.q(), r, v(&st.a), v(&st.mlp))?;
            p.barrier();
            k.ds_add(p, v(&st.h), v(&st.mlp), v(&st.h), r * H)?;
            p.barrier();
        }
        // mask rows 1..=depth of every block -> final norm (contiguous [nb][depth] rows) -> draft head over all of them
        let norm = ds[0].norm;
        for i in 0..nb { k.rmsnorm(p, at(&st.h, i * BLOCK + 1, H), norm, at(&st.dhid, i * depth, H), H, depth, ik::RMS_EPS)?; }
        p.barrier();
        let nv = ds[0].nv;
        match &ds[0].head { Some(h) => dmm(k, p, &h.q(), nb * depth, v(&st.dhid), v(&st.dlog))?,
                            None => dmm(k, p, &model.lm_head, nb * depth, v(&st.dhid), v(&st.dlog))? }
        p.barrier();
        for step in 0..depth {
            for (i, ((d, &a), sm)) in ds.iter().zip(anchors).zip(samp).enumerate() {
                k.mk_step(p, v(&d.state), d.w1, at(&st.dhid, i * depth, H), v(&d.rowsf), d.rnn_w, d.rnn_b, v(&d.parts), v(&d.tokens),
                          v(&d.proj), v(&d.fold), View { buf: &st.dlog, offset: (i * depth + step) * nv * 2 },
                          sm.map(|(t, tp, kk, seed)| (t, tp, kk, seed, v(&d.qlog), v(&d.cidx), v(&d.cval), v(&d.qid), v(&d.qp), v(&d.cid))),
                          a, step, SOFTCAP, nv, d.vmap.as_ref().map(|b| v(b)))?;
            }
            p.barrier();
        }
        for (d, sm) in ds.iter().zip(samp) { if sm.is_none() { k.mk_final(p, v(&d.parts), v(&d.tokens), depth - 1, nv)?; } }
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }

    pub fn reset(&mut self) { self.fed = 0; }
    /// The context ring (per layer K then V) and the Markov head's newest context row: the prefix cache's copy of it.
    pub fn ring(&self) -> (Vec<Buffer>, Buffer) {
        (self.ring_k.iter().chain(self.ring_v.iter()).cloned().collect(), self.rowsf.clone())
    }

    /// Write rows [0, n) of the target's last forward (taps + final norm) as context positions fed .. fed + n.
    /// (rows row0 .. row0 + n of the last forward; n <= MAX_ROWS per call.)
    pub fn context(&mut self, k: &mut Kernels, p: &Pass, sc: &Scratch, row0: usize, n: usize) -> Result<(), String> {
        assert!(n >= 1 && n <= ik::MAX_ROWS);
        k.ds_mix(p, v(&sc.taps), v(&sc.fin), v(&self.alpha), v(&self.mixw), v(&self.mix), ik::PREFILL_ROWS, row0, n)?;
        for (l, dl) in self.layers.iter().enumerate() {
            let mixl = View { buf: &self.mix, offset: l * n * H * 2 };
            k.qmv(p, ik::default_qmv_cfg(1024, H), &dl.kc.q(), n, mixl, v(&self.ck))?;
            k.qmv(p, ik::default_qmv_cfg(1024, H), &dl.vc.q(), n, mixl, v(&self.cv))?;
            k.ds_prep(p, v(&self.ck), Some(dl.k_norm_ctx), v(&self.ring_k[l]), 8, n, self.fed, true, RING, THETA)?;
            k.ds_prep(p, v(&self.cv), None, v(&self.ring_v[l]), 8, n, self.fed, false, RING, THETA)?;
        }
        k.copy8(p, View { buf: &self.mix, offset: (3 * n + n - 1) * H * 2 }, v(&self.rowsf), H * 2)?;
        self.fed += n;
        Ok(())
    }

    /// Account for `n` positions that are never attended (older than the window) without projecting them.
    pub fn skip(&mut self, n: usize) { self.fed += n; }

    /// Draft `depth` (1..=7) proposals after `anchor` (at position `fed`) into `tokens[0..depth]`.
    /// `samp` = (temp, top_p, top_k, seed): sample each proposal from its filtered distribution (recorded for the exact
    /// acceptance test, `draft_dist`); None = greedy proposals.
    pub fn draft(&mut self, k: &mut Kernels, p: &Pass, model: &Model<'_>, anchor: u32, depth: usize, samp: Option<(f32, f32, usize, u32)>) -> Result<(), String> {
        assert!(depth >= 1 && depth < BLOCK);
        unsafe { *(metal_rt::contents_ptr(&self.ids) as *mut u32) = anchor };
        k.embed8(p, &model.embed, v(&self.ids), v(&self.xn), 1)?;
        k.rmsnorm(p, v(&self.xn), model.embed_norm, v(&self.h), H, 1, ik::RMS_EPS)?;
        for r in 1..BLOCK { k.copy8(p, self.mask_embed, View { buf: &self.h, offset: r * H * 2 }, H * 2)?; }
        let nring = self.fed.min(WINDOW);
        let start = self.fed - nring;
        for (l, dl) in self.layers.iter().enumerate() {
            k.rmsnorm(p, v(&self.h), dl.in_norm, v(&self.xn), H, BLOCK, ik::RMS_EPS)?;
            k.qmv(p, ik::default_qmv_cfg(3072, H), &dl.q.q(), BLOCK, v(&self.xn), v(&self.pq))?;
            k.qmv(p, ik::default_qmv_cfg(1024, H), &dl.k.q(), BLOCK, v(&self.xn), v(&self.pk))?;
            k.qmv(p, ik::default_qmv_cfg(1024, H), &dl.v.q(), BLOCK, v(&self.xn), v(&self.pv))?;
            k.ds_prep(p, v(&self.pq), Some(dl.q_norm), v(&self.q), 24, BLOCK, self.fed, true, 0, THETA)?;
            k.ds_prep(p, v(&self.pk), Some(dl.k_norm), v(&self.bk), 8, BLOCK, self.fed, true, 0, THETA)?;
            k.ds_attn(p, v(&self.q), v(&self.ring_k[l]), v(&self.ring_v[l]), v(&self.bk), v(&self.pv), v(&self.part), v(&self.att),
                      nring, start, RING, NS)?;
            k.qmv(p, ik::default_qmv_cfg(H, 3072), &dl.o.q(), BLOCK, v(&self.att), v(&self.o))?;
            k.ds_add(p, v(&self.h), v(&self.o), v(&self.h), BLOCK * H)?;
            k.rmsnorm(p, v(&self.h), dl.post_norm, v(&self.xn), H, BLOCK, ik::RMS_EPS)?;
            k.qmv(p, ik::default_qmv_cfg(DI, H), &dl.gate.q(), BLOCK, v(&self.xn), v(&self.g))?;
            k.qmv(p, ik::default_qmv_cfg(DI, H), &dl.up.q(), BLOCK, v(&self.xn), v(&self.u))?;
            k.ds_silu_mul(p, v(&self.g), v(&self.u), v(&self.a), BLOCK * DI)?;
            k.qmv(p, ik::default_qmv_cfg(H, DI), &dl.down.q(), BLOCK, v(&self.a), v(&self.mlp))?;
            k.ds_add(p, v(&self.h), v(&self.mlp), v(&self.h), BLOCK * H)?;
        }
        // mask rows 1..=depth -> final norm -> target lm_head (raw logits; the soft cap follows the Markov bias)
        k.rmsnorm(p, View { buf: &self.h, offset: H * 2 }, self.norm, v(&self.dhid), H, depth, ik::RMS_EPS)?;
        match &self.head { Some(h) => k.qmv(p, ik::default_qmv_cfg(self.nv, H), &h.q(), depth, v(&self.dhid), v(&self.dlog))?,
                           None => k.qmv(p, ik::default_qmv_cfg(VOCAB, H), &model.lm_head, depth, v(&self.dhid), v(&self.dlog))? }
        k.copy8(p, v(&self.zeros), v(&self.state), 256 * 2)?;
        for step in 0..depth {
            k.mk_step(p, v(&self.state), self.w1, v(&self.dhid), v(&self.rowsf), self.rnn_w, self.rnn_b, v(&self.parts), v(&self.tokens),
                      v(&self.proj), v(&self.fold), View { buf: &self.dlog, offset: step * self.nv * 2 },
                      samp.map(|(t, tp, kk, seed)| (t, tp, kk, seed, v(&self.qlog), v(&self.cidx), v(&self.cval), v(&self.qid), v(&self.qp), v(&self.cid))),
                      anchor, step, SOFTCAP, self.nv, self.vmap.as_ref().map(|b| v(b)))?;
        }
        if samp.is_none() { k.mk_final(p, v(&self.parts), v(&self.tokens), depth - 1, self.nv)?; }
        let _ = UNPADDED;
        Ok(())
    }

    /// The exact distribution step `step`'s sampled proposal was drawn from.
    pub fn draft_dist(&self, step: usize) -> Vec<(u32, f32)> {
        let (ids, ps) = (metal_rt::contents_ptr(&self.qid) as *const u32, metal_rt::contents_ptr(&self.qp) as *const f32);
        (0..64).map(|j| unsafe { (*ids.add(step * 64 + j), *ps.add(step * 64 + j)) }).filter(|e| e.0 != u32::MAX && e.1 > 0.0).collect()
    }
    pub fn read_tokens(&self, depth: usize) -> Vec<u32> {
        let p = metal_rt::contents_ptr(&self.tokens) as *const u32;
        (0..depth).map(|i| unsafe { *p.add(i) }).collect()
    }
}
