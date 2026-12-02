//! Inkling 2 Mini (`inkling2_loop`): the model module. Layout and formulas: docs/inkling2.md.
//!
//! 24 decoder layers, of which 6..17 are visited three times (48 visits per token). Each visit owns its KV rows and
//! four short-conv states; the loop pass restarts from the prelude output and mixes in a "message" built from the
//! completed attention-residual blocks.
//!
//! The first version decodes one token per forward pass (no chunked prefill): the buffers below are one row wide, and
//! prefill just runs the decode path over the prompt. Correctness first; a chunked prefill is the speed follow-up.
pub mod dspark;
pub mod vit;
pub mod prefix;
pub mod batch;

use crate::engine::GenStats;
use crate::{Sampler, Store};
use kernels::inkling2::{self as ik, ExpertFmt, Kernels};
use kernels::{Pass, QWeight, View};
use metal_rt::{Buffer, Device};

pub const LAYERS: usize = 24;
pub const H: usize = ik::H;
pub const VOCAB: usize = ik::VOCAB;
pub const UNPADDED: usize = ik::UNPADDED_VOCAB;
pub const E: usize = ik::MOE_EXPERTS;
pub const TOPK: usize = ik::MOE_TOPK;
pub const INTER: usize = ik::MOE_INTER;
pub const EPS: f32 = ik::RMS_EPS;
pub const GATE_CAP: f32 = 4.0;
pub const UP_CAP: f32 = 25.0;
pub const ROUTE_SCALE: f32 = 8.0;
pub const SLIDING: usize = 1024;
pub const EXTENT: usize = 1024;
pub const DREL: usize = 16;
pub const Q_GROUPS: usize = 6;          // attention-residual block boundary every 6 layers
pub const LOOP_CORE: (usize, usize) = (6, 18);
pub const LOOP_PASSES: usize = 3;
pub const LOOP_RANK: usize = 64;
pub const EOS: u32 = 200006;
pub const BLOCKS: usize = 4;            // layer 0 appended + two core blocks + the partial
pub const VISITS: usize = 48;
/// visits whose entering partial is a DSpark context tap (the 4th tap is the final-norm output)
pub const TAP_VISITS: [usize; 3] = [5, 23, 41];

/// Layers that use the sliding window (the checkpoint's `local_layer_ids`).
pub const LOCAL: [usize; 20] = [0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18, 19, 20, 21, 22];

pub fn is_sliding(l: usize) -> bool { LOCAL.contains(&l) }
pub fn is_core(l: usize) -> bool { l >= LOOP_CORE.0 && l < LOOP_CORE.1 }

/// The visits in run order: 0..5, 6..18 three times, 18..24.
pub fn schedule() -> Vec<usize> {
    let mut v: Vec<usize> = (0..LOOP_CORE.0).collect();
    for _ in 0..LOOP_PASSES { v.extend(LOOP_CORE.0..LOOP_CORE.1); }
    v.extend(LOOP_CORE.1..LAYERS);
    v
}

fn v(b: &Buffer) -> View<'_> { View::new(b) }
/// Dev bisect: BOZEN_INKLING_SKIP=attnres,loopctl,proj,lm,... drops those kernels (garbage output, timing only).
/// keys per attention split (more splits = more parallel threadgroups for short contexts); BOZEN_INK_KSPLIT overrides
fn ksplit() -> usize { static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new(); *V.get_or_init(|| std::env::var("BOZEN_INK_KSPLIT").ok().and_then(|v| v.parse().ok()).unwrap_or(64)) }
fn sk(name: &str) -> bool { static S: std::sync::OnceLock<String> = std::sync::OnceLock::new(); S.get_or_init(|| std::env::var("BOZEN_INKLING_SKIP").unwrap_or_default()).split(',').any(|x| x == name) }

/// 8-bit affine g64 weight of this checkpoint (trunk projections, embedding, head).
fn qw<'a>(st: &'a Store, prefix: &str) -> Result<QWeight<'a>, String> {
    let get = |s: &str| st.ck.tensors.get(&format!("{prefix}.{s}")).ok_or(format!("missing {prefix}.{s}"));
    let (tw, ts) = (get("weight")?, get("scales")?);
    let gs = 64usize;
    Ok(QWeight { w: st.view(&format!("{prefix}.weight"))?, scales: st.view(&format!("{prefix}.scales"))?,
                 biases: st.view(&format!("{prefix}.biases"))?, bits: 8, group_size: gs as u32,
                 n: tw.shape[tw.shape.len() - 2], k: ts.shape[ts.shape.len() - 1] * gs })
}

/// A row slice of a stacked weight (also used by the `inkling-load` spot checks) (the fused `in_proj`: q | k | v | r | gate | sink).
pub fn test_slice<'a>(w: &QWeight<'a>, row0: usize, rows: usize) -> QWeight<'a> { slice(w, row0, rows) }

fn slice<'a>(w: &QWeight<'a>, row0: usize, rows: usize) -> QWeight<'a> {
    let wpr = w.k * w.bits as usize / 32 * 4;      // bytes per row of codes
    let gpr = (w.k / w.group_size as usize) * 2;   // bytes per row of scales/biases
    QWeight { w: View { buf: w.w.buf, offset: w.w.offset + row0 * wpr },
              scales: View { buf: w.scales.buf, offset: w.scales.offset + row0 * gpr },
              biases: View { buf: w.biases.buf, offset: w.biases.offset + row0 * gpr },
              bits: w.bits, group_size: w.group_size, n: rows, k: w.k }
}

pub enum Attn<'a> {
    /// sliding layers: one fused q|k|v|r|gate|sink projection plus a depthwise K/V conv
    Local { in_proj: QWeight<'a>, k_conv: View<'a>, v_conv: View<'a>, norm: View<'a> },
    /// global layers: q|r|gate|sink, k|conv-proj, v|conv-proj, static conv weights, per-input norms
    Global { q_proj: QWeight<'a>, k_proj: QWeight<'a>, v_proj: QWeight<'a>,
             k_static: View<'a>, v_static: View<'a>, qn: View<'a>, kn: View<'a>, vn: View<'a> },
}

pub struct Experts<'a> {
    pub fmt: ExpertFmt,
    pub w13: View<'a>, pub s13: View<'a>, pub g13: Option<View<'a>>,
    pub w2: View<'a>, pub s2: View<'a>, pub g2: Option<View<'a>>,
}

pub struct Layer<'a> {
    pub attn: Attn<'a>,
    pub o_proj: QWeight<'a>, pub q_scale: View<'a>, pub r_scale: View<'a>, pub rel_proj: View<'a>,
    pub attn_conv: View<'a>, pub mlp_conv: View<'a>, pub mlp_norm: View<'a>,
    pub router_w: View<'a>, pub router_b: View<'a>, pub experts: Experts<'a>,
    /// attention-residual query (layer 0 has none) and the MLP one
    pub attn_query: Option<View<'a>>, pub mlp_query: View<'a>,
    /// loop message controller: [4][2][H][rank] f32, [4][rank][2H] f32, [4][H] query
    pub loop_down: Option<View<'a>>, pub loop_gf: Option<View<'a>>, pub loop_query: Option<View<'a>>,
}

pub struct Model<'a> {
    pub embed: QWeight<'a>, pub lm_head: QWeight<'a>,
    pub embed_norm: View<'a>, pub norm: View<'a>, pub final_query: View<'a>,
    pub layers: Vec<Layer<'a>>,
}

impl<'a> Model<'a> {
    pub fn load(st: &'a Store) -> Result<Model<'a>, String> {
        let mut layers = Vec::with_capacity(LAYERS);
        for l in 0..LAYERS {
            let pre = format!("model.layers.{l}");
            let attn = if is_sliding(l) {
                Attn::Local { in_proj: qw(st, &format!("{pre}.attn.in_proj"))?, k_conv: st.view(&format!("{pre}.attn.k_conv"))?,
                             v_conv: st.view(&format!("{pre}.attn.v_conv"))?, norm: st.view(&format!("{pre}.attn_norm.weight"))? }
            } else {
                Attn::Global { q_proj: qw(st, &format!("{pre}.attn.q_proj"))?, k_proj: qw(st, &format!("{pre}.attn.k_proj"))?,
                               v_proj: qw(st, &format!("{pre}.attn.v_proj"))?, k_static: st.view(&format!("{pre}.attn.k_static"))?,
                               v_static: st.view(&format!("{pre}.attn.v_static"))?, qn: st.view(&format!("{pre}.q_input_norm.weight"))?,
                               kn: st.view(&format!("{pre}.k_input_norm.weight"))?, vn: st.view(&format!("{pre}.v_input_norm.weight"))? }
            };
            let w13 = format!("{pre}.mlp.experts.w13");
            let w2 = format!("{pre}.mlp.experts.w2");
            let has_gs = st.ck.tensors.contains_key(&format!("{w13}.global_scale"));
            let experts = Experts {
                fmt: if has_gs { ExpertFmt::NvFp4 } else { ExpertFmt::MxFp8 },
                w13: st.view(&format!("{w13}.weight"))?, s13: st.view(&format!("{w13}.scales"))?,
                g13: has_gs.then(|| st.view(&format!("{w13}.global_scale"))).transpose()?,
                w2: st.view(&format!("{w2}.weight"))?, s2: st.view(&format!("{w2}.scales"))?,
                g2: has_gs.then(|| st.view(&format!("{w2}.global_scale"))).transpose()?,
            };
            let opt = |name: String| -> Result<Option<View<'a>>, String> {
                Ok(if st.ck.tensors.contains_key(&name) { Some(st.view(&name)?) } else { None })
            };
            layers.push(Layer {
                attn, o_proj: qw(st, &format!("{pre}.attn.o_proj"))?, q_scale: st.view(&format!("{pre}.attn.q_scale"))?,
                r_scale: st.view(&format!("{pre}.attn.r_scale"))?, rel_proj: st.view(&format!("{pre}.attn.rel_proj"))?,
                attn_conv: st.view(&format!("{pre}.attn_conv"))?, mlp_conv: st.view(&format!("{pre}.mlp_conv"))?,
                mlp_norm: st.view(&format!("{pre}.mlp_norm.weight"))?,
                router_w: st.view(&format!("{pre}.mlp.router_weight"))?, router_b: st.view(&format!("{pre}.mlp.router_bias"))?,
                experts,
                attn_query: opt(format!("{pre}.attn_input.query"))?, mlp_query: st.view(&format!("{pre}.mlp_input.query"))?,
                loop_down: opt(format!("{pre}.loop_down"))?, loop_gf: opt(format!("{pre}.loop_gain_forget"))?,
                loop_query: opt(format!("{pre}.loop_message.query"))?,
            });
        }
        Ok(Model { embed: qw(st, "model.embed")?, lm_head: qw(st, "lm_head")?, embed_norm: st.view("model.embed_norm.weight")?,
                   norm: st.view("model.norm.weight")?, final_query: st.view("model.final_input.query")?, layers })
    }
}

pub struct Scratch {
    pub ids: Buffer,
    pub x: Buffer, pub prelude: Buffer, pub res: Buffer, pub parts: Buffer, pub ctl: Buffer,
    pub normed: Buffer, pub mlp_normed: Buffer, pub h32: Buffer,
    pub pq: Buffer, pub pk: Buffer, pub pv: Buffer, pub pr: Buffer, pub pgate: Buffer, pub psink: Buffer,
    pub ck: Buffer, pub cv: Buffer, pub dynk: Buffer, pub dynv: Buffer,
    pub q2: Buffer, pub k2: Buffer, pub v2: Buffer, pub r2: Buffer,
    pub attn_out: Buffer, pub gated: Buffer, pub o_out: Buffer,
    pub band: Buffer, pub mask: Buffer,
    pub inds: Buffer, pub wts: Buffer, pub act: Buffer, pub route: Buffer, pub mlp_out: Buffer,
    pub logits: Buffer, pub logits_sliced: Buffer,
    /// final-norm hidden rows of the last forward ([rows][H] bf16; the draft model's last tap)
    pub fin: Buffer,
    /// DSpark taps: the partials entering visits 5 / 23 / 41 ([3][MAX_ROWS][H] bf16)
    pub taps: Buffer,
    /// greedy pick per row of the last `forward_rows_ex(.., picks)` (u32)
    pub picks: Buffer,
    /// top-k candidates per verify row for sampled speculation ([MAX_ROWS][64] ids / values)
    pub cidx: Buffer, pub cval: Buffer,
    /// next conv state of a multi-row call (the kernel reads the old state while rows are processed)
    pub convtmp: Buffer,
    pub blocks: Vec<Buffer>,
    pub msgs: Buffer,
    pub cap: usize,
}

impl Scratch {
    pub fn new(dev: &Device, cap: usize) -> Result<Self, String> {
        // row capacity: the prefill chunk (decode / verify use the first <= MAX_ROWS rows)
        Self::new_rows(dev, cap, ik::PREFILL_ROWS, ik::MAX_ROWS)
    }
    /// `rows` forward rows, `lrows` rows of logits / picks / candidates (the batched verify: all slots' rows). The tap
    /// area keeps its PREFILL_ROWS stride (the drafter reads it with that layout).
    pub fn new_rows(dev: &Device, cap: usize, rows: usize, lrows: usize) -> Result<Self, String> {
        #[allow(non_snake_case)] let R = rows;
        Ok(Self {
            ids: dev.alloc(R * 4)?,
            x: dev.alloc(R * H * 2)?, prelude: dev.alloc(R * H * 2)?, res: dev.alloc(R * H * 2)?,
            parts: dev.alloc(3 * R * H * 4)?, ctl: dev.alloc(3 * R * H * 4)?,
            normed: dev.alloc(3 * R * H * 2)?, mlp_normed: dev.alloc(R * H * 2)?, h32: dev.alloc(R * H * 4)?,
            pq: dev.alloc(R * 3072 * 2)?, pk: dev.alloc(R * 1024 * 2)?, pv: dev.alloc(R * 1024 * 2)?, pr: dev.alloc(R * 384 * 2)?,
            pgate: dev.alloc(R * 3072 * 2)?, psink: dev.alloc(R * 24 * 2)?,
            ck: dev.alloc(R * 1024 * 2)?, cv: dev.alloc(R * 1024 * 2)?, dynk: dev.alloc(R * 32 * 2)?, dynv: dev.alloc(R * 32 * 2)?,
            q2: dev.alloc(R * 3072 * 2)?, k2: dev.alloc(R * 1024 * 2)?, v2: dev.alloc(R * 1024 * 2)?, r2: dev.alloc(R * 384 * 2)?,
            attn_out: dev.alloc(R * 3072 * 2)?, gated: dev.alloc(R * 3072 * 2)?, o_out: dev.alloc(R * H * 2)?,
            band: dev.alloc(R * 24 * EXTENT * 4)?, mask: dev.alloc((24 * (cap + 1) * 4).max(ik::MAX_ROWS * 24 * 512 * 130 * 4).max(R * 24 * 4 * 130 * 4))?,
            inds: dev.alloc(R * TOPK * 4)?, wts: dev.alloc(R * TOPK * 4)?, act: dev.alloc(R * TOPK * INTER * 2)?,
            route: dev.alloc(R * TOPK * H * 2)?, mlp_out: dev.alloc(R * H * 2)?,
            logits: dev.alloc(lrows * VOCAB * 2)?, logits_sliced: dev.alloc(lrows * UNPADDED * 2)?, fin: dev.alloc(R * H * 2)?, taps: dev.alloc(3 * ik::PREFILL_ROWS * H * 2)?, picks: dev.alloc(lrows * 4)?, cidx: dev.alloc(lrows * 64 * 4)?, cval: dev.alloc(lrows * 64 * 4)?, convtmp: dev.alloc(4 * 3 * H * 4)?,
            blocks: (0..BLOCKS).map(|_| dev.alloc(R * H * 2)).collect::<Result<_, _>>()?,
            msgs: dev.alloc(12 * 4 * R * H * 4)?,
            cap,
        })
    }
    fn block(&self, i: usize) -> View<'_> { v(&self.blocks[i]) }
    /// The completed blocks [0, n) as views (at least one; `attn_res` wants a non-empty block list).
    fn blocks(&self, n: usize) -> Vec<View<'_>> { (0..n).map(|i| self.block(i)).collect() }
}

/// Per-visit state: the KV rows appended so far and the four conv windows (k, v, attn, mlp).
pub struct Visit { pub kc: Buffer, pub vc: Buffer, pub conv: Buffer, pub len: usize,
                   /// KV row index mask: u32::MAX = linear cache of `cap` rows; RING - 1 = ring of the last RING rows
                   /// (sliding-window visits of a `--concurrency` slot)
                   pub kmask: u32,
                   /// conv state after each row of the last multi-row call ([MAX_ROWS][CONV_LEN]; rollback of rejected drafts)
                   pub snap: Buffer }

pub struct State { pub visits: Vec<Visit>, pub cap: usize,
    /// image features of the current prompt: ([n][H] bf16 rows, absolute position of each row's image token)
    pub vis: Option<(Buffer, Vec<u32>)>,
    /// prompt-prefix cache; the current prompt's cache key (image placeholders keyed by content) and boundary to store
    pub prefix: prefix::PrefixCache, pub key: Option<Vec<u32>>, pub boundary: Option<usize> }

/// Conv-window byte offsets inside a visit's conv buffer (k, v, attn, mlp; each `kernel - 1` rows).
const CONV_OFF: [usize; 4] = [0, 3 * 1024 * 4, 2 * 3 * 1024 * 4, 2 * 3 * 1024 * 4 + 3 * H * 4];
pub const CONV_LEN: usize = 2 * 3 * 1024 * 4 + 2 * 3 * H * 4;
/// Rows of a sliding-window visit's KV ring in a `--concurrency` slot: window (1024) + a prefill chunk (<= 1024) fit,
/// and rejected verify rows never reach a key the window still needs.
pub const KV_RING: usize = 2048;
/// Largest prefill chunk into a ring state.
pub const RING_CHUNK: usize = 1024;

impl State {
    pub fn new(dev: &Device, cap: usize) -> Result<Self, String> {
        let visits = (0..VISITS).map(|_| -> Result<Visit, String> {
            Ok(Visit { kc: dev.alloc(cap * 1024 * 2)?, vc: dev.alloc(cap * 1024 * 2)?, conv: dev.alloc(CONV_LEN)?, len: 0,
                       kmask: u32::MAX, snap: dev.alloc(ik::MAX_ROWS * CONV_LEN)? })
        }).collect::<Result<Vec<_>, _>>()?;
        Ok(Self { visits, cap, vis: None, prefix: prefix::PrefixCache::default(), key: None, boundary: None })
    }
    /// A `--concurrency` slot: sliding-window visits keep a ring of the last `KV_RING` rows (the batch kernel set
    /// addresses them modulo the ring), global visits `cap` rows.
    pub fn new_ring(dev: &Device, cap: usize) -> Result<Self, String> {
        let sched = schedule();
        let visits = sched.iter().map(|&layer| -> Result<Visit, String> {
            let (rows, kmask) = if is_sliding(layer) { (KV_RING.min(cap), (KV_RING - 1) as u32) } else { (cap, u32::MAX) };
            Ok(Visit { kc: dev.alloc(rows * 1024 * 2)?, vc: dev.alloc(rows * 1024 * 2)?, conv: dev.alloc(CONV_LEN)?, len: 0,
                       kmask: if rows < cap { kmask } else { u32::MAX }, snap: dev.alloc(ik::MAX_ROWS * CONV_LEN)? })
        }).collect::<Result<Vec<_>, _>>()?;
        Ok(Self { visits, cap, vis: None, prefix: prefix::PrefixCache::default(), key: None, boundary: None })
    }
    /// Bytes of KV / conv / snapshot memory.
    pub fn bytes(&self) -> usize { self.visits.iter().map(|v| metal_rt::buffer_len(&v.kc) * 2 + CONV_LEN + metal_rt::buffer_len(&v.snap)).sum() }
    fn ring(&self) -> bool { self.visits.iter().any(|v| v.kmask != u32::MAX) }
    /// Keep only the first `keep` rows of the last `t`-row forward: KV lengths and conv states (from the snapshots).
    pub fn rollback(&mut self, k: &mut Kernels, t: usize, keep: usize) -> Result<(), String> {
        if keep >= t { return Ok(()); }
        let p = k.begin()?;
        self.rollback_in(k, &p, t, keep)?;
        p.finish()
    }
    /// `rollback` encoded into `p` (the KV lengths change now, the conv-state copies run with `p`).
    pub fn rollback_in(&mut self, k: &mut Kernels, p: &Pass, t: usize, keep: usize) -> Result<(), String> {
        if keep >= t { return Ok(()); }
        assert!(keep >= 1 && t > 1);
        p.concurrent("ink");
        for vs in &mut self.visits {
            vs.len -= t - keep;
            k.copy8(p, View { buf: &vs.snap, offset: (keep - 1) * CONV_LEN }, View::new(&vs.conv), CONV_LEN)?;
        }
        p.barrier();
        p.set_auto_barrier(true);
        Ok(())
    }
    pub fn reset(&mut self) {
        for v in &mut self.visits {
            v.len = 0;
            unsafe { std::ptr::write_bytes(metal_rt::contents_ptr(&v.conv), 0, metal_rt::buffer_len(&v.conv)) }
        }
    }
}

impl<'a> Layer<'a> {
    /// The attention short-conv weight (used by the `inkling-load` spot checks).
    pub fn attn_sconv_w(&self) -> View<'a> {
        match &self.attn { Attn::Local { k_conv, .. } => *k_conv, Attn::Global { k_static, .. } => *k_static }
    }
}

impl<'a> Model<'a> {
    /// One token through the whole model. Leaves the unpadded, soft-capped logits in `sc.logits_sliced`.
    pub fn forward(&self, k: &mut Kernels, sc: &Scratch, st: &mut State, token: u32) -> Result<(), String> {
        if std::env::var("BOZEN_INK_FWD_V1").is_err() { return self.forward_rows(k, sc, st, &[token]); }
        if st.visits[0].len + 1 > st.cap { return Err(format!("sequence longer than the allocated context ({})", st.cap)); }
        unsafe { *(metal_rt::contents_ptr(&sc.ids) as *mut u32) = token; }
        // one command buffer for the whole token: a commit+wait per layer dominated the decode step (24 syncs)
        let p = k.begin()?;
        k.embed8(&p, &self.embed, v(&sc.ids), v(&sc.res), 1)?;
        k.rmsnorm(&p, v(&sc.res), self.embed_norm, v(&sc.x), H, 1, EPS)?;
        let sched = schedule();
        let stop: usize = std::env::var("BOZEN_INKLING_VISITS").ok().and_then(|v| v.parse().ok()).unwrap_or(VISITS);
        let (mut nblocks, mut prelude_len, mut saved, mut pass_start) = (0usize, 0usize, false, None::<usize>);
        for (visit, &idx) in sched.iter().enumerate() {
            if visit >= stop { break; }
            if idx == LOOP_CORE.0 {
                if !saved {
                    prelude_len = nblocks;
                    saved = true;
                    k.copy8(&p, v(&sc.x), v(&sc.prelude), H * 2)?;
                } else {
                    // bank = completed core blocks after the prelude, plus the hidden entering the pass
                    let first = prelude_len + 1;
                    let bank: Vec<View<'_>> = (first..nblocks).map(|i| sc.block(i)).collect();
                    for li in LOOP_CORE.0..LOOP_CORE.1 {
                        let q = self.layers[li].loop_query.ok_or("loop query")?;
                        k.msg_bank(&p, &bank, v(&sc.x), q, View { buf: &sc.msgs, offset: (li - LOOP_CORE.0) * 4 * H * 4 }, 4, EPS)?;
                    }
                    k.copy8(&p, v(&sc.prelude), v(&sc.x), H * 2)?;
                    nblocks = prelude_len;
                    pass_start = Some(visit);
                }
            }
            let messages = match pass_start { Some(s0) if visit >= s0 && is_core(idx) => Some(idx - LOOP_CORE.0), _ => None };
            self.layer(k, &p, sc, st, idx, visit, nblocks, messages)?;
            if idx % Q_GROUPS == 0 { nblocks += 1; }
        }
        if nblocks == 0 { k.copy8(&p, v(&sc.x), sc.block(0), H * 2)?; nblocks = 1; }   // BOZEN_INKLING_VISITS=0: embed only
        k.attn_res(&p, &sc.blocks(nblocks), v(&sc.x), self.final_query, v(&sc.h32), 1, EPS)?;
        k.rmsnorm_f32(&p, v(&sc.h32), self.norm, v(&sc.x), H, 1, EPS)?;
        if !sk("lm") { k.qmv(&p, ik::default_qmv_cfg(VOCAB, H), &self.lm_head, 1, v(&sc.x), v(&sc.logits))?; }
        k.softcap_slice(&p, v(&sc.logits), v(&sc.logits_sliced), UNPADDED)?;
        let gpu = p.finish_timed()?;
        if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[inkling] forward: gpu {:.1} ms", gpu * 1e3); }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(&self, k: &mut Kernels, p: &Pass, sc: &Scratch, st: &mut State, idx: usize, visit: usize, nblocks: usize, messages: Option<usize>) -> Result<(), String> {
        let l = &self.layers[idx];
        let sliding = is_sliding(idx);
        let boundary = idx % Q_GROUPS == 0;
        let (pos, kc, vc, conv) = { let vs = &st.visits[visit]; (vs.len, vs.kc.clone(), vs.vc.clone(), vs.conv.clone()) };

        // ---- sublayer inputs: attention residual (or the partial itself), then the loop message controllers ----
        let qrows = if sliding { 1 } else { 3 };
        match l.attn_query {
            Some(aq) => k.attn_res(&p, &sc.blocks(nblocks), v(&sc.x), aq, v(&sc.parts), qrows, EPS)?,
            None => k.copy8(&p, v(&sc.x), v(&sc.parts), H * 2)?,   // layer 0: parts[0] = x (bf16 bytes)
        }
        if let Some(slot) = messages {
            let (down, gf) = (l.loop_down.ok_or("loop_down")?, l.loop_gf.ok_or("loop_gain_forget")?);
            for i in 0..3 {
                let s = i.min(qrows - 1);
                k.loop_ctl(&p, View { buf: &sc.parts, offset: s * H * 4 }, View { buf: &sc.msgs, offset: (slot * 4 + i) * H * 4 },
                           View { buf: down.buf, offset: down.offset + i * 2 * H * LOOP_RANK * 4 },
                           View { buf: gf.buf, offset: gf.offset + i * LOOP_RANK * 2 * H * 4 },
                           View { buf: &sc.ctl, offset: i * H * 4 }, LOOP_RANK)?;
            }
        }
        let src = if messages.is_some() { v(&sc.ctl) } else { v(&sc.parts) };
        let is_f32 = messages.is_some() || l.attn_query.is_some();
        let norm_w = |i: usize| -> Result<View<'_>, String> {
            Ok(match &l.attn {
                Attn::Local { norm, .. } => *norm,
                Attn::Global { qn, kn, vn, .. } => [*qn, *kn, *vn][i],
            })
        };
        // parts are fp32 when the residual mixer or a controller produced them, bf16 bytes on layer 0
        if is_f32 {
            for i in 0..3 { k.rmsnorm_f32(&p, View { buf: src.buf, offset: src.offset + i.min(qrows - 1) * H * 4 },
                                         norm_w(i)?, View { buf: &sc.normed, offset: i * H * 2 }, H, 1, EPS)?; }
        } else {
            for i in 0..3 { k.rmsnorm(&p, v(&sc.parts), norm_w(i)?, View { buf: &sc.normed, offset: i * H * 2 }, H, 1, EPS)?; }
        }
        let nq = View { buf: &sc.normed, offset: 0 };
        let nk = View { buf: &sc.normed, offset: H * 2 };
        let nv = View { buf: &sc.normed, offset: 2 * H * 2 };

        // ---- attention projections (row slices of the fused trunk weight) ----
        let (qp, kp, vp, rp, gp, sp) = match &l.attn {
            Attn::Local { in_proj, .. } => (slice(in_proj, 0, 3072), slice(in_proj, 3072, 1024), slice(in_proj, 4096, 1024),
                                            slice(in_proj, 5120, 384), slice(in_proj, 5504, 3072), slice(in_proj, 8576, 24)),
            Attn::Global { q_proj, k_proj, v_proj, .. } => (slice(q_proj, 0, 3072), slice(k_proj, 0, 1024), slice(v_proj, 0, 1024),
                                                           slice(q_proj, 3072, 384), slice(q_proj, 3456, 3072), slice(q_proj, 6528, 24)),
        };
        let skip2 = std::env::var("BOZEN_INKLING_SKIP").unwrap_or_default();
        if skip2.contains("attn") {
            k.copy8(&p, nq, v(&sc.pq), H * 2)?;
            k.copy8(&p, v(&sc.o_out), v(&sc.res), H * 2)?;
        } else {
        if !sk("proj") { k.qmv(&p, ik::default_qmv_cfg(3072, H), &qp, 1, nq, v(&sc.pq))?; }
        if !sk("proj") { k.qmv(&p, ik::default_qmv_cfg(1024, H), &kp, 1, nk, v(&sc.pk))?; }
        if !sk("proj") { k.qmv(&p, ik::default_qmv_cfg(1024, H), &vp, 1, nv, v(&sc.pv))?; }
        if !sk("proj") { k.qmv(&p, ik::default_qmv_cfg(384, H), &rp, 1, nq, v(&sc.pr))?; }
        if !sk("proj") { k.qmv(&p, ik::default_qmv_cfg(3072, H), &gp, 1, nq, v(&sc.pgate))?; }
        if !sk("proj") { k.qmv(&p, ik::default_qmv_cfg(24, H), &sp, 1, nq, v(&sc.psink))?; }

        // ---- K/V short convolutions ----
        match &l.attn {
            Attn::Local { k_conv, v_conv, .. } => {
                k.sconv(&p, v(&sc.pk), View { buf: &conv, offset: CONV_OFF[0] }, *k_conv, None, v(&sc.ck),
                        View { buf: &conv, offset: CONV_OFF[0] }, 1024, 1, 5f32.sqrt())?;
                k.sconv(&p, v(&sc.pv), View { buf: &conv, offset: CONV_OFF[1] }, *v_conv, None, v(&sc.cv),
                        View { buf: &conv, offset: CONV_OFF[1] }, 1024, 1, 5f32.sqrt())?;
            }
            Attn::Global { k_proj, v_proj, k_static, v_static, .. } => {
                let dk = slice(k_proj, 1024, 32); let dv = slice(v_proj, 1024, 32);
                if !sk("proj") { k.qmv(&p, ik::default_qmv_cfg(32, H), &dk, 1, nk, v(&sc.dynk))?; }
                if !sk("proj") { k.qmv(&p, ik::default_qmv_cfg(32, H), &dv, 1, nv, v(&sc.dynv))?; }
                k.sconv_dyn(&p, v(&sc.pk), View { buf: &conv, offset: CONV_OFF[0] }, *k_static, v(&sc.dynk), v(&sc.ck),
                            View { buf: &conv, offset: CONV_OFF[0] }, 1024, 1, 8, 3.0)?;
                k.sconv_dyn(&p, v(&sc.pv), View { buf: &conv, offset: CONV_OFF[1] }, *v_static, v(&sc.dynv), v(&sc.cv),
                            View { buf: &conv, offset: CONV_OFF[1] }, 1024, 1, 8, 3.0)?;
            }
        }

        // ---- head preparation ----
        let thr = 22.627416f32;
        k.l2_clip(&p, v(&sc.pq), Some(l.q_scale), v(&sc.q2), 128, 24, thr)?;
        k.l2_clip(&p, v(&sc.ck), None, v(&sc.k2), 128, 8, thr)?;
        k.rms_ng(&p, v(&sc.cv), v(&sc.v2), 128, 8, EPS)?;
        k.l2_clip(&p, v(&sc.pr), Some(l.r_scale), v(&sc.r2), DREL, 24, 8.0)?;
        // full layers scale q (and the band, via the mask) by log-tau above the floor
        if !sliding {
            let tau = 1.0 + 0.1 * (((pos + 1) as f32) / 8192.0).max(1.0).ln();
            if tau != 1.0 { k.mul_scalar(&p, v(&sc.q2), tau, 3072)?; }
        }

        // ---- KV append, relative band, attention ----
        let s = pos + 1;
        k.copy8(&p, v(&sc.k2), View { buf: &kc, offset: pos * 1024 * 2 }, 1024 * 2)?;
        k.copy8(&p, v(&sc.v2), View { buf: &vc, offset: pos * 1024 * 2 }, 1024 * 2)?;
        k.band_proj(&p, v(&sc.r2), l.rel_proj, v(&sc.band), 24, 1, DREL, EXTENT)?;
        {   // reference path (BOZEN_INK_FWD_V1=1): materialized mask + per-head attention
        let tau = if sliding { None } else { Some((0.1f32, 8192.0f32)) };
        k.band_mask(&p, v(&sc.band), v(&sc.psink), v(&sc.mask), 24, 1, s, EXTENT, pos as i32,
                    if sliding { SLIDING } else { 0 }, tau)?;
        k.attn(&p, v(&sc.q2), View::new(&kc), View::new(&vc), v(&sc.mask), v(&sc.attn_out), 1, s, (128f32).sqrt().recip())?;
        }
        k.gate_mul(&p, v(&sc.attn_out), v(&sc.pgate), v(&sc.gated), 3072)?;
        if !sk("proj") { k.qmv(&p, ik::default_qmv_cfg(H, 3072), &l.o_proj, 1, v(&sc.gated), v(&sc.o_out))?; }
        // attention short conv (+ residual unless this layer opens a new attention-residual block)
        let res = if boundary { None } else { Some(v(&sc.x)) };
        k.sconv(&p, v(&sc.o_out), View { buf: &conv, offset: CONV_OFF[2] }, l.attn_conv, res, v(&sc.res),
                View { buf: &conv, offset: CONV_OFF[2] }, H, 1, 5f32.sqrt())?;
        }
        if boundary { k.copy8(&p, v(&sc.x), sc.block(nblocks), H * 2)?; }
        let nblk = nblocks + boundary as usize;   // the block this layer just appended counts for the MLP mixer

        // ---- MLP: attention residual -> (controller) -> norm -> route -> experts -> combine -> conv ----
        if !sk("attnres") { k.attn_res(&p, &sc.blocks(nblk), v(&sc.res), l.mlp_query, v(&sc.h32), 1, EPS)?; }
        if let Some(slot) = messages {
            let (down, gf) = (l.loop_down.ok_or("loop_down")?, l.loop_gf.ok_or("loop_gain_forget")?);
            k.loop_ctl(&p, v(&sc.h32), View { buf: &sc.msgs, offset: (slot * 4 + 3) * H * 4 },
                       View { buf: down.buf, offset: down.offset + 3 * 2 * H * LOOP_RANK * 4 },
                       View { buf: gf.buf, offset: gf.offset + 3 * LOOP_RANK * 2 * H * 4 }, v(&sc.h32), LOOP_RANK)?;
        }
        k.rmsnorm_f32(&p, v(&sc.h32), l.mlp_norm, v(&sc.mlp_normed), H, 1, EPS)?;
        let skip = std::env::var("BOZEN_INKLING_SKIP").unwrap_or_default();
        if skip.contains("router") { }
        else if skip.contains("moe") { k.copy8(&p, v(&sc.mlp_normed), v(&sc.mlp_out), H * 2)?; }
        else {
        k.router(&p, v(&sc.mlp_normed), l.router_w, l.router_b, v(&sc.inds), v(&sc.wts), E, TOPK, ROUTE_SCALE)?;
        let g13 = l.experts.g13; let g2 = l.experts.g2;
        if skip.contains("experts") { k.copy8(&p, v(&sc.mlp_normed), v(&sc.mlp_out), H * 2)?; } else {
        k.moe_act(&p, l.experts.fmt, v(&sc.mlp_normed), l.experts.w13, l.experts.s13, g13, v(&sc.inds), v(&sc.act),
                  INTER, H, TOPK, TOPK, GATE_CAP, UP_CAP)?;
        k.moe_down(&p, l.experts.fmt, v(&sc.act), l.experts.w2, l.experts.s2, g2, v(&sc.inds), v(&sc.route),
                   H, INTER, TOPK, TOPK)?;
        k.moe_combine(&p, v(&sc.route), v(&sc.wts), v(&sc.mlp_out), 1, TOPK)?;
        } }
        k.sconv(&p, v(&sc.mlp_out), View { buf: &conv, offset: CONV_OFF[3] }, l.mlp_conv, Some(v(&sc.res)), v(&sc.x),
                View { buf: &conv, offset: CONV_OFF[3] }, H, 1, 5f32.sqrt())?;
        st.visits[visit].len = pos + 1;
        Ok(())
    }
}


impl<'a> Model<'a> {
    /// Forward `tokens` (1..=MAX_ROWS rows at consecutive positions) through all 48 visits in one command buffer.
    /// Leaves the softcapped logits of every row in `sc.logits_sliced` ([rows][UNPADDED]) and the final-norm rows in `sc.fin`.
    pub fn forward_rows(&self, k: &mut Kernels, sc: &Scratch, st: &mut State, tokens: &[u32]) -> Result<(), String> {
        self.forward_rows_ex(k, sc, st, tokens, false)
    }
    /// `forward_rows`; with `picks` also the greedy pick of every row into `sc.picks` (u32 per row).
    pub fn forward_rows_ex(&self, k: &mut Kernels, sc: &Scratch, st: &mut State, tokens: &[u32], picks: bool) -> Result<(), String> {
        let t = tokens.len();
        assert!(t >= 1 && t <= ik::PREFILL_ROWS);
        unsafe { std::ptr::copy_nonoverlapping(tokens.as_ptr(), metal_rt::contents_ptr(&sc.ids) as *mut u32, t) };
        let p = self.encode_rows(k, sc, st, t, picks)?;
        let gpu = p.finish_timed()?;
        if std::env::var("BOZEN_TIMING").is_ok() { eprintln!("[inkling] forward rows={t}: gpu {:.1} ms", gpu * 1e3); }
        Ok(())
    }
    /// Encode a `t`-row forward over the token ids already in (or bound for, by an earlier command buffer) `sc.ids`;
    /// the caller commits. Advances the KV lengths.
    pub fn encode_rows(&self, k: &mut Kernels, sc: &Scratch, st: &mut State, t: usize, picks: bool) -> Result<Pass, String> {
        assert!(t >= 1 && t <= ik::PREFILL_ROWS);
        if st.visits[0].len + t > st.cap { return Err(format!("sequence longer than the allocated context ({})", st.cap)); }
        let p = k.begin()?;
        k.embed8(&p, &self.embed, v(&sc.ids), v(&sc.res), t)?;
        k.rmsnorm(&p, v(&sc.res), self.embed_norm, v(&sc.x), H, t, EPS)?;
        if let Some((feat, positions)) = &st.vis {
            // image tokens of this chunk: their rows (after the embedding norm, as the reference) become the features
            let pos0 = st.visits[0].len as u32;
            let (mut fidx, mut rows) = (Vec::new(), Vec::new());
            for (i, &ps) in positions.iter().enumerate() { if ps >= pos0 && ps < pos0 + t as u32 { fidx.push(i as u32); rows.push(ps - pos0); } }
            if !fidx.is_empty() {
                let fb = k.dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(fidx.as_ptr() as *const u8, fidx.len() * 4) })?;
                let rb = k.dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(rows.as_ptr() as *const u8, rows.len() * 4) })?;
                k.scatter_rows(&p, v(feat), v(&fb), v(&rb), v(&sc.x), fidx.len())?;
            }
        }
        let (mut nblocks, mut prelude_len, mut saved, mut pass_start) = (0usize, 0usize, false, None::<usize>);
        for (visit, &idx) in schedule().iter().enumerate() {
            if idx == LOOP_CORE.0 {
                if !saved {
                    prelude_len = nblocks; saved = true;
                    k.copy8(&p, v(&sc.x), v(&sc.prelude), t * H * 2)?;
                } else {
                    // bank = completed core blocks after the prelude + the hidden entering the pass (per row)
                    let bank: Vec<View<'_>> = (prelude_len + 1..nblocks).map(|i| sc.block(i)).collect();
                    for li in LOOP_CORE.0..LOOP_CORE.1 {
                        let q = self.layers[li].loop_query.ok_or("loop query")?;
                        k.attn_res_rows(&p, &bank, v(&sc.x), q, View { buf: &sc.msgs, offset: (li - LOOP_CORE.0) * 4 * t * H * 4 }, 4, EPS, t)?;
                    }
                    k.copy8(&p, v(&sc.prelude), v(&sc.x), t * H * 2)?;
                    nblocks = prelude_len;
                    pass_start = Some(visit);
                }
            }
            if let Some(ti) = TAP_VISITS.iter().position(|&tv| tv == visit) {
                // draft context: the partial entering this visit, rows [ti][r] of `sc.taps`
                k.copy8(&p, v(&sc.x), View { buf: &sc.taps, offset: ti * ik::PREFILL_ROWS * H * 2 }, t * H * 2)?;
            }
            let messages = match pass_start { Some(s0) if visit >= s0 && is_core(idx) => Some(idx - LOOP_CORE.0), _ => None };
            self.layer_rows(k, &p, sc, st, idx, visit, nblocks, messages, t)?;
            if idx % Q_GROUPS == 0 { nblocks += 1; }
        }
        k.attn_res_rows(&p, &sc.blocks(nblocks), v(&sc.x), self.final_query, v(&sc.h32), 1, EPS, t)?;
        k.rmsnorm_f32(&p, v(&sc.h32), self.norm, v(&sc.fin), H, t, EPS)?;
        // logits: every row of a verify / short chunk; only the last row of a prefill chunk (to logits row 0)
        let (lrow, lt) = if t > ik::MAX_ROWS { (t - 1, 1) } else { (0, t) };
        if !sk("lm") { k.qmv(&p, ik::default_qmv_cfg(VOCAB, H), &self.lm_head, lt, View { buf: &sc.fin, offset: lrow * H * 2 }, v(&sc.logits))?; }
        for r in 0..lt { k.softcap_slice(&p, View { buf: &sc.logits, offset: r * VOCAB * 2 }, View { buf: &sc.logits_sliced, offset: r * UNPADDED * 2 }, UNPADDED)?; }
        if picks { k.argmax_rows(&p, v(&sc.logits_sliced), v(&sc.picks), UNPADDED, lt)?; }
        Ok(p)
    }

    /// Short conv over `t` rows with the window state updated in place (via `sc.convtmp` when t > 1).
    #[allow(clippy::too_many_arguments)]
    fn sconv_rows(&self, k: &mut Kernels, p: &Pass, snap: &Buffer, x: View, state: View, w: View, res: Option<View>, y: View, c: usize, t: usize, slot: usize) -> Result<(), String> {
        self.sconv_rows_comb(k, p, snap, x, state, w, res, y, c, t, slot, None)
    }
    #[allow(clippy::too_many_arguments)]
    fn sconv_rows_comb(&self, k: &mut Kernels, p: &Pass, snap: &Buffer, x: View, state: View, w: View, res: Option<View>, y: View, c: usize, t: usize, slot: usize,
                       comb: Option<(View, usize)>) -> Result<(), String> {
        if sk("conv") { return Ok(()); }
        if t == 1 { return k.sconv_x(p, x, state, w, res, y, state, c, 1, 5f32.sqrt(), 0, comb); }
        if t > ik::MAX_ROWS {
            // prefill chunk (never rolled back): the final state only, through the snapshot area's first slot
            let tmp = View { buf: snap, offset: CONV_OFF[slot] };
            k.sconv_x(p, x, state, w, res, y, tmp, c, t, 5f32.sqrt(), 0, comb)?;
            p.barrier();
            return k.copy8(p, tmp, state, 3 * c * 4);
        }
        // the state after every row goes to the visit's snapshot area (rollback); the last one becomes the live state
        k.sconv_x(p, x, state, w, res, y, View { buf: snap, offset: CONV_OFF[slot] }, c, t, 5f32.sqrt(), CONV_LEN / 4, comb)?;
        p.barrier();
        k.copy8(p, View { buf: snap, offset: (t - 1) * CONV_LEN + CONV_OFF[slot] }, state, 3 * c * 4)
    }

    /// Projection of `t` rows: the tensor-unit GEMM for prefill chunks, the multi-row matvec otherwise.
    fn mm(&self, k: &mut Kernels, p: &Pass, w: &QWeight, t: usize, x: View, y: View) -> Result<(), String> {
        if t > ik::MAX_ROWS && w.bits == 8 && w.w.offset % 16 == 0 && w.k % 64 == 0 && std::env::var("BOZEN_INK_NO_GEMM").is_err() && std::env::var("BOZEN_INK_NO_QGEMM").is_err() {
            return k.qgemm(p, w, t, x, y);
        }
        k.qmv(p, ik::default_qmv_cfg(w.n, w.k), w, t, x, y)
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_rows(&self, k: &mut Kernels, p: &Pass, sc: &Scratch, st: &mut State, idx: usize, visit: usize, nblocks: usize, messages: Option<usize>, t: usize) -> Result<(), String> {
        let l = &self.layers[idx];
        let sliding = is_sliding(idx);
        let boundary = idx % Q_GROUPS == 0;
        let (pos, kc, vc, conv, snap) = { let vs = &st.visits[visit]; (vs.len, vs.kc.clone(), vs.vc.clone(), vs.conv.clone(), vs.snap.clone()) };
        k.kmask = st.visits[visit].kmask;
        let th = t * H;
        // ---- sublayer inputs: attention residual ([qrows][t][H] f32) or the partial itself (layer 0, bf16 [t][H]) ----
        let qrows = if sliding { 1 } else { 3 };
        // independent kernels of a visit share a level (explicit barriers between dependent groups); BOZEN_SERIAL=ink = serial
        p.concurrent("ink");
        {   // dev probe: BOZEN_INK_PAD=n adds n empty dependent levels per visit (the cost of one level)
            static PAD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let pad = *PAD.get_or_init(|| std::env::var("BOZEN_INK_PAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
            for _ in 0..pad { k.copy8(p, v(&sc.convtmp), View { buf: &sc.convtmp, offset: 64 }, 16)?; p.barrier(); }
        }
        match l.attn_query {
            Some(aq) => if !sk("res") { k.attn_res_rows(p, &sc.blocks(nblocks), v(&sc.x), aq, v(&sc.parts), qrows, EPS, t)? },
            None => k.copy8(p, v(&sc.x), v(&sc.parts), th * 2)?,
        }
        p.barrier();
        if let Some(slot) = messages {
            let (down, gf) = (l.loop_down.ok_or("loop_down")?, l.loop_gf.ok_or("loop_gain_forget")?);
            for i in 0..3 {
                let s = i.min(qrows - 1);
                if !sk("loop") { k.loop_ctl_rows(p, View { buf: &sc.parts, offset: s * th * 4 }, View { buf: &sc.msgs, offset: (slot * 4 + i) * th * 4 },
                                View { buf: down.buf, offset: down.offset + i * 2 * H * LOOP_RANK * 4 },
                                View { buf: gf.buf, offset: gf.offset + i * LOOP_RANK * 2 * H * 4 },
                                View { buf: &sc.ctl, offset: i * th * 4 }, LOOP_RANK, t)?; }
            }
        }
        if messages.is_some() { p.barrier(); }
        let src = if messages.is_some() { v(&sc.ctl) } else { v(&sc.parts) };
        let is_f32 = messages.is_some() || l.attn_query.is_some();
        let norm_w = |i: usize| -> View<'_> { match &l.attn { Attn::Local { norm, .. } => *norm, Attn::Global { qn, kn, vn, .. } => [*qn, *kn, *vn][i] } };
        for i in 0..3 {
            let dst = View { buf: &sc.normed, offset: i * th * 2 };
            if is_f32 { k.rmsnorm_f32(p, View { buf: src.buf, offset: src.offset + i.min(qrows - 1) * th * 4 }, norm_w(i), dst, H, t, EPS)?; }
            else { k.rmsnorm(p, v(&sc.parts), norm_w(i), dst, H, t, EPS)?; }
        }
        p.barrier();
        let nq = View { buf: &sc.normed, offset: 0 };
        let nk = View { buf: &sc.normed, offset: th * 2 };
        let nv = View { buf: &sc.normed, offset: 2 * th * 2 };
        // ---- attention projections ----
        let (qp, kp, vp, rp, gp, sp) = match &l.attn {
            Attn::Local { in_proj, .. } => (slice(in_proj, 0, 3072), slice(in_proj, 3072, 1024), slice(in_proj, 4096, 1024),
                                            slice(in_proj, 5120, 384), slice(in_proj, 5504, 3072), slice(in_proj, 8576, 24)),
            Attn::Global { q_proj, k_proj, v_proj, .. } => (slice(q_proj, 0, 3072), slice(k_proj, 0, 1024), slice(v_proj, 0, 1024),
                                                           slice(q_proj, 3072, 384), slice(q_proj, 3456, 3072), slice(q_proj, 6528, 24)),
        };
        if !sk("proj") { self.mm(k, p, &qp, t, nq, v(&sc.pq))?; }
        if !sk("proj") { self.mm(k, p, &kp, t, nk, v(&sc.pk))?; }
        if !sk("proj") { self.mm(k, p, &vp, t, nv, v(&sc.pv))?; }
        if !sk("proj") { self.mm(k, p, &rp, t, nq, v(&sc.pr))?; }
        if !sk("proj") { self.mm(k, p, &gp, t, nq, v(&sc.pgate))?; }
        if !sk("proj") { self.mm(k, p, &sp, t, nq, v(&sc.psink))?; }
        if let Attn::Global { k_proj, v_proj, .. } = &l.attn {
            if !sk("proj") { self.mm(k, p, &slice(k_proj, 1024, 32), t, nk, v(&sc.dynk))?; }
            if !sk("proj") { self.mm(k, p, &slice(v_proj, 1024, 32), t, nv, v(&sc.dynv))?; }
        }
        p.barrier();
        // ---- head preparation: fused K/V conv + clip/norm + cache append, query clip, relative band (one level) ----
        let thr = 22.627416f32;
        let cv0 = View { buf: &conv, offset: CONV_OFF[0] };
        let cv1 = View { buf: &conv, offset: CONV_OFF[1] };
        if std::env::var("BOZEN_INK_PREP_V1").is_err() && t <= ik::MAX_ROWS {
            let (w, dynw) = match &l.attn {
                Attn::Local { k_conv, v_conv, .. } => ((*k_conv, *v_conv), None),
                Attn::Global { k_static, v_static, .. } => ((*k_static, *v_static), Some((v(&sc.dynk), v(&sc.dynv)))),
            };
            let snapv = (t > 1).then(|| (View { buf: &snap, offset: CONV_OFF[0] }, View { buf: &snap, offset: CONV_OFF[1] }, CONV_LEN / 4));
            k.kv_prep(p, v(&sc.pk), v(&sc.pv), cv0, cv1, w, dynw, View::new(&kc), View::new(&vc), snapv, t, pos, thr)?;
            k.qr_prep(p, v(&sc.pq), l.q_scale, v(&sc.q2), v(&sc.pr), l.r_scale, l.rel_proj, v(&sc.band), t, EXTENT, thr, 8.0)?;
            p.barrier();
        } else {
        // ---- K/V short convolutions ----
        match &l.attn {
            Attn::Local { k_conv, v_conv, .. } => {
                self.sconv_rows(k, p, &snap, v(&sc.pk), cv0, *k_conv, None, v(&sc.ck), 1024, t, 0)?;
                self.sconv_rows(k, p, &snap, v(&sc.pv), cv1, *v_conv, None, v(&sc.cv), 1024, t, 1)?;
            }
            Attn::Global { k_proj, v_proj, k_static, v_static, .. } => {
                let _ = (k_proj, v_proj);
                for (slot, (x, stv, stat, dynw, y)) in [(v(&sc.pk), cv0, *k_static, v(&sc.dynk), v(&sc.ck)), (v(&sc.pv), cv1, *v_static, v(&sc.dynv), v(&sc.cv))].into_iter().enumerate() {
                    if t == 1 { k.sconv_dyn(p, x, stv, stat, dynw, y, stv, 1024, 1, 8, 3.0)?; }
                    else if t > ik::MAX_ROWS {
                        let tmp = View { buf: &snap, offset: CONV_OFF[slot] };
                        k.sconv_dyn(p, x, stv, stat, dynw, y, tmp, 1024, t, 8, 3.0)?;
                        p.barrier();
                        k.copy8(p, tmp, stv, 3 * 1024 * 4)?;
                    } else {
                        k.sconv_dyn_ss(p, x, stv, stat, dynw, y, View { buf: &snap, offset: CONV_OFF[slot] }, 1024, t, 8, 3.0, CONV_LEN / 4)?;
                        p.barrier();
                        k.copy8(p, View { buf: &snap, offset: (t - 1) * CONV_LEN + CONV_OFF[slot] }, stv, 3 * 1024 * 4)?;
                    }
                }
            }
        }
        p.barrier();
        if t > ik::MAX_ROWS && std::env::var("BOZEN_INK_PREP_V1").is_err() {
            // prefill chunk: K clip / V norm + cache rows, query clip, relative band (one level, parallel over rows)
            if !sk("clip") {
                k.kv_post(p, v(&sc.ck), v(&sc.cv), View::new(&kc), View::new(&vc), t, pos, thr)?;
                k.qr_prep(p, v(&sc.pq), l.q_scale, v(&sc.q2), v(&sc.pr), l.r_scale, l.rel_proj, v(&sc.band), t, EXTENT, thr, 8.0)?;
            }
            p.barrier();
        } else {
        // ---- head preparation (log-tau of global layers is applied per row inside the attention kernel) ----
        if !sk("clip") { k.l2_clip(p, v(&sc.pq), Some(l.q_scale), v(&sc.q2), 128, 24 * t, thr)?; }
        if !sk("clip") { k.l2_clip(p, v(&sc.ck), None, v(&sc.k2), 128, 8 * t, thr)?; }
        if !sk("clip") { k.rms_ng(p, v(&sc.cv), v(&sc.v2), 128, 8 * t, EPS)?; }
        if !sk("clip") { k.l2_clip(p, v(&sc.pr), Some(l.r_scale), v(&sc.r2), DREL, 24 * t, 8.0)?; }
        p.barrier();
        // ---- KV append, relative band, attention ----
        k.copy8(p, v(&sc.k2), View { buf: &kc, offset: pos * 1024 * 2 }, t * 1024 * 2)?;
        k.copy8(p, v(&sc.v2), View { buf: &vc, offset: pos * 1024 * 2 }, t * 1024 * 2)?;
        if !sk("clip") { k.band_proj(p, v(&sc.r2), l.rel_proj, v(&sc.band), 24, t, DREL, EXTENT)?; }
        p.barrier();
        }
        }
        let nkeys = if sliding { (pos + t).min(SLIDING) } else { pos + t };
        // prefill chunks: few splits per row (many rows in flight; the partial buffer stays small). Long contexts
        // (> BOZEN_INK_ATTN3_MIN keys, default 4096): the shared-key kernel (one KV read for all heads x rows of a kv
        // head) with up to 512 splits of >= 128 keys
        static A3: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let a3 = *A3.get_or_init(|| std::env::var("BOZEN_INK_ATTN3_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(4096));
        k.attn_v3 = t <= ik::MAX_ROWS && nkeys > a3;
        static KS3: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let ks3 = *KS3.get_or_init(|| std::env::var("BOZEN_INK_KS3").ok().and_then(|v| v.parse().ok()).unwrap_or(256));
        let nsplit = if k.attn_v3 { nkeys.div_ceil(ks3).clamp(1, 512) } else { nkeys.div_ceil(ksplit()).clamp(1, if t > ik::MAX_ROWS { 4 } else { 64 }) };
        // attention with the output gate fused into its combine (-> sc.gated); prefill chunks: tensor-unit flash attention
        if !sk("attn") && t > ik::MAX_ROWS && std::env::var("BOZEN_INK_NO_FLASH").is_err() {
            k.attn_flash(p, v(&sc.q2), View::new(&kc), View::new(&vc), v(&sc.band), v(&sc.psink), v(&sc.pgate), v(&sc.gated),
                         t, pos, if sliding { SLIDING } else { 0 }, if sliding { 0.0 } else { 0.1 }, 8192.0, EXTENT)?;
        } else if !sk("attn") { k.attn_dec2_g(p, v(&sc.q2), View::new(&kc), View::new(&vc), v(&sc.band), v(&sc.psink), v(&sc.mask), v(&sc.gated),
                    pos + 1, EXTENT, if sliding { SLIDING } else { 0 }, if sliding { 0.0 } else { 0.1 }, 8192.0, (128f32).sqrt().recip(), nsplit, t, Some(v(&sc.pgate)))?; }
        p.barrier();
        if !sk("proj") { self.mm(k, p, &l.o_proj, t, v(&sc.gated), v(&sc.o_out))?; }
        if boundary { k.copy8(p, v(&sc.x), sc.block(nblocks), th * 2)?; }   // reads x only: shares the level
        p.barrier();
        let res = if boundary { None } else { Some(v(&sc.x)) };
        self.sconv_rows(k, p, &snap, v(&sc.o_out), View { buf: &conv, offset: CONV_OFF[2] }, l.attn_conv, res, v(&sc.res), H, t, 2)?;
        p.barrier();
        let nblk = nblocks + boundary as usize;
        // ---- MLP ----
        if !sk("res") { k.attn_res_rows(p, &sc.blocks(nblk), v(&sc.res), l.mlp_query, v(&sc.h32), 1, EPS, t)?; }
        p.barrier();
        if let Some(slot) = messages {
            let (down, gf) = (l.loop_down.ok_or("loop_down")?, l.loop_gf.ok_or("loop_gain_forget")?);
            if !sk("loop") { k.loop_ctl_rows(p, v(&sc.h32), View { buf: &sc.msgs, offset: (slot * 4 + 3) * th * 4 },
                            View { buf: down.buf, offset: down.offset + 3 * 2 * H * LOOP_RANK * 4 },
                            View { buf: gf.buf, offset: gf.offset + 3 * LOOP_RANK * 2 * H * 4 }, v(&sc.h32), LOOP_RANK, t)?; }
            p.barrier();
        }
        // MLP norm + router logits in one dispatch, then the top-k (fallback: norm, logits, top-k)
        let fused = k.router_fused(p, v(&sc.h32), l.mlp_norm, v(&sc.mlp_normed), l.router_w, l.router_b, v(&sc.inds), v(&sc.wts), E, ROUTE_SCALE, t, l.experts.w13)?;
        if !fused {
            if !sk("norm") { k.rmsnorm_f32(p, v(&sc.h32), l.mlp_norm, v(&sc.mlp_normed), H, t, EPS)?; }
            p.barrier();
            if !sk("router") { k.router_rows(p, v(&sc.mlp_normed), l.router_w, l.router_b, v(&sc.inds), v(&sc.wts), E, TOPK, ROUTE_SCALE, t)?; }
            if std::env::var("BOZEN_INK_TWICE").map_or(false, |v| v == "router") { p.barrier(); k.router_rows(p, v(&sc.mlp_normed), l.router_w, l.router_b, v(&sc.inds), v(&sc.wts), E, TOPK, ROUTE_SCALE, t)?; }
            if std::env::var("BOZEN_INK_TWICE").map_or(false, |v| v == "norm") { p.barrier(); k.rmsnorm_f32(p, v(&sc.h32), l.mlp_norm, v(&sc.mlp_normed), H, t, EPS)?; }
        }
        p.barrier();
        let e_min: usize = std::env::var("BOZEN_INK_MOE_E_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
        if sk("moe") {} else if t > ik::MAX_ROWS && std::env::var("BOZEN_INK_NO_GEMM").is_err() && std::env::var("BOZEN_INK_NO_MOEGEMM").is_err() {
            // prefill chunk: grouped expert GEMMs (tensor units), output in (row, slot) order for the fused combine
            k.moe_prefill(p, l.experts.fmt, v(&sc.mlp_normed), l.experts.w13, l.experts.s13, l.experts.g13, l.experts.w2, l.experts.s2, l.experts.g2,
                          v(&sc.inds), v(&sc.route), t, INTER, TOPK, E, GATE_CAP, UP_CAP)?;
        } else if t >= e_min {
            // several rows: expert-ordered kernels (each expert's weights decoded once for all of its rows)
            k.moe_rows(p, l.experts.fmt, v(&sc.mlp_normed), l.experts.w13, l.experts.s13, l.experts.g13, l.experts.w2, l.experts.s2, l.experts.g2,
                       v(&sc.inds), v(&sc.act), v(&sc.route), INTER, t * TOPK, TOPK, E, GATE_CAP, UP_CAP)?;
        } else {
        k.moe_act(p, l.experts.fmt, v(&sc.mlp_normed), l.experts.w13, l.experts.s13, l.experts.g13, v(&sc.inds), v(&sc.act), INTER, H, t * TOPK, TOPK, GATE_CAP, UP_CAP)?;
        p.barrier();
        k.moe_down(p, l.experts.fmt, v(&sc.act), l.experts.w2, l.experts.s2, l.experts.g2, v(&sc.inds), v(&sc.route), H, INTER, t * TOPK, TOPK)?;
        }
        p.barrier();
        // MLP short conv over the weighted expert sum (the MoE combine is fused into the conv's input; prefill chunks
        // combine once per row first: the fused form recomputes the sum for each of the conv's taps)
        if t > ik::MAX_ROWS && std::env::var("BOZEN_INK_COMB_FUSED").is_err() {
            k.moe_combine(p, v(&sc.route), v(&sc.wts), v(&sc.mlp_out), t, TOPK)?;
            p.barrier();
            self.sconv_rows(k, p, &snap, v(&sc.mlp_out), View { buf: &conv, offset: CONV_OFF[3] }, l.mlp_conv, Some(v(&sc.res)), v(&sc.x), H, t, 3)?;
        } else {
        self.sconv_rows_comb(k, p, &snap, v(&sc.route), View { buf: &conv, offset: CONV_OFF[3] }, l.mlp_conv, Some(v(&sc.res)), v(&sc.x), H, t, 3, Some((v(&sc.wts), TOPK)))?;
        }
        p.barrier();
        p.set_auto_barrier(true);
        st.visits[visit].len = pos + t;
        Ok(())
    }
}

/// Prompt prefill shared by both generation loops: restores the longest cached prefix, prefills the rest in chunks
/// (one chunk ends at the cache boundary, where the state is stored), and projects the draft context for the newest
/// positions (of the prompt, and of the boundary, so a stored ring serves any later prompt). Returns the last chunk's rows.
fn prefill<'a>(model: &Model<'a>, mut ds: Option<&mut dspark::DSpark<'a>>, k: &mut Kernels, sc: &Scratch, st: &mut State, ids: &[u32], picks: bool) -> Result<usize, String> {
    let mut task = prefill_begin(ds.as_deref_mut(), st, ids, picks);
    while !prefill_advance(model, ds.as_deref_mut(), k, sc, st, ids, &mut task, usize::MAX)? {}
    Ok(task.last_rows)
}

/// A prompt prefill that can be run a slice at a time (`prefill_advance`): the batched server decodes the other sequences between slices.
pub struct PrefillTask { key: Vec<u32>, bnd: Option<usize>, keep_from: usize, pos: usize, pub last_rows: usize, chunk: usize, picks: bool }

/// Restore the longest cached prefix (`st.prefix`) and plan the prefill of the rest.
fn prefill_begin<'a>(mut ds: Option<&mut dspark::DSpark<'a>>, st: &mut State, ids: &[u32], picks: bool) -> PrefillTask {
    let n = ids.len();
    let key: Vec<u32> = st.key.clone().filter(|kk| kk.len() == n).unwrap_or_else(|| ids.to_vec());
    let bnd = st.boundary.or_else(|| { let b = ((n - 1) / 2048) * 2048; (b >= 2048).then_some(b) }).filter(|&b| b > 0 && b < n);
    let mut start = 0;
    let mut cache = std::mem::take(&mut st.prefix);
    if let Some(i) = cache.lookup(&key) {
        let b = cache.boundary(i);
        let ring = ds.as_ref().map(|d| d.ring());
        cache.restore(i, st, ring.as_ref().map(|(r, w)| (&r[..], w)));
        if let Some(d) = ds.as_mut() { d.fed = b; }
        start = b;
    }
    st.prefix = cache;
    crate::engine::LAST_CACHED.store(start, std::sync::atomic::Ordering::Relaxed);
    let keep_from = n.min(bnd.unwrap_or(n)).saturating_sub(1024);
    let chunk = if st.ring() { prefill_chunk().min(RING_CHUNK) } else { prefill_chunk() };
    PrefillTask { key, bnd, keep_from, pos: start, last_rows: 1, chunk, picks }
}

/// Prefill up to `max_rows` more rows (a whole chunk at a time when `usize::MAX`, the original single-call behaviour).
/// Returns true when the whole prompt is done.
#[allow(clippy::too_many_arguments)]
fn prefill_advance<'a>(model: &Model<'a>, mut ds: Option<&mut dspark::DSpark<'a>>, k: &mut Kernels, sc: &Scratch, st: &mut State, ids: &[u32],
                       t: &mut PrefillTask, max_rows: usize) -> Result<bool, String> {
    let n = ids.len();
    let chunk = if max_rows == usize::MAX { t.chunk } else { t.chunk.min(max_rows.max(1)) };
    let mut cache = std::mem::take(&mut st.prefix);
    let r = (|| -> Result<(), String> {
        while t.pos < n {
            let pos = t.pos;
            let mut end = (pos + chunk).min(n);
            if let Some(b) = t.bnd { if pos < b && end > b { end = b; } }
            let c = &ids[pos..end];
            model.forward_rows_ex(k, sc, st, c, t.picks && end == n)?;
            if let Some(d) = ds.as_mut() {
                let first = t.keep_from.saturating_sub(pos).min(c.len());
                d.skip(first);
                if first < c.len() {
                    let p = k.begin()?;
                    let mut r = first;
                    while r < c.len() { let m = (c.len() - r).min(ik::MAX_ROWS); d.context(k, &p, sc, r, m)?; r += m; }
                    p.finish()?;
                }
            }
            t.last_rows = c.len();
            if Some(end) == t.bnd && cache.enabled && !cache.has(&t.key[..end]) {
                let ring = ds.as_ref().map(|d| d.ring());
                cache.insert(&t.key[..end], st, ring.as_ref().map(|(r, w)| (&r[..], w)));
            }
            t.pos = end;
            if max_rows != usize::MAX { break; }   // one slice per call: the server decodes the other sequences now
        }
        Ok(())
    })();
    st.prefix = cache;
    r?;
    Ok(t.pos >= n)
}

/// Prompt chunk rows: BOZEN_INK_CHUNK, default the GEMM prefill chunk.
fn prefill_chunk() -> usize { std::env::var("BOZEN_INK_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(ik::PREFILL_ROWS).clamp(1, ik::PREFILL_ROWS) }
/// Logits row of the last token of a `t`-row forward (big chunks compute the last row only, into row 0).
fn logit_row(t: usize) -> usize { if t > ik::MAX_ROWS { 0 } else { t - 1 } }

/// Greedy / sampled generation: one token per forward pass (`shortcut: no chunked prefill, the prompt runs the decode
/// path token by token; add a multi-row forward before using this on long prompts`).
pub fn generate(model: &Model<'_>, k: &mut Kernels, sc: &Scratch, st: &mut State, ids: &[u32], max_tokens: usize,
                sampler: &mut Sampler, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
    st.reset();
    let t0 = std::time::Instant::now();
    // prompt in chunks of up to MAX_ROWS rows (one weight pass per chunk); BOZEN_INK_FWD_V1=1 = token by token
    let last_rows = if std::env::var("BOZEN_INK_FWD_V1").is_ok() {
        for &t in ids { model.forward(k, sc, st, t)?; }
        1
    } else { prefill(model, None, k, sc, st, ids, false)? };
    let prefill = t0.elapsed().as_secs_f64();
    let sample = |k: &mut Kernels, sc: &Scratch, sampler: &mut Sampler, row: usize| -> Result<u32, String> {
        let _ = &k;
        let bytes = metal_rt::read_bytes(&sc.logits_sliced, (row + 1) * UNPADDED * 2);
        let d = sampler.dist(&bytes[row * UNPADDED * 2..]);
        Ok(sampler.pick(&d))
    };
    let t1 = std::time::Instant::now();
    let (mut n, mut rounds) = (0usize, 0usize);
    let mut next = sample(k, sc, sampler, logit_row(last_rows))?;
    while n < max_tokens && next != EOS {
        emit(next);
        n += 1; rounds += 1;
        model.forward(k, sc, st, next)?;
        if let Ok(path) = std::env::var("BOZEN_INK_DUMP_LOGITS") {   // dev: logits of decode step n (BOZEN_INK_DUMP_STEP, default 1)
            let at: usize = std::env::var("BOZEN_INK_DUMP_STEP").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
            if n == at { std::fs::write(&path, metal_rt::read_bytes(&sc.logits_sliced, UNPADDED * 2)).ok(); }
        }
        next = sample(k, sc, sampler, 0)?;
    }
    Ok(GenStats { n, rounds, prefill, decode: t1.elapsed().as_secs_f64() })
}

/// Greedy generation with DSpark speculation: draft `depth` proposals after the newest token, verify
/// [token, proposals] in one multi-row forward, keep the longest prefix the target agrees with plus its own next token,
/// roll the rest back (KV lengths, conv states from the per-row snapshots). Output = plain greedy decoding.
/// With sampling (temperature > 0) the proposals are drawn from the draft's filtered distribution q and accepted with
/// probability min(1, p/q) against the target's p (top-k candidates from the GPU, then temperature / top-p); the first
/// rejection draws from max(0, p - q), a full accept draws the bonus from p: the output follows the target sampler.
pub fn generate_spec<'a>(model: &Model<'a>, ds: &mut dspark::DSpark<'a>, k: &mut Kernels, sc: &Scratch, st: &mut State, ids: &[u32],
                     max_tokens: usize, sampler: &mut Sampler, emit: &mut dyn FnMut(u32)) -> Result<GenStats, String> {
    let sampled = sampler.temp > 0.0 && sampler.top_k != 1;
    let kk = if sampler.top_k == 0 { 32 } else { sampler.top_k.min(32) };
    if sampled { sampler.top_k = kk; }
    st.reset(); ds.reset();
    let t0 = std::time::Instant::now();
    let read = |n: usize| -> Vec<u32> { let p = metal_rt::contents_ptr(&sc.picks) as *const u32; (0..n).map(|i| unsafe { *p.add(i) }).collect() };
    let last_rows = prefill(model, Some(&mut *ds), k, sc, st, ids, true)?;
    let prefill = t0.elapsed().as_secs_f64();
    if let Ok(path) = std::env::var("BOZEN_INK_DUMP") {   // dev: KV rows / conv states of every visit + last q2 / band after prefill
        let mut out = Vec::new();
        let n = ids.len();
        for vs in &st.visits {
            out.extend_from_slice(metal_rt::read_bytes(&vs.kc, n * 1024 * 2));
            out.extend_from_slice(metal_rt::read_bytes(&vs.vc, n * 1024 * 2));
            out.extend_from_slice(metal_rt::read_bytes(&vs.conv, CONV_LEN));
        }
        out.extend_from_slice(metal_rt::read_bytes(&sc.q2, last_rows * 3072 * 2));
        out.extend_from_slice(metal_rt::read_bytes(&sc.band, 24 * last_rows * EXTENT * 4));
        std::fs::write(path, out).ok();
    }
    let t1 = std::time::Instant::now();
    // depth: fixed with BOZEN_INK_DEPTH, else chosen per cycle (max BOZEN_INK_MAX_DEPTH, default 5) to maximize expected
    // tokens per ms: per-position conditional acceptance EMAs x a cycle wall-time table (priors from measurements)
    let fixed: Option<usize> = std::env::var("BOZEN_INK_DEPTH").ok().and_then(|v| v.parse().ok());
    let depth_max: usize = fixed.unwrap_or_else(|| std::env::var("BOZEN_INK_MAX_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(5)).clamp(1, dspark::BLOCK - 1);
    let mut pacc = [0.6f64, 0.55, 0.5, 0.5, 0.45, 0.45, 0.4];
    let mut cost: Vec<f64> = (0..dspark::BLOCK).map(|d| 13.5 + 2.0 * d as f64).collect();
    let choose = |pacc: &[f64; 7], cost: &[f64], cap: usize| -> usize {
        let (mut best, mut bd, mut e, mut run) = (0.0f64, 1usize, 1.0f64, 1.0f64);
        for d in 1..=cap { run *= pacc[d - 1]; e += run; let r = e / cost[d]; if r > best { best = r; bd = d; } }
        bd
    };
    let mut next = if sampled {
        let bytes = metal_rt::read_bytes(&sc.logits_sliced, (logit_row(last_rows) + 1) * UNPADDED * 2);
        let d = sampler.dist(&bytes[logit_row(last_rows) * UNPADDED * 2..]);
        sampler.pick(&d)
    } else { read(last_rows)[logit_row(last_rows)] };
    let cands = |row: usize, smp: &Sampler| -> Vec<(u32, f32)> {
        let (ci, cv) = (metal_rt::contents_ptr(&sc.cidx) as *const u32, metal_rt::contents_ptr(&sc.cval) as *const f32);
        let ids: Vec<u32> = (0..kk).map(|j| unsafe { *ci.add(row * 64 + j) }).collect();
        let vals: Vec<f32> = (0..kk).map(|j| unsafe { *cv.add(row * 64 + j) }).collect();
        smp.dist_cands(&ids, &vals)
    };
    let (mut n, mut rounds, mut pending) = (0usize, 0usize, 0usize);
    let (mut drafted, mut accepted) = (0usize, 0usize);
    let timing = std::env::var("BOZEN_TIMING").is_ok();
    let mut undo: Option<(usize, usize)> = None;
    'outer: while next != EOS && n < max_tokens {
        emit(next); n += 1;
        if n >= max_tokens { break; }
        let d = fixed.map_or_else(|| choose(&pacc, &cost, depth_max), |f| f.clamp(1, depth_max)).min(max_tokens - n);
        let tc = std::time::Instant::now();
        // pass A: roll back the previous verify's rejected rows, project the rows it committed, draft after `next`; the
        // proposals go straight into the verify's token ids (rows 1..=d), so pass B is encoded while A runs
        let pa = k.begin()?;
        if let Some((t, keep)) = undo.take() { st.rollback_in(k, &pa, t, keep)?; }
        if pending > 0 { ds.context(k, &pa, sc, 0, pending)?; }
        let samp = sampled.then(|| (sampler.temp, sampler.top_p, kk, sampler.next_f32().to_bits() ^ rounds as u32));
        ds.draft(k, &pa, model, next, d, samp)?;
        k.copy8(&pa, View::new(&ds.tokens), View { buf: &sc.ids, offset: 4 }, d * 4)?;
        unsafe { *(metal_rt::contents_ptr(&sc.ids) as *mut u32) = next };
        let ha = pa.commit();
        let pb = model.encode_rows(k, sc, st, d + 1, !sampled)?;
        if sampled { k.topk_rows(&pb, v(&sc.logits_sliced), v(&sc.cidx), v(&sc.cval), UNPADDED, kk, d + 1, false)?; }
        let g = pb.finish_timed()?;
        let ga = ha.wait()?;
        if timing { eprintln!("[dspark] cycle d={d} ctx={pending}: draft gpu {:.2} ms, verify gpu {:.2} ms", ga * 1e3, g * 1e3); }
        if std::env::var("BOZEN_INK_DISTINCT").is_ok() {   // dev: distinct experts among the verify rows (last visit)
            let ip = metal_rt::contents_ptr(&sc.inds) as *const i32;
            let mut e: Vec<i32> = (0..(d + 1) * TOPK).map(|i| unsafe { *ip.add(i) }).collect();
            let tot = e.len(); e.sort(); e.dedup();
            eprintln!("[distinct] rows {} pairs {tot} experts {}", d + 1, e.len());
        }
        let drafts = ds.read_tokens(d);
        let mut a = 0;
        let bonus = if sampled {
            let mut bonus = None;
            while a < d {
                let (pd, qd) = (cands(a, sampler), ds.draft_dist(a));
                let (px, qx) = (Sampler::prob_of(&pd, drafts[a]), Sampler::prob_of(&qd, drafts[a]));
                if qx > 0.0 && sampler.next_f32() < (px / qx).min(1.0) { a += 1; continue; }
                bonus = Some(sampler.pick(&sampler.residual(&pd, &qd)));
                break;
            }
            bonus.unwrap_or_else(|| { let pd = cands(d, sampler); sampler.pick(&pd) })
        } else {
            let picks = read(d + 1);
            while a < d && picks[a] == drafts[a] { a += 1; }
            picks[a]
        };
        if a < d { undo = Some((d + 1, a + 1)); }
        for i in 0..d.min(a + 1) { pacc[i] = 0.9 * pacc[i] + 0.1 * (i < a) as u8 as f64; }
        cost[d] = 0.8 * cost[d] + 0.2 * tc.elapsed().as_secs_f64() * 1e3;
        if timing { eprintln!("[dspark] cycle wall {:.2} ms", tc.elapsed().as_secs_f64() * 1e3); }
        pending = a + 1; rounds += 1; drafted += d; accepted += a;
        for &tkn in &drafts[..a] {
            if tkn == EOS || n >= max_tokens { break 'outer; }
            emit(tkn); n += 1;
        }
        next = bonus;
    }
    if std::env::var("BOZEN_TIMING").is_ok() || std::env::var("BOZEN_SPEC_STATS").is_ok() {
        eprintln!("[dspark] {rounds} cycles, {accepted}/{drafted} drafts accepted ({:.0}%), mean depth {:.2} (max {depth_max})",
                  100.0 * accepted as f64 / drafted.max(1) as f64, drafted as f64 / rounds.max(1) as f64);
    }
    Ok(GenStats { n, rounds, prefill, decode: t1.elapsed().as_secs_f64() })
}

/// Structured parts the server encodes into the (role, content) list for this template:
/// a `("tools", <specs JSON>)` message (tool declarations), `("tool:NAME", ..)` tool results, and inside assistant
/// content `REASON` .. `REASON` (reasoning_content, first) and `CALL` NAME `SEP` ARGS-JSON `CALL` blocks (tool_calls).
pub use crate::chat::{CALL, REASON, SEP, TOOLS_ROLE};

/// The checkpoint's chat template (chat_template.jinja): an optional `tool_declare` system block first, one thinking
/// effort system message before the first non-system message, every part its own message (role marker + channel),
/// images as `<|content_image|>` messages, assistant reasoning / text / tool calls in that order, and
/// `<|content_model_end_sampling|>` after every assistant turn.
pub fn chat_prompt(messages: &[(&str, &str)], thinking: bool, effort: crate::tokenizer::Effort) -> String {
    use crate::tokenizer::Effort;
    // 0 = no thinking (the template's "none"); otherwise the requested effort
    let mut num = if !thinking { 0.0f32 } else { match effort { Effort::Low => 0.2, Effort::Medium => 0.7, Effort::High => 0.9, Effort::Xhigh => 0.99 } };
    // BOZEN_INKLING_EFFORT=<n> pins the number (cross-checking against another engine, whose default is 0.9)
    if let Some(v) = std::env::var("BOZEN_INKLING_EFFORT").ok().and_then(|v| v.parse::<f32>().ok()) { num = v; }
    let effort_msg = format!("<|message_system|><|content_text|>Thinking effort level: {num}<|end_message|>");
    let mut out = String::new();
    for (role, content) in messages {
        if *role == TOOLS_ROLE { out.push_str("<|message_system|>tool_declare<|content_xml|>"); out.push_str(content); out.push_str("<|end_message|>"); }
    }
    let mut emitted = false;
    for (role, content) in messages {
        if *role == TOOLS_ROLE { continue; }
        let (base, name) = role.split_once(':').unwrap_or((role, ""));
        let token = match base { "assistant" => "<|message_model|>", "system" => "<|message_system|>", "tool" => "<|message_tool|>", _ => "<|message_user|>" };
        let rtok = format!("{token}{name}");
        if base != "system" && !emitted { out.push_str(&effort_msg); emitted = true; }
        let mut text: &str = content;
        let mut reasoning = "";
        let mut calls: Vec<(&str, &str)> = Vec::new();
        if base == "assistant" {
            if let Some(rest) = text.strip_prefix(REASON) { if let Some((r, t)) = rest.split_once(REASON) { reasoning = r; text = t; } }
            if let Some(k) = text.find(CALL) {
                for blk in text[k..].split(CALL).filter(|b| !b.is_empty()) { if let Some((n, a)) = blk.split_once(SEP) { calls.push((n, a)); } }
                text = &text[..k];
            }
            if !reasoning.is_empty() { out.push_str(&rtok); out.push_str("<|content_thinking|>"); out.push_str(reasoning); out.push_str("<|end_message|>"); }
        }
        // images (crate::vision::INKLING_IMAGE_TEXT in the content) are messages of their own, in order with the text parts
        let img = crate::vision::INKLING_IMAGE_TEXT;
        if text.contains(img) {
            let parts: Vec<&str> = text.split(img).collect();
            for (pi, part) in parts.iter().enumerate() {
                if !part.is_empty() { out.push_str(&rtok); out.push_str("<|content_text|>"); out.push_str(part); out.push_str("<|end_message|>"); }
                if pi + 1 < parts.len() { out.push_str(&rtok); out.push_str(img); out.push_str("<|end_message|>"); }
            }
        } else if !text.is_empty() || !(base == "assistant" && (!calls.is_empty() || !reasoning.is_empty())) {
            out.push_str(&rtok);
            out.push_str("<|content_text|>");
            out.push_str(text);
            out.push_str("<|end_message|>");
        }
        for (n, args) in calls {
            // {"name":NAME,"args":{key:value,...}} with the keys sorted (the template's dictsort + compact tojson)
            out.push_str(&format!("<|message_model|>{n}<|content_invoke_tool_json|>{{\"name\":{},\"args\":{args}}}<|end_message|>", serde_json::to_string(n).unwrap()));
        }
        if base == "assistant" { out.push_str("<|content_model_end_sampling|>"); }
    }
    if !emitted { out.push_str(&effort_msg); }
    out
}
