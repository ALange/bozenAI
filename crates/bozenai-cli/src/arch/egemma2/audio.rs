//! EmbeddingGemma 2 audio path: WAV decoding, the Gemma 4 log-mel feature extractor, the conformer audio encoder (fp32 activations, bf16
//! weights, as the reference computes it) and the projection into the text width. Produces the soft tokens that replace the `<|audio|>`
//! placeholder embeddings of the text tower.
use crate::Store;
use kernels::egemma2::{ClipViews, Kernels};
use kernels::{QWeight, View};
use metal_rt::{Buffer, Device};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct AudioDims {
    pub hidden: usize, pub layers: usize, pub heads: usize, pub conv_k: usize, pub chunk: usize, pub past: usize, pub future: usize, pub cap: f32,
    pub residual: f32, pub eps: f32, pub out_dim: usize, pub conv_ch: [usize; 2], pub text_hidden: usize,
    pub sample_rate: usize, pub n_mels: usize, pub frame: usize, pub hop: usize, pub fft: usize, pub mel_floor: f64, pub max_samples: usize, pub pad_multiple: usize,
}
impl AudioDims {
    pub fn from_config(c: &Value, model_dir: &std::path::Path) -> Result<Option<Self>, String> {
        let a = &c["audio_config"];
        if !a.is_object() { return Ok(None); }
        let u = |k: &str| a[k].as_u64().map(|x| x as usize).ok_or(format!("audio_config.{k} missing"));
        let pc: Value = std::fs::read(model_dir.join("processor_config.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or(Value::Null);
        let fe = &pc["feature_extractor"];
        let f = |k: &str, d: f64| fe[k].as_f64().unwrap_or(d);
        let ch: Vec<usize> = a["subsampling_conv_channels"].as_array().map(|v| v.iter().map(|x| x.as_u64().unwrap_or(0) as usize).collect()).unwrap_or_default();
        if ch.len() != 2 { return Err("audio_config.subsampling_conv_channels must have two entries".into()); }
        let d = Self { hidden: u("hidden_size")?, layers: u("num_hidden_layers")?, heads: u("num_attention_heads")?, conv_k: u("conv_kernel_size")?, chunk: u("attention_chunk_size")?,
                       past: u("attention_context_left")?.saturating_sub(1), future: u("attention_context_right")?, cap: a["attention_logit_cap"].as_f64().unwrap_or(50.0) as f32,
                       residual: a["residual_weight"].as_f64().unwrap_or(0.5) as f32, eps: a["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
                       out_dim: a["output_proj_dims"].as_u64().map(|x| x as usize).unwrap_or(u("hidden_size")?), conv_ch: [ch[0], ch[1]],
                       text_hidden: c["text_config"]["hidden_size"].as_u64().unwrap_or(512) as usize,
                       sample_rate: f("sampling_rate", 16000.0) as usize, n_mels: f("feature_size", 128.0) as usize, frame: f("frame_length", 320.0) as usize, hop: f("hop_length", 160.0) as usize,
                       fft: f("fft_length", 512.0) as usize, mel_floor: f("mel_floor", 1e-3), max_samples: 480_000, pad_multiple: 128 };
        if a["gradient_clipping"].as_f64().unwrap_or(1e10) < 1e8 { return Err("audio tower: finite gradient clipping is not supported".into()); }
        if d.future != 0 || d.past != d.chunk || d.hidden % d.heads != 0 || d.hidden % 64 != 0 || d.out_dim % 64 != 0 || fe["preemphasis"].as_f64().unwrap_or(0.0) != 0.0 || fe["per_bin_mean"].is_array() {
            return Err("audio tower: unsupported geometry / feature extractor settings".into());
        }
        Ok(Some(d))
    }
}

// ---------------------------------------------------------------- WAV decoding

/// Decode a RIFF/WAVE file (PCM 8/16/24/32-bit or float32/64, any channel count) to mono f32 at `rate` Hz (linear resampling when it differs).
pub fn decode_wav(b: &[u8], rate: usize) -> Result<Vec<f32>, String> {
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" { return Err("audio: only WAV files are supported".into()); }
    let (mut fmt, mut data): (Option<(u16, u16, u32, u16)>, Option<&[u8]>) = (None, None);
    let mut i = 12;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let sz = u32::from_le_bytes(b[i + 4..i + 8].try_into().unwrap()) as usize;
        let body = &b[i + 8..(i + 8 + sz).min(b.len())];
        if id == b"fmt " && body.len() >= 16 {
            let tag = u16::from_le_bytes([body[0], body[1]]);
            let ch = u16::from_le_bytes([body[2], body[3]]);
            let sr = u32::from_le_bytes(body[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes([body[14], body[15]]);
            let tag = if tag == 0xFFFE && body.len() >= 26 { u16::from_le_bytes([body[24], body[25]]) } else { tag };
            fmt = Some((tag, ch, sr, bits));
        } else if id == b"data" { data = Some(body); }
        i += 8 + sz + (sz & 1);
    }
    let ((tag, ch, sr, bits), data) = (fmt.ok_or("audio: no fmt chunk")?, data.ok_or("audio: no data chunk")?);
    if ch == 0 { return Err("audio: zero channels".into()); }
    let bps = (bits / 8) as usize;
    let get = |p: &[u8]| -> Result<f32, String> { Ok(match (tag, bits) {
        (1, 8) => (p[0] as f32 - 128.0) / 128.0,
        (1, 16) => i16::from_le_bytes([p[0], p[1]]) as f32 / 32768.0,
        (1, 24) => (i32::from_le_bytes([0, p[0], p[1], p[2]]) >> 8) as f32 / 8388608.0,
        (1, 32) => i32::from_le_bytes(p[..4].try_into().unwrap()) as f32 / 2147483648.0,
        (3, 32) => f32::from_le_bytes(p[..4].try_into().unwrap()),
        (3, 64) => f64::from_le_bytes(p[..8].try_into().unwrap()) as f32,
        _ => return Err(format!("audio: unsupported WAV format (tag {tag}, {bits} bits)")),
    }) };
    let frames = data.len() / (bps * ch as usize);
    let mut mono = Vec::with_capacity(frames);
    for f in 0..frames {
        let mut s = 0f32;
        for c in 0..ch as usize { s += get(&data[(f * ch as usize + c) * bps..])?; }
        mono.push(s / ch as f32);
    }
    if sr as usize == rate || mono.is_empty() { return Ok(mono); }
    let n = (mono.len() as f64 * rate as f64 / sr as f64).round() as usize;
    Ok((0..n).map(|i| { let p = i as f64 * sr as f64 / rate as f64; let i0 = p.floor() as usize; let fr = (p - i0 as f64) as f32; let a = mono[i0.min(mono.len() - 1)]; let b2 = mono[(i0 + 1).min(mono.len() - 1)]; a + (b2 - a) * fr }).collect())
}

// ---------------------------------------------------------------- features

/// In-place radix-2 FFT of `n` complex points (n a power of two).
fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n { let mut bit = n >> 1; while j & bit != 0 { j ^= bit; bit >>= 1; } j ^= bit; if i < j { re.swap(i, j); im.swap(i, j); } }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f64::consts::PI / len as f64;
        for i in (0..n).step_by(len) { for k in 0..len / 2 {
            let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
            let (a, b) = (i + k, i + k + len / 2);
            let (tr, ti) = (re[b] * wr - im[b] * wi, re[b] * wi + im[b] * wr);
            re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        } }
        len <<= 1;
    }
}

/// HTK mel filter bank [bins][mels] (transformers' `mel_filter_bank`, norm=None).
fn mel_filters(bins: usize, mels: usize, fmin: f64, fmax: f64, sr: usize) -> Vec<f32> {
    let h2m = |f: f64| 2595.0 * (1.0 + f / 700.0).log10();
    let m2h = |m: f64| 700.0 * (10f64.powf(m / 2595.0) - 1.0);
    let (mn, mx) = (h2m(fmin), h2m(fmax));
    let pts: Vec<f64> = (0..mels + 2).map(|i| m2h(mn + (mx - mn) * i as f64 / (mels + 1) as f64)).collect();
    let mut fb = vec![0f32; bins * mels];
    for b in 0..bins {
        let f = b as f64 * (sr as f64 / 2.0) / (bins - 1) as f64;
        for m in 0..mels {
            let (lo, c, hi) = (pts[m], pts[m + 1], pts[m + 2]);
            let up = (f - lo) / (c - lo).max(1e-10);
            let down = (hi - f) / (hi - c).max(1e-10);
            fb[b * mels + m] = up.min(down).max(0.0) as f32;
        }
    }
    fb
}

pub struct Features { pub frames: usize, pub mel: Vec<f32>, pub invalid: Vec<u8> }

/// The Gemma 4 audio feature extractor: log-mel spectrogram [frames][n_mels] of the waveform (zero where the frame is padding) and the frame validity mask.
pub fn extract_features(wav: &[f32], d: &AudioDims) -> Features {
    let wav = &wav[..wav.len().min(d.max_samples)];
    let real = wav.len();
    let padded = if real % d.pad_multiple != 0 { (real / d.pad_multiple + 1) * d.pad_multiple } else { real };
    let pad_left = d.frame / 2;
    let total = pad_left + padded;
    let window: Vec<f32> = (0..d.frame).map(|n| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * n as f32 / d.frame as f32).cos()).collect();
    let nfr = if total >= d.frame + 1 { (total - (d.frame + 1)) / d.hop + 1 } else { 0 };
    let fb = mel_filters(d.fft / 2 + 1, d.n_mels, 0.0, d.sample_rate as f64 / 2.0, d.sample_rate);
    let mut mel = vec![0f32; nfr * d.n_mels];
    let mut invalid = vec![0u8; nfr];
    let (mut re, mut im) = (vec![0f64; d.fft], vec![0f64; d.fft]);
    for i in 0..nfr {
        for n in 0..d.fft { re[n] = 0.0; im[n] = 0.0; }
        for n in 0..d.frame {
            let pos = i * d.hop + n;               // index in the left-padded signal
            let s = if pos >= pad_left && pos - pad_left < real { wav[pos - pad_left] } else { 0.0 };
            re[n] = (s * window[n]) as f64;
        }
        fft(&mut re, &mut im);
        let end = i * d.hop + d.frame;             // frame_end_indices: the frame's last sample index (frame_length + 1 - 1)
        invalid[i] = !(end >= pad_left && end - pad_left < real) as u8;
        if invalid[i] == 0 {
            let mag: Vec<f32> = (0..d.fft / 2 + 1).map(|k| ((re[k] * re[k] + im[k] * im[k]).sqrt()) as f32).collect();
            for m in 0..d.n_mels {
                let mut s = 0f32;
                for (k, &g) in mag.iter().enumerate() { s += g * fb[k * d.n_mels + m]; }
                mel[i * d.n_mels + m] = ((s as f64 + d.mel_floor).ln()) as f32;
            }
        }
    }
    Features { frames: nfr, mel, invalid }
}

// ---------------------------------------------------------------- the encoder

pub struct Lin<'a> { pub w: View<'a>, pub clip: Option<ClipViews<'a>> }
pub struct Ffn<'a> { pub pre: View<'a>, pub l1: Lin<'a>, pub l2: Lin<'a>, pub post: View<'a> }
pub struct ALayer<'a> {
    pub ff1: Ffn<'a>, pub ff2: Ffn<'a>, pub norm_pre_attn: View<'a>, pub norm_post_attn: View<'a>, pub norm_out: View<'a>,
    pub q: Lin<'a>, pub k: Lin<'a>, pub v: Lin<'a>, pub post: Lin<'a>, pub per_dim_scale: View<'a>,
    pub lc_pre: View<'a>, pub lc_start: Lin<'a>, pub lc_conv: View<'a>, pub lc_norm: View<'a>, pub lc_end: Lin<'a>,
    /// relative key embeddings E[dist][head][dim] (fp32), dist = 0..past
    pub rel: Buffer,
}
pub struct Audio<'a> {
    pub d: AudioDims, pub conv0_w: View<'a>, pub conv0_n: View<'a>, pub conv1_w: View<'a>, pub conv1_n: View<'a>, pub in_proj: View<'a>,
    pub layers: Vec<ALayer<'a>>, pub out_w: View<'a>, pub out_b: View<'a>, pub proj: QWeight<'a>,
}

fn bf16_at(st: &Store, name: &str) -> Result<Vec<f32>, String> {
    let t = st.ck.tensors.get(name).ok_or(format!("missing tensor {name}"))?;
    Ok(st.ck.bytes(t).chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect())
}
fn r16(x: f32) -> f32 { f32::from_bits((weights::mlx_quant::bf16(x) as u32) << 16) }

impl<'a> Audio<'a> {
    pub fn load(st: &'a Store, d: AudioDims, dev: &Device) -> Result<Self, String> {
        let lin = |p: &str| -> Result<Lin<'a>, String> {
            let c = |n: &str| st.view(&format!("{p}.{n}"));
            let clip = if st.ck.tensors.contains_key(&format!("{p}.input_min")) { Some(ClipViews { in_min: c("input_min")?, in_max: c("input_max")?, out_min: c("output_min")?, out_max: c("output_max")? }) } else { None };
            Ok(Lin { w: c("linear.weight")?, clip })
        };
        let ffn = |p: &str| -> Result<Ffn<'a>, String> { Ok(Ffn { pre: st.view(&format!("{p}.pre_layer_norm.weight"))?, l1: lin(&format!("{p}.ffw_layer_1"))?, l2: lin(&format!("{p}.ffw_layer_2"))?, post: st.view(&format!("{p}.post_layer_norm.weight"))? }) };
        let (hd, nh) = (d.hidden / d.heads, d.heads);
        let mut layers = Vec::new();
        for i in 0..d.layers {
            let p = format!("audio_tower.layers.{i}");
            // relative key embeddings: timing signal (bf16) -> relative_k_proj (bf16 output), distances 0..past
            let wrel = bf16_at(st, &format!("{p}.self_attn.relative_k_proj.weight"))?;
            let nt = d.hidden / 2;
            let inc = (10000f64 / 1.0).ln() / (nt - 1).max(1) as f64;
            let mut e = vec![0f32; d.past * nh * hd];
            for dist in 0..d.past {
                let mut sig = vec![0f32; d.hidden];
                for t in 0..nt { let inv = (-(t as f64) * inc).exp() as f32; let a = dist as f32 * inv; sig[t] = r16(a.sin()); sig[nt + t] = r16(a.cos()); }
                for o in 0..nh * hd { let row = &wrel[o * d.hidden..(o + 1) * d.hidden]; let mut s = 0f32; for (a, b) in sig.iter().zip(row) { s += a * b; } e[dist * nh * hd + o] = r16(s); }
            }
            let rel = dev.buffer_from_bytes(unsafe { std::slice::from_raw_parts(e.as_ptr() as *const u8, e.len() * 4) })?;
            layers.push(ALayer {
                ff1: ffn(&format!("{p}.feed_forward1"))?, ff2: ffn(&format!("{p}.feed_forward2"))?, norm_pre_attn: st.view(&format!("{p}.norm_pre_attn.weight"))?,
                norm_post_attn: st.view(&format!("{p}.norm_post_attn.weight"))?, norm_out: st.view(&format!("{p}.norm_out.weight"))?,
                q: lin(&format!("{p}.self_attn.q_proj"))?, k: lin(&format!("{p}.self_attn.k_proj"))?, v: lin(&format!("{p}.self_attn.v_proj"))?, post: lin(&format!("{p}.self_attn.post"))?,
                per_dim_scale: st.view(&format!("{p}.self_attn.per_dim_scale"))?, lc_pre: st.view(&format!("{p}.lconv1d.pre_layer_norm.weight"))?, lc_start: lin(&format!("{p}.lconv1d.linear_start"))?,
                lc_conv: st.view(&format!("{p}.lconv1d.depthwise_conv1d.weight"))?, lc_norm: st.view(&format!("{p}.lconv1d.conv_norm.weight"))?, lc_end: lin(&format!("{p}.lconv1d.linear_end"))?, rel,
            });
        }
        let proj = st.qweight("embed_audio.embedding_projection")?;
        if proj.k != d.out_dim || proj.n != d.text_hidden { return Err("embed_audio.embedding_projection has the wrong shape".into()); }
        let t = "audio_tower.subsample_conv_projection";
        Ok(Self { conv0_w: st.view(&format!("{t}.layer0.conv.weight"))?, conv0_n: st.view(&format!("{t}.layer0.norm.weight"))?, conv1_w: st.view(&format!("{t}.layer1.conv.weight"))?,
                  conv1_n: st.view(&format!("{t}.layer1.norm.weight"))?, in_proj: st.view(&format!("{t}.input_proj_linear.weight"))?, layers,
                  out_w: st.view("audio_tower.output_proj.weight")?, out_b: st.view("audio_tower.output_proj.bias")?, proj, d })
    }
}

/// fp32 activation buffers for up to `cap_mel` mel frames.
pub struct AudioScratch {
    pub mel: Buffer, pub invalid0: Buffer, pub invalid1: Buffer, pub invalid2: Buffer, pub c0: Buffer, pub c1: Buffer,
    pub x: Buffer, pub nrm: Buffer, pub big: Buffer, pub q: Buffer, pub k: Buffer, pub v: Buffer, pub ctx: Buffer, pub tmp: Buffer, pub tmp2: Buffer, pub out: Buffer, pub nrm_b: Buffer, pub soft: Buffer,
}
impl AudioScratch {
    pub fn new(dev: &Device, d: &AudioDims, cap_mel: usize) -> Result<Self, String> {
        let t1 = (cap_mel + 2 - 3) / 2 + 1; let t2 = (t1 + 2 - 3) / 2 + 1;
        let f1 = (d.n_mels + 2 - 3) / 2 + 1; let f2 = (f1 + 2 - 3) / 2 + 1;
        let r = t2.div_ceil(64) * 64;
        let f = |n: usize| dev.alloc(n * 4);
        let hd = d.hidden;
        Ok(Self { mel: f(cap_mel * d.n_mels)?, invalid0: dev.alloc(cap_mel + 16)?, invalid1: dev.alloc(t1 + 16)?, invalid2: dev.alloc(t2 + 16)?,
                  c0: f(t1 * f1 * d.conv_ch[0])?, c1: f(t2 * f2 * d.conv_ch[1])?, x: f(r * hd)?, nrm: f(r * hd)?, big: f(r * hd * 4)?, q: f(r * hd)?, k: f(r * hd)?, v: f(r * hd)?, ctx: f(r * hd)?,
                  tmp: f(r * hd * 2)?, tmp2: f(r * hd * 4)?, out: f(r * d.out_dim)?, nrm_b: dev.alloc(r * d.out_dim * 2)?, soft: dev.alloc(r * d.text_hidden * 2)? })
    }
}

fn vw(b: &Buffer) -> View<'_> { View::new(b) }

impl Audio<'_> {
    fn lin(&self, k: &mut Kernels, p: &kernels::Pass, t: usize, n: usize, kk: usize, l: &Lin, a: View, c: View) -> Result<(), String> { k.gemm_f32(p, t, n, kk, a, l.w, None, l.clip, c) }

    fn ffn(&self, k: &mut Kernels, p: &kernels::Pass, t: usize, f: &Ffn, sc: &AudioScratch) -> Result<(), String> {
        let (h, d) = (self.d.hidden, &self.d);
        k.rmsnorm_f32(p, t, h, d.eps, vw(&sc.x), Some(f.pre), vw(&sc.nrm))?;
        self.lin(k, p, t, 4 * h, h, &f.l1, vw(&sc.nrm), vw(&sc.big))?;
        k.silu_f32(p, t * 4 * h, vw(&sc.big))?;
        self.lin(k, p, t, h, 4 * h, &f.l2, vw(&sc.big), vw(&sc.tmp))?;
        k.rmsnorm_f32(p, t, h, d.eps, vw(&sc.tmp), Some(f.post), vw(&sc.nrm))?;
        k.axpy_f32(p, t * h, d.residual, vw(&sc.x), vw(&sc.nrm))
    }

    /// Run the encoder on features already in `sc.mel` (+ `sc.invalid0`); the soft tokens (bf16 [n, text_hidden]) end up in `sc.soft`. Returns n valid soft tokens.
    /// `stop`: debugging, return after that many conformer layers (the fp32 hidden states stay in `sc.x`).
    pub fn encode(&self, k: &mut Kernels, p: &kernels::Pass, frames: usize, invalid2: &[u8], sc: &AudioScratch, stop: Option<usize>) -> Result<usize, String> {
        let d = &self.d;
        let (h, nh) = (d.hidden, d.heads);
        let (t1, f1) = k.sscp_block(p, frames, d.n_mels, 1, d.conv_ch[0], d.eps, vw(&sc.mel), self.conv0_w, self.conv0_n, vw(&sc.invalid0), vw(&sc.c0))?;
        let (t2, f2) = k.sscp_block(p, t1, f1, d.conv_ch[0], d.conv_ch[1], d.eps, vw(&sc.c0), self.conv1_w, self.conv1_n, vw(&sc.invalid1), vw(&sc.c1))?;
        debug_assert_eq!(f2 * d.conv_ch[1], 1024);
        k.gemm_f32(p, t2, h, f2 * d.conv_ch[1], vw(&sc.c1), self.in_proj, None, None, vw(&sc.x))?;
        let n_layers = stop.unwrap_or(self.layers.len());
        for l in self.layers.iter().take(n_layers) {
            self.ffn(k, p, t2, &l.ff1, sc)?;
            // attention block: x = x + norm_post(attn(norm_pre(x)))
            k.rmsnorm_f32(p, t2, h, d.eps, vw(&sc.x), Some(l.norm_pre_attn), vw(&sc.nrm))?;
            self.lin(k, p, t2, h, h, &l.q, vw(&sc.nrm), vw(&sc.q))?;
            self.lin(k, p, t2, h, h, &l.k, vw(&sc.nrm), vw(&sc.k))?;
            self.lin(k, p, t2, h, h, &l.v, vw(&sc.nrm), vw(&sc.v))?;
            k.local_attn(p, t2, nh, h / nh, d.past, d.cap, vw(&sc.q), vw(&sc.k), vw(&sc.v), vw(&l.rel), l.per_dim_scale, vw(&sc.invalid2), vw(&sc.ctx))?;
            self.lin(k, p, t2, h, h, &l.post, vw(&sc.ctx), vw(&sc.tmp))?;
            k.rmsnorm_f32(p, t2, h, d.eps, vw(&sc.tmp), Some(l.norm_post_attn), vw(&sc.nrm))?;
            k.axpy_f32(p, t2 * h, 1.0, vw(&sc.x), vw(&sc.nrm))?;
            k.mask_rows(p, t2, h, vw(&sc.x), vw(&sc.invalid2))?;
            // light conv: x = x + linear_end(silu(norm(dwconv(glu(linear_start(norm(x)))))))
            k.rmsnorm_f32(p, t2, h, d.eps, vw(&sc.x), Some(l.lc_pre), vw(&sc.nrm))?;
            self.lin(k, p, t2, 2 * h, h, &l.lc_start, vw(&sc.nrm), vw(&sc.tmp2))?;
            k.glu_f32(p, t2, h, vw(&sc.tmp2), vw(&sc.tmp))?;
            k.dwconv_f32(p, t2, h, d.conv_k, vw(&sc.tmp), l.lc_conv, vw(&sc.nrm))?;
            k.rmsnorm_f32(p, t2, h, d.eps, vw(&sc.nrm), Some(l.lc_norm), vw(&sc.tmp))?;
            k.silu_f32(p, t2 * h, vw(&sc.tmp))?;
            self.lin(k, p, t2, h, h, &l.lc_end, vw(&sc.tmp), vw(&sc.nrm))?;
            k.axpy_f32(p, t2 * h, 1.0, vw(&sc.x), vw(&sc.nrm))?;
            self.ffn(k, p, t2, &l.ff2, sc)?;
            k.rmsnorm_f32(p, t2, h, d.eps, vw(&sc.x), Some(l.norm_out), vw(&sc.nrm))?;
            k.f32_copy(p, t2 * h, vw(&sc.nrm), vw(&sc.x))?;
        }
        if stop.is_some() { return Ok(t2); }
        k.gemm_f32(p, t2, d.out_dim, h, vw(&sc.x), self.out_w, Some(self.out_b), None, vw(&sc.out))?;
        k.mask_rows(p, t2, d.out_dim, vw(&sc.out), vw(&sc.invalid2))?;
        // embed_audio: RMSNorm without scale, then the quantized projection (bf16 activations)
        k.rmsnorm_f32(p, t2, d.out_dim, d.eps, vw(&sc.out), None, vw(&sc.tmp2))?;
        k.f32_to_bf16(p, t2 * d.out_dim, vw(&sc.tmp2), vw(&sc.nrm_b))?;
        k.qgemm_any(p, &self.proj, t2, vw(&sc.nrm_b), vw(&sc.soft))?;
        Ok(invalid2.iter().take(t2).filter(|&&x| x == 0).count())
    }
}

/// Mask propagation of the two SSCP stages: mask[::2][:t_out] twice. Returns (invalid1, invalid2).
pub fn downsample_masks(invalid0: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let step = |m: &[u8]| -> Vec<u8> { let t_out = (m.len() + 2 - 3) / 2 + 1; m.iter().step_by(2).take(t_out).copied().collect() };
    let i1 = step(invalid0);
    let i2 = step(&i1);
    (i1, i2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(rate: u32, ch: u16, bits: u16, tag: u16, data: &[u8]) -> Vec<u8> {
        let mut b = b"RIFF".to_vec();
        b.extend((36 + data.len() as u32).to_le_bytes()); b.extend(b"WAVEfmt ");
        b.extend(16u32.to_le_bytes()); b.extend(tag.to_le_bytes()); b.extend(ch.to_le_bytes()); b.extend(rate.to_le_bytes());
        b.extend((rate * ch as u32 * bits as u32 / 8).to_le_bytes()); b.extend((ch * bits / 8).to_le_bytes()); b.extend(bits.to_le_bytes());
        b.extend(b"data"); b.extend((data.len() as u32).to_le_bytes()); b.extend(data);
        b
    }

    #[test]
    fn wav_decoding_mixes_channels_and_resamples() {
        let pcm: Vec<u8> = [16384i16, -16384, 8192, 8192].iter().flat_map(|x| x.to_le_bytes()).collect();   // stereo: (0.5, -0.5), (0.25, 0.25)
        let m = decode_wav(&wav(16000, 2, 16, 1, &pcm), 16000).unwrap();
        assert_eq!(m, vec![0.0, 0.25]);
        let mono: Vec<u8> = (0..160i16).flat_map(|i| (i * 100).to_le_bytes()).collect();
        assert_eq!(decode_wav(&wav(8000, 1, 16, 1, &mono), 16000).unwrap().len(), 320);   // 8 kHz -> 16 kHz doubles the length
        assert!(decode_wav(b"not a wav file", 16000).is_err());
        assert!(decode_wav(&wav(16000, 1, 12, 1, &[0, 0]), 16000).is_err());
    }

    #[test]
    fn masks_follow_the_two_stride_two_stages() {
        let (i1, i2) = downsample_masks(&[0, 0, 0, 0, 0, 0, 1, 1, 1]);   // 9 frames -> 5 -> 3
        assert_eq!((i1.len(), i2.len()), (5, 3));
        assert_eq!(i1, vec![0, 0, 0, 1, 1]); assert_eq!(i2, vec![0, 0, 1]);
    }

    #[test]
    fn feature_frames_and_validity_match_the_reference_counts() {
        let d = AudioDims { hidden: 1024, layers: 12, heads: 8, conv_k: 5, chunk: 12, past: 12, future: 0, cap: 50.0, residual: 0.5, eps: 1e-6, out_dim: 1536, conv_ch: [128, 32], text_hidden: 512,
                            sample_rate: 16000, n_mels: 128, frame: 320, hop: 160, fft: 512, mel_floor: 1e-3, max_samples: 480_000, pad_multiple: 128 };
        let ft = extract_features(&vec![0.1f32; 65521], &d);   // the reference gives 409 frames, all valid, for this clip length
        assert_eq!(ft.frames, 409);
        assert!(ft.mel.iter().all(|x| x.is_finite()));
        let n_valid = ft.invalid.iter().filter(|&&x| x == 0).count();
        assert!(n_valid > 400 && n_valid <= 409);
    }
}
