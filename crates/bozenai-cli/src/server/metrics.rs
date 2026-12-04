//! Live server statistics for the dashboard (`GET /metrics`, `/metrics/stream`).
//! One process-wide `Mutex`; every update is O(1) and happens at most once per token, so it never shows up next to a
//! ~6 ms decode round. Everything is kept twice: for the whole server and per model (`by_model` in the snapshot), so the
//! dashboard can show one model at a time.
use std::collections::{BTreeMap, VecDeque};
use std::sync::Mutex;
use std::time::Instant;

const SERIES: usize = 600; // one point per second: 10 minutes
const HISTORY: usize = 200;

/// How a request was parameterised (shown in the dashboard's request detail).
#[derive(Clone, Debug, Default)]
pub struct Meta { pub temperature: f32, pub top_p: f32, pub top_k: u32, pub seed: u32, pub max_tokens: usize, pub think: bool, pub stream: bool, pub images: usize, pub greedy: bool }
impl Meta {
    fn to_json(&self) -> serde_json::Value {
        serde_json::json!({"temperature": (self.temperature as f64 * 1000.0).round() / 1000.0, "top_p": (self.top_p as f64 * 1000.0).round() / 1000.0, "top_k": self.top_k, "seed": self.seed, "max_tokens": self.max_tokens,
                           "thinking": self.think, "stream": self.stream, "images": self.images, "greedy": self.greedy})
    }
}

/// Identity of a request for the metrics calls.
#[derive(Clone, Debug, Default)]
pub struct ReqInfo { pub id: String, pub model: String, pub meta: Meta }

struct Active {
    id: String,
    model: String,
    meta: Meta,
    prompt: usize,
    cached: usize,
    max_tokens: usize,
    generated: usize,
    start: Instant,
    queue_s: f64,
    ttft: Option<f64>,
}

#[derive(Clone)]
struct Record {
    id: String,
    model: String,
    meta: Meta,
    end_unix_ms: u128,
    prompt: usize,
    cached: usize,
    completion: usize,
    queue_ms: f64,
    ttft_ms: f64,
    prefill_tps: f64,
    decode_tps: f64,
    tok_per_round: f64,
    finish: &'static str,
    error: Option<String>,
}

#[derive(Clone, Copy, Default)]
struct Point { t: f64, gen_tps: f64, prefill_tps: f64, active: usize, queued: usize }

#[derive(Default)]
struct PerModel {
    ctx: usize,
    slots: usize,
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    queued: usize,
    tok_counter: u64,
    prefill_counter: u64,
    last: (u64, u64),
    series: VecDeque<Point>,
    busy: VecDeque<bool>,
    last_used_ms: u128,
}

struct Metrics {
    model: String,
    ctx: usize,
    slots: usize,
    start: Instant,
    requests: u64,
    errors: u64,
    prompt_tokens: u64,
    cached_tokens: u64,
    completion_tokens: u64,
    queued: usize,
    active: Vec<Active>,
    history: VecDeque<Record>,
    series: VecDeque<Point>,
    // counters the sampler turns into per-second rates
    tok_counter: u64,
    prefill_counter: u64,
    busy: VecDeque<bool>,
    models: BTreeMap<String, PerModel>,
}

static M: Mutex<Option<Metrics>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Metrics) -> R) -> Option<R> { M.lock().ok()?.as_mut().map(f) }
fn now_ms() -> u128 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0) }

pub fn init(model: &str, ctx: usize, slots: usize) {
    *M.lock().unwrap() = Some(Metrics {
        model: model.into(), ctx, slots, start: Instant::now(), requests: 0, errors: 0, prompt_tokens: 0, cached_tokens: 0,
        completion_tokens: 0, queued: 0, active: vec![], history: VecDeque::new(), series: VecDeque::new(), tok_counter: 0,
        prefill_counter: 0, busy: VecDeque::new(), models: BTreeMap::new(),
    });
}

/// A model finished loading: remember its context and slots (shown next to its numbers) and make it the "last loaded" model.
pub fn model_loaded(name: &str, ctx: usize, slots: usize) {
    with(|m| { m.model = name.into(); m.ctx = ctx; m.slots = slots; let pm = m.models.entry(name.into()).or_default(); pm.ctx = ctx; pm.slots = slots; });
}

pub fn queued(model: &str) { with(|m| { m.queued += 1; m.models.entry(model.into()).or_default().queued += 1; }); }
pub fn dequeued(model: &str) { with(|m| { m.queued = m.queued.saturating_sub(1); let pm = m.models.entry(model.into()).or_default(); pm.queued = pm.queued.saturating_sub(1); }); }

/// The request ended without a result (rejected at admission, or the engine failed): counted and kept in the log with its message.
pub fn failed(info: &ReqInfo, prompt: usize, code: &str, message: &str) {
    with(|m| {
        let a = m.active.iter().position(|a| a.id == info.id).map(|i| m.active.remove(i));
        m.errors += 1;
        let pm = m.models.entry(info.model.clone()).or_default();
        pm.errors += 1; pm.last_used_ms = now_ms();
        let (queue_s, prompt) = a.as_ref().map(|a| (a.queue_s, a.prompt)).unwrap_or((0.0, prompt));
        m.history.push_front(Record { id: info.id.clone(), model: info.model.clone(), meta: info.meta.clone(), end_unix_ms: now_ms(), prompt, cached: 0, completion: 0,
            queue_ms: queue_s * 1e3, ttft_ms: 0.0, prefill_tps: 0.0, decode_tps: 0.0, tok_per_round: 0.0, finish: "error", error: Some(format!("{code}: {message}")) });
        m.history.truncate(HISTORY);
    });
}

pub fn begin(info: &ReqInfo, prompt: usize, queue_s: f64) {
    with(|m| m.active.push(Active { id: info.id.clone(), model: info.model.clone(), meta: info.meta.clone(), prompt, cached: 0, max_tokens: info.meta.max_tokens, generated: 0,
                                    start: Instant::now(), queue_s, ttft: None }));
}

/// first generated token of request `id`: its prompt is done, so the uncached part counts as prefill throughput now
pub fn first_token(id: &str, ttft: f64, cached: usize) {
    with(|m| if let Some(i) = m.active.iter().position(|a| a.id == id) {
        let (model, fresh) = { let a = &mut m.active[i]; a.ttft = Some(ttft); a.cached = cached.min(a.prompt); (a.model.clone(), (a.prompt - a.cached) as u64) };
        m.prefill_counter += fresh;
        m.models.entry(model).or_default().prefill_counter += fresh;
    });
}

pub fn tokens(id: &str, n: usize) {
    with(|m| {
        m.tok_counter += n as u64;
        if let Some(a) = m.active.iter_mut().find(|a| a.id == id) {
            a.generated += n;
            let model = a.model.clone();
            m.models.entry(model).or_default().tok_counter += n as u64;
        }
    });
}

pub fn finish(id: &str, st: &crate::engine::GenStats, prompt: usize, cached: usize, ttft: f64, length: bool) {
    with(|m| {
        let a = m.active.iter().position(|a| a.id == id).map(|i| m.active.remove(i));
        let queue_s = a.as_ref().map(|a| a.queue_s).unwrap_or(0.0);
        let (model, meta) = a.as_ref().map(|a| (a.model.clone(), a.meta.clone())).unwrap_or_default();
        m.requests += 1;
        m.prompt_tokens += prompt as u64;
        m.cached_tokens += cached.min(prompt) as u64;
        m.completion_tokens += st.n as u64;
        let pm = m.models.entry(model.clone()).or_default();
        pm.requests += 1; pm.prompt_tokens += prompt as u64; pm.cached_tokens += cached.min(prompt) as u64; pm.completion_tokens += st.n as u64; pm.last_used_ms = now_ms();
        let rec = Record {
            id: a.map(|a| a.id).unwrap_or_default(), model, meta,
            end_unix_ms: now_ms(),
            prompt, cached: cached.min(prompt), completion: st.n, queue_ms: queue_s * 1e3, ttft_ms: ttft * 1e3,
            prefill_tps: (prompt - cached.min(prompt)) as f64 / st.prefill.max(1e-9),
            decode_tps: st.n as f64 / st.decode.max(1e-9),
            tok_per_round: st.n as f64 / st.rounds.max(1) as f64,
            finish: if length { "length" } else { "stop" },
            error: None,
        };
        m.history.push_front(rec);
        m.history.truncate(HISTORY);
    });
}

/// 1 Hz: turn the token counters into a time series point (for the whole server and for every model).
pub fn sampler() {
    let mut last = (0u64, 0u64);
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        with(|m| {
            let t = m.start.elapsed().as_secs_f64();
            let p = Point { t, gen_tps: (m.tok_counter - last.0) as f64, prefill_tps: (m.prefill_counter - last.1) as f64, active: m.active.len(), queued: m.queued };
            last = (m.tok_counter, m.prefill_counter);
            m.series.push_back(p);
            while m.series.len() > SERIES { m.series.pop_front(); }
            m.busy.push_back(!m.active.is_empty());
            while m.busy.len() > 60 { m.busy.pop_front(); }
            for (name, pm) in m.models.iter_mut() {
                let active = m.active.iter().filter(|a| &a.model == name).count();
                pm.series.push_back(Point { t, gen_tps: (pm.tok_counter - pm.last.0) as f64, prefill_tps: (pm.prefill_counter - pm.last.1) as f64, active, queued: pm.queued });
                pm.last = (pm.tok_counter, pm.prefill_counter);
                while pm.series.len() > SERIES { pm.series.pop_front(); }
                pm.busy.push_back(active > 0);
                while pm.busy.len() > 60 { pm.busy.pop_front(); }
            }
        });
    }
}

fn sysctl_u64(name: &str) -> Option<u64> {
    let c = std::ffi::CString::new(name).ok()?;
    let mut v: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    let r = unsafe { libc::sysctlbyname(c.as_ptr(), &mut v as *mut u64 as *mut _, &mut len, std::ptr::null_mut(), 0) };
    if r != 0 { return None; }
    Some(if len == 4 { v & 0xffff_ffff } else { v })
}

fn pct(v: &mut Vec<f64>, q: f64) -> f64 {
    if v.is_empty() { return 0.0; }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// Percentiles over the last 20 successful requests of `recs`.
fn recent_json(recs: &[&Record]) -> serde_json::Value {
    let ok: Vec<&&Record> = recs.iter().filter(|r| r.finish != "error").take(20).collect();
    let mut ttft: Vec<f64> = ok.iter().map(|r| r.ttft_ms).collect();
    let mut dec: Vec<f64> = ok.iter().filter(|r| r.completion > 8).map(|r| r.decode_tps).collect();
    let mut pf: Vec<f64> = ok.iter().filter(|r| r.prompt - r.cached >= 256).map(|r| r.prefill_tps).collect();
    let mut tpr: Vec<f64> = ok.iter().filter(|r| r.completion > 8).map(|r| r.tok_per_round).collect();
    serde_json::json!({"n": ok.len(), "ttft_p50_ms": pct(&mut ttft.clone(), 0.5), "ttft_p95_ms": pct(&mut ttft, 0.95),
                       "decode_tps_p50": pct(&mut dec, 0.5), "prefill_tps_p50": pct(&mut pf, 0.5), "tok_per_round_p50": pct(&mut tpr, 0.5)})
}

fn series_json(s: &VecDeque<Point>) -> Vec<serde_json::Value> {
    s.iter().map(|p| serde_json::json!([ (p.t * 10.0).round() / 10.0, p.gen_tps, p.prefill_tps, p.active, p.queued ])).collect()
}

fn busy_frac(b: &VecDeque<bool>) -> f64 { if b.is_empty() { 0.0 } else { b.iter().filter(|x| **x).count() as f64 / b.len() as f64 } }

pub fn snapshot() -> serde_json::Value {
    let pc = crate::prefix::usage();
    let mem_total = sysctl_u64("hw.memsize").unwrap_or(0);
    let mem_free_pct = sysctl_u64("kern.memorystatus_level").unwrap_or(0);
    with(|m| {
        let all: Vec<&Record> = m.history.iter().collect();
        let active: Vec<serde_json::Value> = m.active.iter().map(|a| {
            let el = a.start.elapsed().as_secs_f64();
            let dec_el = a.ttft.map(|t| (el - t).max(1e-6));
            serde_json::json!({"id": a.id, "model": a.model, "prompt": a.prompt, "cached": a.cached, "max_tokens": a.max_tokens, "generated": a.generated,
                "elapsed_s": el, "queue_ms": a.queue_s * 1e3, "ttft_ms": a.ttft.map(|t| t * 1e3),
                "phase": if a.ttft.is_some() { "decode" } else { "prefill" },
                "decode_tps": dec_el.map(|d| a.generated.saturating_sub(1) as f64 / d)})
        }).collect();
        let history: Vec<serde_json::Value> = m.history.iter().map(|r| serde_json::json!({"id": r.id, "model": r.model, "end_ms": r.end_unix_ms as u64,
            "prompt": r.prompt, "cached": r.cached, "completion": r.completion, "queue_ms": r.queue_ms, "ttft_ms": r.ttft_ms,
            "prefill_tps": r.prefill_tps, "decode_tps": r.decode_tps, "tok_per_round": r.tok_per_round, "finish": r.finish,
            "error": r.error, "meta": r.meta.to_json()})).collect();
        let by_model: serde_json::Map<String, serde_json::Value> = m.models.iter().map(|(name, pm)| {
            let recs: Vec<&Record> = all.iter().copied().filter(|r| &r.model == name).collect();
            (name.clone(), serde_json::json!({
                "ctx": pm.ctx, "slots": pm.slots, "last_used_ms": pm.last_used_ms as u64,
                "totals": {"requests": pm.requests, "errors": pm.errors, "prompt_tokens": pm.prompt_tokens, "cached_tokens": pm.cached_tokens,
                           "completion_tokens": pm.completion_tokens,
                           "cache_hit_rate": if pm.prompt_tokens > 0 { pm.cached_tokens as f64 / pm.prompt_tokens as f64 } else { 0.0 }},
                "recent": recent_json(&recs),
                "now": {"active": m.active.iter().filter(|a| &a.model == name).count(), "queued": pm.queued, "busy_60s": busy_frac(&pm.busy),
                        "gen_tps": pm.series.back().map(|p| p.gen_tps).unwrap_or(0.0)},
                "series": series_json(&pm.series),
            }))
        }).collect();
        serde_json::json!({
            "model": m.model, "ctx": m.ctx, "slots": m.slots, "uptime_s": m.start.elapsed().as_secs_f64(),
            "totals": {"requests": m.requests, "errors": m.errors, "prompt_tokens": m.prompt_tokens, "cached_tokens": m.cached_tokens,
                       "completion_tokens": m.completion_tokens,
                       "cache_hit_rate": if m.prompt_tokens > 0 { m.cached_tokens as f64 / m.prompt_tokens as f64 } else { 0.0 }},
            "recent": recent_json(&all),
            "now": {"active": m.active.len(), "queued": m.queued, "busy_60s": busy_frac(&m.busy),
                    "gen_tps": m.series.back().map(|p| p.gen_tps).unwrap_or(0.0)},
            "memory": {"total_bytes": mem_total, "free_pct": mem_free_pct},
            "prefix_cache": pc.map(|(n, b, cap)| serde_json::json!({"entries": n, "bytes": b, "budget": cap})),
            "active": active, "history": history, "by_model": by_model,
            "series_fields": ["t", "gen_tps", "prefill_tps", "active", "queued"], "series": series_json(&m.series),
        })
    }).unwrap_or(serde_json::json!({}))
}

#[cfg(test)]
mod tests {
    use super::*;
    static LOCK: Mutex<()> = Mutex::new(());
    fn info(id: &str, model: &str) -> ReqInfo { ReqInfo { id: id.into(), model: model.into(), meta: Meta { max_tokens: 64, temperature: 0.7, ..Default::default() } } }
    fn stats(n: usize) -> crate::engine::GenStats { crate::engine::GenStats { n, rounds: n / 2 + 1, prefill: 0.5, decode: 0.1 } }

    #[test]
    fn per_model_counters_errors_and_history() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        init("none", 0, 1);
        model_loaded("a", 4096, 2); model_loaded("b", 8192, 1);
        for (id, model) in [("r1", "a"), ("r2", "b"), ("r3", "a")] {
            queued(model); dequeued(model);
            begin(&info(id, model), 100, 0.01);
            first_token(id, 0.2, 40); tokens(id, 10);
            finish(id, &stats(10), 100, 40, 0.2, false);
        }
        failed(&info("r4", "b"), 5000, "400 Bad Request", "prompt too long");
        let s = snapshot();
        assert_eq!(s["totals"]["requests"], 3);
        assert_eq!(s["totals"]["errors"], 1);
        assert_eq!(s["by_model"]["a"]["totals"]["requests"], 2);
        assert_eq!(s["by_model"]["b"]["totals"]["requests"], 1);
        assert_eq!(s["by_model"]["b"]["totals"]["errors"], 1);
        assert_eq!(s["by_model"]["a"]["slots"], 2);
        assert_eq!(s["by_model"]["a"]["totals"]["prompt_tokens"], 200);
        // the failed request is in the log, newest first, with its model and message; it does not count towards the speed percentiles
        let h = s["history"].as_array().unwrap();
        assert_eq!(h[0]["finish"], "error");
        assert_eq!(h[0]["model"], "b");
        assert!(h[0]["error"].as_str().unwrap().contains("prompt too long"));
        assert_eq!(s["recent"]["n"], 3);
        assert_eq!(s["by_model"]["b"]["recent"]["n"], 1);
        assert_eq!(h.iter().filter(|r| r["model"] == "a").count(), 2);
    }

    #[test]
    fn history_is_capped_and_active_requests_are_tracked() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        init("none", 0, 1);
        begin(&info("live", "a"), 10, 0.0);
        assert_eq!(snapshot()["now"]["active"], 1);
        for i in 0..HISTORY + 20 { begin(&info(&format!("x{i}"), "a"), 10, 0.0); finish(&format!("x{i}"), &stats(4), 10, 0, 0.1, false); }
        let s = snapshot();
        assert_eq!(s["history"].as_array().unwrap().len(), HISTORY);
        assert_eq!(s["by_model"]["a"]["totals"]["requests"], (HISTORY + 20) as u64);
        assert_eq!(s["now"]["active"], 1);   // "live" is still running
    }
}
