//! Live server statistics for the dashboard (`GET /metrics`, `/metrics/stream`).
//! One process-wide `Mutex`; every update is O(1) and happens at most once per token, so it never shows up next to a
//! ~6 ms decode round.
use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Instant;

const SERIES: usize = 600; // one point per second: 10 minutes
const HISTORY: usize = 50;

struct Active {
    id: String,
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
}

#[derive(Clone, Copy, Default)]
struct Point { t: f64, gen_tps: f64, prefill_tps: f64, active: usize, queued: usize }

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
}

static M: Mutex<Option<Metrics>> = Mutex::new(None);

fn with<R>(f: impl FnOnce(&mut Metrics) -> R) -> Option<R> { M.lock().ok()?.as_mut().map(f) }

pub fn init(model: &str, ctx: usize, slots: usize) {
    *M.lock().unwrap() = Some(Metrics {
        model: model.into(), ctx, slots, start: Instant::now(), requests: 0, errors: 0, prompt_tokens: 0, cached_tokens: 0,
        completion_tokens: 0, queued: 0, active: vec![], history: VecDeque::new(), series: VecDeque::new(), tok_counter: 0,
        prefill_counter: 0, busy: VecDeque::new(),
    });
}

pub fn queued() { with(|m| m.queued += 1); }
pub fn dequeued() { with(|m| m.queued = m.queued.saturating_sub(1)); }
pub fn failed(id: &str) { with(|m| { m.errors += 1; m.active.retain(|a| a.id != id); }); }

pub fn begin(id: &str, prompt: usize, max_tokens: usize, queue_s: f64) {
    with(|m| m.active.push(Active { id: id.into(), prompt, cached: 0, max_tokens, generated: 0, start: Instant::now(), queue_s, ttft: None }));
}

/// first generated token of request `id`: its prompt is done, so the uncached part counts as prefill throughput now
pub fn first_token(id: &str, ttft: f64, cached: usize) {
    with(|m| if let Some(a) = m.active.iter_mut().find(|a| a.id == id) {
        a.ttft = Some(ttft);
        a.cached = cached.min(a.prompt);
        m.prefill_counter += (a.prompt - a.cached) as u64;
    });
}

pub fn tokens(id: &str, n: usize) { with(|m| { m.tok_counter += n as u64; if let Some(a) = m.active.iter_mut().find(|a| a.id == id) { a.generated += n; } }); }

pub fn finish(id: &str, st: &crate::engine::GenStats, prompt: usize, cached: usize, ttft: f64, length: bool) {
    with(|m| {
        let a = m.active.iter().position(|a| a.id == id).map(|i| m.active.remove(i));
        let queue_s = a.as_ref().map(|a| a.queue_s).unwrap_or(0.0);
        m.requests += 1;
        m.prompt_tokens += prompt as u64;
        m.cached_tokens += cached.min(prompt) as u64;
        m.completion_tokens += st.n as u64;
        let rec = Record {
            id: a.map(|a| a.id).unwrap_or_default(),
            end_unix_ms: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0),
            prompt, cached: cached.min(prompt), completion: st.n, queue_ms: queue_s * 1e3, ttft_ms: ttft * 1e3,
            prefill_tps: (prompt - cached.min(prompt)) as f64 / st.prefill.max(1e-9),
            decode_tps: st.n as f64 / st.decode.max(1e-9),
            tok_per_round: st.n as f64 / st.rounds.max(1) as f64,
            finish: if length { "length" } else { "stop" },
        };
        m.history.push_front(rec);
        m.history.truncate(HISTORY);
    });
}

/// 1 Hz: turn the token counters into a time series point.
pub fn sampler() {
    let mut last = (0u64, 0u64);
    loop {
        std::thread::sleep(std::time::Duration::from_secs(1));
        with(|m| {
            let p = Point {
                t: m.start.elapsed().as_secs_f64(),
                gen_tps: (m.tok_counter - last.0) as f64,
                prefill_tps: (m.prefill_counter - last.1) as f64,
                active: m.active.len(),
                queued: m.queued,
            };
            last = (m.tok_counter, m.prefill_counter);
            m.series.push_back(p);
            while m.series.len() > SERIES { m.series.pop_front(); }
            m.busy.push_back(!m.active.is_empty());
            while m.busy.len() > 60 { m.busy.pop_front(); }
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

pub fn snapshot() -> serde_json::Value {
    let pc = crate::prefix::usage();
    let mem_total = sysctl_u64("hw.memsize").unwrap_or(0);
    let mem_free_pct = sysctl_u64("kern.memorystatus_level").unwrap_or(0);
    with(|m| {
        let recent: Vec<&Record> = m.history.iter().take(20).collect();
        let mut ttft: Vec<f64> = recent.iter().map(|r| r.ttft_ms).collect();
        let mut dec: Vec<f64> = recent.iter().filter(|r| r.completion > 8).map(|r| r.decode_tps).collect();
        let mut pf: Vec<f64> = recent.iter().filter(|r| r.prompt - r.cached >= 256).map(|r| r.prefill_tps).collect();
        let mut tpr: Vec<f64> = recent.iter().filter(|r| r.completion > 8).map(|r| r.tok_per_round).collect();
        let busy = if m.busy.is_empty() { 0.0 } else { m.busy.iter().filter(|b| **b).count() as f64 / m.busy.len() as f64 };
        let active: Vec<serde_json::Value> = m.active.iter().map(|a| {
            let el = a.start.elapsed().as_secs_f64();
            let dec_el = a.ttft.map(|t| (el - t).max(1e-6));
            serde_json::json!({"id": a.id, "prompt": a.prompt, "cached": a.cached, "max_tokens": a.max_tokens, "generated": a.generated,
                "elapsed_s": el, "queue_ms": a.queue_s * 1e3, "ttft_ms": a.ttft.map(|t| t * 1e3),
                "phase": if a.ttft.is_some() { "decode" } else { "prefill" },
                "decode_tps": dec_el.map(|d| a.generated.saturating_sub(1) as f64 / d)})
        }).collect();
        let history: Vec<serde_json::Value> = m.history.iter().map(|r| serde_json::json!({"id": r.id, "end_ms": r.end_unix_ms as u64,
            "prompt": r.prompt, "cached": r.cached, "completion": r.completion, "queue_ms": r.queue_ms, "ttft_ms": r.ttft_ms,
            "prefill_tps": r.prefill_tps, "decode_tps": r.decode_tps, "tok_per_round": r.tok_per_round, "finish": r.finish})).collect();
        let series: Vec<serde_json::Value> = m.series.iter().map(|p| serde_json::json!([ (p.t * 10.0).round() / 10.0, p.gen_tps, p.prefill_tps, p.active, p.queued ])).collect();
        serde_json::json!({
            "model": m.model, "ctx": m.ctx, "slots": m.slots, "uptime_s": m.start.elapsed().as_secs_f64(),
            "totals": {"requests": m.requests, "errors": m.errors, "prompt_tokens": m.prompt_tokens, "cached_tokens": m.cached_tokens,
                       "completion_tokens": m.completion_tokens,
                       "cache_hit_rate": if m.prompt_tokens > 0 { m.cached_tokens as f64 / m.prompt_tokens as f64 } else { 0.0 }},
            "recent": {"n": recent.len(), "ttft_p50_ms": pct(&mut ttft.clone(), 0.5), "ttft_p95_ms": pct(&mut ttft, 0.95),
                       "decode_tps_p50": pct(&mut dec, 0.5), "prefill_tps_p50": pct(&mut pf, 0.5), "tok_per_round_p50": pct(&mut tpr, 0.5)},
            "now": {"active": m.active.len(), "queued": m.queued, "busy_60s": busy,
                    "gen_tps": m.series.back().map(|p| p.gen_tps).unwrap_or(0.0)},
            "memory": {"total_bytes": mem_total, "free_pct": mem_free_pct},
            "prefix_cache": pc.map(|(n, b, cap)| serde_json::json!({"entries": n, "bytes": b, "budget": cap})),
            "active": active, "history": history,
            "series_fields": ["t", "gen_tps", "prefill_tps", "active", "queued"], "series": series,
        })
    }).unwrap_or(serde_json::json!({}))
}
