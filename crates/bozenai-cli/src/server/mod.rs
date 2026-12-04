//! `bozenai serve`: OpenAI-compatible HTTP server plus a live statistics dashboard.
//!
//! Threads: one acceptor, one handler thread per connection (HTTP parsing, SSE writing, UTF-8 / reasoning split) and
//! the engine thread (the caller's thread, which owns the Metal engine). Handlers hand requests to the engine thread
//! over a channel; queued requests wait there instead of in the TCP backlog. With one sequence slot the engine runs
//! jobs FIFO, which is exactly the old one-request-at-a-time behaviour.
//!
//! Endpoints: `GET /v1/models`, `POST /v1/chat/completions`, `GET /` + `/dashboard` (HTML), `GET /metrics` (JSON),
//! `GET /metrics/stream` (SSE, 1 Hz).

pub mod embed;
pub mod metrics;

use crate::{config, engine, reasoning, tokenizer};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::{mpsc, Arc};
use std::time::Instant;

const DASHBOARD: &str = include_str!("dashboard.html");
/// Request bodies above this are refused (base64 images in later versions are capped separately).
const MAX_BODY: usize = 64 << 20;

/// One chat request, rendered and tokenized on the engine thread.
pub struct Job {
    pub msgs: Vec<(String, String)>,
    pub think: bool,
    pub effort: tokenizer::Effort,
    pub max_tokens: usize,
    pub sampling: Option<engine::Sampling>,
    /// preprocessed images, in prompt order (their placeholders are already in `msgs`)
    pub images: Vec<crate::vision::VImage>,
    pub arrived: Instant,
    pub id: String,
    pub reply: mpsc::Sender<Event>,
}

pub enum Event {
    /// prompt accepted: token count, and whether the rendered prompt already opened a reasoning block
    Started { prompt_tokens: usize, open: bool, chan: bool },
    Token(u32),
    Done(engine::GenStats),
    Error(&'static str, String),
}

struct Shared {
    tx: mpsc::Sender<Job>,
    tk: Arc<tokenizer::Tokenizer>,
    mname: String,
    def_max_tokens: usize,
    def_temp: f32,
    def_top_p: f32,
    def_top_k: u32,
    thinking: bool,
    format: reasoning::Format,
    /// image preprocessing of this model (None: text-only model)
    vcfg: Option<crate::vision::VisionCfg>,
    /// the chat template renders tool declarations / calls / results (Inkling 2)
    tool_fmt: Option<crate::chat::ToolFmt>,
}

pub fn serve(a: &[String]) -> Result<(), String> {
    let model = config::resolve_model(a)?;
    if matches!(config::arch(&model), Some((config::Arch::EmbeddingGemma2, _))) { return embed::serve(a, &model); }
    let port: u16 = config::opt_parse(a, "--port", "serve", "port", 8080)?;
    let host: String = config::opt(a, "--host", "serve", "host").unwrap_or("127.0.0.1".into());
    let conc: usize = config::opt_parse(a, "--concurrency", "serve", "concurrency", 1)?;
    // with --concurrency N, --ctx is the capacity of EACH sequence slot (KV + state memory scales with N x ctx)
    let ctx: usize = if conc > 1 { config::opt_parse(a, "--ctx", "serve", "slot_ctx", 65536)? } else { config::opt_parse(a, "--ctx", "serve", "ctx", 524288)? };
    let def_max_tokens: usize = config::opt_parse(a, "--max-tokens", "serve", "max_tokens", 1024)?;
    let thinking = config::flag(a, "--think", "--no-think", "serve", "thinking", false);
    let format = reasoning::Format::parse(&config::opt(a, "--reasoning-format", "serve", "reasoning_format").unwrap_or_else(|| "separate".into()))?;
    let so = crate::sampling_opts(a, "serve")?;
    let (def_temp, def_top_p, def_top_k) = (so.0, so.1, so.2 as u32);
    let dev = metal_rt::Device::new()?;
    let tk = Arc::new(tokenizer::Tokenizer::load(&model)?);
    let mname = model.file_name().and_then(|x| x.to_str()).unwrap_or("bozenai").to_string();
    let mut engine = engine::load(&model, &dev, ctx)?;
    engine.warmup(&tk, ctx, thinking, tokenizer::Effort::Xhigh, true)?;
    engine.enable_prefix();
    if conc > 1 {
        engine.enable_concurrency(conc, ctx)?;
        eprintln!("concurrency: {conc} sequence slots of {ctx} tokens each (batched kernel set)");
    }
    let listener = std::net::TcpListener::bind((host.as_str(), port)).map_err(|e| format!("bind {host}:{port}: {e}"))?;
    metrics::init(&mname, ctx, conc.max(1));
    eprintln!("listening on http://{host}:{port}/v1  (model {mname}, ctx {ctx}, thinking {}, defaults: temperature {def_temp}, top_p {def_top_p}, top_k {def_top_k})", if thinking { "on" } else { "off" });
    eprintln!("dashboard:    http://{host}:{port}/");
    let (tx, rx) = mpsc::channel::<Job>();
    let vcfg = engine.image_token().map(|_| crate::vision::VisionCfg::load(&model));
    if vcfg.is_some() { eprintln!("vision: image inputs accepted (image_url data URIs; the vision tower loads on the first image)"); }
    let tool_fmt = match config::arch(&model) {
        Some((config::Arch::Inkling2, _)) => Some(crate::chat::ToolFmt::Inkling),
        Some((config::Arch::Qwen | config::Arch::Qwen4Moe | config::Arch::Qwen35, _)) => Some(crate::chat::ToolFmt::QwenXml),
        _ => None,
    };
    let shared = Arc::new(Shared { tx, tk: tk.clone(), mname, def_max_tokens, def_temp, def_top_p, def_top_k, thinking, format, vcfg, tool_fmt });
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(s) = conn else { continue };
            let _ = s.set_nodelay(true);
            let sh = shared.clone();
            std::thread::spawn(move || handle(s, &sh));
        }
    });
    std::thread::spawn(metrics::sampler);
    if conc > 1 { return batch_loop(engine.as_mut(), &tk, ctx, rx); }
    // engine thread: FIFO over the job queue
    while let Ok(job) = rx.recv() {
        metrics::dequeued();
        run_job(engine.as_mut(), &tk, ctx, job);
    }
    Ok(())
}

/// A request running in a concurrency slot.
struct Live { job: Job, slot: usize, prompt: usize, n: usize, started: Instant, first: Option<f64>, prefill: f64, cached: usize }

/// Engine thread with `--concurrency`: admit queued requests into free slots, advance all running sequences together.
fn batch_loop(engine: &mut dyn engine::Engine, tk: &tokenizer::Tokenizer, ctx: usize, rx: mpsc::Receiver<Job>) -> Result<(), String> {
    let mut live: Vec<Live> = Vec::new();
    let finish = |l: Live| {
        let dec = l.first.map(|f| l.started.elapsed().as_secs_f64() - f).unwrap_or(0.0);
        let st = engine::GenStats { n: l.n, rounds: 0, prefill: l.prefill, decode: dec };
        metrics::finish(&l.job.id, &st, l.prompt, l.cached, l.first.unwrap_or(l.prefill), l.n >= l.job.max_tokens);
        eprintln!("{} (slot {})", st.line(l.prompt), l.slot);
        let _ = l.job.reply.send(Event::Done(st));
    };
    let dispatch = |live: &mut Vec<Live>, outs: Vec<engine::SlotOut>| {
        for o in outs {
            let Some(i) = live.iter().position(|l| l.slot == o.slot) else { continue };
            let l = &mut live[i];
            if !o.toks.is_empty() { metrics::tokens(&l.job.id, o.toks.len()); }
            for t in o.toks { l.n += 1; let _ = l.job.reply.send(Event::Token(t)); }
            if o.done { finish(live.remove(i)); }
        }
    };
    // Chunked admission: a new prompt is prefilled in slices while other sequences are decoding, with a decode step between slices,
    // so a long prompt no longer freezes the running requests. The slice size adapts to the measured prefill rate so every slice
    // takes about BOZEN_ADMIT_SLICE_MS (default 500 ms: the longest pause a decoding request sees is about that plus one decode
    // step); BOZEN_ADMIT_ROWS fixes it instead. With nothing else running the prompt is prefilled in one go exactly as before.
    let fixed_rows: Option<usize> = std::env::var("BOZEN_ADMIT_ROWS").ok().and_then(|v| v.parse().ok()).map(|r: usize| r.max(64));
    let slice_ms: f64 = std::env::var("BOZEN_ADMIT_SLICE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(500.0);
    let admit_ms: u128 = std::env::var("BOZEN_ADMIT_DECODE_MS").ok().and_then(|v| v.parse().ok()).unwrap_or(20);
    let mut admit_rows: usize = fixed_rows.unwrap_or(2048);
    let chunked = engine.batch_chunked_admit();
    struct Admitting { job: Job, prompt: usize, started: Instant }
    let mut admitting: Option<Admitting> = None;
    // a prompt is fully prefilled: first token out, the request joins the running set
    let complete = |live: &mut Vec<Live>, job: Job, slot: usize, first: Option<u32>, prompt: usize, started: Instant| {
        let prefill = started.elapsed().as_secs_f64();
        let cached = engine::LAST_CACHED.load(std::sync::atomic::Ordering::Relaxed);
        let mut l = Live { job, slot, prompt, n: 0, started, first: None, prefill, cached };
        match first {
            Some(t) => {
                l.first = Some(prefill);
                metrics::first_token(&l.job.id, prefill, cached);
                metrics::tokens(&l.job.id, 1);
                l.n = 1; let _ = l.job.reply.send(Event::Token(t));
                if l.n >= l.job.max_tokens { finish(l); } else { live.push(l); }
            }
            None => finish(l),
        }
    };
    let fail = |job: &Job, e: String| { eprintln!("admission error: {e}"); metrics::failed(&job.id); let _ = job.reply.send(Event::Error("500 Internal Server Error", e)); };
    loop {
        // 1. start admitting the next queued request (block only when nothing is running or being admitted)
        if admitting.is_none() && engine.batch_has_free() {
            let next = if live.is_empty() { match rx.recv() { Ok(j) => Some(j), Err(_) => return Ok(()) } } else { rx.try_recv().ok() };
            if let Some(mut job) = next {
                metrics::dequeued();
                let refs: Vec<(&str, &str)> = job.msgs.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
                let prompt = engine.render(&refs, job.think, job.effort);
                let open = reasoning::prompt_opens_thinking(&prompt);
                let chan = reasoning::prompt_uses_channels(&prompt);
                let mut ids = tk.encode(&prompt);
                let mut bad = None;
                if !job.images.is_empty() {
                    // each image placeholder becomes the image's pad tokens (as on the single-sequence path)
                    let pad = engine.image_token().unwrap_or(u32::MAX);
                    match crate::vision::expand_pads(&ids, pad, &job.images.iter().map(|i| i.n_tokens).collect::<Vec<_>>()) {
                        Ok(x) => ids = x,
                        Err(e) => bad = Some(e),
                    }
                }
                if bad.is_none() && ids.len() + job.max_tokens + 64 > ctx {
                    bad = Some(format!("prompt of {} tokens plus max_tokens exceeds the per-slot context of {ctx}", ids.len()));
                }
                if let Some(e) = bad { let _ = job.reply.send(Event::Error("400 Bad Request", e)); metrics::failed(&job.id); continue; }
                let _ = job.reply.send(Event::Started { prompt_tokens: ids.len(), open, chan });
                let started = Instant::now();
                metrics::begin(&job.id, ids.len(), job.max_tokens, started.duration_since(job.arrived).as_secs_f64());
                engine::LAST_CACHED.store(0, std::sync::atomic::Ordering::Relaxed);
                let images = std::mem::take(&mut job.images);
                if chunked {
                    match engine.batch_admit_begin(&ids, &images, job.max_tokens, job.sampling) {
                        Ok(outs) => { dispatch(&mut live, outs); admitting = Some(Admitting { job, prompt: ids.len(), started }); }
                        Err(e) => fail(&job, e),
                    }
                } else {
                    let admitted = if images.is_empty() { engine.batch_admit(&ids, job.max_tokens, job.sampling) }
                                   else { engine.batch_admit_vision(&ids, &images, job.max_tokens, job.sampling) };
                    match admitted {
                        Ok((slot, first, outs)) => { dispatch(&mut live, outs); complete(&mut live, job, slot, first, ids.len(), started); }
                        Err(e) => fail(&job, e),
                    }
                }
            }
        }
        // 2. prefill the next slice of the request being admitted (everything at once when nothing else is running)
        if admitting.is_some() {
            let rows = if live.is_empty() { usize::MAX } else { admit_rows };
            let ts = Instant::now();
            match engine.batch_admit_advance(rows) {
                Ok(p) => {
                    if rows != usize::MAX && p.done.is_none() && fixed_rows.is_none() {
                        // aim the next slice at `slice_ms`; smoothed, 256..8192 rows
                        let rate = rows as f64 / ts.elapsed().as_secs_f64().max(1e-3);
                        let want = (rate * slice_ms / 1e3).clamp(256.0, 8192.0);
                        admit_rows = ((admit_rows as f64 * 0.5 + want * 0.5) as usize) / 64 * 64;
                    }
                    dispatch(&mut live, p.outs);
                    if let Some((slot, first)) = p.done {
                        let a = admitting.take().unwrap();
                        complete(&mut live, a.job, slot, first, a.prompt, a.started);
                    }
                }
                Err(e) => { let a = admitting.take().unwrap(); fail(&a.job, e); }
            }
        }
        // 3. decode: one step, or - while a prompt is being admitted - steps for `admit_ms` before the next prefill slice
        if live.is_empty() { continue; }
        let t0 = Instant::now();
        loop {
            match engine.batch_step() {
                Ok(outs) => dispatch(&mut live, outs),
                Err(e) => {
                    eprintln!("batched step error: {e}");
                    for l in live.drain(..) { metrics::failed(&l.job.id); let _ = l.job.reply.send(Event::Error("500 Internal Server Error", e.clone())); }
                    return Err(e);
                }
            }
            if admitting.is_none() || live.is_empty() || t0.elapsed().as_millis() >= admit_ms { break; }
        }
    }
}

fn run_job(engine: &mut dyn engine::Engine, tk: &tokenizer::Tokenizer, ctx: usize, mut job: Job) {
    let refs: Vec<(&str, &str)> = job.msgs.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
    let prompt = engine.render(&refs, job.think, job.effort);
    if let Ok(path) = std::env::var("BOZEN_DUMP_PROMPT") { std::fs::write(path, &prompt).ok(); }   // dev: the rendered prompt
    let open = reasoning::prompt_opens_thinking(&prompt);
    let chan = reasoning::prompt_uses_channels(&prompt);
    let mut ids = tk.encode(&prompt);
    if !job.images.is_empty() {
        let pad = engine.image_token().unwrap_or(u32::MAX);
        match crate::vision::expand_pads(&ids, pad, &job.images.iter().map(|i| i.n_tokens).collect::<Vec<_>>()) {
            Ok(x) => ids = x,
            Err(e) => { let _ = job.reply.send(Event::Error("400 Bad Request", e)); metrics::failed(&job.id); return; }
        }
    }
    if ids.len() + job.max_tokens + 64 > ctx {
        let _ = job.reply.send(Event::Error("400 Bad Request", format!("prompt of {} tokens plus max_tokens exceeds the context of {ctx}", ids.len())));
        metrics::failed(&job.id);
        return;
    }
    let _ = job.reply.send(Event::Started { prompt_tokens: ids.len(), open, chan });
    let started = Instant::now();
    metrics::begin(&job.id, ids.len(), job.max_tokens, started.duration_since(job.arrived).as_secs_f64());
    engine::LAST_CACHED.store(0, std::sync::atomic::Ordering::Relaxed);
    let mut first: Option<f64> = None;
    let req = engine::GenReq { ids: &ids, max_tokens: job.max_tokens, ctx, sampling: job.sampling };
    let images = std::mem::take(&mut job.images);
    let mut on_tok = |tid: u32| {
        if first.is_none() {
            let t = started.elapsed().as_secs_f64();
            first = Some(t);
            metrics::first_token(&job.id, t, engine::LAST_CACHED.load(std::sync::atomic::Ordering::Relaxed));
        }
        metrics::tokens(&job.id, 1);
        let _ = job.reply.send(Event::Token(tid));
    };
    let res = if images.is_empty() { engine.generate(req, &mut on_tok) } else { engine.generate_vision(req, &images, &mut on_tok) };
    match res {
        Ok(stats) => {
            let cached = engine::LAST_CACHED.load(std::sync::atomic::Ordering::Relaxed);
            metrics::finish(&job.id, &stats, ids.len(), cached, first.unwrap_or(stats.prefill), stats.n >= job.max_tokens);
            eprintln!("{}", stats.line(ids.len()));
            let _ = job.reply.send(Event::Done(stats));
        }
        Err(e) => {
            eprintln!("generation error: {e}");
            metrics::failed(&job.id);
            let _ = job.reply.send(Event::Error("500 Internal Server Error", e));
        }
    }
}

pub(crate) fn reply(s: &mut TcpStream, code: &str, ctype: &str, body: &str) {
    let _ = send(s, &format!("HTTP/1.1 {code}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n{body}", body.len()));
}

/// One write + flush per message, so each SSE event goes out as a single TCP segment.
pub(crate) fn send(s: &mut TcpStream, text: &str) -> bool { s.write_all(text.as_bytes()).is_ok() && s.flush().is_ok() }

pub(crate) fn err_json(msg: &str) -> String { serde_json::json!({"error": {"message": msg}}).to_string() }

/// Read one HTTP request: (method, path with query, body). Refuses oversized bodies (413) and malformed heads.
fn read_request(s: &mut TcpStream) -> Option<(String, String, String)> {
    let mut buf: Vec<u8> = Vec::new();
    let mut tmp = [0u8; 65536];
    let hdr_end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") { break i + 4; }
        match s.read(&mut tmp) { Ok(0) | Err(_) => break 0, Ok(n) => buf.extend_from_slice(&tmp[..n]) }
        if buf.len() > 1 << 20 { break 0; }
    };
    if hdr_end == 0 { return None; }
    let head = String::from_utf8_lossy(&buf[..hdr_end]).to_string();
    let mut lines = head.lines();
    let first = lines.next().unwrap_or("").to_string();
    let clen: usize = lines.filter_map(|l| { let (n, v) = l.split_once(':')?; if n.eq_ignore_ascii_case("content-length") { v.trim().parse().ok() } else { None } }).next().unwrap_or(0);
    if clen > MAX_BODY { reply(s, "413 Payload Too Large", "application/json", &err_json("request body too large")); return None; }
    while buf.len() < hdr_end + clen { match s.read(&mut tmp) { Ok(0) | Err(_) => break, Ok(n) => buf.extend_from_slice(&tmp[..n]) } }
    let body = String::from_utf8_lossy(&buf[hdr_end..]).to_string();
    let mut parts = first.split_whitespace();
    Some((parts.next().unwrap_or("").to_string(), parts.next().unwrap_or("").to_string(), body))
}

fn handle(mut s: TcpStream, sh: &Shared) {
    let Some((method, path, body)) = read_request(&mut s) else { return };
    let (method, path) = (method.as_str(), path.as_str());
    let path_only = path.split('?').next().unwrap_or("");
    match (method, path_only) {
        ("GET", "/") | ("GET", "/dashboard") | ("GET", "/dashboard/") => reply(&mut s, "200 OK", "text/html; charset=utf-8", DASHBOARD),
        ("GET", "/metrics") => reply(&mut s, "200 OK", "application/json", &metrics::snapshot().to_string()),
        ("GET", "/metrics/stream") => {
            if !send(&mut s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n") { return; }
            loop {
                if !send(&mut s, &format!("data: {}\n\n", metrics::snapshot())) { return; }
                std::thread::sleep(std::time::Duration::from_millis(1000));
            }
        }
        ("GET", p) if p.starts_with("/v1/models") => reply(&mut s, "200 OK", "application/json",
            &serde_json::json!({"object": "list", "data": [{"id": sh.mname, "object": "model", "owned_by": "bozenai"}]}).to_string()),
        ("POST", p) if p.starts_with("/v1/chat/completions") => chat(s, sh, &body),
        _ => reply(&mut s, "404 Not Found", "application/json", &err_json("not found")),
    }
}

fn chat(mut s: TcpStream, sh: &Shared, body: &str) {
    let Ok(req) = serde_json::from_str::<serde_json::Value>(body) else { reply(&mut s, "400 Bad Request", "application/json", &err_json("invalid JSON")); return };
    let mut msgs: Vec<(String, String)> = Vec::new();
    let mut images: Vec<crate::vision::VImage> = Vec::new();
    use crate::chat::{sorted, ToolFmt, CALL, REASON, SEP, TOOLS_ROLE};
    let tools_ok = sh.tool_fmt.is_some();
    let req_tools: Vec<serde_json::Value> = req["tools"].as_array().cloned().unwrap_or_default();
    if !req_tools.is_empty() {
        let specs: Vec<serde_json::Value> = match sh.tool_fmt {
            None => { reply(&mut s, "400 Bad Request", "application/json", &err_json("tool calling is not supported for this model")); return; }
            // Inkling: {description, name, parameters, type}, keys sorted (rendered compact)
            Some(ToolFmt::Inkling) => req_tools.iter().map(|t| {
                let f = if t["function"].is_object() { &t["function"] } else { t };
                sorted(&serde_json::json!({"description": f["description"].as_str().unwrap_or(""), "name": f["name"].as_str().unwrap_or(""),
                                   "parameters": if f["parameters"].is_object() { f["parameters"].clone() } else { serde_json::json!({}) },
                                   "type": t["type"].as_str().unwrap_or("function")}))
            }).collect(),
            // Qwen: each tool object as sent (key order kept; the template prints it with tojson)
            Some(ToolFmt::QwenXml) => req_tools.clone(),
        };
        msgs.push((TOOLS_ROLE.into(), serde_json::to_string(&specs).unwrap()));
    }
    let all_msgs = req["messages"].as_array().cloned().unwrap_or_default();
    for mm in all_msgs.iter().cloned() {
        let mut role = match mm["role"].as_str().unwrap_or("user") { "developer" => "system", r => r }.to_string();
        if role == "tool" && tools_ok {
            // the tool's name: the message's own, or the assistant call it answers
            let name = mm["name"].as_str().map(str::to_string).or_else(|| {
                let id = mm["tool_call_id"].as_str()?;
                all_msgs.iter().filter_map(|m| m["tool_calls"].as_array()).flatten()
                    .find(|tc| tc["id"].as_str() == Some(id)).and_then(|tc| tc["function"]["name"].as_str()).map(str::to_string)
            });
            if let Some(n) = name { role = format!("tool:{n}"); }
        }
        let content = match &mm["content"] {
            serde_json::Value::String(t) => t.clone(),
            serde_json::Value::Array(parts) => {
                let mut c = String::new();
                for p in parts {
                    if let Some(t) = p["text"].as_str() { c.push_str(t); continue; }
                    // OpenAI {"type":"image_url","image_url":{"url":"data:..."}} (or a bare string), Anthropic {"type":"image","source":{"type":"base64","data":..}}
                    let bytes = match p["type"].as_str() {
                        Some("image_url") | Some("input_image") => {
                            let url = p["image_url"]["url"].as_str().or(p["image_url"].as_str()).unwrap_or("");
                            crate::vision::data_uri(url)
                        }
                        Some("image") => match p["source"]["data"].as_str() { Some(d) => crate::vision::base64(d), None => Err("image part without base64 data".into()) },
                        _ => continue,
                    };
                    let Some(vcfg) = sh.vcfg.as_ref() else { reply(&mut s, "400 Bad Request", "application/json", &err_json("this model does not accept images")); return };
                    if role == "system" { reply(&mut s, "400 Bad Request", "application/json", &err_json("images are not allowed in system messages")); return; }
                    match bytes.and_then(|b| crate::vision::preprocess(&b, vcfg)) {
                        Ok(im) => { images.push(im); c.push_str(vcfg.image_text()); }
                        Err(e) => { reply(&mut s, "400 Bad Request", "application/json", &err_json(&e)); return; }
                    }
                }
                c
            }
            _ => String::new(),
        };
        let mut content = content;
        if role == "assistant" && tools_ok {
            // prior assistant turns: reasoning first, then the text, then the calls (the template's order)
            if let Some(r) = mm["reasoning_content"].as_str().filter(|r| !r.is_empty()) { content = format!("{REASON}{r}{REASON}{content}"); }
            for tc in mm["tool_calls"].as_array().cloned().unwrap_or_default() {
                let f = &tc["function"];
                let name = f["name"].as_str().unwrap_or("");
                let args = match &f["arguments"] {
                    serde_json::Value::String(a) => match serde_json::from_str::<serde_json::Value>(a) { Ok(v) if v.is_object() => v, _ => {
                        reply(&mut s, "400 Bad Request", "application/json", &err_json("tool call arguments must be a JSON object")); return; } },
                    v if v.is_object() => v.clone(),
                    _ => serde_json::json!({}),
                };
                let args = if sh.tool_fmt == Some(ToolFmt::Inkling) { sorted(&args) } else { args };
                content.push(CALL); content.push_str(name); content.push(SEP); content.push_str(&serde_json::to_string(&args).unwrap()); content.push(CALL);
            }
        }
        msgs.push((role, content));
    }
    if msgs.is_empty() { reply(&mut s, "400 Bad Request", "application/json", &err_json("messages required")); return; }
    let max_tokens = req["max_completion_tokens"].as_u64().or(req["max_tokens"].as_u64()).unwrap_or(sh.def_max_tokens as u64) as usize;
    let stream = req["stream"].as_bool().unwrap_or(false);
    let temp = req["temperature"].as_f64().unwrap_or(sh.def_temp as f64) as f32;
    let top_p = req["top_p"].as_f64().unwrap_or(sh.def_top_p as f64) as f32;
    let top_k = req["top_k"].as_u64().map(|x| x as u32).unwrap_or(sh.def_top_k);
    let seed = req["seed"].as_u64().map(|x| x as u32).unwrap_or_else(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.subsec_nanos()).unwrap_or(1));
    let sampling = if temp > 0.0 && top_k != 1 { Some((temp, top_p.clamp(0.0, 1.0), if top_k == 0 { 64 } else { top_k.min(64) }, seed)) } else { None };
    let mut think = req["chat_template_kwargs"]["enable_thinking"].as_bool().or(req["enable_thinking"].as_bool()).unwrap_or(sh.thinking);
    // reasoning_effort (OpenAI style, or in chat_template_kwargs): none / minimal / low / medium / high / xhigh / max
    let mut effort = tokenizer::Effort::Xhigh;
    if let Some(v) = req["reasoning_effort"].as_str().or(req["chat_template_kwargs"]["reasoning_effort"].as_str()) {
        match tokenizer::Effort::parse(v) {
            Some((t, e)) => { think = t; effort = e; }
            None => { reply(&mut s, "400 Bad Request", "application/json", &err_json(&format!("unknown reasoning_effort {v:?}"))); return; }
        }
    }
    let id = format!("chatcmpl-{:x}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0));
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let (rtx, rrx) = mpsc::channel::<Event>();
    metrics::queued();
    if sh.tx.send(Job { msgs, think, effort, max_tokens, sampling, images, arrived: Instant::now(), id: id.clone(), reply: rtx }).is_err() {
        reply(&mut s, "503 Service Unavailable", "application/json", &err_json("engine stopped")); return;
    }
    let (prompt_tokens, open, chan) = match rrx.recv() {
        Ok(Event::Started { prompt_tokens, open, chan }) => (prompt_tokens, open, chan),
        Ok(Event::Error(code, m)) => { reply(&mut s, code, "application/json", &err_json(&m)); return; }
        _ => { reply(&mut s, "500 Internal Server Error", "application/json", &err_json("engine error")); return; }
    };
    let mname = &sh.mname;
    let chunk = |delta: serde_json::Value, fin: serde_json::Value| serde_json::json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": mname, "choices": [{"index": 0, "delta": delta, "finish_reason": fin}]});
    let mut alive = true;
    if stream {
        alive = send(&mut s, &format!("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\ndata: {}\n\n", chunk(serde_json::json!({"role": "assistant", "content": ""}), serde_json::Value::Null)));
    }
    let mut utf8 = tokenizer::Utf8Stream::default();
    let inline = sh.format == reasoning::Format::Inline;
    let mut splitter = reasoning::Splitter::new(open, chan, inline);
    let xml_tools = sh.tool_fmt == Some(crate::chat::ToolFmt::QwenXml) && !req_tools.is_empty();
    if xml_tools { splitter = splitter.with_xml_tools(); }
    let open = open || chan;
    let mut text = String::new();
    let mut thought = String::new();
    let mut emit = |reason: bool, piece: &str| {
        if stream {
            if !alive { return; }
            let delta = if reason { serde_json::json!({"reasoning_content": piece}) } else { serde_json::json!({"content": piece}) };
            alive = send(&mut s, &format!("data: {}\n\n", chunk(delta, serde_json::Value::Null)));
        } else if reason { thought.push_str(piece); } else { text.push_str(piece); }
    };
    if inline && open && !chan { emit(false, "<think>\n"); }
    let stats = loop {
        // while the engine prefills a long prompt no token arrives for seconds: send an empty-content chunk once a second so the
        // client (and any proxy) sees a live stream instead of silence
        let ev = match rrx.recv_timeout(std::time::Duration::from_millis(1000)) {
            Ok(ev) => ev,
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if stream { emit(false, ""); }   // an empty content delta
                continue;
            }
            Err(_) => return,
        };
        match ev {
            Event::Token(tid) => {
                let bytes = sh.tk.token_bytes(tid);
                splitter.token(bytes.len());
                utf8.push(&bytes, |piece| {
                    // Qwen inline: the raw text already carries <think>; Inkling: the splitter strips markers
                    if inline && !chan { emit(false, piece); }
                    splitter.push(piece, |r, t| { if !inline || chan { emit(r, t); } });
                });
            }
            Event::Done(st) => break st,
            Event::Error(code, m) => { if !stream { reply(&mut s, code, "application/json", &err_json(&m)); } return; }
            _ => return,
        }
    };
    let n = stats.n;
    let mut fin = if n >= max_tokens { "length" } else { "stop" };
    splitter.finish(fin == "length", |r, t| { if !inline || chan { emit(r, t); } });
    // tool calls: payload {"name":..,"args":{..}} -> OpenAI function calls, arguments as a JSON string; Qwen XML values
    // are raw strings, typed from the declared parameter schema
    let calls: Vec<serde_json::Value> = splitter.tool_calls().iter().enumerate().map(|(i, (hname, payload))| {
        let mut v: serde_json::Value = serde_json::from_str(payload).unwrap_or(serde_json::Value::Null);
        let name = v["name"].as_str().map(str::to_string).unwrap_or_else(|| hname.clone());
        if xml_tools {
            let props = req_tools.iter().map(|t| if t["function"].is_object() { &t["function"] } else { t })
                .find(|f| f["name"].as_str() == Some(&name)).map(|f| f["parameters"]["properties"].clone()).unwrap_or_default();
            if let Some(m) = v["args"].as_object_mut() {
                for (k, x) in m.iter_mut() { if let Some(raw) = x.as_str().map(str::to_string) { *x = crate::chat::convert_param(&raw, props.get(k.as_str())); } }
            }
        }
        let args = if v["args"].is_object() { serde_json::to_string(&v["args"]).unwrap() } else { payload.clone() };
        serde_json::json!({"index": i, "id": format!("call_{}_{i}", &id[id.len().saturating_sub(12)..]), "type": "function", "function": {"name": name, "arguments": args}})
    }).collect();
    if !calls.is_empty() {
        fin = "tool_calls";
        if stream && alive {
            alive = send(&mut s, &format!("data: {}\n\n", chunk(serde_json::json!({"tool_calls": calls}), serde_json::Value::Null)));
        }
    }
    let usage = serde_json::json!({"prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n,
        "completion_tokens_details": {"reasoning_tokens": splitter.reasoning_tokens()}});
    if stream {
        let mut last = chunk(serde_json::json!({}), serde_json::json!(fin));
        last["usage"] = usage;
        let _ = send(&mut s, &format!("data: {}\n\ndata: [DONE]\n\n", last));
    } else {
        let mut message = serde_json::json!({"role": "assistant", "content": text});
        if !calls.is_empty() {
            message["tool_calls"] = serde_json::Value::Array(calls.iter().map(|c| { let mut c = c.clone(); c.as_object_mut().unwrap().remove("index"); c }).collect());
            if message["content"].as_str() == Some("") { message["content"] = serde_json::Value::Null; }
        }
        if !inline && open { message["reasoning_content"] = thought.into(); }
        let body = serde_json::json!({"id": id, "object": "chat.completion", "created": created, "model": mname,
            "choices": [{"index": 0, "message": message, "finish_reason": fin}], "usage": usage});
        reply(&mut s, "200 OK", "application/json", &body.to_string());
    }
}
