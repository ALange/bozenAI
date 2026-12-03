//! `bozenai serve` for an embedding model: `POST /v1/embeddings` with oMLX's request shapes for EmbeddingGemma 2 --
//! `input` (a string, a list of strings, or a list of OpenAI content parts = one multimodal input) or `items`
//! (`[{"text", "image", "audio"}]`, media as inline data URIs / base64), plus `dimensions`, `max_length`, `truncation`,
//! `encoding_format` -- and one extension: video as `{"type": "video", "frames": [image data URIs]}` (content part) or
//! `"video": {"frames": [...]}` (item). `GET /v1/models`, `GET /health`.
use super::{err_json, read_request, reply};
use crate::{arch::egemma2::engine::Embedder, config};
use serde_json::{json, Value};
use std::net::TcpStream;
use std::sync::{mpsc, Arc};

use crate::arch::egemma2::engine::{Item, MAX_TOKENS, MAX_TOKENS_LIMIT};

/// A parsed `/v1/embeddings` request.
struct Req { items: Vec<Item>, b64: bool, dims: Option<usize>, max_len: usize, truncate: bool }

struct Job { req: Req, reply: mpsc::Sender<Result<(Vec<Vec<f32>>, usize), String>> }

struct Shared { tx: mpsc::Sender<Job>, mname: String }

/// A media reference of a request: an inline `data:` URI (remote URLs and file paths are never fetched).
fn media_bytes(url: &str, what: &str) -> Result<Vec<u8>, String> {
    if url.starts_with("data:") { crate::vision::data_uri(url) }
    else if what == "audio" && !url.starts_with("http") && !url.starts_with('/') && !url.starts_with('.') && url.len() > 16 { crate::vision::base64(url) }   // bare base64 (OpenAI input_audio)
    else { Err(format!("{what} must be sent inline as a data: URI (remote URLs and file paths are not fetched)")) }
}

fn url_of(v: &Value) -> Option<String> { v.as_str().map(str::to_string).or_else(|| v["url"].as_str().map(str::to_string)) }

fn audio_of(v: &Value) -> Result<Vec<u8>, String> {
    match v {
        Value::String(s) => media_bytes(s, "audio"),
        Value::Object(_) => match v["data"].as_str() { Some(d) => media_bytes(d, "audio"), None => match url_of(v) { Some(u) => media_bytes(&u, "audio"), None => Err("audio requires base64 `data`".into()) } },
        _ => Err("audio requires base64 `data`".into()),
    }
}

fn frames_of(v: &Value) -> Result<Vec<Vec<u8>>, String> {
    let a = v.as_array().ok_or("video needs a `frames` list of image data URIs (video files are not decoded)")?;
    a.iter().map(|f| media_bytes(&url_of(f).ok_or("a video frame must be an image data URI")?, "video frame")).collect()
}

/// OpenAI-style content parts -> one multimodal item (texts joined by newlines, at most one image / audio / video).
fn item_from_parts(parts: &[Value]) -> Result<Item, String> {
    let (mut texts, mut item) = (Vec::new(), Item::default());
    for p in parts {
        if !p.is_object() { return Err("Embedding input cannot mix plain strings with content parts".into()); }
        match p["type"].as_str() {
            Some("text") => texts.push(p["text"].as_str().ok_or("Embedding content part 'text' requires a string")?.to_string()),
            Some(t @ ("image_url" | "image" | "input_image")) => {
                if item.image.is_some() { return Err("Embedding input supports at most one image per item".into()); }
                let field = if t == "image_url" { "image_url" } else { t };
                let u = url_of(&p[field]).or_else(|| url_of(&p["image_url"])).ok_or_else(|| format!("Embedding content part '{field}' requires a non-empty url"))?;
                item.image = Some(media_bytes(&u, "image")?);
            }
            Some("input_audio") => {
                if item.audio.is_some() { return Err("Embedding input supports at most one audio per item".into()); }
                item.audio = Some(audio_of(&p["input_audio"])?);
            }
            Some("video") => {
                if item.video.is_some() { return Err("Embedding input supports at most one video per item".into()); }
                item.video = Some(frames_of(&p["frames"])?);
            }
            t => return Err(format!("Unsupported embedding content part type: {t:?}")),
        }
    }
    let joined = texts.into_iter().filter(|t| !t.is_empty()).collect::<Vec<_>>().join("\n");
    if !joined.is_empty() { item.text = Some(joined); }
    if item.text.is_none() && !item.has_media() { return Err("Embedding content parts contain no text, image, audio or video".into()); }
    Ok(item)
}

fn parse_request(r: &Value) -> Result<Req, String> {
    let items: Vec<Item> = if let Some(its) = r.get("items").filter(|x| !x.is_null()) {
        let a = its.as_array().ok_or("`items` must be a list")?;
        a.iter().map(|x| {
            let o = x.as_object().ok_or("`items` entries must be objects")?;
            if let Some(k) = o.keys().find(|k| !["text", "image", "audio", "video"].contains(&k.as_str())) { return Err(format!("unknown field `{k}` in an embedding item")); }
            let it = Item { text: o.get("text").and_then(Value::as_str).map(str::to_string),
                            image: o.get("image").filter(|v| !v.is_null()).map(|v| media_bytes(v.as_str().unwrap_or(""), "image")).transpose()?,
                            audio: o.get("audio").filter(|v| !v.is_null()).map(audio_of).transpose()?,
                            video: o.get("video").filter(|v| !v.is_null()).map(|v| frames_of(&v["frames"]).or_else(|_| frames_of(v))).transpose()? };
            if it.text.is_none() && !it.has_media() { return Err("Embedding input item must include text, image, or audio".to_string()); }
            Ok(it)
        }).collect::<Result<_, String>>()?
    } else {
        match &r["input"] {
            Value::Null => return Err("`input` or `items` is required".into()),
            Value::String(s) => vec![Item::text(s)],
            Value::Array(a) if a.iter().all(Value::is_string) => a.iter().map(|x| Item::text(x.as_str().unwrap())).collect(),
            Value::Array(a) => vec![item_from_parts(a)?],
            _ => return Err("`input` must be a string, a list of strings or a list of content parts".into()),
        }
    };
    if items.is_empty() { return Err("Input cannot be empty".into()); }
    let b64 = match r["encoding_format"].as_str() { None | Some("float") => false, Some("base64") => true, Some(_) => return Err("encoding_format must be \"float\" or \"base64\"".into()) };
    let pos = |k: &str| -> Result<Option<usize>, String> { match r.get(k).filter(|v| !v.is_null()) { None => Ok(None), Some(v) => match v.as_u64() { Some(n) if n > 0 => Ok(Some(n as usize)), _ => Err(format!("`{k}` must be a positive integer")) } } };
    Ok(Req { items, b64, dims: pos("dimensions")?, max_len: pos("max_length")?.unwrap_or(MAX_TOKENS).min(MAX_TOKENS_LIMIT), truncate: r["truncation"].as_bool().unwrap_or(true) })
}

/// Cut to the first `dims` components and renormalise (Matryoshka-style, like oMLX).
fn truncate_embedding(v: &[f32], dims: usize) -> Vec<f32> {
    if dims >= v.len() { return v.to_vec(); }
    let n = v[..dims].iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>().sqrt();
    if n > 0.0 { v[..dims].iter().map(|x| (*x as f64 / n) as f32).collect() } else { v[..dims].to_vec() }
}

fn b64(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        out.push(T[(n >> 18) as usize & 63] as char); out.push(T[(n >> 12) as usize & 63] as char);
        out.push(if c.len() > 1 { T[(n >> 6) as usize & 63] as char } else { '=' }); out.push(if c.len() > 2 { T[n as usize & 63] as char } else { '=' });
    }
    out
}

fn handle(mut s: TcpStream, sh: &Shared) {
    let Some((method, path, body)) = read_request(&mut s) else { return };
    let path_only = path.split('?').next().unwrap_or("");
    match (method.as_str(), path_only) {
        ("GET", "/health") | ("GET", "/") => reply(&mut s, "200 OK", "application/json", &json!({"status": "ok", "model": sh.mname}).to_string()),
        ("GET", p) if p.starts_with("/v1/models") => reply(&mut s, "200 OK", "application/json",
            &json!({"object": "list", "data": [{"id": sh.mname, "object": "model", "owned_by": "bozenai"}]}).to_string()),
        ("POST", "/v1/embeddings") => {
            let Ok(raw) = serde_json::from_str::<Value>(&body) else { reply(&mut s, "400 Bad Request", "application/json", &err_json("invalid JSON")); return };
            let req = match parse_request(&raw) { Ok(r) => r, Err(e) => { reply(&mut s, "400 Bad Request", "application/json", &err_json(&e)); return } };
            let (as_b64, dims) = (req.b64, req.dims);
            let (rtx, rrx) = mpsc::channel();
            if sh.tx.send(Job { req, reply: rtx }).is_err() { reply(&mut s, "500 Internal Server Error", "application/json", &err_json("engine stopped")); return; }
            match rrx.recv() {
                Ok(Ok((vecs, tokens))) => {
                    let data: Vec<Value> = vecs.iter().enumerate().map(|(i, v)| {
                        let v = match dims { Some(d) => truncate_embedding(v, d), None => v.clone() };
                        let e = if as_b64 { Value::String(b64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())) } else { json!(v) };
                        json!({"object": "embedding", "index": i, "embedding": e})
                    }).collect();
                    reply(&mut s, "200 OK", "application/json", &json!({"object": "list", "data": data, "model": sh.mname, "usage": {"prompt_tokens": tokens, "total_tokens": tokens}}).to_string());
                }
                Ok(Err(e)) => reply(&mut s, "400 Bad Request", "application/json", &err_json(&e)),
                Err(_) => reply(&mut s, "500 Internal Server Error", "application/json", &err_json("engine stopped")),
            }
        }
        _ => reply(&mut s, "404 Not Found", "application/json", &err_json("not found")),
    }
}

pub fn serve(a: &[String], model: &std::path::Path) -> Result<(), String> {
    let port: u16 = config::opt_parse(a, "--port", "serve", "port", 8080)?;
    let host: String = config::opt(a, "--host", "serve", "host").unwrap_or("127.0.0.1".into());
    let dev = metal_rt::Device::new()?;
    let mut emb = Embedder::load(model, &dev)?;
    // warm-up: compile every pipeline and touch the weights, so the first request is a hot one
    if std::env::var("BOZEN_NO_WARMUP").is_err() { let t0 = std::time::Instant::now(); emb.warmup()?; eprintln!("[warm-up (text, image, audio paths) {:.2?}]", t0.elapsed()); }
    let listener = std::net::TcpListener::bind((host.as_str(), port)).map_err(|e| format!("bind {host}:{port}: {e}"))?;
    eprintln!("listening on http://{host}:{port}/v1  (embedding model {}, {} dims)  POST /v1/embeddings", emb.name, emb.out_dim());
    let (tx, rx) = mpsc::channel::<Job>();
    let shared = Arc::new(Shared { tx, mname: emb.name.clone() });
    std::thread::spawn(move || {
        for conn in listener.incoming() {
            let Ok(s) = conn else { continue };
            let _ = s.set_nodelay(true);
            let sh = shared.clone();
            std::thread::spawn(move || handle(s, &sh));
        }
    });
    while let Ok(job) = rx.recv() {
        let t0 = std::time::Instant::now();
        let r = run_items(&mut emb, &job.req);
        match &r { Ok((v, n)) => eprintln!("embeddings: {} input(s), {n} tokens, {:.1} ms", v.len(), t0.elapsed().as_secs_f64() * 1e3), Err(e) => eprintln!("embeddings: failed: {e}") }
        let _ = job.reply.send(r);
    }
    Ok(())
}

/// Embed the items of one request in order: runs of plain texts share packed passes, every item with media is its own pass.
fn run_items(emb: &mut Embedder, req: &Req) -> Result<(Vec<Vec<f32>>, usize), String> {
    let items = &req.items;
    let mut out: Vec<Vec<f32>> = Vec::with_capacity(items.len());
    let mut tokens = 0;
    let mut i = 0;
    while i < items.len() {
        if !items[i].has_media() {
            let mut j = i;
            while j < items.len() && !items[j].has_media() { j += 1; }
            let texts: Vec<&str> = items[i..j].iter().map(|x| x.text.as_deref().unwrap_or("")).collect();
            let (v, n) = emb.embed_texts_with(&texts, req.max_len, req.truncate)?;
            out.extend(v); tokens += n; i = j;
        } else {
            let (v, n) = emb.embed_item(&items[i], req.max_len, req.truncate)?;
            out.push(v); tokens += n; i += 1;
        }
    }
    Ok((out, tokens))
}
