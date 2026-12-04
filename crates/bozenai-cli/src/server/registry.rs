//! Model registry of `bozenai serve`: the installed models, each loaded into its own engine thread on demand (first request, the
//! dashboard, or the admin API) and unloaded again (explicitly, or evicted least-recently-used to fit the memory budget).
//!
//! Every loaded model owns its engine, tokenizer, job queue and Metal device queue; requests are routed by the `model` field.
//! Per-model settings are persisted in `models.json` next to the config file. Settings that only matter while serving a request
//! (sampling defaults, thinking, max tokens, reasoning format) apply live; context length, sequence slots and the prefix-cache
//! budget are allocated at load time and need a reload.
use super::{embed, Job, LiveSettings, Shared};
use crate::{config, engine, reasoning, tokenizer};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind { Chat, Embed }
impl Kind { fn label(self) -> &'static str { match self { Kind::Chat => "chat", Kind::Embed => "embedding" } } }

/// What a loaded model serves.
#[derive(Clone)]
pub enum Handle { Chat(Arc<Shared>), Embed(Arc<embed::EShared>) }

#[derive(Clone, Debug)]
pub struct Settings {
    pub ctx: usize, pub concurrency: usize, pub prefix_cache_gb: f64,
    pub thinking: bool, pub temperature: f32, pub top_p: f32, pub top_k: u32, pub max_tokens: usize, pub reasoning_format: String,
    pub pinned: bool, pub autoload: bool,
}
/// Keys that are allocated when the model loads (changing them on a loaded model takes effect after a reload).
const RELOAD_KEYS: [&str; 3] = ["ctx", "concurrency", "prefix_cache_gb"];

impl Settings {
    pub fn to_json(&self) -> Value {
        json!({"ctx": self.ctx, "concurrency": self.concurrency, "prefix_cache_gb": self.prefix_cache_gb, "thinking": self.thinking,
               "temperature": ((self.temperature as f64) * 1000.0).round() / 1000.0, "top_p": ((self.top_p as f64) * 1000.0).round() / 1000.0, "top_k": self.top_k, "max_tokens": self.max_tokens,
               "reasoning_format": self.reasoning_format, "pinned": self.pinned, "autoload": self.autoload})
    }
    /// Apply the keys present in `v` (validated); returns the keys that need a reload to take effect.
    pub fn apply(&mut self, v: &Value) -> Result<Vec<&'static str>, String> {
        let o = v.as_object().ok_or("settings must be a JSON object")?;
        let mut next = self.clone();
        let mut reload = Vec::new();
        for (k, x) in o {
            let num = |lo: f64, hi: f64| -> Result<f64, String> { x.as_f64().filter(|n| *n >= lo && *n <= hi).ok_or(format!("`{k}` must be a number in {lo}..={hi}")) };
            let flag = || -> Result<bool, String> { x.as_bool().ok_or(format!("`{k}` must be true or false")) };
            match k.as_str() {
                "ctx" => next.ctx = num(1024.0, 2_097_152.0)? as usize,
                "concurrency" => next.concurrency = num(1.0, 8.0)? as usize,
                "prefix_cache_gb" => next.prefix_cache_gb = num(0.0, 1024.0)?,
                "temperature" => next.temperature = num(0.0, 5.0)? as f32,
                "top_p" => next.top_p = num(0.0, 1.0)? as f32,
                "top_k" => next.top_k = num(0.0, 1000.0)? as u32,
                "max_tokens" => next.max_tokens = num(1.0, 1_000_000.0)? as usize,
                "thinking" => next.thinking = flag()?,
                "pinned" => next.pinned = flag()?,
                "autoload" => next.autoload = flag()?,
                "reasoning_format" => {
                    let f = x.as_str().ok_or("`reasoning_format` must be a string")?;
                    reasoning::Format::parse(f)?;
                    next.reasoning_format = f.to_string();
                }
                other => return Err(format!("unknown setting `{other}`")),
            }
        }
        for key in RELOAD_KEYS {
            if o.contains_key(key) && self.to_json()[key] != next.to_json()[key] { reload.push(key); }
        }
        *self = next;
        Ok(reload)
    }
    fn live(&self) -> LiveSettings {
        LiveSettings { def_max_tokens: self.max_tokens, def_temp: self.temperature, def_top_p: self.top_p, def_top_k: self.top_k, thinking: self.thinking,
               format: reasoning::Format::parse(&self.reasoning_format).unwrap_or(reasoning::Format::Separate) }
    }
}

#[derive(Clone, PartialEq, Debug)]
pub enum State { Unloaded, Loading, Ready, Unloading, Error(String) }
impl State {
    fn label(&self) -> &'static str { match self { State::Unloaded => "unloaded", State::Loading => "loading", State::Ready => "ready", State::Unloading => "unloading", State::Error(_) => "error" } }
}

struct Entry {
    name: String, path: PathBuf, kind: Kind, arch: String,
    size_gb: f64, settings: Settings, state: State, handle: Option<Handle>,
    stop: Arc<AtomicBool>, inflight: Arc<AtomicUsize>,
    last_used: Instant, loaded_at: Option<Instant>, load_secs: f64,
    /// what a loading engine is doing right now ("loading weights", "warm-up", ...) and since when
    phase: String, phase_since: Instant,
    /// the live view the running chat engine reads (updated by settings changes)
    live: Option<Arc<RwLock<LiveSettings>>>,
}

/// Server-wide settings the dashboard can change at runtime (persisted in `server.json`).
#[derive(Clone, Debug)]
pub struct Globals { pub budget_gb: f64, pub autoload: bool, pub idle_unload_min: f64 }

pub struct Registry {
    inner: Mutex<Vec<Entry>>,
    cv: Condvar,
    globals: Mutex<Globals>,
    default_model: Mutex<Option<String>>,
    pub api_key: Option<String>,
    started: Instant,
    defaults: Settings,
}

fn server_path() -> PathBuf { config::config_path().with_file_name("server.json") }

/// KV-cache bytes per token of a model type (README / docs figures); `None` when not known.
pub fn kv_bytes_per_token(model_type: &str) -> Option<f64> {
    match model_type {
        "qwen4_moe" | "qwen4_exp" => Some(25e3),
        "qwen3_5" | "qwen4" => Some(64e3),
        "embedding_gemma2" => Some(0.0),
        _ => None,
    }
}
/// Memory outside the weight files and the KV cache (the 27B keeps tile-repacked verify weights next to the originals).
fn extra_gb(model_type: &str) -> f64 { if model_type == "qwen3_5" { 14.0 } else { 0.0 } }
/// (weights GB, KV GB, estimated total GB) of a model with `st` loaded.
pub fn estimate_gb(model_type: &str, weights_gb: f64, st: &Settings, kind: Kind) -> (f64, f64, f64) {
    let kv = if kind == Kind::Chat { kv_bytes_per_token(model_type).unwrap_or(0.0) * st.ctx as f64 * st.concurrency.max(1) as f64 / 1e9 } else { 0.0 };
    (weights_gb, kv, weights_gb * 1.05 + extra_gb(model_type) + kv)
}

static NEXT_ENGINE_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Keeps a model busy (not evictable, not unloadable before the request ends).
pub struct Lease { pub handle: Handle, pub name: String, inflight: Arc<AtomicUsize> }
impl Drop for Lease { fn drop(&mut self) { self.inflight.fetch_sub(1, Ordering::SeqCst); } }

fn dir_gb(d: &std::path::Path) -> f64 {
    std::fs::read_dir(d).map(|r| r.flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum::<u64>()).unwrap_or(0) as f64 / 1e9
}
fn settings_path() -> PathBuf { config::config_path().with_file_name("models.json") }

impl Registry {
    pub fn new(defaults: Settings, globals: Globals, api_key: Option<String>) -> Arc<Registry> {
        let saved: Value = std::fs::read_to_string(settings_path()).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or(Value::Null);
        let mut entries = Vec::new();
        for d in config::discover() {
            let Some((arch, mt)) = config::arch(&d) else { continue };
            if !arch.implemented() { continue; }
            let name = d.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
            let kind = if arch == config::Arch::EmbeddingGemma2 { Kind::Embed } else { Kind::Chat };
            let mut settings = defaults.clone();
            if let Some(o) = saved.get(&name) { let _ = settings.apply(o); }
            entries.push(Entry { name, size_gb: dir_gb(&d), path: d, kind, arch: mt, settings, state: State::Unloaded, handle: None,
                                 stop: Arc::new(AtomicBool::new(false)), inflight: Arc::new(AtomicUsize::new(0)), last_used: Instant::now(), loaded_at: None, load_secs: 0.0, phase: String::new(), phase_since: Instant::now(), live: None });
        }
        Arc::new(Registry { inner: Mutex::new(entries), cv: Condvar::new(), globals: Mutex::new(globals), default_model: Mutex::new(None), api_key, started: Instant::now(), defaults })
    }


    /// Register a model directory given explicitly (outside the configured model directories, or a converted GGUF).
    pub fn add_path(&self, d: &std::path::Path) -> Result<(), String> {
        let (arch, mt) = config::arch(d).ok_or("no readable config.json")?;
        if !arch.implemented() { return Err(format!("{mt}: {}", arch.label())); }
        let name = d.file_name().map(|f| f.to_string_lossy().to_string()).unwrap_or_default();
        let kind = if arch == config::Arch::EmbeddingGemma2 { Kind::Embed } else { Kind::Chat };
        let mut g = self.inner.lock().unwrap();
        g.push(Entry { name, size_gb: dir_gb(d), path: d.to_path_buf(), kind, arch: mt, settings: self.defaults.clone(), state: State::Unloaded, handle: None,
                       stop: Arc::new(AtomicBool::new(false)), inflight: Arc::new(AtomicUsize::new(0)), last_used: Instant::now(), loaded_at: None, load_secs: 0.0, phase: String::new(), phase_since: Instant::now(), live: None });
        Ok(())
    }

    /// Unload idle, unpinned models that have not served a request for `minutes`.
    pub fn sweep_idle(self: &Arc<Self>, minutes: f64) {
        let names: Vec<String> = { let g = self.inner.lock().unwrap();
            g.iter().filter(|e| e.state == State::Ready && !e.settings.pinned && e.inflight.load(Ordering::SeqCst) == 0 && e.last_used.elapsed().as_secs_f64() > minutes * 60.0).map(|e| e.name.clone()).collect() };
        for n in names { eprintln!("[registry] unloading {n}: idle for more than {minutes} min"); let _ = self.unload(&n); }
    }

    /// Block until `name` is ready (Err with the load error when it failed).
    pub fn wait_ready(&self, name: &str) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        loop {
            match g.iter().find(|e| e.name == name).map(|e| e.state.clone()) {
                Some(State::Ready) => return Ok(()),
                Some(State::Error(m)) => return Err(format!("{name}: {m}")),
                Some(State::Unloaded) => return Err(format!("{name} did not load")),
                Some(_) => { g = self.cv.wait_timeout(g, Duration::from_secs(1)).unwrap().0; }
                None => return Err(format!("unknown model {name}")),
            }
        }
    }

    pub fn set_default(&self, name: &str) { *self.default_model.lock().unwrap() = Some(name.to_string()); }
    pub fn has(&self, name: &str) -> bool { self.inner.lock().unwrap().iter().any(|e| e.name == name) }
    pub fn name_of(&self, path: &std::path::Path) -> Option<String> { self.inner.lock().unwrap().iter().find(|e| e.path == path).map(|e| e.name.clone()) }

    fn save(g: &[Entry]) {
        let mut o = serde_json::Map::new();
        for e in g { o.insert(e.name.clone(), e.settings.to_json()); }
        let p = settings_path();
        if let Some(d) = p.parent() { let _ = std::fs::create_dir_all(d); }
        let _ = std::fs::write(p, serde_json::to_string_pretty(&Value::Object(o)).unwrap_or_default());
    }

    /// Entry name for a request: exact (case-insensitive) match, a unique substring, else the default model (clients often send
    /// arbitrary names), else an error that lists the installed models of that kind.
    fn resolve(&self, g: &[Entry], requested: Option<&str>, kind: Kind) -> Result<String, (&'static str, String)> {
        let of_kind: Vec<&Entry> = g.iter().filter(|e| e.kind == kind).collect();
        if let Some(r) = requested.map(str::trim).filter(|r| !r.is_empty()) {
            let l = r.to_lowercase();
            if let Some(e) = of_kind.iter().find(|e| e.name.to_lowercase() == l) { return Ok(e.name.clone()); }
            let sub: Vec<&&Entry> = of_kind.iter().filter(|e| e.name.to_lowercase().contains(&l)).collect();
            if sub.len() == 1 { return Ok(sub[0].name.clone()); }
        }
        if let Some(d) = self.default_model.lock().unwrap().as_ref() { if of_kind.iter().any(|e| &e.name == d) { return Ok(d.clone()); } }
        if let [only] = of_kind.as_slice() { return Ok(only.name.clone()); }
        let list = of_kind.iter().map(|e| e.name.as_str()).collect::<Vec<_>>().join(", ");
        Err(("404 Not Found", format!("model {:?} not found; installed {} models: {}", requested.unwrap_or(""), kind.label(), if list.is_empty() { "none".into() } else { list })))
    }

    /// The model for a request, loading it first when needed (and allowed).
    pub fn acquire(self: &Arc<Self>, requested: Option<&str>, kind: Kind) -> Result<Lease, (&'static str, String)> {
        let name = { let g = self.inner.lock().unwrap(); self.resolve(&g, requested, kind)? };
        let deadline = Instant::now() + Duration::from_secs(1800);
        loop {
            let mut g = self.inner.lock().unwrap();
            let i = g.iter().position(|e| e.name == name).ok_or(("404 Not Found", "model vanished".to_string()))?;
            match g[i].state.clone() {
                State::Ready => {
                    let e = &mut g[i];
                    let Some(h) = e.handle.clone() else { return Err(("503 Service Unavailable", "model is shutting down".into())) };
                    e.inflight.fetch_add(1, Ordering::SeqCst);
                    e.last_used = Instant::now();
                    return Ok(Lease { handle: h, name, inflight: e.inflight.clone() });
                }
                State::Unloaded | State::Error(_) => {
                    if !(self.globals.lock().unwrap().autoload && g[i].settings.autoload) {
                        return Err(("503 Service Unavailable", format!("model {name} is not loaded (load it from the dashboard, POST /admin/api/models/{name}/load, or enable autoload)")));
                    }
                    drop(g);
                    self.load(&name).map_err(|e| ("503 Service Unavailable", e))?;
                }
                State::Loading | State::Unloading => {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() { return Err(("504 Gateway Timeout", format!("model {name} did not become ready in time"))); }
                    let _ = self.cv.wait_timeout(g, left.min(Duration::from_secs(5))).unwrap();
                }
            }
        }
    }

    /// Start loading `name` (evicting models to make room); returns once the load has been started.
    pub fn load(self: &Arc<Self>, name: &str) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        let i = g.iter().position(|e| e.name == name).ok_or_else(|| format!("unknown model {name}"))?;
        match &g[i].state {
            State::Ready | State::Loading => return Ok(()),
            State::Unloading => return Err(format!("{name} is unloading; try again in a moment")),
            _ => {}
        }
        // evict least-recently-used idle, unpinned models until this one fits the budget
        let need = Self::est(&g[i]);
        let budget = self.globals.lock().unwrap().budget_gb;
        let deadline = Instant::now() + Duration::from_secs(600);
        loop {
            let busy: Vec<usize> = (0..g.len()).filter(|&j| j != i && matches!(g[j].state, State::Loading | State::Ready | State::Unloading)).collect();
            let used: f64 = busy.iter().map(|&j| Self::est(&g[j])).sum();
            if used + need <= budget { break; }
            if busy.iter().any(|&j| g[j].state == State::Unloading) {   // an eviction is already running: wait for it
                if Instant::now() > deadline { return Err("timed out waiting for another model to unload".into()); }
                g = self.cv.wait_timeout(g, Duration::from_secs(2)).unwrap().0; continue;
            }
            let pick = busy.iter().copied().filter(|&j| g[j].state == State::Ready && !g[j].settings.pinned && g[j].inflight.load(Ordering::SeqCst) == 0).min_by_key(|&j| g[j].last_used);
            let Some(j) = pick else {
                return Err(format!("not enough memory budget: {name} needs ~{need:.0} GB (weights + KV cache for its context), {used:.0} GB of {budget:.0} GB are used by pinned, loading or busy models"));
            };
            eprintln!("[registry] unloading {} to make room for {name}", g[j].name);
            Self::begin_unload(&mut g[j]);
        }
        let e = &mut g[i];
        e.state = State::Loading; e.handle = None; e.stop = Arc::new(AtomicBool::new(false)); e.phase = "starting".into(); e.phase_since = Instant::now();
        let (path, kind, settings, stop, inflight, nm) = (e.path.clone(), e.kind, e.settings.clone(), e.stop.clone(), e.inflight.clone(), e.name.clone());
        drop(g);
        self.cv.notify_all();
        let reg = self.clone();
        std::thread::Builder::new().name(format!("model-{nm}")).spawn(move || reg.model_thread(nm, path, kind, settings, stop, inflight)).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn begin_unload(e: &mut Entry) { e.state = State::Unloading; e.handle = None; e.stop.store(true, Ordering::SeqCst); }

    pub fn unload(self: &Arc<Self>, name: &str) -> Result<(), String> {
        let mut g = self.inner.lock().unwrap();
        let e = g.iter_mut().find(|e| e.name == name).ok_or_else(|| format!("unknown model {name}"))?;
        match e.state {
            State::Ready => { Self::begin_unload(e); drop(g); self.cv.notify_all(); Ok(()) }
            State::Unloaded | State::Error(_) | State::Unloading => Ok(()),
            State::Loading => Err(format!("{name} is still loading")),
        }
    }

    pub fn put_settings(&self, name: &str, v: &Value) -> Result<Value, String> {
        let mut g = self.inner.lock().unwrap();
        let e = g.iter_mut().find(|e| e.name == name).ok_or_else(|| format!("unknown model {name}"))?;
        let reload = e.settings.apply(v)?;
        if let Some(l) = &e.live { *l.write().unwrap() = e.settings.live(); }
        let out = json!({"settings": e.settings.to_json(), "reload_needed": if e.state == State::Ready { reload } else { vec![] }});
        Self::save(&g);
        Ok(out)
    }

    fn est(e: &Entry) -> f64 { estimate_gb(&e.arch, e.size_gb, &e.settings, e.kind).2 }

    pub fn models_json(&self) -> Value {
        let g = self.inner.lock().unwrap();
        let gl = self.globals.lock().unwrap().clone();
        let r1 = |x: f64| (x * 10.0).round() / 10.0;
        let used: f64 = g.iter().filter(|e| matches!(e.state, State::Loading | State::Ready | State::Unloading)).map(|e| Self::est(e)).sum();
        let default = self.default_model.lock().unwrap().clone();
        let list: Vec<Value> = g.iter().map(|e| {
            let (w, kv, total) = estimate_gb(&e.arch, e.size_gb, &e.settings, e.kind);
            json!({
                "name": e.name, "kind": e.kind.label(), "arch": e.arch, "state": e.state.label(),
                "error": if let State::Error(m) = &e.state { Value::String(m.clone()) } else { Value::Null },
                "size_gb": r1(e.size_gb), "weights_gb": r1(w), "kv_gb": r1(kv), "est_gb": r1(total), "kv_known": kv_bytes_per_token(&e.arch).is_some(),
                "in_flight": e.inflight.load(Ordering::SeqCst),
                "idle_s": if e.state == State::Ready { json!(e.last_used.elapsed().as_secs()) } else { Value::Null },
                "load_s": if e.loaded_at.is_some() { json!(r1(e.load_secs)) } else { Value::Null },
                "phase": if e.state == State::Loading { json!(e.phase) } else { Value::Null },
                "loading_s": if e.state == State::Loading { json!(r1(e.phase_since.elapsed().as_secs_f64())) } else { Value::Null },
                "default": default.as_deref() == Some(e.name.as_str()),
                "settings": e.settings.to_json(),
            })
        }).collect();
        json!({"memory": {"budget_gb": gl.budget_gb, "loaded_gb": r1(used).max(0.0)}, "uptime_s": self.started.elapsed().as_secs(), "models": list, "server": self.globals_json_locked(&gl)})
    }

    fn globals_json_locked(&self, g: &Globals) -> Value {
        json!({"memory_gb": (g.budget_gb * 10.0).round() / 10.0, "autoload": g.autoload, "idle_unload_minutes": g.idle_unload_min,
               "default_model": self.default_model.lock().unwrap().clone(), "api_key_required": self.api_key.is_some()})
    }
    pub fn globals_json(&self) -> Value { let g = self.globals.lock().unwrap().clone(); self.globals_json_locked(&g) }
    pub fn globals(&self) -> Globals { self.globals.lock().unwrap().clone() }

    fn save_globals(&self) {
        let p = server_path();
        if let Some(d) = p.parent() { let _ = std::fs::create_dir_all(d); }
        let _ = std::fs::write(p, serde_json::to_string_pretty(&self.globals_json()).unwrap_or_default());
    }

    /// Apply `{memory_gb, autoload, idle_unload_minutes, default_model}` (any subset), validated, and persist.
    pub fn put_globals(&self, v: &Value) -> Result<Value, String> {
        let o = v.as_object().ok_or("settings must be a JSON object")?;
        let mut next = self.globals.lock().unwrap().clone();
        let mut new_default: Option<Option<String>> = None;
        for (k, x) in o {
            match k.as_str() {
                "memory_gb" => next.budget_gb = x.as_f64().filter(|n| *n >= 1.0 && *n <= 4096.0).ok_or("`memory_gb` must be a number in 1..=4096")?,
                "autoload" => next.autoload = x.as_bool().ok_or("`autoload` must be true or false")?,
                "idle_unload_minutes" => next.idle_unload_min = x.as_f64().filter(|n| *n >= 0.0 && *n <= 100_000.0).ok_or("`idle_unload_minutes` must be a number >= 0 (0 = never)")?,
                "default_model" => {
                    if x.is_null() { new_default = Some(None); }
                    else {
                        let n = x.as_str().ok_or("`default_model` must be a model name or null")?;
                        if !self.has(n) { return Err(format!("unknown model {n}")); }
                        new_default = Some(Some(n.to_string()));
                    }
                }
                "api_key_required" => {}
                other => return Err(format!("unknown server setting `{other}`")),
            }
        }
        *self.globals.lock().unwrap() = next;
        if let Some(d) = new_default { *self.default_model.lock().unwrap() = d; }
        self.save_globals();
        self.cv.notify_all();
        Ok(self.globals_json())
    }

    /// At start: saved server settings win over the config defaults, but flags given on the command line win over both.
    pub fn load_saved_globals(&self, explicit_memory: bool, explicit_autoload: bool, explicit_idle: bool) {
        let Some(saved) = std::fs::read_to_string(server_path()).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()) else { return };
        let mut o = serde_json::Map::new();
        if !explicit_memory { if let Some(x) = saved.get("memory_gb") { o.insert("memory_gb".into(), x.clone()); } }
        if !explicit_autoload { if let Some(x) = saved.get("autoload") { o.insert("autoload".into(), x.clone()); } }
        if !explicit_idle { if let Some(x) = saved.get("idle_unload_minutes") { o.insert("idle_unload_minutes".into(), x.clone()); } }
        if let Some(x) = saved.get("default_model") { if x.as_str().is_some_and(|n| self.has(n)) { o.insert("default_model".into(), x.clone()); } }
        if let Err(e) = self.put_globals(&Value::Object(o)) { eprintln!("[registry] ignoring saved server settings: {e}"); }
    }

    pub fn unload_all(self: &Arc<Self>) -> Vec<String> {
        let names: Vec<String> = { let g = self.inner.lock().unwrap(); g.iter().filter(|e| e.state == State::Ready).map(|e| e.name.clone()).collect() };
        for n in &names { let _ = self.unload(n); }
        names
    }

    /// What `GET /admin/api/info` reports for the connect card: the models by kind and whether a key is needed.
    pub fn info_json(&self) -> Value {
        let g = self.inner.lock().unwrap();
        let ready = |k: Kind| -> Vec<String> { g.iter().filter(|e| e.kind == k && e.state == State::Ready).map(|e| e.name.clone()).collect() };
        let all = |k: Kind| -> Vec<String> { g.iter().filter(|e| e.kind == k).map(|e| e.name.clone()).collect() };
        json!({"version": env!("CARGO_PKG_VERSION"), "api_key_required": self.api_key.is_some(), "default_model": self.default_model.lock().unwrap().clone(),
               "chat_loaded": ready(Kind::Chat), "embedding_loaded": ready(Kind::Embed), "chat_installed": all(Kind::Chat), "embedding_installed": all(Kind::Embed)})
    }

    pub fn set_phase(&self, name: &str, phase: &str) {
        let mut g = self.inner.lock().unwrap();
        if let Some(e) = g.iter_mut().find(|e| e.name == name) { e.phase = phase.into(); e.phase_since = Instant::now(); }
    }

    /// (name, ready) for `GET /v1/models`.
    pub fn v1_models(&self) -> Value {
        let g = self.inner.lock().unwrap();
        let data: Vec<Value> = g.iter().map(|e| json!({"id": e.name, "object": "model", "owned_by": "bozenai", "loaded": e.state == State::Ready, "type": e.kind.label()})).collect();
        json!({"object": "list", "data": data})
    }

    /// Names of the models currently loading or loaded (dashboard / metrics).
    pub fn loaded_names(&self) -> Vec<String> {
        self.inner.lock().unwrap().iter().filter(|e| matches!(e.state, State::Ready | State::Loading)).map(|e| e.name.clone()).collect()
    }

    fn finish(&self, name: &str, f: impl FnOnce(&mut Entry)) {
        let mut g = self.inner.lock().unwrap();
        if let Some(e) = g.iter_mut().find(|e| e.name == name) { f(e); }
        drop(g);
        self.cv.notify_all();
    }

    fn model_thread(self: Arc<Self>, name: String, path: PathBuf, kind: Kind, st: Settings, stop: Arc<AtomicBool>, inflight: Arc<AtomicUsize>) {
        let t0 = Instant::now();
        // a fresh id per load: the process-wide prefix caches keep one cache per engine id, so models of one family never share state
        crate::prefix::set_engine_id(NEXT_ENGINE_ID.fetch_add(1, Ordering::SeqCst) + 1);
        let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| match kind {
            Kind::Chat => self.chat_engine(&name, &path, &st, &stop, &inflight, t0),
            Kind::Embed => self.embed_engine(&name, &path, &stop, &inflight, t0),
        }));
        let err = match out { Ok(Ok(())) => None, Ok(Err(e)) => Some(e), Err(_) => Some("the engine thread panicked (see the server log)".to_string()) };
        if let Some(e) = &err { eprintln!("[registry] {name}: {e}"); }
        self.finish(&name, |e| { e.handle = None; e.live = None; e.loaded_at = None; e.state = match err { Some(m) => State::Error(m), None => State::Unloaded }; });
        eprintln!("[registry] {name} unloaded");
    }

    fn mark_ready(&self, name: &str, handle: Handle, live: Option<Arc<RwLock<LiveSettings>>>, t0: Instant) {
        self.finish(name, |e| {
            // a stop requested while loading (unload during load is refused, but a clash eviction may race): stay unloaded
            e.handle = Some(handle); e.live = live; e.state = State::Ready; e.last_used = Instant::now(); e.loaded_at = Some(Instant::now()); e.load_secs = t0.elapsed().as_secs_f64();
        });
        eprintln!("[registry] {name} ready in {:.1} s", t0.elapsed().as_secs_f64());
    }

    fn chat_engine(&self, name: &str, path: &std::path::Path, st: &Settings, stop: &AtomicBool, inflight: &AtomicUsize, t0: Instant) -> Result<(), String> {
        let dev = metal_rt::Device::new()?;
        let tk = Arc::new(tokenizer::Tokenizer::load(path)?);
        let ctx = st.ctx;
        self.set_phase(name, "loading weights");
        let mut eng = engine::load(path, &dev, ctx)?;
        self.set_phase(name, "warm-up");
        eng.warmup(&tk, ctx, st.thinking, tokenizer::Effort::Xhigh, true)?;
        if st.prefix_cache_gb > 0.0 { eng.enable_prefix(Some(st.prefix_cache_gb)); }
        if st.concurrency > 1 { self.set_phase(name, "allocating sequence slots"); eng.enable_concurrency(st.concurrency, ctx)?; }
        let (tx, rx) = mpsc::channel::<Job>();
        let vcfg = eng.image_token().map(|_| crate::vision::VisionCfg::load(path));
        let tool_fmt = match config::arch(path) {
            Some((config::Arch::Inkling2, _)) => Some(crate::chat::ToolFmt::Inkling),
            Some((config::Arch::Qwen | config::Arch::Qwen4Moe | config::Arch::Qwen35, _)) => Some(crate::chat::ToolFmt::QwenXml),
            _ => None,
        };
        let live = Arc::new(RwLock::new(st.live()));
        let shared = Arc::new(Shared { tx, tk: tk.clone(), mname: name.to_string(), live: live.clone(), vcfg, tool_fmt });
        super::metrics::model_loaded(name, ctx, st.concurrency.max(1));
        self.mark_ready(name, Handle::Chat(shared), Some(live), t0);
        if st.concurrency > 1 { return super::batch_loop(eng.as_mut(), &tk, ctx, rx, stop, inflight); }
        loop {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(job) => { super::metrics::dequeued(&job.model); super::run_job(eng.as_mut(), &tk, ctx, job); }
                Err(mpsc::RecvTimeoutError::Timeout) => { if stop.load(Ordering::SeqCst) && inflight.load(Ordering::SeqCst) == 0 { break; } }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        Ok(())
    }

    fn embed_engine(&self, name: &str, path: &std::path::Path, stop: &AtomicBool, inflight: &AtomicUsize, t0: Instant) -> Result<(), String> {
        let dev = metal_rt::Device::new()?;
        self.set_phase(name, "loading weights");
        let mut emb = crate::arch::egemma2::engine::Embedder::load(path, &dev)?;
        self.set_phase(name, "warm-up");
        if std::env::var("BOZEN_NO_WARMUP").is_err() { emb.warmup()?; }
        let (tx, rx) = mpsc::channel::<embed::EJob>();
        self.mark_ready(name, Handle::Embed(Arc::new(embed::EShared { tx, mname: name.to_string() })), None, t0);
        loop {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(job) => embed::run_job(&mut emb, job),
                Err(mpsc::RecvTimeoutError::Timeout) => { if stop.load(Ordering::SeqCst) && inflight.load(Ordering::SeqCst) == 0 { break; } }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        Ok(())
    }
}

/// Memory budget for loaded models: `--memory-gb`, else the config, else 90 % of what Metal recommends as the working set.
pub fn default_budget_gb() -> f64 {
    metal_rt::Device::new().map(|d| d.recommended_working_set_bytes() as f64 / 1e9 * 0.95).unwrap_or(64.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn base() -> Settings { Settings { ctx: 65536, concurrency: 1, prefix_cache_gb: 24.0, thinking: false, temperature: 1.0, top_p: 0.95, top_k: 20, max_tokens: 1024,
                                       reasoning_format: "separate".into(), pinned: false, autoload: true } }

    #[test]
    fn settings_validate_and_report_reload_keys() {
        let mut s = base();
        assert_eq!(s.apply(&json!({"temperature": 0.2, "ctx": 131072})).unwrap(), vec!["ctx"]);
        assert_eq!(s.ctx, 131072); assert!((s.temperature - 0.2).abs() < 1e-6);
        assert!(s.apply(&json!({"ctx": 10})).is_err());
        assert!(s.apply(&json!({"temperature": 9})).is_err());
        assert!(s.apply(&json!({"bogus": 1})).is_err());
        assert!(s.apply(&json!({"reasoning_format": "xml"})).is_err());
        // a rejected update changes nothing
        assert_eq!(s.ctx, 131072);
        assert!(s.apply(&json!({"ctx": 131072})).unwrap().is_empty());   // unchanged value: no reload needed
    }

    #[test]
    fn memory_estimate_counts_weights_kv_and_extras() {
        let mut s = base(); s.ctx = 100_000;
        let (w, kv, total) = estimate_gb("qwen4_moe", 35.2, &s, Kind::Chat);
        assert_eq!(w, 35.2);
        assert!((kv - 2.5).abs() < 1e-9, "25 KB x 100k tokens = 2.5 GB, got {kv}");
        assert!((total - (35.2 * 1.05 + 2.5)).abs() < 1e-9);
        s.concurrency = 4;
        assert!((estimate_gb("qwen4_moe", 35.2, &s, Kind::Chat).1 - 10.0).abs() < 1e-9);          // the context is per slot
        assert!(estimate_gb("qwen3_5", 17.0, &base(), Kind::Chat).2 > 17.0 * 1.05 + 14.0);          // 27B: tile-repacked verify weights
        assert_eq!(estimate_gb("embedding_gemma2", 1.3, &s, Kind::Embed).1, 0.0);
        assert_eq!(kv_bytes_per_token("something_new"), None);
    }
}
