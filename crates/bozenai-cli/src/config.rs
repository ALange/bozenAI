//! User configuration: `~/.config/bozenai/config.toml` (or `$BOZEN_CONFIG`), model discovery and name resolution.
//!
//! Precedence for every setting: command-line flag > environment variable > config file > built-in default.
//! The built-in defaults are the fastest settings measured on this machine (see `DEFAULT_CONFIG`).
//! The file format is a TOML subset: `[section]` headers, `key = value` lines (strings, numbers, booleans) and `#` comments.
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The documented default config written by `bozenai config init`. Every value equals the built-in default.
pub const DEFAULT_CONFIG: &str = r#"# bozenai configuration
# Precedence: command-line flag > environment variable > this file > built-in default.
# Every value below is the built-in default (the fastest settings measured); delete a line to keep the default.
# Modes: `bozenai chat`, `bozenai serve`, `bozenai benchmark`. MTP speculative decoding is always on.

# Model to use when --model is not given: a path, or a model directory name (matched case-insensitively,
# a unique substring is enough) found under one of `model_dirs`.
# model = "Qwen3.8-Flash-Next-Uncensored-oQ6e-mtp"
model_dirs = ["~/.omlx/models", "~/.cache/bozenai/models"]

[sampling]
# Defaults for chat / serve / benchmark; OpenAI request fields override them per request in serve.
# temperature 0 = greedy (bit-exact speculative decoding, fastest).
temperature = 1.0
top_p = 0.95
top_k = 20            # 1..64 keeps speculative decoding on

[serve]
host = "0.0.0.0"
port = 8080
ctx = 524288          # maximum prompt + completion tokens (tested to 1M: needle retrieval and NLL hold; ~25 KB of KV per token)
thinking = false      # <think> reasoning before the answer
reasoning_format = "separate"  # separate reasoning_content field or inline <think> tags
max_tokens = 32768     # when a request does not set max_tokens
prefix_cache_gb = 24  # prompt prefix cache (repeated system prompts / chat history); 0 disables
concurrency = 1       # sequences decoded together (1..8); >1 uses the batched kernel set
slot_ctx = 65536      # with concurrency > 1: context of each sequence slot (memory ~ concurrency x slot_ctx x 25 KB)

[chat]
ctx = 32768
max_tokens = 1024
thinking = true
effort = "xhigh"      # low | medium | xhigh (reasoning effort in thinking mode)

[benchmark]
reps = 2              # passes over the 6 code + 4 prose prompts (after one warm-up pass)
max_tokens = 400      # completion length per prompt
contexts = "1024,16384,65536"   # long-context prefill/decode table ("" skips it)
context_gen = 300     # tokens decoded at each context length

[engine]
calib = true          # one-time activation calibration for the 4-bit weights on first use (--no-calib skips it)
spec_depth = "auto"   # auto (adaptive 2/3) | 1 | 2 | 3
prefill_chunk = "auto"  # tokens per prefill pass (auto: 4096; 16384 for Qwen4-35B-A3B)
a8_prefill = true     # int8-activation MoE prefill kernels
resident = true       # keep weights resident in GPU memory (Metal residency set)
experts_4bit = "default"  # 4-bit expert sidecars: "default" (activation-weighted, built on first use) | "off"
dense_4bit = "default"    # 4-bit dense sidecars: "default" (gdn,hc,shared) | "off" | comma list
mtp_4bit = true       # 4-bit draft (MTP) layer
gdn_defer = true      # deferred GDN state commit during speculative verification

[env]
# Raw environment overrides for experimental knobs, e.g.
# BOZEN_TIMING = "1"
"#;

/// Config keys that are implemented through the existing environment variables: (key, env var, value mapping).
const ENV_KEYS: &[(&str, &str, fn(&str) -> Option<String>)] = &[
    ("engine.calib", "BOZEN_NO_CALIB", |v| if is_false(v) { Some("1".into()) } else { None }),
    ("serve.prefix_cache_gb", "BOZEN_PREFIX_GB", |v| Some(v.into())),
    ("engine.spec_depth", "BOZEN_SPEC_DEPTH", |v| if v == "auto" { None } else { Some(v.into()) }),
    ("engine.prefill_chunk", "BOZEN_CHUNK", |v| if v == "auto" { None } else { Some(v.into()) }),
    ("engine.a8_prefill", "BOZEN_A8", |v| Some(if is_false(v) { "0" } else { "1" }.into())),
    ("engine.resident", "BOZEN_NO_RESIDENT", |v| if is_false(v) { Some("1".into()) } else { None }),
    ("engine.experts_4bit", "BOZEN_EXP4", |v| if v == "default" { None } else { Some(v.into()) }),
    ("engine.dense_4bit", "BOZEN_DENSE4", |v| if v == "default" { None } else { Some(v.into()) }),
    ("engine.mtp_4bit", "BOZEN_MTP4", |v| Some(if is_false(v) { "0" } else { "1" }.into())),
    ("engine.gdn_defer", "BOZEN_GDN_DEFER", |v| Some(if is_false(v) { "0" } else { "1" }.into())),
];

fn is_false(v: &str) -> bool { matches!(v, "false" | "0" | "off" | "no") }

pub struct Config {
    pub path: PathBuf,
    pub found: bool,
    /// "section.key" -> value (strings unquoted; arrays kept as raw "[...]")
    pub values: BTreeMap<String, String>,
    /// keys from the built-in default config (for `bozenai config` source display)
    pub defaults: BTreeMap<String, String>,
}

pub fn config_path() -> PathBuf {
    if let Ok(p) = std::env::var("BOZEN_CONFIG") { return expand(&p); }
    let base = std::env::var("XDG_CONFIG_HOME").map(PathBuf::from).unwrap_or_else(|_| home().join(".config"));
    base.join("bozenai").join("config.toml")
}
fn home() -> PathBuf { std::env::var("HOME").map(PathBuf::from).unwrap_or_else(|_| PathBuf::from("/")) }
pub fn expand(p: &str) -> PathBuf { if let Some(r) = p.strip_prefix("~/") { home().join(r) } else if p == "~" { home() } else { PathBuf::from(p) } }

/// Parse the TOML subset. Errors name the line.
pub fn parse(text: &str) -> Result<BTreeMap<String, String>, String> {
    let mut out = BTreeMap::new();
    let mut section = String::new();
    for (i, raw) in text.lines().enumerate() {
        let line = strip_comment(raw).trim().to_string();
        if line.is_empty() { continue; }
        if let Some(s) = line.strip_prefix('[') {
            section = s.strip_suffix(']').ok_or(format!("line {}: bad section header", i + 1))?.trim().to_string();
            continue;
        }
        let (k, v) = line.split_once('=').ok_or(format!("line {}: expected key = value", i + 1))?;
        let k = k.trim().trim_matches('"').to_string();
        let v = v.trim();
        let v = if v.starts_with('"') { v.strip_prefix('"').and_then(|x| x.strip_suffix('"')).ok_or(format!("line {}: unterminated string", i + 1))?.to_string() } else { v.to_string() };
        out.insert(if section.is_empty() { k } else { format!("{section}.{k}") }, v);
    }
    Ok(out)
}
fn strip_comment(l: &str) -> &str {
    let mut in_str = false;
    for (i, c) in l.char_indices() { match c { '"' => in_str = !in_str, '#' if !in_str => return &l[..i], _ => {} } }
    l
}

static CFG: OnceLock<Config> = OnceLock::new();

/// Load the config once (at startup, before any threads) and export env-backed keys that are not already set.
pub fn init() -> Result<&'static Config, String> {
    if let Some(c) = CFG.get() { return Ok(c); }
    let path = config_path();
    let defaults = parse(DEFAULT_CONFIG).expect("built-in config parses");
    let (found, user) = match std::fs::read_to_string(&path) {
        Ok(t) => (true, parse(&t).map_err(|e| format!("{}: {e}", path.display()))?),
        Err(_) => (false, BTreeMap::new()),
    };
    for k in user.keys() {
        if !k.starts_with("env.") && !defaults.contains_key(k) && k != "model" {
            eprintln!("warning: {}: unknown setting `{k}` (see `bozenai config init` for the list)", path.display());
        }
    }
    let mut values = defaults.clone();
    values.extend(user);
    for (k, env, map) in ENV_KEYS {
        if std::env::var_os(env).is_some() { continue; }
        if let Some(v) = values.get(*k).and_then(|v| map(v)) { unsafe { std::env::set_var(env, v) }; }
    }
    for (k, v) in &values {
        if let Some(name) = k.strip_prefix("env.") { if std::env::var_os(name).is_none() { unsafe { std::env::set_var(name, v) }; } }
    }
    Ok(CFG.get_or_init(|| Config { path, found, values, defaults }))
}
pub fn get() -> &'static Config { init().expect("config") }

impl Config {
    /// `{cmd}.{key}`, then the top-level / `[sampling]` key of the same name.
    pub fn lookup(&self, cmd: &str, key: &str) -> Option<&str> {
        self.values.get(&format!("{cmd}.{key}")).or_else(|| self.values.get(key)).or_else(|| self.values.get(&format!("sampling.{key}"))).map(String::as_str)
    }
    pub fn model_dirs(&self) -> Vec<PathBuf> {
        let raw = self.values.get("model_dirs").cloned().unwrap_or_default();
        raw.trim_matches(|c| c == '[' || c == ']').split(',').map(|s| s.trim().trim_matches('"')).filter(|s| !s.is_empty()).map(expand).collect()
    }
}

/// A command-line option with config fallback: `--flag value` > `[cmd] key` > top-level / [sampling] key.
pub fn opt(a: &[String], flag: &str, cmd: &str, key: &str) -> Option<String> {
    a.iter().position(|x| x == flag).and_then(|i| a.get(i + 1).cloned()).or_else(|| get().lookup(cmd, key).map(String::from))
}
pub fn opt_parse<T: std::str::FromStr>(a: &[String], flag: &str, cmd: &str, key: &str, default: T) -> Result<T, String> {
    match opt(a, flag, cmd, key) { None => Ok(default), Some(v) => v.parse().map_err(|_| format!("invalid value for {flag} / {cmd}.{key}: {v}")) }
}
/// Boolean with `--flag` / `--no-flag` switches over the config value.
pub fn flag(a: &[String], on: &str, off: &str, cmd: &str, key: &str, default: bool) -> bool {
    if a.iter().any(|x| x == on) { return true; }
    if a.iter().any(|x| x == off) { return false; }
    get().lookup(cmd, key).map(|v| !is_false(v)).unwrap_or(default)
}

// ---------------- models ----------------

/// One variant per architecture, each with its own kernel set (`kernels::<arch>`), model module and pipeline
/// namespace. Nothing a kernel set needs is shared with another one.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Arch { Qwen, Qwen35, Inkling2, Qwen4, Qwen4Moe, EmbeddingGemma2, Unsupported }
impl Arch {
    pub fn label(self) -> &'static str {
        match self {
            Arch::Qwen | Arch::Qwen35 | Arch::Inkling2 | Arch::Qwen4 | Arch::Qwen4Moe | Arch::EmbeddingGemma2 => "supported",
            Arch::Unsupported => "unsupported",
        }
    }
    /// Architectures with a `kernels::<arch>` set and an `engine::load` arm.
    pub fn implemented(self) -> bool { matches!(self, Arch::Qwen | Arch::Qwen35 | Arch::Inkling2 | Arch::Qwen4 | Arch::Qwen4Moe | Arch::EmbeddingGemma2) }
}

/// Architecture and human-readable model type of a parsed `config.json`.
fn classify(c: &serde_json::Value) -> (Arch, String) {
    let Some(mt) = c["model_type"].as_str() else { return (Arch::Unsupported, "no model_type".into()) };
    match mt {
        // Qwen4-Exp (Flash Next) has its own engine; a `qwen4_moe` checkpoint with the Flash geometry (hidden 2560) is the same model renamed
        "qwen4_exp" => (Arch::Qwen, mt.into()),
        // Qwen4-35B-A3B: same layer design as Flash Next at other dimensions, its own kernel set (docs/qwen4-moe.md)
        "qwen4_moe" => match crate::arch::qwen4_moe::dims::check(c) {
            Ok(true) => (Arch::Qwen4Moe, mt.into()),
            Ok(false) => (Arch::Qwen, mt.into()),
            Err(e) => (Arch::Unsupported, format!("{mt} ({e})")),
        },
        // Qwen4 (dense): the depth, vocabulary and MLP width are read from the config; the block geometry must match the kernels
        "qwen4" => match crate::arch::qwen4::dims::Dims::from_config(c) { Ok(_) => (Arch::Qwen4, mt.into()), Err(e) => (Arch::Unsupported, format!("{mt} ({e})")) },
        // EmbeddingGemma 2: multimodal embedding model (served on /v1/embeddings, not a chat model)
        "embedding_gemma2" => match crate::arch::egemma2::model::TextDims::from_config(c) { Ok(_) => (Arch::EmbeddingGemma2, mt.into()), Err(e) => (Arch::Unsupported, format!("{mt} ({e})")) },
        // the 27B text model: accept it only with the exact shape this engine's kernel set implements
        "qwen3_5" => if qwen35_shape_ok(&c["text_config"]) { (Arch::Qwen35, mt.into()) } else { (Arch::Unsupported, format!("{mt} (unexpected text_config shape)")) },
        "inkling2_loop" => if inkling2_shape_ok(&c["text_config"]) { (Arch::Inkling2, mt.into()) } else { (Arch::Unsupported, format!("{mt} (unexpected text_config shape)")) },
        _ => (Arch::Unsupported, mt.into()),
    }
}

/// Shape gate for Inkling-2-Mini (looped MoE): refuse a checkpoint that is not the exact geometry the Inkling 2
/// kernels will implement. See docs/inkling2.md for the layout these numbers come from.
fn inkling2_shape_ok(t: &serde_json::Value) -> bool {
    let n = |k: &str| t[k].as_u64();
    let f = |k: &str| t[k].as_f64();
    let loop_ok = (t["loop_config"]["core_start"].as_u64(), t["loop_config"]["core_end"].as_u64(),
                   t["loop_config"]["num_passes"].as_u64(), t["loop_config"]["gate_rank"].as_u64())
        == (Some(6), Some(18), Some(3), Some(64));
    n("hidden_size") == Some(2304) && n("num_hidden_layers") == Some(24) && n("vocab_size") == Some(201024)
        && n("num_attention_heads") == Some(24) && n("num_key_value_heads") == Some(8) && n("head_dim") == Some(128)
        && n("d_rel") == Some(16) && n("rel_extent") == Some(1024) && n("sliding_window_size") == Some(1024)
        && n("n_routed_experts") == Some(128) && n("num_experts_per_tok") == Some(8) && n("intermediate_size") == Some(1152)
        && n("sconv_kernel_size") == Some(4) && n("n_layers_per_attn_res_block") == Some(6)
        && n("local_layer_ids").is_none_or(|_| t["local_layer_ids"].as_array().is_some_and(|a| a.len() == 20))
        && f("rms_norm_eps").is_some_and(|v| (v - 1e-6).abs() < 1e-12) && loop_ok
}

/// Shape gate: refuse a `qwen3_5` checkpoint that does not match the kernels (hidden 5120, 64 layers, 24/4 heads x 256,
/// GDN 16/48 x 128, interval 4, dense 17408, vocab 248320).
fn qwen35_shape_ok(t: &serde_json::Value) -> bool {
    let n = |k: &str| t[k].as_u64();
    let lt = t["layer_types"].as_array().map(|a| a.len()).unwrap_or(0);
    n("hidden_size") == Some(5120) && n("num_hidden_layers") == Some(64) && lt == 64
        && n("num_attention_heads") == Some(24) && n("num_key_value_heads") == Some(4) && n("head_dim") == Some(256)
        && n("linear_num_key_heads") == Some(16) && n("linear_num_value_heads") == Some(48)
        && n("linear_key_head_dim") == Some(128) && n("linear_value_head_dim") == Some(128)
        && n("full_attention_interval") == Some(4) && n("intermediate_size") == Some(17408) && n("vocab_size") == Some(248320)
}

/// Vision support of a checkpoint: `Some(image_token_id)` when config.json has a vision tower (`vision_config`) and an
/// image placeholder token, and the weights ship `vision_tower.*` tensors (checked when the tower is loaded).
pub fn vision(dir: &Path) -> Option<u32> {
    let c: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    if c.get("vision_config").is_none() || c["language_model_only"].as_bool() == Some(true) { return None; }
    if let Some(x) = c["image_token_id"].as_u64() { return Some(x as u32); }
    // Inkling 2: processor_config.json names the token; tokenizer.json gives its id
    let pc: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("processor_config.json")).ok()?).ok()?;
    let name = pc["image_token"].as_str()?;
    let tk: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("tokenizer.json")).ok()?).ok()?;
    tk["added_tokens"].as_array()?.iter().find(|a| a["content"].as_str() == Some(name)).and_then(|a| a["id"].as_u64()).map(|x| x as u32)
}

pub fn arch(dir: &Path) -> Option<(Arch, String)> {
    let c: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json")).ok()?).ok()?;
    Some(classify(&c))
}

/// Model directories (containing config.json + safetensors) up to two levels below each model dir.
pub fn discover() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for root in get().model_dirs() {
        let mut stack = vec![(root, 0)];
        while let Some((d, depth)) = stack.pop() {
            if d.join("config.json").is_file() && std::fs::read_dir(&d).map(|r| r.flatten().any(|e| e.path().extension().is_some_and(|x| x == "safetensors"))).unwrap_or(false) { out.push(d); continue; }
            if depth >= 2 { continue; }
            if let Ok(rd) = std::fs::read_dir(&d) { for e in rd.flatten() { if e.path().is_dir() { stack.push((e.path(), depth + 1)); } } }
        }
    }
    out.sort(); out.dedup(); out
}

/// GGUF model files (llama.cpp format) up to two levels below each model dir; a split set is listed by its first
/// part, and tiny files (vocab-only test files) are skipped.
pub fn discover_gguf() -> Vec<PathBuf> {
    let mut out = Vec::new();
    for root in get().model_dirs() {
        let mut stack = vec![(root, 0)];
        while let Some((d, depth)) = stack.pop() {
            let Ok(rd) = std::fs::read_dir(&d) else { continue };
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() { if depth < 2 { stack.push((p, depth + 1)); } continue; }
                let name = p.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
                if !name.ends_with(".gguf") { continue; }
                if name.contains("-of-") && !name.contains("-00001-of-") { continue; }
                if e.metadata().map(|m| m.len() < 100 << 20).unwrap_or(true) { continue; }
                out.push(p);
            }
        }
    }
    out.sort(); out
}

/// A `.gguf` given as the model: convert it once (cached) and use the converted directory.
fn gguf_model(p: &Path) -> Result<PathBuf, String> { crate::gguf_convert::ensure_converted(p) }

/// Resolve `--model` (path or name), else the configured `model`, else the only supported model found.
pub fn resolve_model(a: &[String]) -> Result<PathBuf, String> {
    let given = a.iter().position(|x| x == "--model").and_then(|i| a.get(i + 1).cloned()).or_else(|| get().values.get("model").cloned());
    let found = discover();
    let Some(name) = given else {
        let sup: Vec<&PathBuf> = found.iter().filter(|d| arch(d).is_some_and(|x| x.0.implemented())).collect();
        return match sup.as_slice() {
            [one] => Ok((*one).clone()),
            [] => Err(format!("no supported model found under {:?}; pass --model <dir> or set `model` in {}{}", get().model_dirs(), get().path.display(),
                               found.iter().filter_map(|d| arch(d)).filter(|(a, _)| !a.implemented())
                                   .map(|(a, mt)| format!("\n  found {}: {}", mt, a.label())).collect::<String>())),
            many => Err(format!("several models found, choose one with --model <name> or `model = ...` in {}:\n{}", get().path.display(),
                                many.iter().map(|p| format!("  {}", p.file_name().unwrap().to_string_lossy())).collect::<Vec<_>>().join("\n"))),
        };
    };
    let p = expand(&name);
    if p.join("config.json").is_file() { return Ok(p); }
    if p.is_file() && p.extension().is_some_and(|x| x == "gguf") { return gguf_model(&p); }
    let lower = name.to_lowercase();
    let exact: Vec<&PathBuf> = found.iter().filter(|d| d.file_name().is_some_and(|f| f.to_string_lossy().to_lowercase() == lower)).collect();
    if let [one] = exact.as_slice() { return Ok((*one).clone()); }
    let sub: Vec<&PathBuf> = found.iter().filter(|d| d.to_string_lossy().to_lowercase().contains(&lower)).collect();
    match sub.as_slice() {
        [one] => Ok((*one).clone()),
        [] => {
            let gg: Vec<PathBuf> = discover_gguf().into_iter().filter(|g| g.file_name().is_some_and(|f| f.to_string_lossy().to_lowercase().contains(&lower))).collect();
            match gg.as_slice() {
                [one] => gguf_model(one),
                [] => Err(format!("model `{name}` not found (not a directory with config.json or a .gguf file, and no match under {:?}); see `bozenai models`", get().model_dirs())),
                many => Err(format!("model `{name}` is ambiguous:\n{}", many.iter().map(|p| format!("  {}", p.display())).collect::<Vec<_>>().join("\n"))),
            }
        }
        many => Err(format!("model `{name}` is ambiguous:\n{}", many.iter().map(|p| format!("  {}", p.display())).collect::<Vec<_>>().join("\n"))),
    }
}

fn dir_size(d: &Path) -> u64 { std::fs::read_dir(d).map(|r| r.flatten().filter_map(|e| e.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum()).unwrap_or(0) }

/// `bozenai models`
pub fn cmd_models() -> Result<(), String> {
    let found = discover();
    let default = resolve_model(&[]).ok();
    if found.is_empty() { println!("no models found under {:?} (set `model_dirs` in {})", get().model_dirs(), get().path.display()); return Ok(()); }
    println!("{:<2}{:<50} {:>8}  {:<12} {}", "", "MODEL", "SIZE", "TYPE", "STATUS");
    for d in &found {
        let (a, mt) = arch(d).unwrap_or((Arch::Unsupported, "?".into()));
        let mark = if default.as_ref() == Some(d) { "* " } else { "  " };
        println!("{mark}{:<50} {:>6.0}GB  {:<12} {}", d.file_name().unwrap().to_string_lossy(), dir_size(d) as f64 / 1e9, mt, a.label());
    }
    if default.is_some() { println!("\n* default model (used when --model is not given)"); }
    let gg = discover_gguf();
    if !gg.is_empty() {
        println!("\nGGUF files (converted to the native format on first use, cached in ~/.cache/bozenai/gguf):");
        for p in &gg {
            let (arch, ty, size) = match weights::gguf::Gguf::open(p) {
                Ok(g) => (g.arch().unwrap_or("?").to_string(), g.main_type().to_string(), g.data_bytes()),
                Err(e) => (format!("unreadable: {}", e.chars().take(60).collect::<String>()), String::new(), 0),
            };
            let ok = matches!(arch.as_str(), "qwen35" | "qwen4exp");
            let conv = crate::gguf_convert::cache_dir_for(p).map(|d| crate::gguf_convert::is_converted(&d)).unwrap_or(false);
            let status = if !ok { "unsupported" } else if conv { "supported, converted" } else { "supported, not converted yet" };
            println!("  {:<50} {:>6.0}GB  {:<12} {}", p.file_name().unwrap().to_string_lossy(), size as f64 / 1e9, format!("{arch} {ty}"), status);
        }
    }
    Ok(())
}

/// `bozenai config [init [--force] | path]`
pub fn cmd_config(a: &[String]) -> Result<(), String> {
    let c = get();
    match a.get(2).map(String::as_str) {
        Some("path") => { println!("{}", c.path.display()); Ok(()) }
        Some("init") => {
            if c.found && !a.iter().any(|x| x == "--force") { return Err(format!("{} already exists (use --force to overwrite)", c.path.display())); }
            if let Some(dir) = c.path.parent() { std::fs::create_dir_all(dir).map_err(|e| e.to_string())?; }
            std::fs::write(&c.path, DEFAULT_CONFIG).map_err(|e| e.to_string())?;
            println!("wrote {}", c.path.display()); Ok(())
        }
        None | Some("show") => {
            println!("# config file: {} ({})", c.path.display(), if c.found { "loaded" } else { "not present; built-in defaults; create it with `bozenai config init`" });
            let env_of = |k: &str| ENV_KEYS.iter().find(|x| x.0 == k).map(|x| x.1);
            let user = c.found.then(|| std::fs::read_to_string(&c.path).ok().and_then(|t| parse(&t).ok())).flatten().unwrap_or_default();
            let show = |k: &str, v: &String| {
                let key = k.split_once('.').map(|x| x.1).unwrap_or(k);
                let shown = if v.starts_with('[') || v.parse::<f64>().is_ok() || v == "true" || v == "false" { v.clone() } else { format!("\"{v}\"") };
                let src = match env_of(k) {
                    Some(e) if std::env::var_os(e).is_some() && !user.contains_key(k) && c.defaults.get(k).and_then(|d| ENV_KEYS.iter().find(|x| x.0 == k).and_then(|x| (x.2)(d))) != std::env::var(e).ok() => format!("  # overridden by ${e}"),
                    _ if user.contains_key(k) && c.defaults.get(k) != Some(v) => format!("  # config file (default {})", c.defaults.get(k).map(String::as_str).unwrap_or("none")),
                    _ => String::new(),
                };
                println!("{key} = {shown}{src}");
            };
            println!();
            for (k, v) in c.values.iter().filter(|(k, _)| !k.contains('.')) { show(k, v); }
            let mut section = String::new();
            for (k, v) in c.values.iter().filter(|(k, _)| k.contains('.')) {
                let s = k.split_once('.').unwrap().0;
                if s != section { println!("\n[{s}]"); section = s.to_string(); }
                show(k, v);
            }
            match resolve_model(&[]) { Ok(m) => println!("\n# default model -> {}", m.display()), Err(e) => println!("\n# default model: {}", e.lines().next().unwrap_or("")) }
            Ok(())
        }
        Some(x) => Err(format!("unknown `config {x}`; use `bozenai config [show|init [--force]|path]`")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_gemma2() {
        let t = serde_json::json!({"vocab_size": 262144, "hidden_size": 512, "intermediate_size": 2048, "num_hidden_layers": 24, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 256,
            "hidden_size_per_layer_input": 512, "embedding_dim": 768, "sliding_window": 512, "rms_norm_eps": 1e-6,
            "per_layer_config": {"05": {"head_dim": 512, "num_key_value_heads": 1}}});
        let (a, mt) = classify(&serde_json::json!({"model_type": "embedding_gemma2", "text_config": t}));
        assert_eq!(a, Arch::EmbeddingGemma2); assert_eq!(mt, "embedding_gemma2");
        assert!(Arch::EmbeddingGemma2.implemented());
        // an unusable geometry is refused with the reason
        let mut bad = t.clone(); bad["hidden_size"] = serde_json::json!(500);
        assert_eq!(classify(&serde_json::json!({"model_type": "embedding_gemma2", "text_config": bad})).0, Arch::Unsupported);
        assert_eq!(classify(&serde_json::json!({"model_type": "embedding_gemma2"})).0, Arch::Unsupported);
    }

    #[test]
    fn qwen4_family() {
        // qwen4_moe is the renamed Qwen4-Exp layout
        assert_eq!(classify(&serde_json::json!({"model_type": "qwen4_moe"})).0, Arch::Unsupported);
        // qwen4 (dense) is gated on the block geometry the kernels implement; depth / vocab / MLP width are free
        let t = serde_json::json!({"hidden_size": 2560, "num_attention_heads": 24, "num_key_value_heads": 2, "head_dim": 256,
            "linear_num_key_heads": 16, "linear_num_value_heads": 48, "num_hidden_layers": 12, "vocab_size": 248320, "intermediate_size": 8192,
            "indexer_n_heads": 4, "indexer_head_dim": 128, "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 1e7}});
        assert_eq!(classify(&serde_json::json!({"model_type": "qwen4", "text_config": t})).0, Arch::Qwen4);
        let mut wide = t.clone(); wide["hidden_size"] = 5120.into();
        let (a, why) = classify(&serde_json::json!({"model_type": "qwen4", "text_config": wide}));
        assert_eq!(a, Arch::Unsupported); assert!(why.contains("hidden_size = 5120"), "{why}");
        assert_eq!(classify(&serde_json::json!({"model_type": "qwen4"})).0, Arch::Unsupported);
    }

    #[test]
    fn detect() {
        assert_eq!(classify(&serde_json::json!({"model_type": "qwen4_exp"})).0, Arch::Qwen);
        // only the architectures with a kernel set are runnable; everything else is refused
        for mt in ["glm5_next", "llama"] {
            assert_eq!(classify(&serde_json::json!({"model_type": mt})).0, Arch::Unsupported, "{mt}");
        }
        // a shape that does not change `model_type` must not sneak past either
        assert_eq!(classify(&serde_json::json!({"model_type": "qwen4_exp", "text_config": {"hidden_size": 1}})).0, Arch::Qwen);
        assert_eq!(classify(&serde_json::json!({})).1, "no model_type");
        // qwen3_5 is gated on the exact text_config shape our kernels implement
        let q35 = serde_json::json!({"hidden_size": 5120, "num_hidden_layers": 64, "layer_types": vec!["linear_attention"; 64],
            "num_attention_heads": 24, "num_key_value_heads": 4, "head_dim": 256, "linear_num_key_heads": 16,
            "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "full_attention_interval": 4, "intermediate_size": 17408, "vocab_size": 248320});
        assert_eq!(classify(&serde_json::json!({"model_type": "qwen3_5", "text_config": q35})).0, Arch::Qwen35);
        let mut bad = q35.clone(); bad["hidden_size"] = serde_json::json!(4096);
        assert_eq!(classify(&serde_json::json!({"model_type": "qwen3_5", "text_config": bad})).0, Arch::Unsupported);
    }

    #[test]
    fn only_implemented_architectures_are_runnable() {
        assert!(Arch::Qwen.implemented() && Arch::Qwen35.implemented() && Arch::Inkling2.implemented());
        assert!(!Arch::Unsupported.implemented());
        assert_eq!(Arch::Inkling2.label(), "supported");
    }

    #[test]
    fn inkling2_shape_gate() {
        let text = serde_json::json!({"hidden_size": 2304, "num_hidden_layers": 24, "vocab_size": 201024,
            "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128, "d_rel": 16,
            "rel_extent": 1024, "sliding_window_size": 1024, "n_routed_experts": 128,
            "num_experts_per_tok": 8, "intermediate_size": 1152, "sconv_kernel_size": 4,
            "n_layers_per_attn_res_block": 6, "rms_norm_eps": 1e-6,
            "loop_config": {"core_start": 6, "core_end": 18, "num_passes": 3, "gate_rank": 64, "is_varloop": false}});
        let cfg = serde_json::json!({"model_type": "inkling2_loop", "text_config": text});
        assert_eq!(classify(&cfg).0, Arch::Inkling2);
        // a different loop geometry is refused, not run with three passes assumed
        let mut bad = cfg.clone();
        bad["text_config"]["loop_config"]["num_passes"] = serde_json::json!(2);
        assert_eq!(classify(&bad).0, Arch::Unsupported);
        let mut bad = cfg;
        bad["text_config"]["n_routed_experts"] = serde_json::json!(384);
        assert_eq!(classify(&bad).0, Arch::Unsupported);
    }
}
