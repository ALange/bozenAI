# Serving several models (`bozenai serve`)

`bozenai serve` discovers every supported model under the configured model directories (the same list as `bozenai models`) and
serves them from one port. Nothing is loaded until it is needed, unless `--model M` asks for it.

## How it works

* **Registry** (`server/registry.rs`): one entry per installed model with a state (`unloaded`, `loading`, `ready`, `unloading`,
  `error`), its settings and its memory estimate (the size of its weight files). Each loaded model has its own engine thread, command
  queue, tokenizer and job queue, so two models can generate at the same time (they share the GPU and slow each other down).
* **Routing:** the `model` field of `/v1/chat/completions` and `/v1/embeddings` picks the entry: an exact name (case-insensitive), a unique
  substring, otherwise the `--model` default (clients often send arbitrary names), otherwise a 404 that lists the installed models.
  An unloaded model is loaded on the first request (`autoload`, per model and `--no-autoload` globally); the request waits for it.
* **Memory:** `--memory-gb N` (default 95% of Metal's recommended working set). Loading a model that does not fit evicts the least
  recently used idle model that is not pinned; if none can be evicted the request fails with a message saying why. `--idle-unload MIN`
  also unloads models that have been idle that long.
* **Same-family models can be loaded together** (for example two quantizations of Qwen4-35B-A3B): the prompt-prefix caches are kept per engine
  (each load gets a fresh engine id, held in a thread-local of the engine's thread), so one model never restores another's cached state.
* **Unloading really frees the memory:** the engine owns its weights (`engine::OwnedStore`), the residency sets are released with it and
  the per-family caches are cleared (`bozenai unload-test --model M` checks that wired memory returns to the baseline).

## Settings

Kept per model in `models.json` next to the config file; the `serve` flags and the config's `[serve]` section are the defaults.

| setting | meaning | applies |
|---|---|---|
| `ctx` | context length (per slot with `concurrency` > 1) | next load |
| `concurrency` | sequence slots (1-8) | next load |
| `prefix_cache_gb` | prompt-prefix cache budget | next load |
| `max_tokens`, `temperature`, `top_p`, `top_k`, `thinking`, `reasoning_format` | defaults for requests that do not set them | immediately |
| `pinned` | never evicted to make room | immediately |
| `autoload` | load on the first request | immediately |

## Admin API (same port; `--api-key K` protects it and `/v1/*`: `Authorization: Bearer K`, or `?key=K` for the dashboard's event stream)

```
GET  /admin/api/models                      registry: memory budget, every model with state, size, load time, activity, settings
POST /admin/api/models/NAME/load            start loading (evicts others if needed)
POST /admin/api/models/NAME/unload          unload once its running requests finish
PUT  /admin/api/models/NAME/settings        {"temperature": 0.7, "ctx": 131072}  -> {"settings": ..., "reload_needed": ["ctx"]}
POST /admin/api/models/NAME/default         answer requests that name no installed model with this one
GET  /admin/api/server                      server-wide settings: memory_gb, autoload, idle_unload_minutes, default_model, api_key_required
PUT  /admin/api/server                      {"memory_gb": 200, "idle_unload_minutes": 30}  applied immediately, saved in server.json
POST /admin/api/unload-all                  unload every loaded model once its requests finish
GET  /admin/api/info                        base URL, loaded / installed models by kind, whether a key is needed (the dashboard's Connect card)
GET  /admin/api/log?since=N                 the server's stderr (loads, evictions, calibration, errors) from line N: {"lines": [...], "next": N}
GET  /v1/models                             OpenAI list with "loaded" and "type" (chat / embedding)
```

The dashboard's **Models** tab uses these endpoints (state, memory bar, load / unload, a settings panel with a "reload now" button for the
load-time settings) and the Chat tab has a model selector. Link straight to a model's settings with `/#models/NAME`.

## Limits

* The memory estimate is the weight size on disk; the KV cache of a large `ctx` is not counted, so leave headroom in `--memory-gb`.
* The aggregate request metrics (tiles, charts, request log) are process-wide, not per model; the prefix-cache budget (`prefix_cache_gb`, default 24 GB of host memory) is per model.
* Several environment-variable tuning knobs (`BOZEN_*`) are read once per process and cannot differ per model.


## Dashboard tour

- **Dashboard**: tiles and charts for the whole server or one model (the *Show* box), alerts (memory budget above 90 %, system memory low, requests
  queued for more than 30 s, failed requests, a model that failed to load), a Connect card with copy-ready curl / OpenAI SDK snippets, active
  sequences and the request log. Click a request for its detail (model, sampling parameters, tokens, cache hit, queue / TTFT / prefill / decode, finish
  reason or error message). Failed requests are in the log with their message; prompts and replies are never stored.
- **Models**: a stacked memory bar (one colour per loaded model; sizes are weights plus the KV cache for the configured context and slots), load
  phase and elapsed time while loading, per-model decode speed and request counts, load / unload / make default, settings with a live memory estimate
  that warns when the model would not fit, and the **Server** card (memory budget, idle unload, default model, autoload, "Unload all").
- **Chat**: saved conversations (kept in the browser), system prompt, top-p / top-k / seed, regenerate, edit last message, markdown with copy
  buttons, per-message speed, and **Compare models** (one prompt to two models at once).
- **Benchmark**: prompt-size sweep through the server's own API (TTFT, prefill and decode speed, cold and hot runs, saved runs to compare, CSV).
  Uses random-word text so the prefix cache never hits and speculative decoding gets unpredictable text: decode is lower than on code.
- **Logs**: live tail of everything the server prints, with filter, pause and download.
