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
* **One model per architecture family:** the prompt-prefix caches are process-wide per family, so Qwen3.8-Flash-Next, Qwen4-35B-A3B and
  Qwen3.8-27B can each be loaded once at a time; loading a second model of the same family replaces the first (if it is idle and
  not pinned). Inkling-2, Qwen4 (dense) and the embedding model have no such limit.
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
GET  /v1/models                             OpenAI list with "loaded" and "type" (chat / embedding)
```

The dashboard's **Models** tab uses these endpoints (state, memory bar, load / unload, a settings panel with a "reload now" button for the
load-time settings) and the Chat tab has a model selector. Link straight to a model's settings with `/#models/NAME`.

## Limits

* Models of the same family cannot be loaded together (see above); lifting that needs per-engine prefix caches.
* The memory estimate is the weight size on disk; the KV cache of a large `ctx` is not counted, so leave headroom in `--memory-gb`.
* `LAST_CACHED` (the cached-token count shown in the request log) and the aggregate request metrics are process-wide, not per model.
* Several environment-variable tuning knobs (`BOZEN_*`) are read once per process and cannot differ per model.
