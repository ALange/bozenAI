# 2026-11-28 bozenai vs oMLX, Qwen3.8-Flash-Next oQ6e-mtp, M5 Ultra (same client: bozenai benchmark --url)

## oMLX
```
benchmark of http://127.0.0.1:8000 (model Qwen3.8-Flash-Next-Uncensored-oQ6e-mtp) | temperature 1, top_p 0.95, top_k 20 | thinking off | 2 x (6 code + 4 prose) prompts, up to 400 tokens each

generation:
  code   decode mean  184.0 tok/s  median  186.0  (min 151.1, max 198.2, n=12)   time to first token 165 ms
  prose  decode mean  139.3 tok/s  median  137.1  (min 134.1, max 148.5, n=8)   time to first token 159 ms

long context (code: oMLX code_mixed corpus, prose: novel_en; prompt of N tokens, then 300 generated tokens; prefill = time to first token):
  kind  context |              prefill |                 decode
  code     1024 |     412 ms   2486 tok/s |   151.8 tok/s (300 tok)
  code     4096 |     951 ms   4306 tok/s |   139.8 tok/s (300 tok)
  code    16384 |    3294 ms   4973 tok/s |   134.0 tok/s (300 tok)
  code    32768 |    6595 ms   4969 tok/s |   118.2 tok/s (300 tok)
  code    65536 |   13543 ms   4839 tok/s |   111.5 tok/s (300 tok)
  code   131072 |   27584 ms   4752 tok/s |    90.3 tok/s (300 tok)
  code   196608 |   44025 ms   4466 tok/s |    85.6 tok/s (300 tok)
  code   260000 |   61190 ms   4249 tok/s |    87.8 tok/s (300 tok)
 prose     1024 |     393 ms   2606 tok/s |   124.0 tok/s (300 tok)
 prose     4096 |     963 ms   4255 tok/s |   108.0 tok/s (300 tok)
 prose    16384 |    3293 ms   4975 tok/s |   100.1 tok/s (300 tok)
 prose    32768 |    6826 ms   4801 tok/s |   111.5 tok/s (300 tok)
 prose    65535 |   14076 ms   4656 tok/s |   100.9 tok/s (300 tok)
 prose   131072 |   28837 ms   4545 tok/s |    86.0 tok/s (300 tok)
 prose   196608 |   44929 ms   4376 tok/s |    82.1 tok/s (300 tok)
 prose   260000 |   61456 ms   4231 tok/s |    81.1 tok/s (300 tok)
```

## bozenai serve --ctx 262144
```
benchmark of http://127.0.0.1:8080 (model Qwen3.8-Flash-Next-Uncensored-oQ6e-mtp) | temperature 1, top_p 0.95, top_k 20 | thinking off | 2 x (6 code + 4 prose) prompts, up to 400 tokens each

generation:
  code   decode mean  197.8 tok/s  median  194.1  (min 171.8, max 222.1, n=12)   time to first token 128 ms
  prose  decode mean  158.6 tok/s  median  159.8  (min 148.0, max 166.8, n=8)   time to first token 126 ms

long context (code: oMLX code_mixed corpus, prose: novel_en; prompt of N tokens, then 300 generated tokens; prefill = time to first token):
  kind  context |              prefill |                 decode
  code     1024 |     259 ms   3948 tok/s |   162.7 tok/s (300 tok)
  code     4096 |     821 ms   4991 tok/s |   173.6 tok/s (300 tok)
  code    16384 |    3131 ms   5233 tok/s |   167.2 tok/s (300 tok)
  code    32768 |    6152 ms   5326 tok/s |   178.9 tok/s (300 tok)
  code    65536 |   12291 ms   5332 tok/s |   172.5 tok/s (300 tok)
  code   131072 |   24815 ms   5282 tok/s |   159.3 tok/s (300 tok)
  code   196608 |   37672 ms   5219 tok/s |   153.7 tok/s (300 tok)
  code   260000 |   50523 ms   5146 tok/s |   172.2 tok/s (300 tok)
 prose     1024 |     248 ms   4131 tok/s |   145.9 tok/s (300 tok)
 prose     4096 |     816 ms   5019 tok/s |   145.5 tok/s (300 tok)
 prose    16384 |    3086 ms   5308 tok/s |   129.4 tok/s (300 tok)
 prose    32768 |    6108 ms   5364 tok/s |   137.1 tok/s (300 tok)
 prose    65536 |   12382 ms   5293 tok/s |   127.7 tok/s (300 tok)
 prose   131072 |   24887 ms   5267 tok/s |   130.4 tok/s (300 tok)
 prose   196608 |   38262 ms   5139 tok/s |   132.2 tok/s (300 tok)
 prose   260000 |   52306 ms   4971 tok/s |   130.9 tok/s (300 tok)
```
