# Long-context reasoning (bozenai long-eval --reason --seeds 2), thinking off, greedy, 2026-11-28
```
  length  seed | multi-needle var-chain   count  two-hop | overall
   65462     0 |         100%       71%      ok       0% |     68%   (bells 6 answered Some(6))
   65468     1 |         100%      100%   wrong       0% |     50%   (bells 5 answered Some(4))
  131001     0 |         100%       60%   wrong       0% |     40%   (bells 6 answered Some(5))
  131005     1 |         100%       62%   wrong       0% |     41%   (bells 5 answered Some(4))
  262067     0 |         100%       67%   wrong       0% |     42%   (bells 6 answered Some(7))
  262073     1 |         100%       67%   wrong     100% |     67%   (bells 5 answered Some(4))
  524214     0 |         100%       83%   wrong       0% |     46%   (bells 6 answered Some(4))
  524217     1 |         100%       67%   wrong       0% |     42%   (bells 5 answered Some(3))
 1048498     0 |          50%       60%   wrong       0% |     28%   (bells 6 answered Some(4))
 1048501     1 |         100%       20%   wrong       0% |     30%   (bells 5 answered Some(2))

summary (mean over 2 seeds):
  length | multi-needle var-chain   count  two-hop | overall
     64k |         100%       86%     50%       0% |     59%
    128k |         100%       61%      0%       0% |     40%
    256k |         100%       67%      0%      50% |     54%
    512k |         100%       75%      0%       0% |     44%
   1024k |          75%       40%      0%       0% |     29%

```

## Thinking on, sampled (t 1.0, top_p 0.95, top_k 20), 8192-token budget
```
thinking on, sampled: temperature 1, top_p 0.95, top_k 20
  length  seed | multi-needle var-chain   count  two-hop | overall
  (seed 0: 2994 generated tokens)
   65460     0 |         100%      100%   wrong     100% |     75%   (bells 6 answered Some(5))
  (seed 1: 6206 generated tokens)
   65466     1 |         100%      100%      ok     100% |    100%   (bells 5 answered Some(5))
  (seed 0: 3864 generated tokens)
  131002     0 |         100%      100%   wrong     100% |     75%   (bells 6 answered Some(5))
  (seed 1: 3498 generated tokens)
  131001     1 |         100%      100%      ok     100% |    100%   (bells 5 answered Some(5))
  (seed 0: 5973 generated tokens)
  262074     0 |         100%      100%   wrong     100% |     75%   (bells 6 answered Some(5))
  (seed 1: thinking did not finish within the budget; 8192 tokens)
  (seed 1: 8192 generated tokens)
  262067     1 |           0%        0%   wrong       0% |      0%   (bells 5 answered None)
  (seed 0: thinking did not finish within the budget; 8192 tokens)
  (seed 0: 8192 generated tokens)
  524211     0 |           0%        0%   wrong       0% |      0%   (bells 6 answered None)
  (seed 1: 1883 generated tokens)
  524214     1 |         100%       60%   wrong     100% |     65%   (bells 5 answered Some(2))
  (seed 0: 4842 generated tokens)
 1048499     0 |          33%       40%   wrong     100% |     43%   (bells 6 answered Some(4))
  (seed 1: 4228 generated tokens)
 1048499     1 |          83%       80%   wrong     100% |     66%   (bells 5 answered Some(2))

summary (mean over 2 seeds):
  length | multi-needle var-chain   count  two-hop | overall
     64k |         100%      100%     50%     100% |     88%
    128k |         100%      100%     50%     100% |     88%
    256k |          50%       50%      0%      50% |     38%
    512k |          50%       30%      0%      50% |     32%
   1024k |          58%       60%      0%     100% |     55%

```
