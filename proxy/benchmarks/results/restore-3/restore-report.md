# Restore cost and hit-rate (cold vs restored, paired)

Restore avoids re-prefill: overall hit-rate 100% at threshold 0.9; fastest size 72000 tokens at 713.05x.

| tokens | attempts | hit-rate | hit | partial | miss | cold p50 s | restored p50 s | speed-up | clears proven |
|---|---|---|---|---|---|---|---|---|---|
| 38000 | 2 | 100% | 2 | 0 | 0 | 44.572 | 0.118 | 377.73 | 2/2 |
| 72000 | 2 | 100% | 2 | 0 | 0 | 104.105 | 0.146 | 713.05 | 2/2 |

Cross-check: token-derived cached ratio agreed with usage details.

Hit is token-derived (`cached_tokens = prompt_total - prompt_n`), never latency-derived: a restore that returns OK and re-prefills the whole prompt is a miss.