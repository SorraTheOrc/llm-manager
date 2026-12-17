# Slot save cost

12 attempts, 12 ok (1.0), failures retained by class (0).

| tokens | attempts | ok | save p50 s | p90 s | max s | MiB | B/token | vs KV table | failures |
|---|---|---|---|---|---|---|---|---|---|
| 38000 | 2 | 2 | 0.133 | 0.271 | 0.271 | 748.8 | 20592.41 | — | — |
| 72000 | 2 | 2 | 0.183 | 0.415 | 0.415 | 1191.5 | 17320.90 | — | — |
| 100000 | 2 | 2 | 0.581 | 0.912 | 0.912 | 1556.0 | 16294.92 | — | — |

Every failure is counted in its class and never retried: the intermittent save ReadTimeout is part of the measured cost.