# Chunked cache reuse (n_cache_reuse)

Build: b13115-98c7da373
Run label: cache_reuse_20261217_4096
Llama-server log: /var/log/llama-proxy/llama-server.log
Thresholds swept: 64, 256, 1024 (baseline threshold 0)

## Gate and recommendation

Correctness gate (AC1): FAIL — 18 comparisons, 12 mismatch(es), shapes checked: cold_control, cross_slot, exact_replay, one_turn_extension, prefix_drift, removed_mid_block
Server support: UNSUPPORTED — llama-server logged 'cache reuse is not supported - ignoring n_cache_reuse' on 15 reuse-on request(s)
Unattributed log markers: 0
**Decision: NO_GO** — failure mode: cache_reuse_unsupported

llama-server refused the per-request n_cache_reuse field on 15 reuse-on request(s) ('cache reuse is not supported - ignoring n_cache_reuse'), so no chunk was shifted; chunked KV reuse is structurally unavailable on this build and configuration (llama_kv_cache::get_can_shift() is false under M-RoPE's n_pos_per_embd() > 1). Do not retry this lever until the engine or model geometry changes.

## Reuse fraction and shift cost per shape and threshold

Cached ratio and prompt wall time are shown as mean / median. Shift cost is the reuse-on prompt wall time beyond the residual prefill expected at the baseline rate; avoided re-prefill is the baseline prompt time for the tokens no longer processed; net saved = avoided - shift overhead.

| shape | tokens | threshold | base cached ratio | reuse cached ratio | delta ratio | base prompt ms | reuse prompt ms | net saved ms | avoided ms | shift overhead ms | log chunks | log tokens |
|---|---|---:|---|---|---|---|---|---|---|---|---:|---:|
| cold_control | 4096 | 1024 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 4269.4 / 4269.4 | 4264.0 / 4264.0 | 5.4 / 5.4 | 0.0 / 0.0 | -5.4 / -5.4 | 0 | 0 |
| cold_control | 4096 | 256 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 4269.4 / 4269.4 | 4265.6 / 4265.6 | 3.8 / 3.8 | 0.0 / 0.0 | -3.8 / -3.8 | 0 | 0 |
| cold_control | 4096 | 64 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 4269.4 / 4269.4 | 4261.9 / 4261.9 | 7.5 / 7.5 | 0.0 / 0.0 | -7.5 / -7.5 | 0 | 0 |
| cross_slot | 4096 | 1024 | 0.755 / 0.755 | 0.755 / 0.755 | 0.000 / 0.000 | 1191.7 / 1191.7 | 1197.2 / 1197.2 | -5.5 / -5.5 | 0.0 / 0.0 | 5.5 / 5.5 | 0 | 0 |
| cross_slot | 4096 | 256 | 0.755 / 0.755 | 0.755 / 0.755 | 0.000 / 0.000 | 1191.7 / 1191.7 | 1181.7 / 1181.7 | 10.0 / 10.0 | 0.0 / 0.0 | -10.0 / -10.0 | 0 | 0 |
| cross_slot | 4096 | 64 | 0.755 / 0.755 | 0.755 / 0.755 | 0.000 / 0.000 | 1191.7 / 1191.7 | 1185.3 / 1185.3 | 6.4 / 6.4 | 0.0 / 0.0 | -6.4 / -6.4 | 0 | 0 |
| exact_replay | 4096 | 1024 | 0.999 / 0.999 | 0.999 / 0.999 | 0.000 / 0.000 | 82.1 / 82.1 | 80.9 / 80.9 | 1.2 / 1.2 | 0.0 / 0.0 | -1.2 / -1.2 | 0 | 0 |
| exact_replay | 4096 | 256 | 0.999 / 0.999 | 0.999 / 0.999 | 0.000 / 0.000 | 82.1 / 82.1 | 80.4 / 80.4 | 1.7 / 1.7 | 0.0 / 0.0 | -1.7 / -1.7 | 0 | 0 |
| exact_replay | 4096 | 64 | 0.999 / 0.999 | 0.999 / 0.999 | 0.000 / 0.000 | 82.1 / 82.1 | 79.1 / 79.1 | 3.0 / 3.0 | 0.0 / 0.0 | -3.0 / -3.0 | 0 | 0 |
| one_turn_extension | 4096 | 1024 | 0.755 / 0.755 | 0.755 / 0.755 | 0.000 / 0.000 | 1172.4 / 1172.4 | 1176.1 / 1176.1 | -3.7 / -3.7 | 0.0 / 0.0 | 3.7 / 3.7 | 0 | 0 |
| one_turn_extension | 4096 | 256 | 0.755 / 0.755 | 0.755 / 0.755 | 0.000 / 0.000 | 1172.4 / 1172.4 | 1173.0 / 1173.0 | -0.6 / -0.6 | 0.0 / 0.0 | 0.6 / 0.6 | 0 | 0 |
| one_turn_extension | 4096 | 64 | 0.755 / 0.755 | 0.755 / 0.755 | 0.000 / 0.000 | 1172.4 / 1172.4 | 1170.2 / 1170.2 | 2.2 / 2.2 | 0.0 / 0.0 | -2.2 / -2.2 | 0 | 0 |
| prefix_drift | 4096 | 1024 | 0.003 / 0.003 | 0.003 / 0.003 | 0.000 / 0.000 | 4130.4 / 4130.4 | 4138.6 / 4138.6 | -8.2 / -8.2 | 0.0 / 0.0 | 8.2 / 8.2 | 0 | 0 |
| prefix_drift | 4096 | 256 | 0.003 / 0.003 | 0.003 / 0.003 | 0.000 / 0.000 | 4130.4 / 4130.4 | 4124.2 / 4124.2 | 6.2 / 6.2 | 0.0 / 0.0 | -6.2 / -6.2 | 0 | 0 |
| prefix_drift | 4096 | 64 | 0.003 / 0.003 | 0.003 / 0.003 | 0.000 / 0.000 | 4130.4 / 4130.4 | 4172.4 / 4172.4 | -42.0 / -42.0 | 0.0 / 0.0 | 42.0 / 42.0 | 0 | 0 |
| removed_mid_block | 4096 | 1024 | 0.784 / 0.784 | 0.784 / 0.784 | 0.000 / 0.000 | 996.0 / 996.0 | 985.7 / 985.7 | 10.2 / 10.2 | 0.0 / 0.0 | -10.2 / -10.2 | 0 | 0 |
| removed_mid_block | 4096 | 256 | 0.784 / 0.784 | 0.784 / 0.784 | 0.000 / 0.000 | 996.0 / 996.0 | 990.6 / 990.6 | 5.4 / 5.4 | 0.0 / 0.0 | -5.4 / -5.4 | 0 | 0 |
| removed_mid_block | 4096 | 64 | 0.784 / 0.784 | 0.784 / 0.784 | 0.000 / 0.000 | 996.0 / 996.0 | 999.9 / 999.9 | -4.0 / -4.0 | 0.0 / 0.0 | 4.0 / 4.0 | 0 | 0 |

## Correctness mismatches

- exact_replay threshold 64: output_diverged (prompt sha256 763007336afcecf91bc1d0e824d38cf44237f3a148300c6ba63f6b60999d2040); offending prompt excerpt: 'SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z target=4096\n924504,749483,703146,265313,990641,118196,233367,20199,84561,986495,756707,196690,755263,853229,539484,258811,29281,480809,919967,112778,6…'
- exact_replay threshold 256: output_diverged (prompt sha256 763007336afcecf91bc1d0e824d38cf44237f3a148300c6ba63f6b60999d2040); offending prompt excerpt: 'SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z target=4096\n924504,749483,703146,265313,990641,118196,233367,20199,84561,986495,756707,196690,755263,853229,539484,258811,29281,480809,919967,112778,6…'
- exact_replay threshold 1024: output_diverged (prompt sha256 763007336afcecf91bc1d0e824d38cf44237f3a148300c6ba63f6b60999d2040); offending prompt excerpt: 'SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z target=4096\n924504,749483,703146,265313,990641,118196,233367,20199,84561,986495,756707,196690,755263,853229,539484,258811,29281,480809,919967,112778,6…'
- prefix_drift threshold 64: output_diverged (prompt sha256 23c3fd92224056dbcb61706b450e08fb02863d20a05d772548d8b03ff52884da); offending prompt excerpt: 'DRIFTED-HEAD SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z target=4096\n924504,749483,703146,265313,990641,118196,233367,20199,84561,986495,756707,196690,755263,853229,539484,258811,29281,480809,91…'
- prefix_drift threshold 256: output_diverged (prompt sha256 23c3fd92224056dbcb61706b450e08fb02863d20a05d772548d8b03ff52884da); offending prompt excerpt: 'DRIFTED-HEAD SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z target=4096\n924504,749483,703146,265313,990641,118196,233367,20199,84561,986495,756707,196690,755263,853229,539484,258811,29281,480809,91…'
- prefix_drift threshold 1024: output_diverged (prompt sha256 23c3fd92224056dbcb61706b450e08fb02863d20a05d772548d8b03ff52884da); offending prompt excerpt: 'DRIFTED-HEAD SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z target=4096\n924504,749483,703146,265313,990641,118196,233367,20199,84561,986495,756707,196690,755263,853229,539484,258811,29281,480809,91…'
- removed_mid_block threshold 64: output_diverged (prompt sha256 763007336afcecf91bc1d0e824d38cf44237f3a148300c6ba63f6b60999d2040); offending prompt excerpt: 'SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z target=4096\n924504,749483,703146,265313,990641,118196,233367,20199,84561,986495,756707,196690,755263,853229,539484,258811,29281,480809,919967,112778,6…'
- removed_mid_block threshold 256: output_diverged (prompt sha256 763007336afcecf91bc1d0e824d38cf44237f3a148300c6ba63f6b60999d2040); offending prompt excerpt: 'SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z target=4096\n924504,749483,703146,265313,990641,118196,233367,20199,84561,986495,756707,196690,755263,853229,539484,258811,29281,480809,919967,112778,6…'
- removed_mid_block threshold 1024: output_diverged (prompt sha256 763007336afcecf91bc1d0e824d38cf44237f3a148300c6ba63f6b60999d2040); offending prompt excerpt: 'SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z target=4096\n924504,749483,703146,265313,990641,118196,233367,20199,84561,986495,756707,196690,755263,853229,539484,258811,29281,480809,919967,112778,6…'
- cold_control threshold 64: output_diverged (prompt sha256 39bf9332c8e85e7685a602aaf1863e8aad2452be60b51bb3d1ef9d60b0aa5f95); offending prompt excerpt: 'SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z-cold-unseen target=4096\n425742,27618,541708,285815,495844,886973,89464,637579,938204,955246,400898,566751,185895,246547,452389,239185,214909,498809,86…'
- cold_control threshold 256: output_diverged (prompt sha256 39bf9332c8e85e7685a602aaf1863e8aad2452be60b51bb3d1ef9d60b0aa5f95); offending prompt excerpt: 'SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z-cold-unseen target=4096\n425742,27618,541708,285815,495844,886973,89464,637579,938204,955246,400898,566751,185895,246547,452389,239185,214909,498809,86…'
- cold_control threshold 1024: output_diverged (prompt sha256 39bf9332c8e85e7685a602aaf1863e8aad2452be60b51bb3d1ef9d60b0aa5f95); offending prompt excerpt: 'SLOT SAVE/RESTORE BENCHMARK salt=20261217T114156Z-cold-unseen target=4096\n425742,27618,541708,285815,495844,886973,89464,637579,938204,955246,400898,566751,185895,246547,452389,239185,214909,498809,86…'
