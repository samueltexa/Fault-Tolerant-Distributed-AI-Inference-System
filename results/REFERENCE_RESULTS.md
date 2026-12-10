# Reference execution results

These are actual measurements collected on one container host from the final worker/coordinator implementation, not measurements on the student's laptop. Use a fresh local run for final reporting.

- Python: 3.13.5; platform: Linux-6.18.64-x86_64-with-glibc2.41.
- AI model: 97.50% held-out accuracy (360 samples).
- Correctness: 360/360 returned; 0 mismatches versus local inference.
- Routing: {'W1': 10, 'W2': 10, 'W3': 10}; expected cycle matched: True.
- Automated tests: 18 passed; see `test_run.txt`. The CLI demo also completed with an actual retry, recovery and expected 503.
- Browser page and sample endpoints passed integration tests; JavaScript syntax check passed. The environment blocked Chromium navigation to localhost, so interactive browser rendering was not verified here. The CLI demonstration is fully tested.

## Scaling experiment

Three trials per configuration; 300 requests per trial, concurrency 10, 30 warm-up requests excluded. The following columns are arithmetic means of per-trial summaries, not pooled latency quantiles.

| Workers | Mean throughput (req/s) | Mean median latency (ms) | Mean p95 latency (ms) | Successful / submitted |
|---:|---:|---:|---:|---:|
| 1 | 485.74 | 16.94 | 40.60 | 900/900 |
| 2 | 609.11 | 14.56 | 26.90 | 900/900 |
| 3 | 581.82 | 15.18 | 32.29 | 900/900 |

Results reflect a small CPU inference workload on a shared host. The three-worker measurements vary across trials; no claim of physical cluster speedup follows. See raw per-trial records and figures.

## Failure experiment

One 60-second trial at two requests per second (the script defaults to three trials). W2 was killed at 20.014 s and restart was requested at 40.001 s. The coordinator confirmed rejoin at 43.116 s.
- 120/120 successful logical requests, 1 request(s) with multiple attempts; p95 successful latency 11.022 ms.
- Observed down-transition time relative to process stop: 0.000 s (UTC log timestamps; may be negative if the coordinator detected the failure while termination was still being confirmed).
- Observed healthy-transition time after restart requested: 3.046 s (includes startup).

| Dispatch phase | Successful / submitted | Worker counts |
|---|---:|---|
| before_failure | 41/41 | {'W1': 14, 'W2': 13, 'W3': 14} |
| worker_down | 39/39 | {'W3': 20, 'W1': 19} |
| restarting | 7/7 | {'W1': 4, 'W3': 3} |
| recovered | 33/33 | {'W2': 11, 'W3': 11, 'W1': 11} |

The observed success rate is limited to this experiment and fault model. It does not establish tolerance to coordinator failure or arbitrary network partitions.

## Reproducibility

Run `python benchmark.py --out results/my_full_run` followed by `python plot_results.py results/my_full_run` and `python audit_results.py results/my_full_run`. The reference audit reconciled 3,210 distinct logical requests across 12 completed experiments with zero warnings.
