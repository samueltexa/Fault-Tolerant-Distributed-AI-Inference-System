# Demonstration recording guide

This is a practical recording outline, not a video or a claim that the final submission has been recorded. Use your own computer and show the live system running. Aim for a concise demonstration rather than explaining every source file. Confirm the professor's actual video requirements before recording.

## Before recording

1. Extract the project, activate its virtual environment, install dependencies, retrain (`python train_model.py`), export CSVs (`python export_data.py`) and verify artifacts (`python verify_artifacts.py`).
2. Run `python -m pytest -q` and save the output. Run `python benchmark.py --out results/my_full_run` (new directory) and `python plot_results.py results/my_full_run`. Audit with `python audit_results.py results/my_full_run`.
3. Close unrelated programs. Stop all local clusters before recording. Use the manual startup procedure in the README to keep W2's terminal accessible for failure and restart.

## Suggested recording sequence (adjust length as needed)

| Segment | Show | Explain |
|---|---|---|
| Introduction | Project title and architecture from README | One coordinator, three independent workers, one replicated digit model; inference rather than distributed training. |
| Model | Run `python train_model.py` and inspect the training metrics file | 1,797 samples, stratified split, StandardScaler + RBF SVC, held-out accuracy; workers load identical versions. |
| Startup | W1, W2, W3 and coordinator terminals; browser `/dashboard` | Separate processes and ports, HTTP message passing and readiness checks. |
| Normal serving | Select a held-out digit and click Predict, then Send 9 requests | Correct prediction, request ID, serving worker, rotation among healthy workers. |
| Failure and recovery | Stop W2 in its terminal, continue submitting requests, restart W2 | Coordinator detects unavailability; eligible workers continue; rejoin after health and hash checks. Explain that retries are bounded and inference is read-only. |
| Explicit retry | Stop the manual cluster; execute `python dashboard.py` | Automated process kill, retries where a request encounters a failed worker, rejoin and 503 when all workers are offline. A probe may detect a failure before a request encounters it, so a retry is not guaranteed on every run. |
| Evaluation | Local results and charts | Accuracy, routing distribution, throughput/latency comparison, request success through the failure phases; explain shared-host limitations. |
| Conclusion | Scope and limitations | Worker failover demonstrated; coordinator not replicated; no production high-availability or physical-cluster scalability claim. |

Use actual output, not fabricated screenshots. You can increase terminal font size. In the browser, the input grid, worker health, attempt count and recent requests are visible together. If the browser is unavailable, the CLI demo is sufficient. The `--delay 1.5` worker option and integration tests demonstrate timeout retries if a crash is detected before a request can reach the failed worker.

## Evidence for the report

- Model settings/accuracy/confusion matrix: `artifacts/digit_model.json` and the run's `model_metrics.json` snapshot.
- Prediction agreement: `correctness/summary.json` and `requests.csv`.
- Load balance: `routing/summary.json` and chart `routing.png`.
- Scale: `scale/scale_summary.csv`, nine per-trial summaries, throughput and latency plots.
- Crash: `failure/trial*/summary.json`, `injection_events.csv`, `health_events.csv`, `attempts.csv` and failure plots.
- Software and hardware: `environment.json` and `protocol.json`.
- Verification: `results/test_run.txt`, `results/dashboard_run.txt` and local audit output.

Use your own locally reproduced results in the final report. Describe the reference results as a separate container-based verification if you choose to include them. Do not claim a physical cluster unless you actually deploy and measure across separate hosts. Convert the final proposal and report to PDFs and submit the project ZIP and your recorded MP4 separately, following the professor's instructions.
