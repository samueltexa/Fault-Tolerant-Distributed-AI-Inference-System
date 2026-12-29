# Fault-Tolerant Distributed AI Inference System

**Alinda Samuel (Student ID: 611521410)**  
Distributed Systems, National Dong Hwa University  
Instructor: Prof. Shiow-yang Wu

## 1. Project purpose and architecture

This project implements a CPU-based distributed AI inference application for handwritten digit recognition. It combines machine learning inference with model replication, HTTP message passing, load balancing, concurrent request handling, health monitoring, bounded failover and worker recovery.

The client sends 64 grayscale pixel values representing an 8 × 8 image to the coordinator. The coordinator validates the request, selects an eligible worker, forwards the request, validates the returned result and responds to the client. It does not execute model inference itself. Each worker is an independent operating-system process with an in-memory replica of the same trained model.

![System architecture](images/Architecture.png)

| Component | Local address | Responsibility |
|---|---|---|
| Coordinator | 127.0.0.1:8000 | Scheduling, health checks, version validation, deadlines and retries |
| W1 | 127.0.0.1:8001 | AI model replica 1 |
| W2 | 127.0.0.1:8002 | AI model replica 2 |
| W3 | 127.0.0.1:8003 | AI model replica 3 |
| W4 | 127.0.0.1:8004 | AI model replica 4 |
| Client / dashboard | Coordinator HTTP endpoints | Submit and observe prediction requests |
| Cluster manager | Local process-control bridge (dynamic port) | Start, stop, restart and delay worker processes |

The coordinator supports random and round-robin scheduling. It probes every configured worker, verifies the worker identity and SHA-256 model version, and excludes unavailable or mismatched replicas. A worker that returns to readiness and reports the expected version automatically rejoins. Requests are read-only and may be retried on a different eligible worker, within per-attempt and overall deadlines. An attempt is not the same as a logical request.

![Inference workflow](images/System_working.png)

## 2. Requirements and setup

- Python **3.13.5**, the tested interpreter; use the exact dependency versions in `requirements.txt`.
- A standard CPU-based computer with available TCP ports 8000–8004, 18000–18004 and 18080–18084 for the full automated workflow.
- Internet access is needed for the initial package installation. The dataset is bundled with scikit-learn and does not require an external download.
- Node.js is optional and used only to run the dashboard JavaScript logic checks in section 6. It is not required to run the system.

Extract this ZIP and open a terminal in the directory containing this README.

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on macOS/Linux:

```bash
source .venv/bin/activate
```

Or on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Automated reproduction

With the virtual environment activated, stop any running cluster and execute the following command from the project root on Windows, Linux or macOS:

```bash
python run_all.py
```

The script installs dependencies, trains the model, exports the dataset, verifies the artifacts, runs all tests and demonstrations, executes the benchmarks, audits the results and generates the charts. JavaScript tests run if Node.js is installed. All commands execute in sequence, stopping if a command fails. Generated logs, results and charts are saved in a new timestamped directory under `results/verification/`.

To reproduce the experiments using the supplied model and dataset without retraining:

```bash
python run_all.py --keep-model
```

To launch the dashboard after completing the automated workflow:

```bash
python run_all.py --dashboard
```

Open `http://127.0.0.1:8000/dashboard` in a browser. Both options can be combined.

### Manual installation

To execute the individual commands in the following sections instead, install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 3. AI model and dataset

The model uses `sklearn.datasets.load_digits()`, containing 1,797 labeled grayscale handwritten digits (classes 0–9), with 64 features per image and pixel intensities from 0 to 16.

The supplied artifact is a scikit-learn pipeline of `StandardScaler` and a Support Vector Classifier with an RBF kernel (C=1.0, gamma=scale). Training uses a stratified 80/20 split with random seed 42: 1,437 training samples and 360 held-out testing samples. The supplied model achieved 97.5% held-out accuracy (351 of 360). Model metrics, the confusion matrix, and exact model/dataset hashes are recorded in `artifacts/digit_model.json`.

![Model training and data flow](images/Training.png)

The trained artifact and data are already included. Start by verifying them without changing them:

```bash
python verify_artifacts.py
```

To regenerate the model and dataset locally, first stop all worker and coordinator processes. Then run:

```bash
python train_model.py
python export_data.py
python verify_artifacts.py
```

These commands replace the model/data artifacts with locally generated ones. Restart all services together afterward to ensure a consistent version. Only load trusted, locally generated or supplied model artifacts.

## 4. Start and demonstrate the system

### Interactive browser dashboard

Start a four-worker cluster. Keep the terminal running:

```bash
python cluster.py
```

Visit `http://127.0.0.1:8000/dashboard` in a browser. The default mode is random scheduling. To demonstrate round-robin instead, stop the cluster with Ctrl+C and launch it using:

```bash
python cluster.py --routing round-robin
```

The dashboard shows the actual worker ports, process IDs, model hashes, readiness, current scheduling policy, completed predictions, worker counters and request attempts. Use the cluster-manager launch mode to enable process controls.

![Dashboard reference screenshot from the original implementation](images/SystemDisplay.png)

The dashboard visualizes system activity using actual sequenced coordinator events, including incoming requests, completed inference attempts and failed requests. Recent events are retrieved through periodic polling and displayed as animated request paths between the coordinator and workers. During high workloads, event sampling maintains visualization responsiveness. The animation reflects actual request processing and worker activity, while the pause control allows visualization playback to be managed independently of ongoing inference operations.

Suggested demonstration:

1. Verify all four replicas are ready and their reported SHA-256 hashes match.
2. Select held-out sample #0 (true label 5), load it and click **Predict digit**. Alternatively, draw an 8 × 8 digit; a custom drawing may be misclassified.
3. Click **Send 12 requests (Parallel)** to submit concurrent requests and observe real worker counters. Random allocation need not be uniform.
4. Crash W1 and wait for the coordinator to show three eligible workers. Submit another batch. Stop W3 gracefully to demonstrate operation with two remaining workers. The coordinator only routes to eligible workers.
5. Restart W1 and W3, then wait for four healthy replicas and inspect their new process IDs.
6. Simulate a 1.5-second inference delay on W4. That worker can still answer readiness checks, but a request assigned to it can exceed the one-second attempt timeout and retry on another eligible worker. Observe the attempt count and events. Timing and destination vary with the scheduling policy. Clear the delay.
7. Crash all workers, wait until zero replicas are eligible, and submit a request. Expect HTTP 503 (no usable worker). Start all workers again, wait for health checks, then predict another digit.
8. The **Reset Metrics** control is available when requests are idle. It clears in-memory counters and recent events, not the append-only log. A reset during active inference is rejected with HTTP 409 and can be retried after requests finish.

On POSIX systems, crash and graceful stop use the operating-system process kill/terminate signals (SIGKILL/SIGTERM). On Windows, the equivalent subprocess lifecycle operations are used; POSIX signal semantics do not apply.

### Command-line demonstration and client

Note: Do not run demo.py and cluster.py simultaneously using the same ports

```bash
python demo.py
```

The self-contained demonstration starts four workers, verifies round-robin operation, kills and restarts W2, and checks complete outage handling. It writes real process and coordinator logs. In a separate terminal with a cluster already running, try:

```bash
python client.py --index 0
python client.py --status
```

API documentation: `http://127.0.0.1:8000/docs`.

Use Ctrl+C to stop a managed cluster and its child processes. Do not run two clusters using the same ports. Use `--port` to choose a different base port if necessary.

## 5. API and fault budget

Worker endpoints:

| Method and path | Purpose |
|---|---|
| GET /health | Readiness, worker identity, model version and configured delay |
| POST /predict | Inference on exactly 64 bounded numeric pixel values |
| POST /control/delay | Controlled artificial inference delay for testing |

Coordinator endpoints:

| Method and path | Purpose |
|---|---|
| GET /status | Current workers, settings, active request count and counters |
| POST /predict | Validates input, assigns an eligible worker and performs bounded retry |
| GET /dashboard | Browser demonstration interface |
| GET /dashboard/samples | Held-out samples for the editable digit grid |
| GET /dashboard/state | Actual worker/process states, recent activity and sequenced flow events |
| POST /control/workers/{worker_id}/stop | Stop or crash a managed worker |
| POST /control/workers/{worker_id}/start | Restart a worker |
| POST /control/workers/{worker_id}/delay | Change a worker's artificial delay |
| POST /control/workers/stop-all | Stop all managed workers |
| POST /control/workers/start-all | Start all stopped workers |
| POST /control/reset | Reset in-memory metrics when idle (409 if active) |

The default health interval is 1 second, health probe timeout 0.5 seconds, inference attempt deadline 1 second and overall logical-request deadline 3 seconds. At most four distinct replicas are attempted in the four-worker configuration, subject to those deadlines. HTTP 422 indicates invalid input, HTTP 503 no usable worker, HTTP 504 overall deadline expiry. A wrong identity, wrong model version, failed request, or timeout is never accepted as a successful inference.

## 6. Verification and benchmarks

Stop any existing cluster before running the tests and the benchmark. Tests use independent local worker/coordinator processes on their own test ports.

```bash
python verify_artifacts.py
python -m pytest -q
```

Optional dashboard JavaScript logic checks (requires a recent Node.js with `node:test`):

```bash
node --test tests/test_dashboard_logic.js
```

These checks test the actual event-consumption and routing-description logic without a GUI runtime. Open the dashboard locally for visual and interaction verification.

The separate random-mode interface check exercises real four-worker HTTP controls, parallel predictions, observed activity, two stopped workers, restart, delay-based failover, total outage and restoration:

```bash
python tests/check_random_demo.py --out results/random_demo_check_01
```


To reproduce all performance experiments, use a **new empty** result directory:

```bash
python benchmark.py --out results/local_run_01
python audit_results.py results/local_run_01
python plot_results.py results/local_run_01
python tests/check_benchmark_evidence.py results/local_run_01 --summary results/local_run_01_independent_summary.json
```

The default protocol uses round-robin scheduling to make the comparison repeatable:

| Experiment | Configuration |
|---|---|
| Correctness | Four workers, all 360 held-out samples; compare with local model predictions |
| Routing | Four workers, 40 sequential requests; expected 10 per worker |
| Scaling | One, two, three and four workers; three trials per configuration; 300 measured requests per trial; concurrency 10; 30 warm-up requests excluded per trial |
| Worker failure and recovery | Four workers with W2 killed at approximately 20 seconds and restarted at approximately 40 seconds; three 60-second trials at two requests per second |

Latency is end-to-end client response time. Report median and p95 for successful requests and separate failure latencies. Throughput is successful logical requests per measured second. Failure phases are classified by dispatch phase; a request sent before the kill may encounter a failure while in flight. Worker-start and health event timestamps are saved separately. Retries count additional attempts and an individual request may succeed after an earlier attempt failed; attempts must not be counted as additional logical successes.

The verification directory and its contents are generated by the automated reproduction script. The full four-worker protocol records raw request and attempt CSVs, coordinator health events, model and environment metadata, per-trial summaries, charts, and audit output. Local times, throughput and latency will differ with hardware and load.

## 7. Project files

```text
Fault-Tolerant-Distributed-AI-Inference-System/
├── artifacts
│   ├── digit_model.joblib
│   ├── digit_model.json
│   └── README.md
├── audit_results.py
├── benchmark.py
├── client.py
├── cluster.py
├── common.py
├── coordinator.py
├── data
│   ├── digits_split.npz
│   ├── README.md
│   ├── test_samples.csv
│   └── train_samples.csv
├── demo.py
├── export_data.py
├── images
│   ├── Architecture.png
│   ├── SystemDisplay.png
│   ├── System_working.png
│   └── Training.png
├── plot_results.py
├── pytest.ini
├── README.md
├── requirements.txt
├── results
│   └── README.md
├── schemas.py
├── tests
│   ├── check_benchmark_evidence.py
│   ├── check_random_demo.py
│   ├── test_dashboard_logic.js
│   ├── test_integration.py
│   └── test_unit.py
├── train_model.py
├── verify_artifacts.py
├── web
│   └── dashboard.html
└── worker.py
```

## 8. Scope and limitations

- The coordinator is a single point of failure.
- The system was tested using independent processes on a single computer.
- Performance depends on available computational resources and communication overhead.
- The system supports worker fault tolerance, not coordinator fault tolerance.
