# Fault-Tolerant Distributed AI Inference System

**Alinda Samuel | Student ID 611521410**  
National Dong Hwa University • Distributed Systems • Instructor Prof. Shiow-yang Wu

This CPU-based academic project implements a trained handwritten-digit classifier across independent HTTP worker processes. A central coordinator distributes inference requests, monitors worker availability, verifies model consistency and automatically retries failed requests. The project demonstrates fundamental distributed systems principles, including load balancing, model replication, interprocess communication, fault tolerance, scalability and performance evaluation in an AI inference environment.

## 1. Architecture

Each worker loads its **own in-memory replica** of the same serialized model at startup. The coordinator checks SHA-256 model identity; it does not run the classifier. All processes use real TCP/HTTP requests even on localhost. They can run on separate hosts, but the included reference experiments were conducted on one host. The coordinator is a single point of failure and is not replicated.
![System Architecture](images/Architecture.png)

## 2. Requirements and first run

- Python **3.11–3.13** recommended; the included reference run used Python 3.13.5 and the pinned dependencies in `requirements.txt`. Other Python/OS combinations have not been validated here.
- A CPU-only laptop or desktop; enough RAM for several small Python processes; TCP ports 8000–8003 (or a different contiguous range). Internet is needed to install packages if not cached. The digits dataset ships with scikit-learn; no external data download, account, GPU, API key, or paid service is required.
- Extract the ZIP, then open a terminal in `Fault-Tolerant-Distributed-AI-Inference-System` (the folder containing `README.md`).

### 2.1 Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

If activation is blocked, use `.venv\Scripts\python.exe` on Windows or `.venv/bin/python` on macOS/Linux in place of `python` in every command. On systems where `python` is not installed as an alias, use `python3` for creating the environment.

### 2.2 Install dependencies, prepare the model, and run tests
```bash
python -m pip install --upgrade pip      # Update the package installer
python -m pip install -r requirements.txt # Install project dependencies
python train_model.py                    # Train, evaluate and save the AI model
python export_data.py                    # Export training and testing data to CSV
python verify_artifacts.py               # Verify data integrity and reproduce model accuracy
python -m pytest -q                      # Run automated tests in quiet mode
```

The training and export steps are intentionally included even though a reference model and split are supplied. This lets you regenerate them locally, avoids cross-version pickle issues, and makes the project independent of the prebuilt artifact. **Only load trusted local joblib files.** Retraining replaces the default artifact and dataset; stop all services first and restart the coordinator and every worker afterwards. Prior benchmark results remain historical and are identified by model/data hashes.

#### Model Training and Data Flow

The `train_model.py` script loads the built-in handwritten digits dataset from scikit-learn into memory, splits it into training and testing sets, and trains the classifier.

The trained model is saved in `artifacts/`, while the dataset split is saved in `data/digits_split.npz`.

The `export_data.py` script reads this NumPy file and exports the training and testing samples into readable CSV files. It does not retrain the model.

![Model Training and Data Flow](images/Training.png)


## 3. Demonstration

### 3.1 Automated Command-Line Interface (CLI) Demonstration

This demonstration runs entirely in the terminal and does not require a browser or graphical user interface.
The script automatically starts the coordinator and three independent
worker processes and demonstrates the following:

- Normal operation and round-robin load balancing.
- Handwritten digit prediction.
- Worker failure through actual process termination.
- Automatic request retry and redirection to available workers.
- Worker recovery and reintegration into the system.
- HTTP 503 response when all workers are unavailable.

The results are displayed directly in the terminal, including predictions, assigned workers, response latency, worker health
and request statistics.

#### Run the following command from the project directory:

```bash
python demo.py
```
### Note:
 - Do not run both **python demo.py** and **python cluster.py** simultaneously, as they use the same network ports.

### Browser demonstration


### 3.2 Interactive Web-Based Graphical User Interface (GUI) Demonstration

This demonstration provides a browser-based interface for interacting
with the distributed AI inference system in real time.

The interface allows users to:

- Draw handwritten digits using an editable 8×8 pixel grid.
- Load existing images from the held-out test dataset.
- Submit images for AI inference.
- View the predicted digit and the worker responsible for processing it.
- Monitor worker availability, response latency and request attempts.
- Send multiple requests to demonstrate round-robin load balancing.
- View recent prediction requests and their results.

#### Start the distributed system (Terminal 1):

```bash
python cluster.py # Keep this running throughout the demonstration.
```

#### Access the graphical interface:

Open the following URL in your web browser:

http://127.0.0.1:8000/demo

The interactive API documentation is also available at:

http://127.0.0.1:8000/docs

#### Optional: Interact with the system through the CLI (Terminal 2)

While the cluster is running, open another terminal in the project
directory with the Python environment activated.

```bash
python client.py --status   # Check coordinator and worker status
python client.py --index 7  # Submit test image at index 7 for prediction
```

#### Stop the distributed system

Press `Ctrl+C` in Terminal 1 to stop the coordinator and all
worker processes.

**Note:** Unlike the automated CLI demonstration, this demonstration
allows users to interact with the running system manually.
The browser interface monitors worker availability but does not
terminate or restart worker processes.

### 3.3 Manual Server Deployment and Live Failure Injection

This demonstration allows individual control of the coordinator
and worker processes to demonstrate fault tolerance and recovery
under manually controlled failure conditions.


In terminal 1:

```bash
python cluster.py
```

Open `http://127.0.0.1:8000/demo` in a recent browser. The page shows an editable 8×8 digit grid, held-out samples, latest prediction, serving worker, attempt count, latency, health and recent request history. Select a test sample and send nine sequential requests to demonstrate rotation. The API documentation is also available at `http://127.0.0.1:8000/docs`.

In terminal 2:

```bash
python client.py --status
python client.py --index 7
```

Ctrl+C in terminal 1 stops the launcher and its worker processes. Browser controls do not manipulate processes. For a controlled manual failure/restart, use the individual-server commands below.

### Manual startup and live failure injection (five terminals)

Open four terminals in the same project directory, with the environment activated. Run one command in each:

```bash
python worker.py --id W1 --port 8001
python worker.py --id W2 --port 8002
python worker.py --id W3 --port 8003
python coordinator.py --port 8000 --log results/manual/coordinator.jsonl
```

Open the browser page or use a fifth terminal for `python client.py --status` and `python client.py --index 0`. Confirm all workers are healthy and their model versions match. Stop W2 with Ctrl+C (graceful shutdown), then send more predictions and inspect status. Restart W2 with its original command; the coordinator's next successful probe returns it to service. The automated demo and benchmark use actual abrupt process termination instead of graceful shutdown. For a controlled slow worker, start W2 with `--delay 1.5` while W1 and W3 remain normal; the default one-second attempt timeout should cause a retry when W2 is selected. Restore W2 without the artificial delay after testing.

## 4. Retraining and experimentation

The default pipeline is `StandardScaler` followed by an RBF-kernel `SVC` with `C=1.0`, `gamma=scale`. The 1,797 original digits have 64 features in [0,16] and labels 0–9. A stratified 80/20 split with random seed 42 yields 1,437 training examples and 360 held-out examples. Scaling is fitted only on training data. No test examples are used to fit the default classifier.

```bash
python train_model.py --help
python train_model.py --seed 42 --test-size 0.2 --c 2.0 --gamma scale
python export_data.py
python verify_artifacts.py
```

This is an example of retraining, not a recommended tuning result. To compare model variants fairly, avoid repeatedly choosing hyperparameters on the final test set; use validation or cross-validation on training data. Retain the default split when comparing system throughput, and do not change the model across configurations. Use `--model` and `--data` to save experimental variants separately (choose a `.joblib` and `.npz` extension); default launchers and benchmark scripts use the default paths. For a different default model, retrain to those paths and regenerate CSV exports. If using alternate paths manually, specify the same model artifact for all workers and the coordinator and the corresponding data path for the client.

`artifacts/digit_model.json` records training settings, held-out accuracy, classification report, confusion matrix, model hash, dataset hash and software versions. `data/digits_split.npz` stores features, labels and source indices for both splits. `export_data.py` writes human-readable CSVs. The model artifact and data split are a pair; `verify_artifacts.py` checks both hashes and reproduces accuracy.

## 5. API contract

All endpoints are JSON except the optional HTML demo and its sample CSV. FastAPI generates interactive OpenAPI docs for both coordinator and workers.

| Endpoint | Behavior |
|---|---|
| Worker `GET /health` | Returns readiness, worker ID and loaded model SHA-256. |
| Worker `POST /predict` | Accepts 64 pixel values; returns digit, request ID, worker ID and model version. |
| Coordinator `GET /status` | Worker health, reasons, expected model version, request counters, timeout settings. |
| Coordinator `POST /predict` | Routes a request and returns the worker response plus attempt count. |
| Coordinator `GET /demo` | Local interactive browser page. |

Example request (in Python):

```python
import httpx
import numpy as np
with np.load('data/digits_split.npz') as data:
    pixels = data['X_test'][0].tolist()
with httpx.Client(timeout=5, trust_env=False) as client:
    response = client.post('http://127.0.0.1:8000/predict',
                           json={'request_id': 'sample-001', 'pixels': pixels})
    print(response.status_code, response.json())
```

- `200`: successful prediction, e.g. a JSON object with `prediction`, `request_id`, `worker_id`, `model_version`, `attempts`.
- `422`: invalid client input, rejected before forwarding (64 finite numbers between 0 and 16, optional nonempty request ID).
- `503`: no eligible worker or all eligible attempts failed before the overall deadline.
- `504`: coordinator overall deadline exhausted.

A client may supply an ID or let the coordinator generate one. IDs are for correlation, not deduplication. Use a unique ID for each logical request. Predictions are read-only; duplicate computation after a timed-out attempt is acceptable. This is not an exactly-once protocol.

## 6. Distributed mechanism and settings

The coordinator starts by probing every worker. It advances the cursor once per logical request to the slot after the first healthy primary, skips unhealthy workers, and tries each distinct eligible worker at most once. This preserves round-robin selection among eligible workers; retries do not advance the primary cursor. A valid response must contain the expected request ID, worker ID and model version. A timeout, connection error, worker-side HTTP error or invalid response marks that worker unavailable and permits another attempt within the remaining deadline. A background health loop probes even unavailable workers, permitting recovery. A generation check prevents a probe that began before an inference failure from overwriting the newer health state. The shared HTTP client is asynchronous. All state transitions are synchronous within one event loop; no network I/O occurs during a state update.

| Default | Value |
|---|---|
| Health interval | 1 second between probe rounds |
| Health probe deadline | 0.5 seconds |
| Single inference attempt deadline | 1 second |
| Overall coordinator deadline | 3 seconds |
| Maximum distinct worker attempts | 3 |
| Benchmark/client deadline | 5 seconds |
| Numerical library threads | 1 by default; `AI_THREADS` environment variable |

See `python coordinator.py --help`, `python worker.py --help`, and `python cluster.py --help`. Health checks measure readiness, not inference performance: an artificially slow worker may rejoin after a successful health probe and time out again. Repeated failures and recovery are recorded. No circuit-breaker cooldown is implemented.

### Optional separate-host deployment

Copy the same trusted model artifact and project code to each worker host. Install matching dependencies, verify artifact hashes, and bind each worker to its private network interface (or `--host 0.0.0.0` on a trusted isolated LAN). For example:

```bash
python worker.py --id W1 --host 0.0.0.0 --port 8001
```

On the coordinator host, replace the illustrative addresses below with actual private IPs:

```bash
python coordinator.py --worker W1=http://192.168.1.11:8001 --worker W2=http://192.168.1.12:8002 --worker W3=http://192.168.1.13:8003
```

The coordinator needs a local copy of the same model artifact for its expected hash. Configure firewalls to allow only intended traffic. Use `client.py --url http://<coordinator-private-IP>:8000` if the coordinator is bound to the LAN. This is a teaching prototype with no authentication or TLS; never expose it directly to the public Internet. Multi-host operation is a proposed deployment option, not an included tested result. `benchmark.py` manages local subprocesses; remote-host experiments would require adapting the orchestration.

## 7. Automated tests

```bash
python -m pytest -v
python -m pytest tests/test_unit.py -v
python -m pytest tests/test_integration.py -v
```

Unit tests cover input validation, rotating routing, stale-probe protection, invalid worker responses and overall timeouts. Integration tests launch actual worker/coordinator subprocesses on ports 18000–18003, verify correct prediction and routing, reject invalid inputs, crash and restart a worker, reject wrong-version workers, retry a deliberately slow worker, and confirm all-workers-offline behavior. Set `TEST_BASE_PORT` if ports are occupied. Tests are sequential by design; do not run them in parallel against the same port range. Test logs in `results/test_run.txt` record a real reference execution.

## 8. Reproduce the experiments

Stop any manual cluster first. The benchmark script creates isolated subprocesses and closes them after each experiment, writes all raw logs, and refuses to overwrite nonempty result directories. Do not run another workload on the same machine during benchmarking.

Full protocol (three scale trials per configuration, three 60-second crash trials):

```bash
python benchmark.py --out results/my_full_run
python plot_results.py results/my_full_run
python audit_results.py results/my_full_run
```

Fast smoke run:

```bash
python benchmark.py --out results/my_smoke_run --trials 1 --failure-duration 12 --failure-trials 1
python plot_results.py results/my_smoke_run
```

Run individual experiments by using `--mode correctness`, `--mode routing`, `--mode scale`, or `--mode failure`. Every run needs a new output directory. To reproduce the included reference protocol, use `--failure-trials 1` with other defaults. The reference contains all nine scale trials but one 60-second failure trial; the full protocol repeats the failure experiment three times. Exact performance will differ across hosts, workloads and resource limits.

| Experiment | Method |
|---|---|
| Correctness | Submit all held-out samples sequentially. Compare returned predictions to local inference on the identical model and calculate labeled accuracy. |
| Routing | 30 sequential requests, three healthy workers; check cycle and 10 requests per worker. |
| Scale | 1, 2, 3 workers; same ordered 300 test inputs, concurrency 10, 30 sequential warm-up requests excluded; three trials each. |
| Failure | Three workers; target 2 requests/s for 60 seconds, abruptly kill W2 at 20 s and restart at 40 s; record actual timing, health transitions, retry counts and per-phase metrics. |

Throughput = successful logical requests / measured run seconds. Success rate = successful / submitted. Latency is measured from client HTTP dispatch to response or failure, excluding time waiting for the benchmark semaphore. Median and p95 latency refer to successful requests in the overall summaries, with failures recorded separately. Failure phase metrics include all dispatches within each phase (latencies include failures if any). Accuracy is correct predictions / successful labeled requests; report request failures independently. Warm-up is excluded from `requests.csv`, `attempts.csv` and summary metrics, but retained in the raw coordinator log. Attempts are not logical requests. The HTTP client timeout limits total dispatch-to-response time; scheduler and OS delays may affect observed bounds. No guaranteed speedup or high-availability claim is made.

## 9. Project files

```text
02_Project_Files/
  README.md                    This document
  requirements.txt             Tested direct dependency pins
  train_model.py               Reusable model training and evaluation
  export_data.py               Regenerate human-readable data exports
  verify_artifacts.py          Verify model/data pair and reproduce accuracy
  common.py                    Paths, logs, environment and thread limits
  schemas.py                   Shared input/output validation
  worker.py                    Independent model-serving process
  coordinator.py               Routing, health monitoring and bounded retries
  cluster.py                   Local process launcher and lifecycle manager
  client.py                    Command-line prediction/status client
  demo.py                      Automatic live crash/recovery demonstration
  benchmark.py                 Correctness, routing, scaling and fault tests
  plot_results.py              Generate figures from measured results
  audit_results.py             Reconcile raw request/attempt logs
  DEMONSTRATION_GUIDE.md       Practical recording and evidence guide
  web/demo.html                Optional browser client
  tests/                       Unit and real HTTP integration tests
  pytest.ini                   Pytest configuration
  artifacts/                   Trained joblib model and training metrics
  data/                        Saved split, CSV data, and data notes
  results/                     Actual reference measurements and evidence
```

`results/reference_run/` includes protocol, environment, model metadata snapshot, raw request CSVs, attempt CSVs, health transition CSVs, raw JSONL logs, service logs, per-run summaries and generated charts. Each request has an ID for matching its attempts. `results/REFERENCE_RESULTS.md` summarizes the measurements and caveats. These are measurements from the bundled implementation in a container on one host, not measurements from your laptop. Run the full protocol locally and report those results for your final submission, noting the environment and any differences. Keep previous runs in separate directories.

## 10. Troubleshooting and limitations

- **Address already in use:** stop previous processes; use `--port 8100` for the launcher/benchmark/demo (workers automatically follow); for manual startup set matching worker URLs explicitly.
- **Model file missing or incompatible:** activate the environment, run `python train_model.py`, `python export_data.py`, then restart all servers. Version mismatches intentionally prevent routing to a stale model.
- **No healthy workers:** check each worker's `/health`, coordinator `/status`, startup logs and network addresses. Ensure all workers use the same model and expected identity.
- **Slow results:** keep `AI_THREADS` constant, close other heavy applications, record resource limits and repeat trials. Multiple processes on one host share CPU/memory, so throughput may plateau or decrease. Do not claim physical cluster scaling based on this test.
- **Benchmark crash or interrupted run:** the launcher attempts to terminate its children on normal exit or Ctrl+C. If forcibly terminated, inspect OS processes and stop only the project-specific worker/coordinator processes before rerunning. Choose a new output directory.
- **Report scope:** only worker crashes, connection errors, timeouts and invalid responses are covered. Coordinator crashes, network partitions, persistent queues, TLS, consensus, exactly-once execution and distributed training are out of scope. Health/version checks do not establish that a worker is honest or that all future requests will succeed.