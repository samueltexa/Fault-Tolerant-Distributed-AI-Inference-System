# Fault-Tolerant Distributed AI Inference System

**Alinda Samuel | Student ID 611521410**

National Dong Hwa University | Distributed Systems | Prof. Shiow-yang Wu

This project implements a distributed AI inference system for handwritten digit recognition. It demonstrates load balancing, model replication, HTTP communication, failure detection, automatic request retry and worker recovery.

## 1. Architecture

The system consists of a client, a central coordinator and up to four independent worker processes.

- **Client:** Submits prediction requests.
- **Coordinator:** Distributes requests using random or round-robin routing, monitors worker health and retries failed requests.
- **Workers:** Each loads its own replica of the trained AI model and performs inference.
- **Model consistency:** SHA-256 hashes ensure that workers use the expected model version.

All components communicate over HTTP. The system tolerates worker failures, but the coordinator remains a single point of failure.

![System Architecture](images/Architecture.png)

## 2. Requirements and First Run

- Python 3.13.5 (tested version).
- Python dependencies listed in `requirements.txt`.
- A standard computer with sufficient RAM.
- Available TCP ports 8000–8004.
- Internet connection for initial dependency installation.

No GPU, external dataset download or paid API is required.

Extract the project ZIP and open a terminal in the directory containing `README.md`.

## 3. Create a Virtual Environment

Create the environment:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate on macOS/Linux:

```bash
source .venv/bin/activate
```

## 4. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## 5. Model Training and Data Preparation

```bash
python train_model.py    # Train, evaluate and save the AI model
python export_data.py    # Export training and testing data to CSV
```

Although a trained model is already included, these commands allow users to regenerate the model and dataset locally.

### 5.1 Data Flow during model training

The `train_model.py` script loads the built-in handwritten digits dataset from scikit-learn, splits it into training (80%) and testing (20%) sets, and trains the classifier.

The trained model is saved in `artifacts/`, while the dataset split is saved in `data/digits_split.npz`.

The `export_data.py` script converts the saved dataset into readable CSV files without retraining the model.

![Model Training and Data Flow](images/Training.png)

## 6. Verification and Automated Testing

```bash
python verify_artifacts.py # verifies model and dataset integrity
python -m pytest -q    # # Run automated tests in quiet mode
```

## 7. System Demonstration

Automated Command-Line Demonstration

```bash
python demo.py
```
This script automatically starts the coordinator and 4 worker processes to demonstrate:
- Handwritten digit prediction.
- Round-robin load balancing.
- Worker failure and automatic request retry.
- Worker recovery and reintegration.
- HTTP 503 response when all workers are unavailable.
Predictions, worker assignments, latency and request statistics are displayed in the terminal.

**Note:** Do not run `demo.py` and `cluster.py` simultaneously using the same ports


### Browser demonstration

```bash
python cluster.py # Keep this running throughout the demonstration.
```
- Access the graphical interface:

Open the URL in the web browser: http://127.0.0.1:8000/demo

API documentation is also available at: http://127.0.0.1:8000/docs


## 8. API Endpoints

The coordinator and workers communicate through REST APIs using HTTP and JSON.

**Worker APIs**

- `GET /health` — Checks worker availability and model version.
- `POST /predict` — Receives image data and returns the predicted digit.
- `POST /control/delay` — Introduces an artificial processing delay.

**Coordinator APIs**

- `GET /status` — Returns worker status and request statistics.
- `POST /predict` — Distributes prediction requests to available workers.
- `/control/workers/` — Controls worker shutdown, restart and delay.
- `POST /control/reset` — Resets system metrics.

## 9. How the Distributed AI inference system works

When the system starts, each of the four workers loads an independent replica of the same trained AI model into memory. The coordinator checks the availability of each worker and verifies its model version using SHA-256 hashes.

When a prediction request arrives, the coordinator receives the image as an array of 64 pixel values and assigns it to an available worker using one of two scheduling algorithms:

- **Random:** Selects an available worker randomly.
- **Round-robin:** Distributes requests among available workers in a rotating sequence.

The selected worker passes the received data to its local model replica, performs inference and sends the predicted digit back to the coordinator. The coordinator validates the response and returns the result to the client.

If a worker fails or does not respond within the specified timeout, the coordinator marks it unavailable and redirects the request to another available worker.

The coordinator continuously performs health checks on all workers. When a failed worker recovers and passes the health and model-version checks, it automatically rejoins the system and resumes processing requests.

Since every worker holds a replica of the same model, inference can continue even when some workers fail, provided at least one eligible worker remains available within the request deadline.


## 9. Project Files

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
## 11. System Limitations

- The coordinator is a single point of failure.
- The system was tested using independent processes on a single computer.
- Performance depends on available computational resources and communication overhead.
- The system supports worker fault tolerance, not coordinator fault tolerance.