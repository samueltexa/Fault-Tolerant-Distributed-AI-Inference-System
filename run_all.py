"""Reproduce the project using the currently activated Python environment."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable
ENV = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")


def run(out, log_name, *command):
    """Display command output, save a log, and stop on failure."""
    command = [str(arg) for arg in command]
    print(f"\n>>> {subprocess.list2cmdline(command)}", flush=True)
    with (out / log_name).open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            command, cwd=ROOT, env=ENV, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        ) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep-model", action="store_true", help="Use the supplied model and dataset instead of retraining")
    parser.add_argument("--dashboard", action="store_true", help="Start the interactive dashboard after all checks")
    args = parser.parse_args()

    if not (ROOT / "requirements.txt").is_file() or not (ROOT / "cluster.py").is_file():
        parser.error("Place run_all.py in the project root.")

    out = ROOT / "results" / "verification" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)

    # 1. Install the pinned dependencies into the active environment.
    run(out, "pip_upgrade.txt", PYTHON, "-m", "pip", "install", "--upgrade", "pip")
    run(out, "install_dependencies.txt", PYTHON, "-m", "pip", "install", "-r", "requirements.txt")

    # 2. Train the model, export the data, and verify the artifacts.
    if not args.keep_model:
        run(out, "train_model.txt", PYTHON, "train_model.py")
        run(out, "export_data.txt", PYTHON, "export_data.py")
    run(out, "verify_artifacts.txt", PYTHON, "verify_artifacts.py")

    # 3. Run Python unit and integration tests.
    run(out, "pytest.txt", PYTHON, "-m", "pytest", "-q")

    # 4. Run optional dashboard JavaScript logic tests.
    node = shutil.which("node")
    if node:
        run(out, "dashboard_logic_tests.txt", node, "--test", "tests/test_dashboard_logic.js")
    else:
        print("Node.js not installed; optional JavaScript logic tests skipped.")

    # 5. Run the self-contained command-line demonstration.
    run(out, "cli_demo.txt", PYTHON, "demo.py", "--out", out / "cli_demo")

    # 6. Start a real cluster, exercise the client, and stop the cluster.
    client_demo = """
import subprocess
import sys
from cluster import Cluster

with Cluster(sys.argv[1], count=4, base_port=8000, routing="random"):
    subprocess.run([sys.executable, "client.py", "--index", "0"], check=True)
    subprocess.run([sys.executable, "client.py", "--status"], check=True)
"""
    run(out, "client_demo.txt", PYTHON, "-c", client_demo, out / "manual")

    # 7. Check random routing, parallel requests, failures and recovery.
    run(out, "random_demo_check.txt", PYTHON, "tests/check_random_demo.py", "--out", out / "random_demo_check")

    # 8. Run every benchmark with the default experimental protocol.
    benchmark = out / "benchmark"
    run(out, "benchmark_console.txt", PYTHON, "benchmark.py", "--mode", "all", "--out", benchmark)

    # 9. Audit the results and generate all charts.
    run(out, "audit_results.txt", PYTHON, "audit_results.py", benchmark)
    run(out, "plot_results.txt", PYTHON, "plot_results.py", benchmark)

    # 10. Independently verify the benchmark evidence and save the summary.
    run(out, "independent_audit.txt", PYTHON, "tests/check_benchmark_evidence.py", benchmark, "--summary", out / "summary.json")

    print(f"\nReproduction complete. Results: {out}", flush=True)

    # 11. Optionally leave the managed dashboard running until Ctrl+C.
    if args.dashboard:
        print("Dashboard: http://127.0.0.1:8000/dashboard", flush=True)
        subprocess.run(
            [PYTHON, "cluster.py", "--directory", str(out / "dashboard"), "--routing", "random"],
            cwd=ROOT, env=ENV, check=True,
        )


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"Reproduction stopped: command exited with status {exc.returncode}. See the output above and the saved logs.")
    except KeyboardInterrupt:
        sys.exit(130)
