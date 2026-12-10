"""Shared file paths, reproducibility settings, and append-only event logging."""
import hashlib
import json
import os
import platform
import sys
import threading
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'artifacts' / 'digit_model.joblib'
DATA = ROOT / 'data' / 'digits_split.npz'

def limit_threads():
    # Call before importing numerical packages; users may choose another value.
    n = os.environ.get('AI_THREADS', '1')
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[key] = n


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')


def environment():
    packages = ('numpy', 'scipy', 'scikit-learn', 'joblib', 'fastapi', 'uvicorn', 'httpx', 'pydantic', 'pytest', 'matplotlib')
    result = {'python': sys.version, 'platform': platform.platform(), 'processor': platform.processor(),
              'logical_cpus': os.cpu_count(), 'ai_threads': os.environ.get('AI_THREADS', '1'),
              'packages': {p: version(p) for p in packages}}
    if Path('/proc/cpuinfo').exists():
        result['cpu_model'] = next((l.split(':', 1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')), 'unknown')
    if Path('/proc/meminfo').exists():
        result['memory_host'] = Path('/proc/meminfo').read_text().splitlines()[0]
    for name in ('cpu.max', 'memory.max'):
        p = Path('/sys/fs/cgroup') / name
        if p.exists(): result[name] = p.read_text().strip()
    return result


class EventLog:
    """One writer process per file. Records are flushed on each append."""
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()

    def emit(self, event, **fields):
        record = {'timestamp': utc_now(), 'event': event, **fields}
        with self.lock, self.path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(record, allow_nan=False) + '\n')
