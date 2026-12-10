"""Re-train a local digit classifier and export reproducible data and metrics."""
import argparse
from pathlib import Path
from common import ROOT, MODEL, DATA, limit_threads, sha256, write_json, environment, utc_now
limit_threads()
import joblib
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


def train(model_path=MODEL, data_path=DATA, seed=42, test_size=.2, c=1.0, gamma='scale'):
    model_path, data_path = Path(model_path), Path(data_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    data_path.parent.mkdir(parents=True, exist_ok=True)
    X, y = load_digits(return_X_y=True)
    tr, te = train_test_split(np.arange(len(y)), test_size=test_size, random_state=seed, stratify=y)
    model = Pipeline([('scale', StandardScaler()), ('svc', SVC(C=c, gamma=gamma, kernel='rbf'))])
    model.fit(X[tr], y[tr])
    pred = model.predict(X[te])
    joblib.dump(model, model_path, compress=3)
    np.savez_compressed(data_path, X_train=X[tr], y_train=y[tr], X_test=X[te], y_test=y[te], train_indices=tr, test_indices=te)
    metrics = {'trained_at': utc_now(), 'dataset': 'sklearn.datasets.load_digits', 'seed': seed, 'test_size': test_size,
               'C': c, 'gamma': gamma, 'train_count': len(tr), 'test_count': len(te), 'accuracy': float(accuracy_score(y[te], pred)),
               'confusion_matrix': confusion_matrix(y[te], pred, labels=list(range(10))).tolist(),
               'classification_report': classification_report(y[te], pred, output_dict=True, zero_division=0),
               'model_sha256': sha256(model_path), 'data_sha256': sha256(data_path), 'environment': environment()}
    write_json(model_path.with_suffix('.json'), metrics)
    print(f"Held-out accuracy: {metrics['accuracy']:.4%} ({len(te)} samples)\nModel SHA-256: {metrics['model_sha256']}")
    return metrics

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, default=MODEL); p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--seed', type=int, default=42); p.add_argument('--test-size', type=float, default=.2)
    p.add_argument('--c', type=float, default=1.0); p.add_argument('--gamma', default='scale', help='scale, auto, or positive number')
    a = p.parse_args(); gamma = a.gamma if a.gamma in ('scale','auto') else float(a.gamma)
    train(a.model, a.data, a.seed, a.test_size, a.c, gamma)
