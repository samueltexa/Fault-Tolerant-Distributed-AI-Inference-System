"""Verify the model/data pair and reproduce held-out accuracy without training."""
import json
from common import MODEL, DATA, sha256, limit_threads
limit_threads()
import numpy as np
import joblib

if __name__=='__main__':
    meta=json.loads(MODEL.with_suffix('.json').read_text())
    assert sha256(MODEL)==meta['model_sha256'], 'Model hash differs from recorded metadata'
    assert sha256(DATA)==meta['data_sha256'], 'Dataset hash differs from recorded metadata'
    with np.load(DATA) as d:
        assert not set(d['train_indices']) & set(d['test_indices']), 'Train and test sets overlap'
        p=joblib.load(MODEL).predict(d['X_test']); accuracy=float(np.mean(p==d['y_test']))
        assert len(p)==meta['test_count'] and abs(accuracy-meta['accuracy'])<1e-12
    print(f'Artifact hashes valid; no train/test index overlap; reproduced accuracy {accuracy:.2%}')
