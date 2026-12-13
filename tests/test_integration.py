"""Tests use real independent HTTP processes, not mocked servers."""
import os
import time
import uuid
import httpx
import pytest
from common import MODEL, DATA, limit_threads, sha256
limit_threads()
import numpy as np
import joblib
from cluster import Cluster

@pytest.fixture(scope='module')
def system(tmp_path_factory):
    directory=tmp_path_factory.mktemp('cluster')
    with Cluster(directory,3,int(os.getenv('TEST_BASE_PORT','18000'))) as c:
        yield c

@pytest.fixture(scope='module')
def sample():
    with np.load(DATA) as d:
        x=d['X_test'][0].tolist()
    return x,int(joblib.load(MODEL).predict(np.array(x).reshape(1,64))[0])


def call(c,x):
    rid=uuid.uuid4().hex
    with httpx.Client(timeout=5,trust_env=False) as h:
        r=h.post(c.url+'/predict',json={'request_id':rid,'pixels':x})
    if r.status_code==200: assert r.json()['request_id']==rid
    return r


def test_real_routing_and_correctness(system,sample):
    x,expected=sample
    responses=[call(system,x).raise_for_status().json() for _ in range(9)]
    assert [r['worker_id'] for r in responses]==['W1','W2','W3']*3
    assert all(r['prediction']==expected and r['model_version']==sha256(MODEL) and r['attempts']==1 for r in responses)


def test_invalid_request(system):
    before=system.status()['counters']['attempts']
    assert call(system,[0]*63).status_code==422
    assert system.status()['counters']['attempts']==before


def test_crash_and_rejoin(system,sample):
    x,_=sample
    system.stop('W2',crash=True)
    try:
        assert all(call(system,x).status_code==200 for _ in range(6))
        system.wait_healthy(2)
        assert {call(system,x).json()['worker_id'] for _ in range(4)}=={'W1','W3'}
    finally:
        system.start_worker(2); system.wait_healthy(3)
    assert {call(system,x).json()['worker_id'] for _ in range(6)}=={'W1','W2','W3'}


def test_wrong_version_not_routed(system,sample,tmp_path):
    # A different, valid serialized model, fitted with different hyperparameters.
    model=joblib.load(MODEL); model.set_params(svc__C=2.0)
    with np.load(DATA) as d: model.fit(d['X_train'],d['y_train'])
    path=tmp_path/'other.joblib'; joblib.dump(model,path)
    system.stop('W2'); system.wait_healthy(2)
    try:
        system.start_worker(2,model=path)
        time.sleep(1.8)
        assert not next(w for w in system.status()['workers'] if w['worker_id']=='W2')['healthy']
        assert all(call(system,sample[0]).json()['worker_id']!='W2' for _ in range(6))
    finally:
        system.stop('W2'); system.start_worker(2); system.wait_healthy(3)


def test_slow_worker_bounded_retry(system,sample):
    system.stop('W2'); system.wait_healthy(2)
    try:
        system.start_worker(2,delay=1.5); system.wait_healthy(3)
        results=[]
        for _ in range(3):
            start=time.monotonic(); r=call(system,sample[0]); assert time.monotonic()-start<4.5
            results.append(r.raise_for_status().json())
        assert any(r['attempts']>1 for r in results)
    finally:
        system.stop('W2'); system.start_worker(2); system.wait_healthy(3)


def test_dashboard_assets(system):
    with httpx.Client(timeout=5,trust_env=False) as h:
        page=h.get(system.url+'/dashboard').raise_for_status()
        assert 'Distributed AI inference' in page.text
        samples=h.get(system.url+'/dashboard/samples').raise_for_status().text.splitlines()
        with np.load(DATA) as d: assert len(samples)==len(d['y_test'])+1


def test_gui_control_and_state(system):
    with httpx.Client(timeout=10,trust_env=False) as h:
        state=h.get(system.url+'/dashboard/state').raise_for_status().json()
        assert state['control_managed'] is True
        assert state['model_metrics']['accuracy'] is not None
        assert [w['replica'] for w in state['workers']]==[1,2,3]
        assert all(w['process_running'] and w['pid'] for w in state['workers'])
        h.post(system.url+'/control/workers/W2/delay',json={'delay':1.5}).raise_for_status()
        state=h.get(system.url+'/dashboard/state').raise_for_status().json()
        assert next(w for w in state['workers'] if w['worker_id']=='W2')['delay']==1.5
        h.post(system.url+'/control/workers/W2/delay',json={'delay':0.0}).raise_for_status()
        h.post(system.url+'/control/workers/W2/stop',json={'crash':True}).raise_for_status()
        state=h.get(system.url+'/dashboard/state').raise_for_status().json()
        assert next(w for w in state['workers'] if w['worker_id']=='W2')['process_running'] is False
        system.wait_healthy(2)
        h.post(system.url+'/control/workers/W2/start').raise_for_status()
        system.wait_healthy(3)


def test_all_workers_offline(system,sample):
    for i in (1,2,3): system.stop(f'W{i}',crash=True)
    system.wait_healthy(0)
    start=time.monotonic(); r=call(system,sample[0]); assert r.status_code==503 and time.monotonic()-start<4
