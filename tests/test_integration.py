"""Tests use real independent HTTP processes, not mocked servers."""
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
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
    with Cluster(directory,4,int(os.getenv('TEST_BASE_PORT','18000')),routing='round-robin') as c:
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
    responses=[call(system,x).raise_for_status().json() for _ in range(12)]
    assert [r['worker_id'] for r in responses]==['W1','W2','W3','W4']*3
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
        system.wait_healthy(3)
        assert {call(system,x).json()['worker_id'] for _ in range(6)}=={'W1','W3','W4'}
    finally:
        system.start_worker(2); system.wait_healthy(4)
    assert {call(system,x).json()['worker_id'] for _ in range(8)}=={'W1','W2','W3','W4'}


def test_wrong_version_not_routed(system,sample,tmp_path):
    # A different, valid serialized model, fitted with different hyperparameters.
    model=joblib.load(MODEL); model.set_params(svc__C=2.0)
    with np.load(DATA) as d: model.fit(d['X_train'],d['y_train'])
    path=tmp_path/'other.joblib'; joblib.dump(model,path)
    system.stop('W2'); system.wait_healthy(3)
    try:
        system.start_worker(2,model=path)
        time.sleep(1.8)
        assert not next(w for w in system.status()['workers'] if w['worker_id']=='W2')['healthy']
        assert all(call(system,sample[0]).json()['worker_id']!='W2' for _ in range(6))
    finally:
        system.stop('W2'); system.start_worker(2); system.wait_healthy(4)


def test_slow_worker_bounded_retry(system,sample):
    system.stop('W2'); system.wait_healthy(3)
    try:
        system.start_worker(2,delay=1.5); system.wait_healthy(4)
        results=[]
        for _ in range(4):
            start=time.monotonic(); r=call(system,sample[0]); assert time.monotonic()-start<4.5
            results.append(r.raise_for_status().json())
        assert any(r['attempts']>1 for r in results)
    finally:
        system.stop('W2'); system.start_worker(2); system.wait_healthy(4)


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
        assert [w['replica'] for w in state['workers']]==[1,2,3,4]
        assert all(w['process_running'] and w['pid'] for w in state['workers'])
        h.post(system.url+'/control/workers/W2/delay',json={'delay':1.5}).raise_for_status()
        state=h.get(system.url+'/dashboard/state').raise_for_status().json()
        assert next(w for w in state['workers'] if w['worker_id']=='W2')['delay']==1.5
        h.post(system.url+'/control/workers/W2/delay',json={'delay':0.0}).raise_for_status()
        h.post(system.url+'/control/workers/W2/stop',json={'crash':True}).raise_for_status()
        state=h.get(system.url+'/dashboard/state').raise_for_status().json()
        assert next(w for w in state['workers'] if w['worker_id']=='W2')['process_running'] is False
        system.wait_healthy(3)
        h.post(system.url+'/control/workers/W2/start').raise_for_status()
        system.wait_healthy(4)


def test_observed_flow_events_are_real_and_idle_is_silent(system,sample):
    with httpx.Client(timeout=5,trust_env=False) as h:
        def state():
            return h.get(system.url+'/dashboard/state').raise_for_status().json()
        before=state()
        time.sleep(1.2)
        assert state()['flow_sequence']==before['flow_sequence']
        response=call(system,sample[0]).raise_for_status().json()
        after=state()
        new=[e for e in after['flow_events'] if e['sequence']>before['flow_sequence']]
        assert [e['kind'] for e in new]==['request_started','attempt_completed']
        assert all(e['request_id']==response['request_id'] for e in new)
        assert new[1]['worker_id']==response['worker_id'] and new[1]['success'] is True
        assert after['active_requests']==0


def test_reset_endpoint_rejects_inflight_then_clears_metrics(system,sample):
    with httpx.Client(timeout=8,trust_env=False) as h:
        def state():
            return h.get(system.url+'/dashboard/state').raise_for_status().json()
        d=state()
        primary=d['next_worker']
        assert primary is not None and d['active_requests']==0
        h.post(system.url+f'/control/workers/{primary}/delay',json={'delay':1.5}).raise_for_status()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future=pool.submit(call,system,sample[0])
                deadline=time.monotonic()+3
                while state()['active_requests']==0 and not future.done() and time.monotonic()<deadline:
                    time.sleep(.015)
                assert state()['active_requests']>0
                reset=h.post(system.url+'/control/reset')
                assert reset.status_code==409 and 'in progress' in reset.json()['detail']
                assert future.result(timeout=6).status_code==200
        finally:
            h.post(system.url+f'/control/workers/{primary}/delay',json={'delay':0}).raise_for_status()
            system.wait_healthy(4)
        before=state()
        assert before['active_requests']==0
        assert before['counters']['requests']==before['counters']['succeeded']+before['counters']['failed']
        h.post(system.url+'/control/reset').raise_for_status()
        after=state()
        assert after['counters']==dict(requests=0,succeeded=0,failed=0,attempts=0,retries=0)
        assert all(w['requests_served']==0 for w in after['workers'])
        assert after['recent_requests']==[] and after['flow_events']==[] and after['flow_sequence']==0
        assert after['flow_stream_id']!=before['flow_stream_id']


def test_all_workers_offline_and_restore(system,sample):
    with httpx.Client(timeout=25,trust_env=False) as h:
        h.post(system.url+'/control/workers/stop-all',json={'crash':True}).raise_for_status()
        system.wait_healthy(0)
        try:
            start=time.monotonic()
            r=call(system,sample[0])
            assert r.status_code==503 and time.monotonic()-start<4
            detail=r.json()['detail']
            assert detail['attempts']==0
            d=h.get(system.url+'/dashboard/state').raise_for_status().json()
            events=[e for e in d['flow_events'] if e['request_id']==detail['request_id']]
            assert [e['kind'] for e in events]==['request_started','request_failed']
            assert events[-1]['status']==503
        finally:
            h.post(system.url+'/control/workers/start-all').raise_for_status()
            system.wait_healthy(4)
        assert call(system,sample[0]).raise_for_status().json()['prediction']==sample[1]
