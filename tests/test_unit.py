import asyncio
import random
import httpx
import pytest
from pydantic import ValidationError
from schemas import PredictionRequest, WorkerResult
from coordinator import Router, Settings
from common import EventLog

VERSION='a'*64
PIXELS=[0]*64

@pytest.mark.parametrize('pixels',[[0]*63,[0]*65,[17]*64,[-1]*64,[float('nan')]*64,['1']*64,[True]*64])
def test_invalid_pixels(pixels):
    with pytest.raises(ValidationError): PredictionRequest(pixels=pixels)


def test_router_rotation_and_stale_probe(tmp_path):
    r=Router([('W1','http://w1'),('W2','http://w2'),('W3','http://w3')],VERSION,EventLog(tmp_path/'events'),Settings())
    assert [r.order()[0].id for _ in range(4)]==['W1','W2','W3','W1']
    w=r.workers[0]; r.set_health(w,True,'ready'); gen=w.generation
    r.set_health(w,False,'inference failure'); r.set_health(w,True,'stale probe',probe_generation=gen)
    assert not w.healthy


def test_retry_on_wrong_response_identity(tmp_path):
    async def run():
        r=Router([('W1','http://w1'),('W2','http://w2')],VERSION,EventLog(tmp_path/'events'),Settings())
        for w in r.workers:r.set_health(w,True,'ready')
        def mock(req):
            worker='W1' if req.url.host=='w1' else 'W2'
            return httpx.Response(200,json={'request_id':'wrong' if worker=='W1' else 'id','worker_id':worker,'prediction':3,'model_version':VERSION})
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as h:
            r.http=h; result=await r.predict(PredictionRequest(request_id='id',pixels=PIXELS))
        assert result.worker_id=='W2' and result.attempts==2 and not r.workers[0].healthy
    asyncio.run(run())


def test_total_timeout(tmp_path):
    from fastapi import HTTPException
    async def run():
        r=Router([('W1','http://w1')],VERSION,EventLog(tmp_path/'events'),Settings(1,.5,1,.05,3))
        r.set_health(r.workers[0],True,'ready')
        async def mock(req):
            await asyncio.sleep(.5); return httpx.Response(500)
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as h:
            r.http=h
            with pytest.raises(HTTPException) as error: await r.predict(PredictionRequest(pixels=PIXELS))
            assert error.value.status_code==504
    asyncio.run(run())


def test_rotation_when_worker_unavailable(tmp_path):
    r=Router([('W1','http://w1'),('W2','http://w2'),('W3','http://w3')],VERSION,EventLog(tmp_path/'events'),Settings())
    r.set_health(r.workers[0],True,'ready'); r.set_health(r.workers[2],True,'ready')
    served=[next(w.id for w in r.order() if w.healthy) for _ in range(8)]
    assert served==['W1','W3']*4


def test_random_routing_4_workers(tmp_path,monkeypatch):
    monkeypatch.setattr("coordinator.random.shuffle", random.Random(42).shuffle)
    r=Router([('W1','http://w1'),('W2','http://w2'),('W3','http://w3'),('W4','http://w4')],VERSION,EventLog(tmp_path/'events'),Settings(routing='random'))
    for w in r.workers: r.set_health(w,True,'ready')
    assert r.peek_next_worker() is None
    served={next(w.id for w in r.order() if w.healthy) for _ in range(40)}
    assert served=={'W1','W2','W3','W4'}
    r.set_health(r.workers[1],False,'down'); r.set_health(r.workers[3],False,'down')
    served_two={next(w.id for w in r.order() if w.healthy) for _ in range(30)}
    assert served_two=={'W1','W3'}
    r.set_health(r.workers[0],False,'down')
    assert [next(w.id for w in r.order() if w.healthy) for _ in range(5)]==['W3']*5



def test_flow_reports_actual_retry_targets_and_outcome(tmp_path):
    from fastapi import HTTPException
    async def run():
        r=Router([('W1','http://w1'),('W2','http://w2')],VERSION,EventLog(tmp_path/'events'),Settings())
        assert list(r.flow_events)==[] and r.flow_sequence==0
        for w in r.workers:r.set_health(w,True,'ready')
        assert list(r.flow_events)==[]  # readiness probes never generate inference traffic
        def mock(req):
            if req.url.host=='w1': return httpx.Response(500)
            return httpx.Response(200,json={'request_id':'actual','worker_id':'W2','prediction':3,'model_version':VERSION})
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as h:
            r.http=h
            result=await r.predict(PredictionRequest(request_id='actual',pixels=PIXELS))
        assert result.attempts==2 and r.active_requests==0
        events=list(r.flow_events)
        assert [e['sequence'] for e in events]==[1,2,3]
        assert [e['kind'] for e in events]==['request_started','attempt_completed','attempt_completed']
        assert [(e['worker_id'],e['success']) for e in events[1:]]==[('W1',False),('W2',True)]
        for w in r.workers:r.set_health(w,False,'down')
        with pytest.raises(HTTPException) as error:
            await r.predict(PredictionRequest(request_id='outage',pixels=PIXELS))
        assert error.value.status_code==503
        events=list(r.flow_events)
        assert [(e['kind'],e['request_id']) for e in events[-2:]]==[('request_started','outage'),('request_failed','outage')]
        assert events[-1]['status']==503 and r.active_requests==0
    asyncio.run(run())


def test_metrics_reset_is_atomic_with_active_request(tmp_path):
    from fastapi import HTTPException
    async def run():
        r=Router([('W1','http://w1')],VERSION,EventLog(tmp_path/'events'),Settings())
        r.set_health(r.workers[0],True,'ready')
        entered=asyncio.Event()
        release=asyncio.Event()
        async def mock(req):
            entered.set()
            await release.wait()
            return httpx.Response(200,json={'request_id':'pending','worker_id':'W1','prediction':1,'model_version':VERSION})
        async with httpx.AsyncClient(transport=httpx.MockTransport(mock)) as h:
            r.http=h
            t=asyncio.create_task(r.predict(PredictionRequest(request_id='pending',pixels=PIXELS)))
            await asyncio.wait_for(entered.wait(), .5)
            assert r.active_requests==1
            with pytest.raises(HTTPException) as err:
                r.reset_metrics()
            assert err.value.status_code==409 and r.counters['requests']==1
            release.set()
            await t
        assert r.active_requests==0 and r.counters==dict(requests=1,succeeded=1,failed=0,attempts=1,retries=0)
        stream=r.flow_stream_id
        r.reset_metrics()
        assert r.counters==dict(requests=0,succeeded=0,failed=0,attempts=0,retries=0)
        assert r.flow_stream_id!=stream and not r.flow_events and r.flow_sequence==0 and not r.recent_requests
    asyncio.run(run())
