"""Real four-worker random-mode HTTP demonstration check; no browser rendering claim."""
import argparse
import asyncio,json,sys,time,uuid
from pathlib import Path
project=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(project))
from common import DATA,MODEL,limit_threads,sha256
limit_threads()
import httpx
import numpy as np
from cluster import Cluster

p=argparse.ArgumentParser(description="Run the four-worker random-mode HTTP demonstration checks.")
p.add_argument('--out',type=Path,required=True,help='New/empty evidence directory')
p.add_argument('--port',type=int,default=18080)
args=p.parse_args()
run=args.out.resolve()
run.mkdir(parents=True,exist_ok=True)
if any(run.iterdir()): p.error('Choose an empty output directory')
results=[]
with np.load(DATA,allow_pickle=False) as data:
    pixels=data['X_test'][0].tolist()
    label=int(data['y_test'][0])

def record(name,**fields):
    row=dict(test=name,result='PASS',**fields)
    results.append(row); print(json.dumps(row),flush=True)

try:
    with Cluster(run,4,base_port=args.port,routing='random') as c, httpx.Client(timeout=25,trust_env=False) as h:
        url=c.url
        def state(): return h.get(url+'/dashboard/state').raise_for_status().json()
        def control(path,body=None):
            return h.post(url+'/control/workers/'+path,json=body or {}).raise_for_status().json()
        def predict():
            rid=uuid.uuid4().hex
            response=h.post(url+'/predict',json=dict(pixels=pixels,request_id=rid))
            if response.status_code==200:
                d=response.json()
                assert d['request_id']==rid and d['prediction']==label and d['model_version']==sha256(MODEL)
            return response
        async def batch_async(n):
            async with httpx.AsyncClient(timeout=6,trust_env=False) as client:
                async def request():
                    rid=uuid.uuid4().hex; started=time.monotonic()
                    r=await client.post(url+'/predict',json=dict(pixels=pixels,request_id=rid)); r.raise_for_status()
                    d=r.json()
                    assert d['request_id']==rid and d['prediction']==label and d['model_version']==sha256(MODEL)
                    return dict(**d,client_elapsed_ms=(time.monotonic()-started)*1000)
                return await asyncio.gather(*(request() for i in range(n)))
        def batch(n=12): return asyncio.run(batch_async(n))
        d=state(); initial_pids={w['worker_id']:w['pid'] for w in d['workers']}
        assert len(initial_pids)==4 and len(set(initial_pids.values()))==4 and all(initial_pids.values())
        assert d['control_managed'] and d['routing']=='random' and all(w['healthy'] and w['version_match'] for w in d['workers'])
        record('four-worker random cluster',pids=initial_pids,accuracy=d['model_metrics']['accuracy'],model_sha256=d['model_version'])
        page=h.get(url+'/dashboard').raise_for_status()
        samples=h.get(url+'/dashboard/samples').raise_for_status().text.splitlines()
        assert 'Send 12 requests (Parallel)' in page.text and len(samples)==361
        assert h.get(url+'/docs').status_code==200
        record('dashboard HTML, sample CSV and API docs served',samples=len(samples)-1)
        first=predict().raise_for_status().json()
        record('held-out sample #0 classified',label=label,response=first)
        responses=batch()
        snapshot=state()
        for response in responses:
            observed=[e for e in snapshot['flow_events'] if e['request_id']==response['request_id']]
            assert observed[0]['kind']=='request_started'
            assert any(e['kind']=='attempt_completed' and e['worker_id']==response['worker_id'] and e['success'] for e in observed)
        record('12 concurrent random predictions and observed activity',workers=[r['worker_id'] for r in responses],success=len(responses))
        control('W1/stop',{'crash':True}); c.wait_healthy(3)
        assert next(w for w in state()['workers'] if w['worker_id']=='W1')['process_running'] is False
        responses=batch(); assert all(r['worker_id']!='W1' for r in responses)
        record('W1 SIGKILL exclusion',success=len(responses),workers=sorted({r['worker_id'] for r in responses}))
        control('W3/stop',{'crash':False});c.wait_healthy(2)
        responses=batch(); assert all(r['worker_id'] in {'W2','W4'} for r in responses)
        record('W3 graceful termination with W1 still offline',success=len(responses),workers=sorted({r['worker_id'] for r in responses}))
        control('W1/start');c.wait_healthy(3)
        control('W3/start');c.wait_healthy(4)
        d=state(); pids={w['worker_id']:w['pid'] for w in d['workers']}
        assert pids['W1']!=initial_pids['W1'] and pids['W3']!=initial_pids['W3']
        record('restarted workers rejoin with new PIDs',pids=pids)
        control('W4/delay',{'delay':1.5})
        assert next(w for w in state()['workers'] if w['worker_id']=='W4')['delay']==1.5
        retry=None
        for i in range(4):
            responses=batch()
            retry=next((r for r in responses if r['attempts']>1),None)
            if retry is not None: break
        assert retry is not None
        record('1.5 s slow worker; successful bounded retry',response=retry)
        control('W4/delay',{'delay':0});c.wait_healthy(4)
        assert next(w for w in state()['workers'] if w['worker_id']=='W4')['delay']==0
        record('delay cleared and all replicas ready')
        control('stop-all',{'crash':True});c.wait_healthy(0)
        start=time.monotonic();response=predict();elapsed=(time.monotonic()-start)*1000
        assert response.status_code==503 and response.json()['detail']['attempts']==0
        record('complete outage 503',response=response.json(),latency_ms=elapsed)
        control('start-all');c.wait_healthy(4)
        response=predict().raise_for_status().json()
        record('all workers restored without restarting coordinator',response=response)
        before=state()['counters']['attempts']
        err=h.post(url+'/predict',json={'pixels':[0]*63})
        assert err.status_code==422 and state()['counters']['attempts']==before
        record('invalid input 422 without inference attempts')
        d=state()
        record('final coordinator counters',counters=d['counters'])
        h.post(url+'/control/reset').raise_for_status()
        assert all(v==0 for v in state()['counters'].values())
        record('dashboard metrics reset endpoint')
except BaseException as e:
    results.append(dict(test='four-worker interface check',result='FAIL',error=f'{type(e).__name__}: {e}'))
    raise
finally:
    (run/'check_results.json').write_text(json.dumps(results,indent=2)+'\n')
