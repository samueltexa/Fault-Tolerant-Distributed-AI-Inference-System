"""Reproducible correctness, routing, throughput and worker-crash experiments."""
import argparse
import asyncio
import csv
import json
import time
import shutil
import uuid
from collections import Counter
from pathlib import Path
import httpx
from common import ROOT, MODEL, DATA, limit_threads, write_json, environment, utc_now, sha256
limit_threads()
import numpy as np
import joblib
from cluster import Cluster


DEMO_WORKERS = 4
ROUTING_REQUESTS = 40
SCALE_WORKER_COUNTS = (1, 2, 3, 4)


def read_data():
    with np.load(DATA) as d: return d['X_test'].tolist(), d['y_test'].tolist()


def csv_write(path, rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


async def request(http, url, pixels, label, index, run_id, phase='normal'):
    rid=f'{run_id}-{uuid.uuid4().hex}'
    row=dict(run_id=run_id, request_id=rid, index=index, phase=phase, submitted_at=utc_now(), true_label=label,
             status=0, prediction=None, worker_id=None, attempts=None, error=None)
    start=time.monotonic()
    try:
        async with asyncio.timeout(5):
            response=await http.post(url+'/predict',json={'pixels':pixels,'request_id':rid},timeout=5)
            row['status']=response.status_code
            data=response.json()
            if response.status_code==200:
                row.update(prediction=data['prediction'],worker_id=data['worker_id'],attempts=data['attempts'],model_version=data['model_version'])
                if data['request_id']!=rid: raise ValueError('request ID mismatch')
            else:
                detail=data.get('detail',{})
                row['attempts']=detail.get('attempts') if isinstance(detail,dict) else None
                row['error']=str(detail)
    except Exception as exc:
        row.update(status=0,error=f'{type(exc).__name__}: {exc}')
    row['elapsed_ms']=round((time.monotonic()-start)*1000,3)
    return row


def summarize(rows,elapsed):
    ok=[r for r in rows if r['status']==200]
    fail=[r for r in rows if r['status']!=200]
    def latency(items,q): return round(float(np.percentile([r['elapsed_ms'] for r in items],q)),3) if items else None
    return dict(submitted=len(rows),successful=len(ok),failed=len(fail),success_rate=round(len(ok)/len(rows),6) if rows else None,
        elapsed_s=round(elapsed,6),throughput_rps=round(len(ok)/elapsed,3) if elapsed else None,
        median_ms=latency(ok,50),p95_ms=latency(ok,95),failure_median_ms=latency(fail,50),failure_p95_ms=latency(fail,95),
        accuracy=round(sum(r['prediction']==r['true_label'] for r in ok)/len(ok),6) if ok else None,
        retry_requests=sum((r['attempts'] or 0)>1 for r in rows),known_attempts=sum(r['attempts'] or 0 for r in rows),
        unknown_attempt_counts=sum(r['attempts'] is None for r in rows),worker_counts=dict(Counter(r['worker_id'] for r in ok)))


async def workload(url, n, concurrency, run_id, warmup=0):
    X,y=read_data()
    async with httpx.AsyncClient(trust_env=False,limits=httpx.Limits(max_connections=max(concurrency,1))) as http:
        for i in range(warmup): await request(http,url,X[i%len(X)],y[i%len(y)],i%len(X),run_id+'-warmup','warmup')
        sem=asyncio.Semaphore(concurrency)
        async def one(i):
            async with sem:
                idx=i%len(X)
                return await request(http,url,X[idx],y[idx],idx,run_id)
        start=time.monotonic(); rows=await asyncio.gather(*(one(i) for i in range(n))); elapsed=time.monotonic()-start
    return rows,summarize(rows,elapsed)


def export_attempts(directory, rows):
    ids={r['request_id'] for r in rows}
    events=[json.loads(l) for l in (directory/'coordinator.jsonl').read_text().splitlines() if l.strip()]
    csv_write(directory/'attempts.csv',[e for e in events if e['event']=='attempt' and e['request_id'] in ids])
    csv_write(directory/'health_events.csv',[e for e in events if e['event']=='health_change'])


def save_run(directory, rows, summary):
    csv_write(directory/'requests.csv',rows); write_json(directory/'summary.json',summary); export_attempts(directory,rows)


def correctness(directory, base):
    X,y=read_data()
    with Cluster(directory,DEMO_WORKERS,base,routing='round-robin') as c:
        rows,summary=asyncio.run(workload(c.url,len(X),1,'correctness'))
        pred=joblib.load(MODEL).predict(np.array(X))
        summary['workers']=DEMO_WORKERS
        summary['local_prediction_mismatches']=sum(r['status']==200 and r['prediction']!=int(pred[r['index']]) for r in rows)
        summary['expected_local_accuracy']=float(np.mean(pred==y))
        save_run(directory,rows,summary)
    print('Correctness:',summary,flush=True); return summary


def routing(directory,base):
    with Cluster(directory,DEMO_WORKERS,base,routing='round-robin') as c:
        rows,summary=asyncio.run(workload(c.url,ROUTING_REQUESTS,1,'routing'))
        summary['workers']=DEMO_WORKERS
        summary['expected_cycle_match']=all(r['status']==200 and r['worker_id']==f'W{i%DEMO_WORKERS+1}' for i,r in enumerate(rows))
        save_run(directory,rows,summary)
    print('Routing:',summary,flush=True); return summary


def scale(directory,base,n,trials,concurrency,warmup):
    results=[]
    for count in SCALE_WORKER_COUNTS:
        for trial in range(1,trials+1):
            path=directory/f'w{count}_trial{trial}'
            with Cluster(path,count,base,routing='round-robin') as c:
                rows,summary=asyncio.run(workload(c.url,n,concurrency,f'w{count}-t{trial}',warmup))
                summary.update(workers=count,trial=trial,concurrency=concurrency,warmup=warmup)
                save_run(path,rows,summary)
            results.append(summary); print(f'Scale {count} workers, trial {trial}: {summary["throughput_rps"]} req/s',flush=True)
    csv_write(directory/'scale_summary.csv',results); write_json(directory/'scale_summary.json',results)
    return results


async def failure_workload(c,duration,rate,stop_at,restart_at,run_id):
    X,y=read_data(); rows=[]; events=[]; start=time.monotonic(); state='before_failure'
    def event(name): events.append(dict(event=name,timestamp=utc_now(),elapsed_s=round(time.monotonic()-start,6)))
    async def inject():
        nonlocal state
        await asyncio.sleep(stop_at); event('kill_requested'); state='worker_down'
        await asyncio.to_thread(c.stop,'W2',True); event('worker_process_stopped')
        await asyncio.sleep(max(0,start+restart_at-time.monotonic())); event('restart_requested'); state='restarting'
        await asyncio.to_thread(c.start_worker,2); event('worker_http_ready')
        await asyncio.to_thread(c.wait_healthy,c.count); event('coordinator_rejoined'); state='recovered'
    async with httpx.AsyncClient(trust_env=False) as http:
        async def send(i,phase):
            idx=i%len(X); return await request(http,c.url,X[idx],y[idx],idx,run_id,phase)
        task=asyncio.create_task(inject()); tasks=[]
        try:
            for i in range(int(duration*rate)):
                await asyncio.sleep(max(0,start+i/rate-time.monotonic()))
                tasks.append(asyncio.create_task(send(i,state)))
            rows=await asyncio.gather(*tasks); elapsed=time.monotonic()-start
            await task
        finally:
            if not task.done(): task.cancel(); await asyncio.gather(task,return_exceptions=True)
    return rows,summarize(rows,elapsed),events


def failure(directory,base,duration,rate,trials):
    results=[]
    for trial in range(1,trials+1):
        path=directory/f'trial{trial}'
        with Cluster(path,DEMO_WORKERS,base,routing='round-robin') as c:
            rows,summary,events=asyncio.run(failure_workload(c,duration,rate,duration/3,2*duration/3,f'failure-{trial}'))
            summary.update(trial=trial,workers=DEMO_WORKERS,duration_target_s=duration,rate_target_rps=rate,events=events)
            summary['phase_metrics']={}
            for phase in sorted({r['phase'] for r in rows}):
                group=[r for r in rows if r['phase']==phase]
                ok=[r for r in group if r['status']==200]
                failures=[r for r in group if r['status']!=200]
                def latency(items,q):
                    return round(float(np.percentile([r['elapsed_ms'] for r in items],q)),3) if items else None
                summary['phase_metrics'][phase]=dict(
                    submitted=len(group),successful=len(ok),failed=len(failures),
                    success_rate=round(len(ok)/len(group),6),
                    median_ms=latency(ok,50),p95_ms=latency(ok,95),
                    failure_median_ms=latency(failures,50),failure_p95_ms=latency(failures,95),
                    retries=sum((r['attempts'] or 0)>1 for r in group),
                    worker_counts=dict(Counter(r['worker_id'] for r in ok))
                )
            save_run(path,rows,summary); csv_write(path/'injection_events.csv',events)
        results.append(summary); print(f'Failure trial {trial}: {summary["successful"]}/{summary["submitted"]} successful',flush=True)
    write_json(directory/'failure_summary.json',results); return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['all','correctness','routing','scale','failure'],default='all')
    p.add_argument('--out',type=Path,default=ROOT/'results'/('run_'+time.strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--port',type=int,default=8000); p.add_argument('--requests',type=int,default=300); p.add_argument('--concurrency',type=int,default=10)
    p.add_argument('--warmup',type=int,default=30); p.add_argument('--trials',type=int,default=3)
    p.add_argument('--failure-duration',type=float,default=60); p.add_argument('--failure-rate',type=float,default=2); p.add_argument('--failure-trials',type=int,default=3)
    a=p.parse_args()
    if min(a.requests,a.concurrency,a.trials,a.failure_rate,a.failure_trials)<=0 or a.failure_duration<9 or a.warmup<0: p.error('Positive counts, duration >=9 s and nonnegative warmup required')
    a.out=a.out.resolve(); a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()): p.error('Output directory must be empty to avoid mixing experiments')
    shutil.copy2(MODEL.with_suffix('.json'),a.out/'model_metrics.json'); write_json(a.out/'environment.json',environment()); write_json(a.out/'protocol.json',{**vars(a),'out':str(a.out),'model_sha256':sha256(MODEL),'data_sha256':sha256(DATA),'started_at':utc_now(),'routing':'round-robin','demo_workers':DEMO_WORKERS,'routing_requests':ROUTING_REQUESTS,'scale_worker_counts':SCALE_WORKER_COUNTS})
    for mode in ('correctness','routing','scale','failure'):
        if a.mode not in ('all',mode): continue
        directory=a.out/mode; directory.mkdir()
        if mode=='correctness': correctness(directory,a.port)
        elif mode=='routing': routing(directory,a.port)
        elif mode=='scale': scale(directory,a.port,a.requests,a.trials,a.concurrency,a.warmup)
        else: failure(directory,a.port,a.failure_duration,a.failure_rate,a.failure_trials)
    print('Results saved to',a.out)
