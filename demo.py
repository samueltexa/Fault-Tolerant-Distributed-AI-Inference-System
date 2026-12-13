"""Self-contained live demonstration: actual predictions, rotation, crash and rejoin."""
import argparse
import json
import time
import uuid
from pathlib import Path
import httpx
from common import ROOT, DATA, limit_threads
limit_threads()
import numpy as np
from cluster import Cluster
from client import display_digit


def run(directory,port):
    with np.load(DATA) as d: x=d['X_test'].tolist(); y=d['y_test'].tolist()
    with Cluster(directory,4,port) as c, httpx.Client(timeout=5,trust_env=False) as h:
        print('Independent worker processes and coordinator started:',flush=True)
        print('Process IDs:',{k:v.pid for k,v in c.processes.items()},flush=True)
        def show_status():
            print('Health:',{w['worker_id']:w['healthy'] for w in c.status()['workers']},flush=True)
        def send(i):
            start=time.monotonic(); r=h.post(c.url+'/predict',json={'pixels':x[i],'request_id':uuid.uuid4().hex})
            if r.status_code==200:
                d=r.json(); print(f'  label={y[i]} predicted={d["prediction"]} worker={d["worker_id"]} attempts={d["attempts"]} latency={(time.monotonic()-start)*1000:.1f}ms',flush=True)
            else: print(f'  HTTP {r.status_code}: {r.text}',flush=True)
            return r.status_code
        show_status(); print('\nA held-out sample:\n'+display_digit(x[0]),flush=True)
        print('\nNormal operation (round-robin):',flush=True)
        for i in range(6): assert send(i)==200
        print('\nCrash W2 (actual OS process kill):',flush=True); c.stop('W2',crash=True)
        for i in range(6,12): assert send(i)==200
        c.wait_healthy(3); show_status()
        print('\nRestart W2:',flush=True); c.start_worker(2); c.wait_healthy(4); show_status()
        for i in range(12,18): assert send(i)==200
        print('\nAll workers offline (bounded 503 expected):',flush=True)
        for i in (1,2,3,4): c.stop(f'W{i}',crash=True)
        c.wait_healthy(0); assert send(18)==503
        print('\nFinal counters:',json.dumps(c.status()['counters'],indent=2),flush=True)
        print('Demo finished. Child processes will be stopped.',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--port',type=int,default=8000); p.add_argument('--out',type=Path,default=ROOT/'results'/('demo_'+time.strftime('%Y%m%d_%H%M%S'))); a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()): p.error('Choose an empty demo output folder')
    run(a.out,a.port)
