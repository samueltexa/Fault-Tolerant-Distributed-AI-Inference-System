"""Local subprocess lifecycle utilities; no shell commands or external services required."""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
import httpx
from common import ROOT, MODEL

class Cluster:
    def __init__(self, directory, count=3, base_port=8000, model=MODEL, extra_coordinator=None):
        self.directory=Path(directory); self.directory.mkdir(parents=True,exist_ok=True)
        self.count=count; self.port=base_port; self.model=Path(model).resolve()
        self.extra=extra_coordinator or []; self.processes={}; self.url=f'http://127.0.0.1:{base_port}'

    def launch(self,name,args):
        if name in self.processes and self.processes[name].poll() is None: raise RuntimeError(f'{name} already running')
        with (self.directory/f'{name}.log').open('a',encoding='utf-8') as log:
            p=subprocess.Popen([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=os.environ.copy())
        self.processes[name]=p
        return p

    def wait(self,name,url,timeout=20):
        end=time.monotonic()+timeout
        with httpx.Client(trust_env=False,timeout=.5) as h:
            while time.monotonic()<end:
                if self.processes[name].poll() is not None: raise RuntimeError(f'{name} exited; see {self.directory/name}.log')
                try:
                    if h.get(url).status_code==200:
                        # Detect a process which failed to bind to an already occupied port.
                        time.sleep(.1)
                        if self.processes[name].poll() is None: return
                except httpx.HTTPError: pass
                time.sleep(.1)
        raise TimeoutError(f'{name} readiness timeout; check logs in {self.directory}')

    def start_worker(self,i,delay=0,model=None):
        name=f'W{i}'
        self.launch(name,['worker.py','--id',name,'--port',self.port+i,'--model',model or self.model,'--delay',delay])
        self.wait(name,f'http://127.0.0.1:{self.port+i}/health')

    def start(self):
        try:
            for i in range(1,self.count+1): self.start_worker(i)
            args=['coordinator.py','--port',self.port,'--model',self.model,'--log',self.directory/'coordinator.jsonl']
            for i in range(1,self.count+1): args+=['--worker',f'W{i}=http://127.0.0.1:{self.port+i}']
            self.launch('coordinator',args+self.extra); self.wait('coordinator',self.url+'/status')
            self.wait_healthy(self.count)
            return self
        except BaseException:
            self.close(); raise

    def status(self):
        with httpx.Client(trust_env=False,timeout=2) as h: return h.get(self.url+'/status').raise_for_status().json()

    def wait_healthy(self,count,timeout=10):
        end=time.monotonic()+timeout
        while time.monotonic()<end:
            if sum(w['healthy'] for w in self.status()['workers'])==count: return
            time.sleep(.1)
        raise TimeoutError(f'Expected {count} healthy workers')

    def stop(self,name,crash=False):
        p=self.processes.get(name)
        if p is None or p.poll() is not None: return
        if crash: p.kill()
        else: p.terminate()
        try: p.wait(timeout=4)
        except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=4)

    def close(self):
        for name in reversed(list(self.processes)): self.stop(name)

    def __enter__(self): return self.start()
    def __exit__(self,*args): self.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Start a local cluster; Ctrl+C stops all child processes.')
    p.add_argument('--workers',type=int,choices=[1,2,3],default=3); p.add_argument('--port',type=int,default=8000)
    p.add_argument('--directory',type=Path,default=ROOT/'results'/'manual'); a=p.parse_args()
    try:
        with Cluster(a.directory,a.workers,a.port) as c:
            print(f'Coordinator: {c.url} | interactive API: {c.url}/docs\nCtrl+C to stop.',flush=True)
            while True: time.sleep(1)
    except KeyboardInterrupt: pass
