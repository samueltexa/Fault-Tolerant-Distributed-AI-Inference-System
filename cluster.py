"""Local subprocess lifecycle utilities; no shell commands or external services required."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
import httpx
from common import ROOT, MODEL

class Cluster:
    def __init__(self, directory, count=4, base_port=8000, model=MODEL, extra_coordinator=None, routing='round-robin'):
        self.directory=Path(directory); self.directory.mkdir(parents=True,exist_ok=True)
        self.count=count; self.port=base_port; self.model=Path(model).resolve()
        self.extra=extra_coordinator or []; self.routing=routing; self.processes={}; self.url=f'http://127.0.0.1:{base_port}'
        self._lock=threading.RLock(); self._action_lock=threading.Lock(); self.worker_delays={}; self._control_server=None; self._control_thread=None; self.control_url=None

    def launch(self,name,args):
        with self._lock:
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
        with self._lock:
            self.worker_delays[name]=float(delay)
            self.launch(name,['worker.py','--id',name,'--port',self.port+i,'--model',model or self.model,'--delay',delay])
        self.wait(name,f'http://127.0.0.1:{self.port+i}/health')

    def worker_states(self):
        with self._lock:
            out={}
            for i in range(1,self.count+1):
                name=f'W{i}'
                p=self.processes.get(name)
                running=p is not None and p.poll() is None
                out[name]={
                    'worker_id': name,
                    'replica': i,
                    'running': running,
                    'pid': p.pid if running else None,
                    'port': self.port+i,
                    'delay': self.worker_delays.get(name,0.0) if running else 0.0,
                }
            return out

    def _start_control_server(self):
        cluster=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args): pass
            def _reply(self, code, payload):
                data=json.dumps(payload).encode('utf-8')
                self.send_response(code); self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
            def _read_json(self):
                length=int(self.headers.get('Content-Length','0') or 0)
                if not length: return {}
                return json.loads(self.rfile.read(length).decode('utf-8'))
            def do_GET(self):
                if self.path=='/state':
                    return self._reply(200,{'managed':True,'coordinator_port':cluster.port,'workers':cluster.worker_states()})
                return self._reply(404,{'detail':'Not found'})
            def do_POST(self):
                parts=[p for p in self.path.split('/') if p]
                try:
                    body=self._read_json()
                    with cluster._action_lock:
                        if parts==['workers','stop-all']:
                            crash=bool(body.get('crash',True))
                            for i in range(1,cluster.count+1): cluster.stop(f'W{i}',crash=crash)
                            return self._reply(200,{'ok':True,'workers':cluster.worker_states()})
                        if parts==['workers','start-all']:
                            for i in range(1,cluster.count+1):
                                name=f'W{i}'
                                p=cluster.processes.get(name)
                                if p is None or p.poll() is not None: cluster.start_worker(i,delay=0.0)
                            return self._reply(200,{'ok':True,'workers':cluster.worker_states()})
                        if len(parts)==3 and parts[0]=='workers':
                            name,action=parts[1],parts[2]
                            valid={f'W{i}':i for i in range(1,cluster.count+1)}
                            if name not in valid: return self._reply(404,{'detail':f'Unknown worker {name}'})
                            idx=valid[name]
                            if action=='stop':
                                cluster.stop(name,crash=bool(body.get('crash',True)))
                                return self._reply(200,cluster.worker_states()[name])
                            if action=='start':
                                p=cluster.processes.get(name)
                                if p is None or p.poll() is not None:
                                    cluster.start_worker(idx,delay=float(body.get('delay',0.0)))
                                return self._reply(200,cluster.worker_states()[name])
                            if action=='delay':
                                delay=float(body.get('delay',0.0))
                                if delay<0 or delay>30: return self._reply(422,{'detail':'delay must be in [0, 30]'})
                                p=cluster.processes.get(name)
                                if p is None or p.poll() is not None:
                                    return self._reply(409,{'detail':f'{name} is not running'})
                                with httpx.Client(trust_env=False,timeout=2.0) as h:
                                    h.post(f'http://127.0.0.1:{cluster.port+idx}/control/delay',json={'delay':delay}).raise_for_status()
                                with cluster._lock: cluster.worker_delays[name]=delay
                                return self._reply(200,cluster.worker_states()[name])
                    return self._reply(404,{'detail':'Not found'})
                except Exception as exc:
                    return self._reply(500,{'detail':str(exc)})
        self._control_server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        self._control_server.daemon_threads=True
        self.control_url=f'http://127.0.0.1:{self._control_server.server_address[1]}'
        self._control_thread=threading.Thread(target=self._control_server.serve_forever,daemon=True)
        self._control_thread.start()

    def start(self):
        try:
            for i in range(1,self.count+1): self.start_worker(i)
            self._start_control_server()
            args=['coordinator.py','--port',self.port,'--model',self.model,'--log',self.directory/'coordinator.jsonl','--routing',self.routing,'--max-attempts',max(self.count,3),'--control-url',self.control_url]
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
        with self._lock:
            p=self.processes.get(name)
            if p is None or p.poll() is not None: return
            if crash: p.kill()
            else: p.terminate()
        try: p.wait(timeout=4)
        except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=4)

    def close(self):
        for name in reversed(list(self.processes)): self.stop(name)
        if self._control_server is not None:
            self._control_server.shutdown()
            self._control_server.server_close()
            self._control_server=None

    def __enter__(self): return self.start()
    def __exit__(self,*args): self.close()

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Start a local cluster; Ctrl+C stops all child processes.')
    p.add_argument('--workers',type=int,choices=[1,2,3,4],default=4); p.add_argument('--port',type=int,default=8000)
    p.add_argument('--routing',choices=['random','round-robin'],default='random')
    p.add_argument('--directory',type=Path,default=ROOT/'results'/'manual'); a=p.parse_args()
    try:
        with Cluster(a.directory,a.workers,a.port,routing=a.routing) as c:
            print(f'Coordinator: {c.url} | Dashboard GUI: {c.url}/dashboard | API docs: {c.url}/docs\nCtrl+C to stop.',flush=True)
            while True: time.sleep(1)
    except KeyboardInterrupt: pass
