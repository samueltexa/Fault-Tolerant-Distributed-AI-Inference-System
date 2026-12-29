"""Async HTTP coordinator: rotating routing, health checks and bounded failover."""
import argparse
import asyncio
import json
import random
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse
import httpx
import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from common import ROOT, MODEL, EventLog, sha256, utc_now
from schemas import DelayUpdate, PredictionRequest, WorkerHealth, WorkerResult, PredictionResult


class StopRequest(BaseModel):
    crash: bool = True


@dataclass
class Worker:
    id: str
    url: str
    replica: int = 1
    healthy: bool = False
    generation: int = 0
    last_check: str | None = None
    reason: str = 'not yet checked'
    reported_version: str | None = None
    delay: float = 0.0
    requests_served: int = 0


def load_model_metrics(model_path):
    metrics_path = Path(model_path).with_suffix('.json')
    if not metrics_path.is_file():
        return None
    try:
        data = json.loads(metrics_path.read_text(encoding='utf-8'))
        return {
            'accuracy': data.get('accuracy'),
            'train_count': data.get('train_count'),
            'test_count': data.get('test_count'),
            'dataset': data.get('dataset'),
            'C': data.get('C'),
            'gamma': data.get('gamma'),
            'trained_at': data.get('trained_at'),
        }
    except Exception:
        return None


class Settings(NamedTuple):
    health_interval: float = 1.0
    probe_timeout: float = .5
    attempt_timeout: float = 1.0
    total_timeout: float = 3.0
    max_attempts: int = 4
    routing: str = 'round-robin'


class Router:
    """All mutable state belongs to one asyncio event loop.

    State changes have no await points, so they are atomic with respect to other
    coroutines. Network I/O always occurs outside those changes. Run one Uvicorn
    process for the coordinator; adding coordinator processes is out of scope.
    """
    def __init__(self, workers, version, log, settings):
        self.workers = [Worker(id, url.rstrip('/'), replica=i + 1) for i, (id, url) in enumerate(workers)]
        if not self.workers or len({w.id for w in self.workers}) != len(self.workers):
            raise ValueError('At least one worker and unique worker IDs required')
        self.version, self.log, self.settings = version, log, settings
        self.cursor = 0
        self.counters = dict(requests=0, succeeded=0, failed=0, attempts=0, retries=0)
        self.events = deque(maxlen=100)
        self.recent_requests = deque(maxlen=30)
        self.active_requests = 0
        # Bounded in-memory feed of observed request activity, not a packet
        # trace. The visualization never generates an inference request.
        self.flow_events = deque(maxlen=512)
        self.flow_stream_id = uuid.uuid4().hex
        self.flow_sequence = 0

    def add_flow_event(self, kind, **data):
        self.flow_sequence += 1
        self.flow_events.append({'sequence': self.flow_sequence, 'kind': kind, **data})

    def add_event(self, kind, message, level='info', **data):
        self.events.appendleft({
            'timestamp': utc_now(),
            'kind': kind,
            'level': level,
            'message': message,
            **data,
        })

    def reset_metrics(self):
        # All state changes occur in one event loop. Do not separate starts
        # from completions by resetting the counters mid-request.
        if self.active_requests:
            raise HTTPException(409, 'Cannot reset metrics while inference requests are in progress. Try again when idle.')
        self.counters = dict(requests=0, succeeded=0, failed=0, attempts=0, retries=0)
        for w in self.workers:
            w.requests_served = 0
        self.events.clear()
        self.recent_requests.clear()
        self.flow_events.clear()
        self.flow_stream_id = uuid.uuid4().hex
        self.flow_sequence = 0
        self.add_event('reset', 'Dashboard counters and event history cleared', level='info')

    def peek_next_worker(self):
        if self.settings.routing == 'random':
            return None
        order = self.workers[self.cursor:] + self.workers[:self.cursor]
        w = next((item for item in order if item.healthy), None)
        return w.id if w else None

    def order(self):
        if self.settings.routing == 'random':
            healthy = [w for w in self.workers if w.healthy]
            unhealthy = [w for w in self.workers if not w.healthy]
            random.shuffle(healthy)
            random.shuffle(unhealthy)
            return healthy + unhealthy
        n = len(self.workers)
        start = self.cursor
        order = self.workers[start:] + self.workers[:start]
        # Rotate to the slot after the first eligible primary, not merely the
        # next configured slot. This avoids bias toward the successor of a
        # failed worker. Retries do not advance the cursor again.
        primary = next((i for i,w in enumerate(order) if w.healthy), 0)
        self.cursor = (start + primary + 1) % n
        return order

    def set_health(self, w, healthy, reason, *, probe_generation=None, reported_version=None, delay=None):
        # A probe that started before an inference failure must not overwrite it.
        if probe_generation is not None and probe_generation != w.generation:
            return
        old = w.healthy
        w.healthy, w.reason, w.last_check = healthy, reason, utc_now()
        if reported_version is not None or not healthy:
            w.reported_version = reported_version
        if delay is not None:
            w.delay = delay
        elif not healthy:
            w.delay = 0.0
        if probe_generation is None:
            w.generation += 1
        if old != healthy:
            self.log.emit('health_change', worker_id=w.id, old=old, new=healthy, reason=reason)
            if healthy:
                self.add_event('health_change', f'Worker {w.id} (Replica {w.replica}) health probe passed — online', level='success', worker_id=w.id)
            else:
                self.add_event('health_change', f'Worker {w.id} (Replica {w.replica}) marked offline ({reason})', level='error', worker_id=w.id)

    async def probe(self, w):
        gen = w.generation
        reported_version = None
        delay = 0.0
        try:
            async with asyncio.timeout(self.settings.probe_timeout):
                response = await self.http.get(w.url + '/health', timeout=self.settings.probe_timeout)
                response.raise_for_status()
                result = WorkerHealth.model_validate(response.json())
                reported_version = result.model_version
                delay = result.delay
                if not result.ready or result.worker_id != w.id or result.model_version != self.version:
                    raise ValueError('readiness, identity or model version mismatch')
            self.set_health(w, True, 'health probe passed', probe_generation=gen, reported_version=reported_version, delay=delay)
        except Exception as exc:
            self.set_health(w, False, f'probe: {type(exc).__name__}: {str(exc)[:150]}', probe_generation=gen, reported_version=reported_version, delay=delay)

    async def probe_all(self):
        await asyncio.gather(*(self.probe(w) for w in self.workers))

    async def health_loop(self):
        while True:
            await asyncio.sleep(self.settings.health_interval)
            await self.probe_all()

    async def predict(self, req):
        self.active_requests += 1
        try:
            return await self._predict(req)
        finally:
            self.active_requests -= 1

    async def _predict(self, req):
        rid = req.request_id or uuid.uuid4().hex
        payload = dict(request_id=rid, pixels=req.pixels)
        started = time.monotonic()
        deadline = started + self.settings.total_timeout
        attempts = 0
        self.counters['requests'] += 1
        self.add_flow_event('request_started', request_id=rid)
        order = self.order()
        for w in order:
            if attempts >= self.settings.max_attempts or time.monotonic() >= deadline:
                break
            if not w.healthy:
                continue
            attempt_start = time.monotonic()
            budget = min(self.settings.attempt_timeout, deadline - attempt_start)
            if budget <= 0: break
            attempts += 1
            self.counters['attempts'] += 1
            if attempts > 1: self.counters['retries'] += 1
            outcome = 'ok'
            try:
                async with asyncio.timeout(budget):
                    response = await self.http.post(w.url + '/predict', json=payload, timeout=budget)
                    response.raise_for_status()
                    result = WorkerResult.model_validate(response.json())
                    if result.worker_id != w.id or result.request_id != rid or result.model_version != self.version:
                        raise ValueError('worker identity, request ID or model version mismatch')
            except Exception as exc:
                outcome = f'{type(exc).__name__}: {str(exc)[:150]}'
                self.set_health(w, False, 'inference: ' + outcome)
                self.add_event('attempt_failed', f'{w.id} (Replica {w.replica}) attempt #{attempts} failed: {outcome}', level='warning', worker_id=w.id, request_id=rid)
            elapsed_attempt = round((time.monotonic()-attempt_start)*1000,3)
            self.log.emit('attempt', request_id=rid, attempt_number=attempts, worker_id=w.id,
                          elapsed_ms=elapsed_attempt, outcome=outcome)
            self.add_flow_event('attempt_completed', request_id=rid, worker_id=w.id,
                                attempt_number=attempts, success=(outcome == 'ok'))
            if outcome == 'ok':
                w.requests_served += 1
                self.counters['succeeded'] += 1
                total_elapsed = round((time.monotonic()-started)*1000,3)
                self.log.emit('logical_request', request_id=rid, status=200, worker_id=w.id,
                              attempts=attempts, elapsed_ms=total_elapsed, prediction=result.prediction)
                self.recent_requests.appendleft({
                    'timestamp': utc_now(),
                    'request_id': rid,
                    'prediction': result.prediction,
                    'worker_id': w.id,
                    'replica': w.replica,
                    'attempts': attempts,
                    'elapsed_ms': total_elapsed,
                    'status': 200,
                })
                self.add_event(
                    'logical_request',
                    f'Prediction={result.prediction} served by {w.id} (Replica {w.replica}) in {total_elapsed:.1f} ms ({attempts} attempt(s))',
                    level='warning' if attempts > 1 else 'success',
                    worker_id=w.id,
                    request_id=rid,
                )
                return PredictionResult(**result.model_dump(), attempts=attempts)
        status = 504 if time.monotonic() >= deadline else 503
        self.counters['failed'] += 1
        self.add_flow_event('request_failed', request_id=rid, status=status)
        total_elapsed = round((time.monotonic()-started)*1000,3)
        self.log.emit('logical_request', request_id=rid, status=status, attempts=attempts,
                      elapsed_ms=total_elapsed)
        self.recent_requests.appendleft({
            'timestamp': utc_now(),
            'request_id': rid,
            'prediction': None,
            'worker_id': None,
            'replica': None,
            'attempts': attempts,
            'elapsed_ms': total_elapsed,
            'status': status,
        })
        self.add_event(
            'request_failed',
            f'Request failed with HTTP {status}: {"Overall deadline expired" if status == 504 else "No usable worker"}',
            level='error',
            request_id=rid,
        )
        raise HTTPException(status, detail={'request_id':rid,'attempts':attempts,'message':'Overall deadline expired' if status==504 else 'No usable worker'})


def create_app(workers, model_path=MODEL, log_path=ROOT/'results'/'coordinator.jsonl', settings=Settings(), control_url=None):
    router = Router(workers, sha256(model_path), EventLog(log_path), settings)
    model_metrics = load_model_metrics(model_path)

    def find_worker(worker_id):
        w = next((item for item in router.workers if item.id == worker_id), None)
        if w is None:
            raise HTTPException(404, f'Unknown worker: {worker_id}')
        return w

    async def proxy_control(method, path, payload=None):
        if not control_url:
            raise HTTPException(501, 'Process control requires launching via cluster.py')
        try:
            url = control_url.rstrip('/') + path
            if method == 'GET':
                r = await router.http.get(url, timeout=2.0)
            else:
                r = await router.http.post(url, json=payload or {}, timeout=25.0)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPStatusError as exc:
            raise HTTPException(exc.response.status_code, exc.response.text)
        except httpx.HTTPError as exc:
            raise HTTPException(502, f'Cluster control bridge error: {exc}')

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(trust_env=False, limits=httpx.Limits(max_connections=100, max_keepalive_connections=30)) as http:
            router.http = http
            await router.probe_all()
            router.add_event('startup', f'Coordinator started with {len(router.workers)} worker replica(s)', level='info')
            task = asyncio.create_task(router.health_loop())
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError): await task

    app = FastAPI(title='Distributed AI inference coordinator', lifespan=lifespan)

    @app.get('/dashboard', include_in_schema=False)
    async def dashboard_page():
        return FileResponse(ROOT/'web'/'dashboard.html', media_type='text/html')

    @app.get('/dashboard/samples', include_in_schema=False)
    async def dashboard_samples():
        path = ROOT/'data'/'test_samples.csv'
        if not path.is_file(): raise HTTPException(404, 'Run export_data.py')
        return FileResponse(path, media_type='text/csv')

    @app.get('/dashboard/state', include_in_schema=False)
    async def dashboard_state(request: Request):
        control_state = None
        if control_url:
            try:
                control_state = await proxy_control('GET', '/state')
            except HTTPException:
                control_state = None
        ctrl_workers = (control_state or {}).get('workers', {})
        workers_payload = []
        for w in router.workers:
            cw = ctrl_workers.get(w.id, {})
            workers_payload.append({
                'worker_id': w.id,
                'replica': w.replica,
                'url': w.url,
                'port': cw.get('port') or urlparse(w.url).port,
                'healthy': w.healthy,
                'last_check': w.last_check,
                'reason': w.reason,
                'reported_version': w.reported_version,
                'version_match': (w.reported_version == router.version) if w.reported_version else None,
                'delay': cw.get('delay', w.delay) if cw else w.delay,
                'requests_served': w.requests_served,
                'pid': cw.get('pid'),
                'process_running': cw.get('running'),
            })
        return {
            'coordinator_port': request.url.port or (control_state or {}).get('coordinator_port'),
            'model_version': router.version,
            'model_metrics': model_metrics,
            'routing': router.settings.routing,
            'next_worker': router.peek_next_worker(),
            'control_managed': bool(control_state),
            'workers': workers_payload,
            'counters': dict(router.counters),
            'active_requests': router.active_requests,
            'flow_stream_id': router.flow_stream_id,
            'flow_sequence': router.flow_sequence,
            'flow_events': list(router.flow_events),
            'settings': router.settings._asdict(),
            'events': list(router.events),
            'recent_requests': list(router.recent_requests),
        }

    @app.get('/status')
    async def status():
        return dict(
            model_version=router.version,
            routing=router.settings.routing,
            workers=[dict(worker_id=w.id, url=w.url, replica=w.replica, healthy=w.healthy, last_check=w.last_check, reason=w.reason, reported_version=w.reported_version, delay=w.delay, requests_served=w.requests_served) for w in router.workers],
            counters=dict(router.counters),
            active_requests=router.active_requests,
            settings=router.settings._asdict(),
        )

    @app.post('/control/workers/stop-all')
    async def control_stop_all(body: StopRequest = Body(default=StopRequest())):
        res = await proxy_control('POST', '/workers/stop-all', {'crash': body.crash})
        mode = 'crashed (SIGKILL)' if body.crash else 'stopped (SIGTERM)'
        router.add_event('worker_stopped', f'All workers {mode} via GUI', level='error')
        return res

    @app.post('/control/workers/start-all')
    async def control_start_all():
        res = await proxy_control('POST', '/workers/start-all', {})
        router.add_event('worker_started', 'All stopped workers restarted via GUI — awaiting health probes', level='info')
        return res

    @app.post('/control/workers/{worker_id}/stop')
    async def control_stop_worker(worker_id: str, body: StopRequest = Body(default=StopRequest())):
        w = find_worker(worker_id)
        res = await proxy_control('POST', f'/workers/{worker_id}/stop', {'crash': body.crash})
        mode = 'crashed (SIGKILL)' if body.crash else 'stopped gracefully (SIGTERM)'
        router.add_event('worker_stopped', f'Worker {w.id} (Replica {w.replica}) {mode} via GUI', level='error', worker_id=w.id)
        return res

    @app.post('/control/workers/{worker_id}/start')
    async def control_start_worker(worker_id: str):
        w = find_worker(worker_id)
        res = await proxy_control('POST', f'/workers/{worker_id}/start', {})
        pid = res.get('pid')
        pid_note = f' (PID {pid})' if pid else ''
        router.add_event('worker_started', f'Worker {w.id} (Replica {w.replica}) restarted{pid_note} — awaiting health probe', level='info', worker_id=w.id)
        return res

    @app.post('/control/workers/{worker_id}/delay')
    async def control_worker_delay(worker_id: str, update: DelayUpdate):
        w = find_worker(worker_id)
        if control_url:
            res = await proxy_control('POST', f'/workers/{worker_id}/delay', {'delay': update.delay})
        else:
            try:
                r = await router.http.post(w.url + '/control/delay', json={'delay': update.delay}, timeout=2.0)
                r.raise_for_status()
                res = r.json()
            except httpx.HTTPError as exc:
                raise HTTPException(502, f'Worker unreachable: {exc}')
        w.delay = float(update.delay)
        if w.delay > 0:
            router.add_event('delay_changed', f'Worker {w.id} artificial delay set to {w.delay:.1f}s (attempt timeout {router.settings.attempt_timeout:.1f}s)', level='warning', worker_id=w.id)
        else:
            router.add_event('delay_changed', f'Worker {w.id} artificial delay cleared (0.0s)', level='info', worker_id=w.id)
        return res

    @app.post('/control/reset')
    async def control_reset():
        router.reset_metrics()
        return {'ok': True}

    @app.post('/predict', response_model=PredictionResult)
    async def predict(req: PredictionRequest):
        return await router.predict(req)
    return app


def parse_worker(raw):
    id, sep, url = raw.partition('=')
    parsed = urlparse(url)
    if not sep or not id or parsed.scheme not in ('http','https') or not parsed.hostname:
        raise argparse.ArgumentTypeError('Worker format: W1=http://127.0.0.1:8001')
    return id,url

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--worker', action='append', type=parse_worker, help='Repeat for each worker')
    p.add_argument('--host',default='127.0.0.1'); p.add_argument('--port',type=int,default=8000)
    p.add_argument('--model',type=Path,default=MODEL); p.add_argument('--log',type=Path,default=ROOT/'results'/'coordinator.jsonl')
    p.add_argument('--health-interval',type=float,default=1); p.add_argument('--probe-timeout',type=float,default=.5)
    p.add_argument('--attempt-timeout',type=float,default=1); p.add_argument('--total-timeout',type=float,default=3); p.add_argument('--max-attempts',type=int,default=4)
    p.add_argument('--routing', choices=['random', 'round-robin'], default='random', help='Worker selection strategy')
    p.add_argument('--control-url', default=None, help='Optional cluster control HTTP server URL')
    a=p.parse_args()
    if min(a.health_interval,a.probe_timeout,a.attempt_timeout,a.total_timeout,a.max_attempts)<=0: p.error('Timeouts and max attempts must be positive')
    workers = a.worker or [(f'W{i}',f'http://127.0.0.1:{8000+i}') for i in range(1,5)]
    uvicorn.run(create_app(workers,a.model,a.log,Settings(a.health_interval,a.probe_timeout,a.attempt_timeout,a.total_timeout,a.max_attempts,a.routing),control_url=a.control_url),host=a.host,port=a.port,access_log=False)
