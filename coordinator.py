"""Async HTTP coordinator: rotating routing, health checks and bounded failover."""
import argparse
import asyncio
import time
import uuid
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlparse
import httpx
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from common import ROOT, MODEL, EventLog, sha256, utc_now
from schemas import PredictionRequest, WorkerHealth, WorkerResult, PredictionResult


@dataclass
class Worker:
    id: str
    url: str
    healthy: bool = False
    generation: int = 0
    last_check: str | None = None
    reason: str = 'not yet checked'


class Settings(NamedTuple):
    health_interval: float = 1.0
    probe_timeout: float = .5
    attempt_timeout: float = 1.0
    total_timeout: float = 3.0
    max_attempts: int = 3


class Router:
    """All mutable state belongs to one asyncio event loop.

    State changes have no await points, so they are atomic with respect to other
    coroutines. Network I/O always occurs outside those changes. Run one Uvicorn
    process for the coordinator; adding coordinator processes is out of scope.
    """
    def __init__(self, workers, version, log, settings):
        self.workers = [Worker(id, url.rstrip('/')) for id,url in workers]
        if not self.workers or len({w.id for w in self.workers}) != len(self.workers):
            raise ValueError('At least one worker and unique worker IDs required')
        self.version, self.log, self.settings = version, log, settings
        self.cursor = 0
        self.counters = dict(requests=0, succeeded=0, failed=0, attempts=0, retries=0)

    def order(self):
        n = len(self.workers)
        start = self.cursor
        order = self.workers[start:] + self.workers[:start]
        # Rotate to the slot after the first eligible primary, not merely the
        # next configured slot. This avoids bias toward the successor of a
        # failed worker. Retries do not advance the cursor again.
        primary = next((i for i,w in enumerate(order) if w.healthy), 0)
        self.cursor = (start + primary + 1) % n
        return order

    def set_health(self, w, healthy, reason, *, probe_generation=None):
        # A probe that started before an inference failure must not overwrite it.
        if probe_generation is not None and probe_generation != w.generation:
            return
        old = w.healthy
        w.healthy, w.reason, w.last_check = healthy, reason, utc_now()
        if probe_generation is None:
            w.generation += 1
        if old != healthy:
            self.log.emit('health_change', worker_id=w.id, old=old, new=healthy, reason=reason)

    async def probe(self, w):
        gen = w.generation
        try:
            async with asyncio.timeout(self.settings.probe_timeout):
                response = await self.http.get(w.url + '/health', timeout=self.settings.probe_timeout)
                response.raise_for_status()
                result = WorkerHealth.model_validate(response.json())
                if not result.ready or result.worker_id != w.id or result.model_version != self.version:
                    raise ValueError('readiness, identity or model version mismatch')
            self.set_health(w, True, 'health probe passed', probe_generation=gen)
        except Exception as exc:
            self.set_health(w, False, f'probe: {type(exc).__name__}: {str(exc)[:150]}', probe_generation=gen)

    async def probe_all(self):
        await asyncio.gather(*(self.probe(w) for w in self.workers))

    async def health_loop(self):
        while True:
            await asyncio.sleep(self.settings.health_interval)
            await self.probe_all()

    async def predict(self, req):
        rid = req.request_id or uuid.uuid4().hex
        payload = dict(request_id=rid, pixels=req.pixels)
        started = time.monotonic()
        deadline = started + self.settings.total_timeout
        attempts = 0
        self.counters['requests'] += 1
        order = self.order()
        for w in order:
            if attempts >= self.settings.max_attempts or time.monotonic() >= deadline:
                break
            if not w.healthy:
                continue
            attempts += 1
            self.counters['attempts'] += 1
            if attempts > 1: self.counters['retries'] += 1
            attempt_start = time.monotonic()
            budget = min(self.settings.attempt_timeout, deadline - attempt_start)
            if budget <= 0: break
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
            self.log.emit('attempt', request_id=rid, attempt_number=attempts, worker_id=w.id,
                          elapsed_ms=round((time.monotonic()-attempt_start)*1000,3), outcome=outcome)
            if outcome == 'ok':
                self.counters['succeeded'] += 1
                self.log.emit('logical_request', request_id=rid, status=200, worker_id=w.id,
                              attempts=attempts, elapsed_ms=round((time.monotonic()-started)*1000,3), prediction=result.prediction)
                return PredictionResult(**result.model_dump(), attempts=attempts)
        status = 504 if time.monotonic() >= deadline else 503
        self.counters['failed'] += 1
        self.log.emit('logical_request', request_id=rid, status=status, attempts=attempts,
                      elapsed_ms=round((time.monotonic()-started)*1000,3))
        raise HTTPException(status, detail={'request_id':rid,'attempts':attempts,'message':'Overall deadline expired' if status==504 else 'No usable worker'})


def create_app(workers, model_path=MODEL, log_path=ROOT/'results'/'coordinator.jsonl', settings=Settings()):
    router = Router(workers, sha256(model_path), EventLog(log_path), settings)

    @asynccontextmanager
    async def lifespan(app):
        async with httpx.AsyncClient(trust_env=False, limits=httpx.Limits(max_connections=100, max_keepalive_connections=30)) as http:
            router.http = http
            await router.probe_all()
            task = asyncio.create_task(router.health_loop())
            try:
                yield
            finally:
                task.cancel()
                with suppress(asyncio.CancelledError): await task

    app = FastAPI(title='Distributed AI inference coordinator', lifespan=lifespan)

    @app.get('/demo', include_in_schema=False)
    async def demo_page():
        return FileResponse(ROOT/'web'/'demo.html', media_type='text/html')

    @app.get('/demo/samples', include_in_schema=False)
    async def demo_samples():
        path = ROOT/'data'/'test_samples.csv'
        if not path.is_file(): raise HTTPException(404, 'Run export_data.py')
        return FileResponse(path, media_type='text/csv')

    @app.get('/status')
    async def status():
        return dict(model_version=router.version, workers=[dict(worker_id=w.id,url=w.url,healthy=w.healthy,last_check=w.last_check,reason=w.reason) for w in router.workers], counters=dict(router.counters),settings=router.settings._asdict())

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
    p.add_argument('--attempt-timeout',type=float,default=1); p.add_argument('--total-timeout',type=float,default=3); p.add_argument('--max-attempts',type=int,default=3)
    a=p.parse_args()
    if min(a.health_interval,a.probe_timeout,a.attempt_timeout,a.total_timeout,a.max_attempts)<=0: p.error('Timeouts and max attempts must be positive')
    workers = a.worker or [(f'W{i}',f'http://127.0.0.1:{8000+i}') for i in range(1,4)]
    uvicorn.run(create_app(workers,a.model,a.log,Settings(a.health_interval,a.probe_timeout,a.attempt_timeout,a.total_timeout,a.max_attempts)),host=a.host,port=a.port,access_log=False)
