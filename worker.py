"""Independent model replica with HTTP health and inference endpoints."""
import argparse
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from common import MODEL, limit_threads, sha256
limit_threads()
import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from schemas import DelayUpdate, PredictionRequest, WorkerResult, WorkerHealth


def create_app(worker_id, model_path=MODEL, delay=0.0):
    @asynccontextmanager
    async def lifespan(app):
        # Fail startup rather than claiming readiness for a broken model.
        path = Path(model_path)
        before = sha256(path)
        app.state.model = joblib.load(path)  # trusted, locally generated artifacts only
        app.state.model_version = sha256(path)
        if before != app.state.model_version:
            raise RuntimeError('Model changed during loading; restart after training finishes.')
        app.state.model.predict(np.zeros((1,64)))
        app.state.delay = float(delay)
        yield

    app = FastAPI(title=f'AI inference worker {worker_id}', lifespan=lifespan)

    @app.get('/health', response_model=WorkerHealth)
    def health():
        if not hasattr(app.state, 'model'):
            raise HTTPException(503, 'Model not ready')
        return dict(
            ready=True,
            worker_id=worker_id,
            model_version=app.state.model_version,
            delay=getattr(app.state, 'delay', 0.0),
        )

    @app.post('/control/delay')
    def set_delay(update: DelayUpdate):
        app.state.delay = float(update.delay)
        return dict(worker_id=worker_id, delay=app.state.delay)

    @app.post('/predict', response_model=WorkerResult)
    def predict(req: PredictionRequest):
        current_delay = getattr(app.state, 'delay', 0.0)
        if current_delay > 0:
            time.sleep(current_delay)  # controlled fault-injection option, not normal execution
        digit = int(app.state.model.predict(np.asarray(req.pixels).reshape(1,64))[0])
        return dict(request_id=req.request_id or uuid.uuid4().hex, prediction=digit, worker_id=worker_id, model_version=app.state.model_version)
    return app

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--id', required=True); p.add_argument('--port', type=int, required=True)
    p.add_argument('--host', default='127.0.0.1'); p.add_argument('--model', type=Path, default=MODEL)
    p.add_argument('--delay', type=float, default=0, help='Artificial inference delay in seconds for testing')
    a = p.parse_args()
    if a.delay < 0: p.error('delay must be nonnegative')
    uvicorn.run(create_app(a.id, a.model, a.delay), host=a.host, port=a.port, access_log=False)
