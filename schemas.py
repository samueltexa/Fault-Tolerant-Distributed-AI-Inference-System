"""Wire contracts shared by coordinator and workers."""
from typing import Annotated
from pydantic import BaseModel, Field, ConfigDict

Pixel = Annotated[float, Field(ge=0, le=16, allow_inf_nan=False, strict=True)]
RequestID = Annotated[str, Field(min_length=1, max_length=128)]
Version = Annotated[str, Field(pattern=r'^[0-9a-f]{64}$')]

class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    request_id: RequestID | None = None
    pixels: Annotated[list[Pixel], Field(min_length=64, max_length=64)]

class WorkerResult(BaseModel):
    request_id: RequestID
    prediction: Annotated[int, Field(ge=0, le=9, strict=True)]
    worker_id: str
    model_version: Version

class PredictionResult(WorkerResult):
    attempts: Annotated[int, Field(ge=1)]

class WorkerHealth(BaseModel):
    ready: bool
    worker_id: str
    model_version: Version
    delay: float = 0.0


class DelayUpdate(BaseModel):
    model_config = ConfigDict(extra='forbid')
    delay: Annotated[float, Field(ge=0.0, le=30.0, allow_inf_nan=False)]
