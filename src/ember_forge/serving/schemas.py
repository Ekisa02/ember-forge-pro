from __future__ import annotations

from typing import List
from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    inputs: List[List[float]] = Field(..., description="Batch of feature vectors")


class PredictResponse(BaseModel):
    predictions: List[int]
    probabilities: List[List[float]]
    model_version: int


class HealthResponse(BaseModel):
    status: str
    model_version: int | None


class MetadataResponse(BaseModel):
    model_version: int | None
    input_dim: int | None
    output_dim: int | None
    metrics: dict | None
