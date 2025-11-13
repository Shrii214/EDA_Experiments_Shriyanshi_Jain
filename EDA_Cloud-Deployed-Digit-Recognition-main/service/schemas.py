from pydantic import BaseModel, Field
from typing import List, Optional

class ArrayInput(BaseModel):
    # 28x28 grayscale pixels. Either 0..255 or 0..1; we'll normalize.
    pixels: List[List[float]]
    normalize: Optional[bool] = True
    invert: Optional[bool] = False

class Base64Input(BaseModel):
    # Base64-encoded PNG/JPEG (grayscale or RGB is fine)
    image_b64: str = Field(..., description="Base64-encoded PNG/JPEG")

class PredictResponse(BaseModel):
    digit: int
    confidence: float
    probs: List[float]
    model_type: str = "keras"
    latency_ms: float
