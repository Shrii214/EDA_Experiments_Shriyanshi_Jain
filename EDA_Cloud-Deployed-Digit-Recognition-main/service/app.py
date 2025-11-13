import io
import numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, Body
from pydantic import ValidationError
from service.schemas import PredictResponse, ArrayInput, Base64Input
from service.inference import (
    load_model, preprocess_from_base64, preprocess_from_array,
    predict, _prep_pil
)
from PIL import Image

app = FastAPI(title="Digit CNN API", version="1.0.0")

@app.on_event("startup")
def _startup():
    # Load model once & warm up
    load_model()
    dummy = np.zeros((1, 28, 28, 1), dtype="float32")
    _ = predict(dummy)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(
    file: UploadFile | None = File(default=None),
    base64_payload: Base64Input | None = Body(default=None),
    array_payload: ArrayInput | None = Body(default=None),
):
    """
    Send exactly one of:
      - multipart file: `file=@digit.png`
      - JSON: { "image_b64": "..." }
      - JSON: { "pixels": [[...]], "normalize": true, "invert": false }
    """
    try:
        # 1) Multipart image
        if file is not None:
            content = await file.read()
            arr = _prep_pil(Image.open(io.BytesIO(content)), invert=None)

        # 2) Base64 JSON
        elif base64_payload is not None:
            arr = preprocess_from_base64(base64_payload.image_b64)

        # 3) Raw array JSON
        elif array_payload is not None:
            arr = preprocess_from_array(
                array_payload.pixels,
                normalize=array_payload.normalize,
                invert=array_payload.invert,
            )
        else:
            raise HTTPException(status_code=400, detail="No input provided")

        digit, conf, probs, latency_ms = predict(arr)
        return PredictResponse(
            digit=digit,
            confidence=conf,
            probs=probs,
            model_type="keras",
            latency_ms=latency_ms
        )
    except ValidationError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"processing error: {e}")
