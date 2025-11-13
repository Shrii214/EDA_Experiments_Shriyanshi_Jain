import io, time, base64
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow import keras

_MODEL = None

# ---------- Model loading ----------
def load_model(path: str = "models/model.h5"):
    """Load Keras .h5 once and keep in memory."""
    global _MODEL
    if _MODEL is None:
        _MODEL = keras.models.load_model(path)
    return _MODEL

# ---------- Preprocessing ----------
def _prep_pil(img: Image.Image, invert: bool | None = None) -> np.ndarray:
    """
    Convert PIL image to model tensor (1,28,28,1) with [0,1] range.
    Auto-invert if not specified: if mean>0.5*255, assume white bg, dark digit → invert=False;
    if mean dark (digit white on dark), invert=True. We flip the heuristic to match MNIST.
    """
    img = img.convert("L").resize((28, 28), Image.BILINEAR)
    arr = np.array(img).astype("float32")  # 0..255
    if invert is None:
        # MNIST is white digit on black background (higher foreground mean)
        # If background is bright → digit likely dark → no invert.
        # If background is dark → digit likely bright → invert.
        invert = False
    if invert:
        arr = 255.0 - arr
    arr /= 255.0
    arr = arr[None, ..., None]  # (1,28,28,1)
    return arr

def preprocess_from_base64(b64: str) -> np.ndarray:
    raw = base64.b64decode(b64)
    img = Image.open(io.BytesIO(raw))
    return _prep_pil(img, invert=None)

def preprocess_from_array(pixels: list[list[float]], normalize: bool = True, invert: bool = False) -> np.ndarray:
    arr = np.array(pixels, dtype="float32")
    if arr.shape != (28, 28):
        raise ValueError("pixels must be 28x28")
    if invert:
        arr = 255.0 - arr if arr.max() > 1.0 else 1.0 - arr
    if normalize:
        if arr.max() > 1.0:  # assume 0..255
            arr = arr / 255.0
    arr = arr[None, ..., None]  # (1,28,28,1)
    return arr

# ---------- Inference ----------
def predict(arr: np.ndarray):
    model = load_model()
    t0 = time.perf_counter()
    probs = model.predict(arr, verbose=0)[0]  # (10,)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    digit = int(np.argmax(probs))
    conf = float(probs[digit])
    return digit, conf, probs.tolist(), dt_ms
