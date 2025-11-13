import io
import time
import requests
import streamlit as st
from PIL import Image, ImageOps

# ====== CONFIG ======
API_URL = "https://digit-cnn-api-222668067583.asia-south1.run.app"
PREDICT_URL = f"{API_URL}/predict"
HEALTH_URL = f"{API_URL}/health"

st.set_page_config(page_title="Digit Recognition (CNN)", page_icon="🔢", layout="centered")

st.title("🔢 Digit Recognition — CNN on Cloud Run")
st.caption("Upload a digit image. It will be resized to 28×28 and sent to your FastAPI service on Cloud Run.")

with st.sidebar:
    st.subheader("Service status")
    try:
        t0 = time.perf_counter()
        r = requests.get(HEALTH_URL, timeout=5)
        dt = (time.perf_counter() - t0) * 1000
        if r.ok:
            st.success(f"API OK ({dt:.0f} ms)")
        else:
            st.warning(f"API unhealthy: {r.status_code}")
    except Exception as e:
        st.error(f"API unreachable: {e}")

    st.markdown("---")
    st.caption("Tips:")
    st.caption("- Thick white digit on dark background is best (MNIST style)")
    st.caption("- Thin digits may need more bold stroke")

# ====== PREPROCESS ======
def preprocess_image(img: Image.Image) -> Image.Image:
    img = ImageOps.grayscale(img)
    img = img.resize((28, 28), Image.BILINEAR)
    return img

# ====== API CALL ======
def predict_image_via_multipart(img: Image.Image):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    files = {"file": ("digit.png", buf, "image/png")}
    t0 = time.perf_counter()
    resp = requests.post(PREDICT_URL, files=files, timeout=30)
    dt = (time.perf_counter() - t0) * 1000
    return resp, dt

# ====== UI ======
uploaded = st.file_uploader("Upload digit image (PNG/JPG)", type=["png", "jpg", "jpeg"])

if uploaded is not None:
    raw = Image.open(uploaded).convert("RGB")
    st.subheader("Preview")
    st.image(raw, caption="Uploaded", use_container_width=True)

    img = preprocess_image(raw)

    st.subheader("Preprocessed (what model sees)")
    st.image(img, width=200)
    st.write("Shape:", img.size, "(w,h)")
    st.write("Grayscale only. Inversion handled by backend.")

    if st.button("Predict"):
        with st.spinner("Calling API..."):
            try:
                resp, latency_ms = predict_image_via_multipart(img)
                if resp.ok:
                    out = resp.json()
                    st.success(f"Digit: **{out['digit']}**  |  Confidence: **{out['confidence']:.4f}**")
                else:
                    st.error(f"API error {resp.status_code}: {resp.text[:300]}")
            except Exception as e:
                st.error(f"Request failed: {e}")

else:
    st.info("Upload a MNIST-style digit to get started.")

st.markdown("---")
st.caption("Backend: FastAPI on Cloud Run • Frontend: Streamlit (local)")
