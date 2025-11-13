#  Digit Recognition using CNN + FastAPI + Google Cloud Run

###  Overview
This project demonstrates a complete **end-to-end Machine Learning deployment pipeline**, starting from model training to cloud deployment and user interaction.

A **Convolutional Neural Network (CNN)** is trained on the **MNIST handwritten digits dataset** and deployed as a **FastAPI microservice** inside a **Docker container**.  
The container is hosted on **Google Cloud Run**, providing a fully managed, serverless inference API.  
A **Streamlit** UI interacts with the API for real-time digit prediction.

---

##  Architecture
```bash
User (Streamlit UI)
│
▼
[POST] → FastAPI Inference API (Cloud Run)
│
▼
TensorFlow CNN Model (.h5)
```

---

##  Tech Stack

| Layer | Tools / Frameworks |
|-------|--------------------|
| Model | TensorFlow / Keras (CNN) |
| API Service | FastAPI + Uvicorn |
| Container | Docker |
| Cloud Deployment | Google Cloud Run + Cloud Build + Artifact Registry |
| Frontend | Streamlit |
| Language | Python 3.10 |

---

##  Model Summary

- Dataset: **MNIST (70,000 grayscale images, 28×28)**
- Model: **2 Conv layers + MaxPooling + Dense + Softmax**
- Accuracy: **≈ 99.3% on test set**
- Saved model: `models/model.h5`

---

##  Local Development

### 1️⃣ Setup Environment
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
### 2️⃣ Run the FastAPI Server
```bash
uvicorn service.app:app --host 0.0.0.0 --port 8080
```
### 3️⃣ Run Streamlit UI
```bash
cd streamlit_app
streamlit run app.py
```
> Upload an image → get prediction from the Cloud Run API.

---

## Docker Deployment
```bash
docker build -t digit-cnn:latest .
docker run -p 8080:8080 digit-cnn:latest
```

---

## Google Cloud Deployment
### 1️⃣ Build image remotely with Cloud Build:
```bash
gcloud builds submit --tag asia-south1-docker.pkg.dev/digit-477717/docker-repo/digit-cnn:v4 .
```
### 2️⃣ Deploy container to Cloud Run:
```bash
gcloud run deploy digit-cnn-api \
  --image asia-south1-docker.pkg.dev/digit-477717/docker-repo/digit-cnn:v4 \
  --region asia-south1 \
  --platform managed \
  --allow-unauthenticated \
  --cpu 1 --memory 512Mi --port 8080 \
  --min-instances 0 --max-instances 1
```
### 3️⃣ Service URL:
```bash
https://digit-cnn-api-222668067583.asia-south1.run.app
```
### 4️⃣ Health Check Endpoint:
```bash
/health  →  {"status": "ok"}
```
### 5️⃣ Prediction Endpoint:
```bash
/predict (POST)
```
### Returns JSON:
```bash
{
  "digit": <int>,
  "confidence": <float>
}
```

---

## Streamlit Interface
- Runs locally and connects to the live Cloud Run API.
- Upload any handwritten digit image (.png, .jpg, .jpeg).
- UI sends the image → Cloud Run → model prediction → displays result.
- Optionally shows class probabilities as a bar chart.

---

## Key Learnings
- Trained and exported CNN model
- Built REST API with FastAPI
- Packaged model and API into Docker container
- Deployed to Cloud Run (serverless inference)
- Created Streamlit client for interactive predictions
- Learned full ML→MLOps workflow (Training → Serving → Deployment → UI)

---

## Author
Satyanarayan Mohapatro
B.Tech (AI & Edge Computing) — MIT ADT University




