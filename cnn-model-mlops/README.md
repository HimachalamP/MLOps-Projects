# CIFAR-10 CNN Classifier: MLOps Deployment

This project serves a Keras CNN, trained on CIFAR-10 and exported to ONNX, as a REST API. The API is built with FastAPI and ONNX Runtime, packaged as a Docker image, and deployed on Kubernetes behind a load balancer.

```
Keras model ──▶ Native Keras 3 Export onnx──▶ cifar10_cnn.onnx ──▶ FastAPI + ONNX Runtime ──▶ Docker image ──▶ Kubernetes (2 replicas + LoadBalancer)
```

## Features

- **Framework-independent inference:** the Keras model is exported to ONNX and runs on ONNX Runtime (CPU), so the serving image does not need TensorFlow.
- **REST API:** one `/predict` endpoint takes an image upload and returns the predicted class, its confidence, and the probabilities for all 10 classes.
- **Interactive docs:** Swagger UI is served at `/docs`, and `/` redirects there.
- **Containerized:** Docker image.
- **Kubernetes-ready:** a Deployment with 2 replicas and a `LoadBalancer` Service on port 80.

## Project Structure

```
.
├── app.py                            # FastAPI app: model loading, preprocessing, inference
├── cifar10_cnn.onnx                  # Exported CNN model
├── requirements.txt                  # Python dependencies
├── Dockerfile                        # Container image definition
├── k8s-deploy.yml                    # Kubernetes Deployment + Service
├── CIFAR10_CNN_Image_Classification  # Container image definition
├── test-images                       # Use these images for testing
└── test-results                      # Screenshots of my testing result

```

## Model

| Property      | Value                                                         |
|---------------|---------------------------------------------------------------|
| Dataset       | CIFAR-10 (60,000 32×32 colour images, 10 classes)             |
| Architecture  | 3 × Conv + ReLU, 2 × MaxPool, 2 × Dense, Softmax output       |
| Parameters    | ~357K                                                         |
| Input         | `keras_tensor`: `float32 [N, 32, 32, 3]` (NHWC, RGB, 0–1)     |
| Output        | `Identity:0`: `float32 [N, 10]` (class probabilities)         |
| Export        | `tf2onnx` 1.17.0, ONNX opset 15                               |

**Classes:** `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship`, `truck`

### Preprocessing (in `app.py`)

1. Decode the uploaded image and convert it to RGB.
2. Resize it to 32×32 with bilinear resampling.
3. Scale the pixels to `[0, 1]` (`/ 255.0`).
4. Add a batch dimension, giving `[1, 32, 32, 3]`.

> If the model was trained with different normalization (for example, per-channel mean/std), update step 3 to match. Otherwise, predictions will be off.

## Getting Started

### Prerequisites

- Python 3.11+
- Docker
- A Kubernetes cluster (minikube, kind, Docker Desktop, or a cloud cluster such as EKS, GKE or AKS) and `kubectl`. Note: For testing locally I used kind.

### 1: Google Colab: Build Model and Save

1. Clone or download this GitHub repository.
2. Open the `.ipynb` notebook in Google Colab.
3. Execute the notebook cells sequentially.
4. The CIFAR-10 dataset will be downloaded automatically.
5. Train the CNN model and evaluate its performance.
6. Save and Export model to ONNX(cifar10_cnn.onnx) and download it from Colab to "cnn-model-mlops" folder. Note: Use this command to export model at end of `.ipynb` notebook: `model.export("cifar10_cnn.onnx", format="onnx")`

### 2. Run locally

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py                      # starts uvicorn on http://127.0.0.1:8000 with auto-reload
```

Then open http://127.0.0.1:8000/docs.

### 3. Run with Docker

```bash
docker build -t himachalamp/cnn-model:v1 .
docker run --rm -p 8000:8000 himachalamp/cnn-model:v1
```

To push the image to Docker Hub:

```bash
docker login
docker push himachalamp/cnn-model:v1
```

### 4. Deploy to Kubernetes

```bash
kubectl apply -f k8s-deploy.yml

kubectl get deployments
kubectl get pods -l app=cnn-model-api
kubectl get svc cnn-model-api-service
```

The Service is of type `LoadBalancer` and maps **port 80 to container port 8000**.

- **Cloud cluster:** use the `EXTERNAL-IP` shown by `kubectl get svc`, at `http://<EXTERNAL-IP>/docs`.
- **minikube:** run `minikube tunnel` in a separate terminal, or use `minikube service cnn-model-api-service --url`.
- **Any cluster (port-forward):**
  ```bash
  kubectl port-forward svc/cnn-model-api-service 1111:80
  # then open http://localhost:1111/docs
  ```

To scale or remove the deployment:

```bash
kubectl scale deployment cnn-model-api --replicas=4
kubectl delete -f k8s-deploy.yml
```

## API Reference

### `GET /`

Redirects to `/docs`.

### `POST /predict`

Classifies an uploaded image. The request body is `multipart/form-data` with a field named `file`. For testing use images in test-images folder.

**Example:**

```bash
curl -X POST "http://localhost:8000/predict" \
     -H "accept: application/json" \
     -F "file=@cat.jpg"
```

**Python:**

```python
import requests

with open("cat.jpg", "rb") as f:
    r = requests.post("http://localhost:8000/predict", files={"file": f})
print(r.json())
```

**Response:**

```json
{
  "predicted_class": "dog",
  "confidence": 0.2252,
  "all_probabilities": {
    "airplane": 0.0858,
    "automobile": 0.0858,
    "bird": 0.0858,
    "cat": 0.0887,
    "deer": 0.0858,
    "dog": 0.2252,
    "frog": 0.0858,
    "horse": 0.0858,
    "ship": 0.0858,
    "truck": 0.0858
  }
}
```

## Tech Stack

Python · Keras/TensorFlow · ONNX · ONNX Runtime · FastAPI · Uvicorn · Pillow · NumPy · Docker · Kubernetes

