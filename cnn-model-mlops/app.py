import io
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import RedirectResponse
import numpy as np
import onnxruntime as ort
from PIL import Image
import uvicorn

app = FastAPI(title="CIFAR-10 ONNX Classifier")

# 1. Load your exported Keras ONNX model
session = ort.InferenceSession(
    "cifar10_cnn.onnx", providers=["CPUExecutionProvider"]
)
input_name = session.get_inputs()[0].name

CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


@app.get("/")
def root():
  return RedirectResponse(url="/docs")


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
  # 2. Read and preprocess image for Keras (Batch=1, Height=32, Width=32, Channels=3)
  image_bytes = await file.read()
  image = (
      Image.open(io.BytesIO(image_bytes))
      .convert("RGB")
      .resize((32, 32), Image.Resampling.BILINEAR)
  )

  # Normalize pixels to [0, 1] (adjust if you used different scaling during Keras training)
  img_array = np.array(image, dtype=np.float32) / 255.0
  input_tensor = np.expand_dims(img_array, axis=0)

  # 3. Run ONNX inference
  logits = session.run(None, {input_name: input_tensor})[0][0]

  # Convert outputs to probabilities
  exp_scores = np.exp(logits - np.max(logits))
  probs = exp_scores / np.sum(exp_scores)
  top_idx = int(np.argmax(probs))

  return {
      "predicted_class": CLASSES[top_idx],
      "confidence": round(float(probs[top_idx]), 4),
      "all_probabilities": {
          CLASSES[i]: round(float(probs[i]), 4) for i in range(10)
      },
  }


if __name__ == "__main__":
  uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
