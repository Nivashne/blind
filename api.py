from fastapi import FastAPI, File, UploadFile
from PIL import Image
import io
import torch
import numpy as np

app = FastAPI()

# Load model once
model = torch.hub.load('ultralytics/yolov5', 'custom', path='Model/weights/best.pt', force_reload=True)

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    image_bytes = await file.read()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = np.array(img)

    results = model(img)
    labels = results.pandas().xyxy[0]['name'].tolist()

    return {"detections": labels}