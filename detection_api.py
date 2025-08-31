from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io

# Initialize FastAPI app
app = FastAPI(
    title="Dental Disease Detection API",
    description="YOLOv8-powered API to detect dental diseases from oral images",
    version="1.0"
)

# Enable CORS for mobile app communication (Flutter)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to your domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model at startup
model_path = "runs/detect/train/weights/best.pt"  # update if needed
model = YOLO(model_path)

# Class mapping
CLASS_NAMES = ['Ulcer', 'calculus', 'caries', 'gingivitis', 'hypodontia', 'tooth_discoloration']

@app.get("/")
async def root():
    return {"message": "Welcome to Dental Disease Detection API"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Read image bytes
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Run detection
        results = model(image)

        # Parse results
        response = []
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = result.names[class_id]
                x1, y1, x2, y2 = map(float, box.xyxy[0])

                response.append({
                    "label": label,
                    "confidence": round(confidence, 4),
                    "bbox": [x1, y1, x2, y2]
                })

        return JSONResponse(content={"predictions": response})

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)

