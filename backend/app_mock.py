from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import io
import cv2
import numpy as np
import random
# import torch  <-- Commented out to avoid DLL error

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "YOLO Multi-Scale IoU-Optimized API (MOCK MODE)"}

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    print("Received file...")
    try:
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img0 = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        # MOCK RETURN RESULTS
        h, w, _ = img0.shape
        
        # Generate some random mock detections
        results = []
        for _ in range(random.randint(1, 4)):
            x1 = random.randint(0, w // 2)
            y1 = random.randint(0, h // 2)
            x2 = x1 + random.randint(50, 200)
            y2 = y1 + random.randint(50, 200)
            
            # Clip
            x2 = min(x2, w)
            y2 = min(y2, h)
            
            results.append({
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "confidence": random.uniform(0.7, 0.99),
                "class": 0,
                "label": "Mock Object"
            })
            
        print(f"Returning {len(results)} mock detections")
        return {"detections": results, "image_size": [w, h]}
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": str(e)}
