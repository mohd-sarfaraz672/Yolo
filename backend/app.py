from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import cv2
import numpy as np

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load YOLOv4-tiny via OpenCV
# This bypasses PyTorch dependencies and uses pre-trained weights
net = cv2.dnn.readNet("backend/weights/yolov4-tiny.weights", "backend/weights/yolov4-tiny.cfg")

# Load COCO Names
with open("backend/weights/coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]

layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

print("YOLOv4-tiny model loaded via OpenCV DNN.")

@app.get("/")
def read_root():
    return {"message": "YOLO Multi-Scale API (OpenCV Backend - COCO Pre-trained)"}

@app.post("/detect")
async def detect(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    height, width, channels = img.shape

    # Preprocessing
    blob = cv2.dnn.blobFromImage(img, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)

    # Post-processing
    class_ids = []
    confidences = []
    boxes = []
    
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.3: # Confidence Threshold
                # Object detected
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                
                # Rectangle coordinates
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
                
    # NMS
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)
    
    results = []
    for i in range(len(boxes)):
        if i in indexes:
            x, y, w, h = boxes[i]
            label = str(classes[class_ids[i]])
            conf = confidences[i]
            
            results.append({
                "bbox": [float(x), float(y), float(x+w), float(y+h)], # xyxy format for frontend
                "confidence": float(conf),
                "class": int(class_ids[i]),
                "label": label
            })
            
    return {"detections": results, "image_size": [width, height]}
