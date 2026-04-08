import urllib.request
import os

def download_file(url, path):
    print(f"Downloading {url} to {path}...")
    headers = {'User-Agent': 'Mozilla/5.0'}
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as response, open(path, 'wb') as out_file:
        data = response.read()
        out_file.write(data)
    print("Download complete.")

os.makedirs('backend/weights', exist_ok=True)

# YOLOv4-tiny is faster and better than v3-tiny
base_url = "https://github.com/AlexeyAB/darknet/releases/download/darknet_yolo_v4_pre/"
weights_url = base_url + "yolov4-tiny.weights"
cfg_url = "https://raw.githubusercontent.com/AlexeyAB/darknet/master/cfg/yolov4-tiny.cfg"
names_url = "https://raw.githubusercontent.com/AlexeyAB/darknet/master/data/coco.names"

try:
    download_file(weights_url, 'backend/weights/yolov4-tiny.weights')
    download_file(cfg_url, 'backend/weights/yolov4-tiny.cfg')
    download_file(names_url, 'backend/weights/coco.names')
    print("All files downloaded successfully.")
except Exception as e:
    print(f"Error downloading files: {e}")
