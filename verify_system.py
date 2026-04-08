import sys
import os
sys.path.append(os.path.join(os.getcwd(), "backend"))

import torch
from backend.model import YOLOModel
from backend.loss import CIoULoss
from backend.utils import non_max_suppression

def verify_system():
    print("=== Verifying System Components ===")
    
    # 1. Verify Model Initialization
    try:
        model = YOLOModel(num_classes=80)
        print("[PASS] Model Initialized (ResNet Backbone + FPN + YOLO Head)")
    except Exception as e:
        print(f"[FAIL] Model Init: {e}")
        return

    # 2. Verify Forward Pass
    try:
        dummy_input = torch.zeros(1, 3, 640, 640)
        outputs = model(dummy_input)
        print(f"[PASS] Forward Pass Successful. Outputs: {[o.shape for o in outputs]}")
    except Exception as e:
        print(f"[FAIL] Forward Pass: {e}")
        return

    # 3. Verify Loss Function (CIoU)
    try:
        loss_fn = CIoULoss()
        box1 = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        box2 = torch.tensor([[0.0, 0.0, 10.0, 10.0]]) # Perfect overlap
        loss = loss_fn(box1, box2)
        assert loss < 1e-4
        print(f"[PASS] CIoU Loss Calculation (Perfect Match Loss: {loss.item()})")
    except Exception as e:
        print(f"[FAIL] Loss Function: {e}")
        return

    # 4. Verify NMS
    try:
        # Create a dummy prediction tensor [1, n_anchors, 85]
        # box, conf, class
        pred = torch.zeros(1, 10, 85) 
        pred[0, 0, :4] = torch.tensor([50, 50, 20, 20])
        pred[0, 0, 4] = 0.9 # Obj conf
        pred[0, 0, 5] = 1.0 # Class 0 conf
        
        nms_out = non_max_suppression(pred, conf_thres=0.5, iou_thres=0.5)
        print(f"[PASS] NMS Execution. Detected: {len(nms_out[0])} boxes")
    except Exception as e:
        print(f"[FAIL] NMS: {e}")
        return

    print("\n=== All System Integration Tests Passed ===")

if __name__ == "__main__":
    verify_system()
