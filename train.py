import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from backend.model import YOLOModel
from backend.loss import CIoULoss, IoULoss
from backend.utils import non_max_suppression # For validation
import numpy as np

# Dummy Dataset for demonstration
class DummyDataset(Dataset):
    def __init__(self, length=100, img_size=640):
        self.length = length
        self.img_size = img_size
        
    def __len__(self):
        return self.length
        
    def __getitem__(self, idx):
        # Return random image and dummy target
        img = torch.rand(3, self.img_size, self.img_size)
        # Target: [idx, class, x, y, w, h] (normalized)
        target = torch.tensor([[0, 0, 0.5, 0.5, 0.2, 0.2]]) 
        return img, target

def train(epochs=5, batch_size=4, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting training on {device}...")
    
    # Model
    model = YOLOModel(num_classes=80).to(device)
    model.train()
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Loss
    compute_loss = CIoULoss() # Custom CIoU Loss component
    
    # Dataloader
    dataset = DummyDataset()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    for epoch in range(epochs):
        epoch_loss = 0
        for i, (imgs, targets) in enumerate(dataloader):
            imgs = imgs.to(device)
            targets = targets.to(device)
            
            optimizer.zero_grad()
            
            # Forward
            preds = model(imgs) # List of [bs, 3, ny, nx, 85]
            
            # Compute Loss (Simplified for demo)
            # Real YOLO loss is complex (assignment of anchors to targets), 
            # here we demonstrate the integration of the CIoU loss function on box preds
            
            # Dummy logic: Assume we filtered preds and matched them to targets
            # In a real scenario: loss = obj_loss + cls_loss + box_loss(CIoU)
            
            # Let's just pretend the first prediction matches the target for the sake of the script running
            # and calculating gradients through our CIoU function
            dummy_pred_box = preds[0][..., :4].sigmoid() # take one head, normalize
            dummy_pred_box = dummy_pred_box.view(imgs.shape[0], -1, 4)[:, 0, :] # Batch, First Box
            
            # Target box
            dummy_target_box = targets[:, 0, 2:] # xywh
            
            # Calculate CIoU
            # We need to ensure we convert xywh to appropriate format if needed by loss
            # The loss function expects xyxy if x1y1x2y2=True
            # Our utils.bbox_iou handles conversions.
            
            loss = compute_loss(dummy_pred_box, dummy_target_box) # This uses the CIoU implementation
            
            loss.backward()
            optimizer.step()
            
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss/len(dataloader):.4f}")
        
    print("Training Complete.")
    torch.save(model.state_dict(), "backend/weights/yolo_ciou_latest.pt")
    print("Model saved to backend/weights/yolo_ciou_latest.pt")

if __name__ == "__main__":
    train()
