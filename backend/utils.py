import torch
import numpy as np
import cv2
import matplotlib.pyplot as plt

def xywh2xyxy(x):
    # Convert nx4 boxes from [x, y, w, h] to [x1, y1, x2, y2]
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2  # top left x
    y[:, 1] = x[:, 1] - x[:, 3] / 2  # top left y
    y[:, 2] = x[:, 0] + x[:, 2] / 2  # bottom right x
    y[:, 3] = x[:, 1] + x[:, 3] / 2  # bottom right y
    return y

def non_max_suppression(prediction, conf_thres=0.25, iou_thres=0.45, classes=None):
    """
    Runs Non-Maximum Suppression (NMS) on inference results
    prediction: (batch_size, num_anchors, 4 + 1 + num_classes)
    Returns:
         list of detections, on (n, 6) tensor per image [xyxy, conf, cls]
    """
    xc = prediction[..., 4] > conf_thres  # candidates

    output = [torch.zeros((0, 6))] * prediction.shape[0]
    for xi, x in enumerate(prediction):  # image index, image inference
        x = x[xc[xi]]  # confidence
        
        if not x.shape[0]:
            continue

        # Compute conf = obj_conf * cls_conf
        x[:, 5:] *= x[:, 4:5]  # conf = obj_conf * cls_conf

        # Box (center x, center y, width, height) to (x1, y1, x2, y2)
        box = xywh2xyxy(x[:, :4])

        # Detections matrix nx6 (xyxy, conf, cls)
        conf, j = x[:, 5:].max(1, keepdim=True)
        x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]
        
        if not x.shape[0]:
            continue

        # Batched NMS
        c = x[:, 5:6] * 7680  # classes
        boxes, scores = x[:, :4] + c, x[:, 4]  # boxes (offset by class), scores
        i = torch.ops.torchvision.nms(boxes, scores, iou_thres)  # NMS
        
        output[xi] = x[i]

    return output

def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    # Rescale coords (xyxy) from img1_shape to img0_shape
    gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])  # gain  = old / new
    pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2  # wh padding

    coords[:, [0, 2]] -= pad[0]  # x padding
    coords[:, [1, 3]] -= pad[1]  # y padding
    coords[:, :4] /= gain
    
    # Clip bounding xyxy bounding boxes to image shape (height, width)
    coords[:, 0].clamp_(0, img0_shape[1])  # x1
    coords[:, 1].clamp_(0, img0_shape[0])  # y1
    coords[:, 2].clamp_(0, img0_shape[1])  # x2
    coords[:, 3].clamp_(0, img0_shape[0])  # y2
    return coords

def plot_boxes(img, boxes, labels=None, color=(0, 255, 0)):
    # plots boxes on image
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        conf = box[4]
        cls = int(box[5])
        
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{cls} {conf:.2f}"
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return img

def make_grid(nx=20, ny=20):
    yv, xv = torch.meshgrid([torch.arange(ny), torch.arange(nx)])
    return torch.stack((xv, yv), 2).view((1, 1, ny, nx, 2)).float()
    
# Decoding helper (simplified for the demo)
def decode_outputs(outputs, anchors, strides, img_size):
    # outputs: list of 3 tensors [bs, 3, 20, 20, 85] (example)
    # returns: (bs, total_anchors, 85)
    all_preds = []
    
    for i, out in enumerate(outputs):
        bs, na, no, ny, nx = out.shape
        stride = strides[i]
        anchor = torch.tensor(anchors[i]).to(out.device).float()
        
        # Grid
        grid = make_grid(nx, ny).to(out.device)
        
        # Decode: sigmoid(tx, ty) + cx, cy
        # exp(tw, th) * anchor
        # sigmoid(conf), sigmoid(cls)
        
        y = out.sigmoid()
        
        # Box coordinates
        y[..., 0:2] = (y[..., 0:2] * 2. - 0.5 + grid) * stride  # xy
        y[..., 2:4] = (y[..., 2:4] * 2) ** 2 * anchor.view(1, na, 1, 1, 2)  # wh
        
        all_preds.append(y.view(bs, -1, no))
        
    return torch.cat(all_preds, 1)
