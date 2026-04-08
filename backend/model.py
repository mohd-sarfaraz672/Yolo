import torch
import torch.nn as nn
import torchvision.models as models

class Conv(nn.Module):
    # Standard convolution block
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):  # ch_in, ch_out, kernel, stride, padding, groups
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p if p is not None else k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU() if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class FPN(nn.Module):
    # Feature Pyramid Network
    def __init__(self, c3, c4, c5, out_channels=256):
        super(FPN, self).__init__()
        self.lateral_c5 = Conv(c5, out_channels, 1, 1) # Reduce channels from largest feature map
        self.lateral_c4 = Conv(c4, out_channels, 1, 1)
        self.lateral_c3 = Conv(c3, out_channels, 1, 1)
        
        self.top_down_4 = nn.Upsample(scale_factor=2, mode='nearest')
        self.top_down_3 = nn.Upsample(scale_factor=2, mode='nearest')
        
        # Smooth output features
        self.smooth_c5 = Conv(out_channels, out_channels, 3, 1)
        self.smooth_c4 = Conv(out_channels, out_channels, 3, 1)
        self.smooth_c3 = Conv(out_channels, out_channels, 3, 1)

    def forward(self, x3, x4, x5):
        # Top-down feature fusion
        p5 = self.lateral_c5(x5)
        
        p4 = self.lateral_c4(x4) + self.top_down_4(p5)
        
        p3 = self.lateral_c3(x3) + self.top_down_3(p4)
        
        # Smooth
        p5 = self.smooth_c5(p5)
        p4 = self.smooth_c4(p4)
        p3 = self.smooth_c3(p3)
        
        return p3, p4, p5  # Multi-scale features (Fine -> Coarse)

class YOLODetectionHead(nn.Module):
    def __init__(self, ch, nc, anchors):
        super(YOLODetectionHead, self).__init__()
        self.ch = ch  # Number of input channels
        self.nc = nc  # Number of classes
        self.no = nc + 5  # Number of outputs per anchor (4 box + 1 obj + nc classes)
        self.nl = len(anchors) // 2  # Number of anchors per layer (usually 3) for this head? Actually, standard YOLO splits anchors across heads.
                                     # Let's assume passed anchors are specific to this head.
        self.na = len(anchors)       # Anchors per head
        self.anchors = anchors
        
        self.conv = nn.Conv2d(ch, self.na * self.no, 1)
        
    def forward(self, x):
        bs, _, ny, nx = x.shape  # x(bs,255,20,20) to x(bs,3,20,20,85)
        x = self.conv(x)
        x = x.view(bs, self.na, self.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous()
        return x

class YOLOModel(nn.Module):
    def __init__(self, num_classes=80):
        super(YOLOModel, self).__init__()
        self.nc = num_classes
        
        # Backbone (ResNet18 for efficiency/demo)
        # We need 3 scales. ResNet:
        # Layer 2 -> stride 8 (x3)
        # Layer 3 -> stride 16 (x4)
        # Layer 4 -> stride 32 (x5)
        resnet = models.resnet18(pretrained=True)
        self.backbone_stem = nn.Sequential(
             resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
             resnet.layer1
        )
        self.backbone_l2 = resnet.layer2 # 128 channels
        self.backbone_l3 = resnet.layer3 # 256 channels
        self.backbone_l4 = resnet.layer4 # 512 channels
        
        # FPN - reduce all to 256 channels
        self.fpn = FPN(128, 256, 512, out_channels=256)
        
        # Detection Heads
        # Anchors (for COCO, just generic examples)
        anchors_p3 = [[10,13], [16,30], [33,23]]  # Small
        anchors_p4 = [[30,61], [62,45], [59,119]] # Medium
        anchors_p5 = [[116,90], [156,198], [373,326]] # Large
        
        self.head_p3 = YOLODetectionHead(256, self.nc, anchors_p3)
        self.head_p4 = YOLODetectionHead(256, self.nc, anchors_p4)
        self.head_p5 = YOLODetectionHead(256, self.nc, anchors_p5)
        
        self.strides = [8, 16, 32]

    def forward(self, x):
        # Backbone
        x = self.backbone_stem(x)
        x3 = self.backbone_l2(x)
        x4 = self.backbone_l3(x3)
        x5 = self.backbone_l4(x4)
        
        # FPN
        p3, p4, p5 = self.fpn(x3, x4, x5)
        
        # Heads
        out_p3 = self.head_p3(p3)
        out_p4 = self.head_p4(p4)
        out_p5 = self.head_p5(p5)
        
        return [out_p3, out_p4, out_p5] # Return raw predictions for loss calculation
