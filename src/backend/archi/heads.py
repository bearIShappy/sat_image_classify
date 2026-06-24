import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

class DetectionHeads(nn.Module):
    def __init__(self, in_channels, num_classes=config.NUM_CLASSES):
        super().__init__()
        self.num_classes = num_classes
        
        # Classification Head
        self.cls_head = nn.Linear(in_channels, num_classes + 1)
        
        # Regression Head
        self.reg_head = nn.Linear(in_channels, 4)
        self.scale = nn.Parameter(torch.ones(4))
        
        # IoU Prediction Head
        self.iou_head = nn.Linear(in_channels, 1)
        
    def forward(self, features):
        """
        features: List[Tensor] from FPN
        Returns dict of outputs
        """
        x = features[-1]
        
        cls_logits = self.cls_head(x)
        
        # Softplus instead of relu, with per-dimension scaling
        box_preds = F.softplus(self.reg_head(x)) * self.scale
        
        # IoU prediction
        iou_pred = torch.sigmoid(self.iou_head(x)).squeeze(-1)
        
        return {
            "cls_logits": cls_logits,
            "box_preds": box_preds,
            "iou_pred": iou_pred
        }
