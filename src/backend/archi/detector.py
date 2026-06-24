import torch
import torch.nn as nn
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from archi.naflex_vit import NaFlexViT
from archi.fpn import SimpleFPN
from archi.heads import DetectionHeads

class NaFlexViTDetector(nn.Module):
    """
    Object detection wrapper for NaFlexViT backbone.
    Integrates FPN and specialized DetectionHeads for classification, regression, and IoU.
    """
    def __init__(self, dim=256, depth=6, num_heads=8, conv_out_ch=256, use_rope=True, num_classes=config.NUM_CLASSES):
        super().__init__()
        # Backbone feature extractor
        self.backbone = NaFlexViT(dim=dim, depth=depth, num_heads=num_heads, conv_out_ch=conv_out_ch, use_rope=use_rope)
        
        # FPN Neck
        self.fpn = SimpleFPN(in_channels=dim, out_channels=dim)
        
        # Detection Heads (cls, reg, iou)
        self.heads = DetectionHeads(in_channels=dim, num_classes=num_classes)
        
    def forward(self, images):
        """
        images: list of (3, H_i, W_i) tensors
        Returns dict containing:
            cls_logits: (N_total, num_classes + 1)
            box_preds:  (N_total, 4)
            iou_pred:   (N_total,)
            image_ids:  (N_total,) mapping tokens to their source image index
        """
        pooled, tokens, image_ids = self.backbone(images)
        
        # FPN Expects a list of feature maps
        fpn_features = self.fpn([tokens])
        
        # Heads return the predictions
        outputs = self.heads(fpn_features)
        
        # Inject image_ids for target assignment during training
        outputs["image_ids"] = image_ids
        
        return outputs

    @staticmethod
    def get_token_centers(images, device):
        """
        Reconstructs the spatial (cx, cy) coordinates for each token dynamically.
        images: list of (3, H_i, W_i) tensors
        Returns:
            centers: (N_total, 2) tensor of (cx, cy)
        """
        centers_list = []
        for img in images:
            _, H, W = img.shape
            Hp = (H + 1) // 2
            Hp = (Hp + 1) // 2
            Hp = (Hp + 1) // 2
            
            Wp = (W + 1) // 2
            Wp = (Wp + 1) // 2
            Wp = (Wp + 1) // 2
            
            # Row-major order matches tokenizer in NaFlexViT
            rows = torch.arange(Hp, device=device).repeat_interleave(Wp)
            cols = torch.arange(Wp, device=device).repeat(Hp)
            
            cx = (cols.float() + 0.5) * 8.0
            cy = (rows.float() + 0.5) * 8.0
            
            img_centers = torch.stack([cx, cy], dim=1) # (N_i, 2)
            centers_list.append(img_centers)
            
        centers = torch.cat(centers_list, dim=0) # (N_total, 2)
        return centers

    @staticmethod
    def decode_boxes(centers, box_preds):
        """
        Decodes box offsets [l, t, r, b] back to absolute [xmin, ymin, xmax, ymax]
        centers: (N_total, 2)
        box_preds: (N_total, 4)
        """
        l = box_preds[:, 0] * 8.0
        t = box_preds[:, 1] * 8.0
        r = box_preds[:, 2] * 8.0
        b = box_preds[:, 3] * 8.0
        
        cx = centers[:, 0]
        cy = centers[:, 1]
        
        xmin = cx - l
        ymin = cy - t
        xmax = cx + r
        ymax = cy + b
        
        return torch.stack([xmin, ymin, xmax, ymax], dim=1)
