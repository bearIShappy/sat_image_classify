import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, bg_weight=0.1, num_classes=8):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.bg_weight = bg_weight
        self.num_classes = num_classes
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        bg_mask = targets == self.num_classes
        weights = torch.ones_like(targets, dtype=torch.float32)
        weights[bg_mask] = self.bg_weight
        
        return (focal_loss * weights).mean()

def generalized_iou_loss(preds, targets):
    pred_l, pred_t, pred_r, pred_b = preds.unbind(-1)
    target_l, target_t, target_r, target_b = targets.unbind(-1)
    
    inter_l = torch.min(pred_l, target_l)
    inter_t = torch.min(pred_t, target_t)
    inter_r = torch.min(pred_r, target_r)
    inter_b = torch.min(pred_b, target_b)
    
    inter_area = (inter_l + inter_r).clamp(min=0) * (inter_t + inter_b).clamp(min=0)
    
    pred_area = (pred_l + pred_r) * (pred_t + pred_b)
    target_area = (target_l + target_r) * (target_t + target_b)
    union_area = pred_area + target_area - inter_area
    
    iou = inter_area / (union_area + 1e-6)
    
    enc_l = torch.max(pred_l, target_l)
    enc_t = torch.max(pred_t, target_t)
    enc_r = torch.max(pred_r, target_r)
    enc_b = torch.max(pred_b, target_b)
    
    enc_area = (enc_l + enc_r).clamp(min=0) * (enc_t + enc_b).clamp(min=0)
    
    giou = iou - (enc_area - union_area) / (enc_area + 1e-6)
    
    return (1 - giou).mean(), iou.detach()

class IoUQualityLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCELoss() # Because heads.py outputs a sigmoid iou_pred already
        
    def forward(self, iou_preds, iou_targets):
        return self.bce(iou_preds, iou_targets)
