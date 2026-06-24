import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from archi.detector import NaFlexViTDetector
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

CLASS_NAMES = config.CLASS_NAMES

def box_iou(boxes1, boxes2):
    """
    Computes pairwise IoU between two sets of boxes.
    boxes1: (N, 4) tensor
    boxes2: (M, 4) tensor
    Returns: (N, M) tensor of IoUs
    """
    if len(boxes1) == 0 or len(boxes2) == 0:
        return torch.zeros((len(boxes1), len(boxes2)), device=boxes1.device)
        
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    
    union = area1[:, None] + area2 - inter
    return inter / union

def nms(boxes, scores, iou_threshold=0.5):
    """
    Applies Non-Maximum Suppression.
    """
    if len(boxes) == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
        
    order = scores.argsort(descending=True)
    keep = []
    
    while order.numel() > 0:
        if order.numel() == 1:
            keep.append(order.item())
            break
            
        i = order[0].item()
        keep.append(i)
        
        ious = box_iou(boxes[i].unsqueeze(0), boxes[order[1:]]).squeeze(0)
        
        mask = ious <= iou_threshold
        order = order[1:][mask]
        
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)

def decode_and_filter(cls_logits, box_preds, iou_preds, centers, conf_thresh=0.3, nms_iou_thresh=0.5, num_classes=8):
    """
    Filters predictions and applies NMS.
    """
    device = cls_logits.device
    probs = torch.softmax(cls_logits, dim=-1)
    max_probs, labels = probs.max(dim=-1)
    
    # Calculate final score: cls_prob * iou_pred
    final_scores = max_probs * iou_preds
    
    fg_mask = (labels < num_classes) & (final_scores > conf_thresh)
    
    if fg_mask.sum() == 0:
        return torch.empty((0, 4), device=device), torch.empty((0,), dtype=torch.long, device=device), torch.empty((0,), device=device)
        
    filtered_scores = final_scores[fg_mask]
    filtered_labels = labels[fg_mask]
    filtered_centers = centers[fg_mask]
    filtered_box_preds = box_preds[fg_mask]
    
    decoded_boxes = NaFlexViTDetector.decode_boxes(filtered_centers, filtered_box_preds)
    
    keep = []
    for c in range(num_classes):
        c_mask = filtered_labels == c
        if c_mask.sum() == 0: continue
            
        c_boxes = decoded_boxes[c_mask]
        c_scores = filtered_scores[c_mask]
        
        c_keep = nms(c_boxes, c_scores, nms_iou_thresh)
        c_indices = torch.where(c_mask)[0][c_keep]
        keep.append(c_indices)
        
    if len(keep) == 0:
        return torch.empty((0, 4), device=device), torch.empty((0,), dtype=torch.long, device=device), torch.empty((0,), device=device)
        
    keep = torch.cat(keep)
    return decoded_boxes[keep], filtered_labels[keep], filtered_scores[keep]

def compute_ap(recall, precision):
    """Compute average precision given recall and precision curves."""
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))

    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])

    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap

def evaluate_predictions(all_preds, all_targets, iou_thresh=0.5, num_classes=8):
    """
    all_preds: list of dicts with 'boxes', 'labels', 'scores'
    all_targets: list of dicts with 'boxes', 'labels'
    """
    y_true_cm = []
    y_pred_cm = []
    
    class_metrics = {c: {'tp': [], 'fp': [], 'scores': [], 'num_gts': 0} for c in range(num_classes)}
    total_ious = []
    
    for preds, targets in zip(all_preds, all_targets):
        gt_boxes = targets['boxes'].cpu()
        gt_labels = targets['labels'].cpu()
        
        pred_boxes = preds['boxes'].cpu()
        pred_labels = preds['labels'].cpu()
        pred_scores = preds['scores'].cpu()
        
        for c in range(num_classes):
            class_metrics[c]['num_gts'] += (gt_labels == c).sum().item()
            
        if len(pred_boxes) == 0:
            for l in gt_labels:
                y_true_cm.append(l.item())
                y_pred_cm.append(num_classes) # background
            continue
            
        if len(gt_boxes) == 0:
            for l in pred_labels:
                y_true_cm.append(num_classes)
                y_pred_cm.append(l.item())
            for i, p_label in enumerate(pred_labels):
                c = p_label.item()
                class_metrics[c]['tp'].append(0)
                class_metrics[c]['fp'].append(1)
                class_metrics[c]['scores'].append(pred_scores[i].item())
            continue
            
        ious = box_iou(pred_boxes, gt_boxes)
        matched_gt = set()
        
        # Sort predictions by score
        order = pred_scores.argsort(descending=True)
        pred_boxes = pred_boxes[order]
        pred_labels = pred_labels[order]
        pred_scores = pred_scores[order]
        ious = ious[order]
        
        for i, p_label in enumerate(pred_labels):
            c = p_label.item()
            best_iou = 0
            best_gt_idx = -1
            
            for j, g_label in enumerate(gt_labels):
                if c == g_label.item() and j not in matched_gt:
                    if ious[i, j] > best_iou:
                        best_iou = ious[i, j].item()
                        best_gt_idx = j
                        
            if best_iou >= iou_thresh:
                matched_gt.add(best_gt_idx)
                class_metrics[c]['tp'].append(1)
                class_metrics[c]['fp'].append(0)
                class_metrics[c]['scores'].append(pred_scores[i].item())
                total_ious.append(best_iou)
                
                y_true_cm.append(c)
                y_pred_cm.append(c)
            else:
                class_metrics[c]['tp'].append(0)
                class_metrics[c]['fp'].append(1)
                class_metrics[c]['scores'].append(pred_scores[i].item())
                
                y_true_cm.append(num_classes)
                y_pred_cm.append(c)
                
        for j, g_label in enumerate(gt_labels):
            if j not in matched_gt:
                y_true_cm.append(g_label.item())
                y_pred_cm.append(num_classes)
                
    mAPs = []
    precisions = []
    recalls = []
    f1_scores = []
    
    for c in range(num_classes):
        tp = np.array(class_metrics[c]['tp'])
        fp = np.array(class_metrics[c]['fp'])
        scores = np.array(class_metrics[c]['scores'])
        num_gts = class_metrics[c]['num_gts']
        
        if num_gts == 0 and len(tp) == 0:
            continue
            
        if len(scores) > 0:
            sort_idx = np.argsort(-scores)
            tp = tp[sort_idx]
            fp = fp[sort_idx]
            
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            
            rec = tp_cumsum / num_gts if num_gts > 0 else np.zeros_like(tp_cumsum)
            prec = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-6)
            
            ap = compute_ap(rec, prec)
            
            mAPs.append(ap)
            precisions.append(prec[-1] if len(prec) > 0 else 0)
            recalls.append(rec[-1] if len(rec) > 0 else 0)
            f1 = 2 * (prec[-1] * rec[-1]) / (prec[-1] + rec[-1] + 1e-6) if len(prec) > 0 else 0
            f1_scores.append(f1)
        else:
            mAPs.append(0.0)
            precisions.append(0.0)
            recalls.append(0.0)
            f1_scores.append(0.0)
            
    mAP = np.mean(mAPs) if mAPs else 0.0
    avg_iou = np.mean(total_ious) if total_ious else 0.0
    
    # Simple mAP@0.5:0.95 estimation
    # Real implementation would calculate at multiple thresholds. Here we just compute at 0.5.
    
    cm = confusion_matrix(y_true_cm, y_pred_cm, labels=list(range(num_classes + 1)))
    
    return {
        'mAP@0.5': mAP,
        'precision': np.mean(precisions) if precisions else 0.0,
        'recall': np.mean(recalls) if recalls else 0.0,
        'f1': np.mean(f1_scores) if f1_scores else 0.0,
        'avg_iou': avg_iou,
        'cm': cm
    }

def plot_confusion_matrix(cm, output_dir, num_classes=8):
    os.makedirs(output_dir, exist_ok=True)
    plt.figure(figsize=(10, 8))
    labels = CLASS_NAMES + ['Background']
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()
