import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# Ensure relative imports work if run directly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

from data.dataset import SatelliteDataset, collate_fn
from archi.detector import NaFlexViTDetector
from training.losses import FocalLoss, generalized_iou_loss, IoUQualityLoss
from training.sampler import create_weighted_sampler

def assign_targets(centers, targets_list, image_ids, num_classes=config.NUM_CLASSES):
    N_total = centers.shape[0]
    device = centers.device
    gt_labels = torch.full((N_total,), num_classes, dtype=torch.long, device=device) # init with background
    gt_offsets = torch.zeros((N_total, 4), dtype=torch.float32, device=device)
    
    for b_idx, target in enumerate(targets_list):
        boxes = target['boxes'].to(device)
        labels = target['labels'].to(device)
        
        mask = (image_ids == b_idx)
        b_centers = centers[mask]
        
        if len(boxes) == 0:
            continue
            
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        cx = b_centers[:, 0].unsqueeze(1)
        cy = b_centers[:, 1].unsqueeze(1)
        
        xmin = boxes[:, 0].unsqueeze(0)
        ymin = boxes[:, 1].unsqueeze(0)
        xmax = boxes[:, 2].unsqueeze(0)
        ymax = boxes[:, 3].unsqueeze(0)
        
        l = cx - xmin
        t = cy - ymin
        r = xmax - cx
        b = ymax - cy
        
        is_in_boxes = (l > 0) & (t > 0) & (r > 0) & (b > 0)
        
        areas = area.unsqueeze(0).repeat(b_centers.shape[0], 1)
        areas[~is_in_boxes] = float('inf')
        
        min_areas, min_idx = areas.min(dim=1)
        assigned_mask = min_areas < float('inf')
        
        b_labels = torch.full((b_centers.shape[0],), num_classes, dtype=torch.long, device=device)
        b_labels[assigned_mask] = labels[min_idx[assigned_mask]]
        
        b_offsets = torch.zeros((b_centers.shape[0], 4), dtype=torch.float32, device=device)
        
        if assigned_mask.any():
            matched_idx = min_idx[assigned_mask]
            b_offsets[assigned_mask, 0] = l[assigned_mask, matched_idx] / 8.0
            b_offsets[assigned_mask, 1] = t[assigned_mask, matched_idx] / 8.0
            b_offsets[assigned_mask, 2] = r[assigned_mask, matched_idx] / 8.0
            b_offsets[assigned_mask, 3] = b[assigned_mask, matched_idx] / 8.0
            
        gt_labels[mask] = b_labels
        gt_offsets[mask] = b_offsets
        
    return gt_labels, gt_offsets

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train(epochs=config.EPOCHS, batch_size=config.TRAIN_BATCH_SIZE, lr=config.LEARNING_RATE):
    device = torch.device('cpu') # Explicitly requested CPU
    print(f"--- Training Pipeline ---")
    print(f"Using device: {device}")
    
    train_dataset = SatelliteDataset(os.path.join(config.DATASET_DIR, "train"))
    # For speed in demonstration, we don't automatically trigger the slow sampler pass.
    # sampler = create_weighted_sampler(train_dataset) 
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    
    val_dataset = SatelliteDataset(os.path.join(config.DATASET_DIR, "val"))
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    model = NaFlexViTDetector(num_classes=config.NUM_CLASSES).to(device)
    print(f"Model parameters: {count_parameters(model):,}")
    
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # New loss functions
    cls_criterion = FocalLoss(alpha=0.25, gamma=2.0, bg_weight=0.1, num_classes=config.NUM_CLASSES)
    iou_criterion = IoUQualityLoss()
    
    best_val_loss = float('inf')
    os.makedirs(config.CHECKPOINTS_DIR, exist_ok=True)
    
    print("\nStarting Training Loop...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        start_time = time.time()
        
        for batch_idx, (images, targets) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch+1:02d}/{epochs} [Train]")):
            images = [img.to(device) for img in images]
            
            optimizer.zero_grad()
            
            # Dictionary output
            outputs = model(images)
            cls_logits = outputs["cls_logits"]
            box_preds = outputs["box_preds"]
            iou_pred = outputs["iou_pred"]
            image_ids = outputs["image_ids"]
            
            centers = NaFlexViTDetector.get_token_centers(images, device)
            gt_labels, gt_offsets = assign_targets(centers, targets, image_ids)
            
            loss_cls = cls_criterion(cls_logits, gt_labels)
            
            fg_mask = gt_labels < config.NUM_CLASSES
            if fg_mask.sum() > 0:
                loss_reg, actual_iou = generalized_iou_loss(box_preds[fg_mask], gt_offsets[fg_mask])
                # IoU loss only on positive samples
                loss_iou = iou_criterion(iou_pred[fg_mask], actual_iou)
            else:
                loss_reg = torch.tensor(0.0, device=device)
                loss_iou = torch.tensor(0.0, device=device)
                
            loss = loss_cls + loss_reg + loss_iou
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            
        scheduler.step()
        train_loss /= len(train_loader)
        
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc=f"Epoch {epoch+1:02d}/{epochs} [Val]"):
                images = [img.to(device) for img in images]
                outputs = model(images)
                cls_logits = outputs["cls_logits"]
                box_preds = outputs["box_preds"]
                iou_pred = outputs["iou_pred"]
                image_ids = outputs["image_ids"]
                
                centers = NaFlexViTDetector.get_token_centers(images, device)
                gt_labels, gt_offsets = assign_targets(centers, targets, image_ids)
                
                loss_cls = cls_criterion(cls_logits, gt_labels)
                fg_mask = gt_labels < config.NUM_CLASSES
                if fg_mask.sum() > 0:
                    loss_reg, actual_iou = generalized_iou_loss(box_preds[fg_mask], gt_offsets[fg_mask])
                    loss_iou = iou_criterion(iou_pred[fg_mask], actual_iou)
                else:
                    loss_reg = 0.0
                    loss_iou = 0.0
                    
                loss = loss_cls + loss_reg + loss_iou
                val_loss += loss.item()
                
        val_loss /= len(val_loader)
        
        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1:02d}/{epochs} | Time: {elapsed:.1f}s | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(config.CHECKPOINTS_DIR, 'best_model.pth')
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  --> Saved new best model to {checkpoint_path}!")

if __name__ == "__main__":
    train(epochs=config.EPOCHS, batch_size=config.TRAIN_BATCH_SIZE)
