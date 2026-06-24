import torch
import json
import os

def collect_hard_negatives(model, dataloader, device, conf_threshold=0.8):
    """
    Run the model on the training set to collect false positives above a confidence threshold.
    """
    model.eval()
    hard_negative_images = []
    
    with torch.no_grad():
        # Requires a dataloader that yields paths alongside images/targets.
        # This implementation matches the dataloader structure provided.
        for batch_idx, (images, targets) in enumerate(dataloader):
            images = [img.to(device) for img in images]
            
            outputs = model(images)
            cls_logits = outputs["cls_logits"]
            image_ids = outputs["image_ids"]
            
            probs = torch.softmax(cls_logits, dim=-1)
            fg_probs, fg_classes = probs[:, :-1].max(dim=-1)
            
            for b_idx, target in enumerate(targets):
                mask = image_ids == b_idx
                if len(target['boxes']) == 0:
                    if (fg_probs[mask] > conf_threshold).any():
                        hard_negative_images.append(b_idx)
                        
    return hard_negative_images

def save_hard_negatives(hard_negative_list, out_path="data/hard_negatives.json"):
    with open(out_path, 'w') as f:
        json.dump(hard_negative_list, f)

def load_hard_negatives(path="data/hard_negatives.json"):
    if not os.path.exists(path):
        return []
    with open(path, 'r') as f:
        return json.load(f)
