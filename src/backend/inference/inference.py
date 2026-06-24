import os
import sys
import glob
import json
import csv
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
from archi.detector import NaFlexViTDetector
from evaluation.evaluate import decode_and_filter, CLASS_NAMES

def pad_image_to_multiple(img, multiple=8):
    W, H = img.size
    new_W = (W + multiple - 1) // multiple * multiple
    new_H = (H + multiple - 1) // multiple * multiple
    
    if new_W == W and new_H == H:
        return img, 0, 0
        
    padded_img = Image.new("RGB", (new_W, new_H), (0, 0, 0))
    padded_img.paste(img, (0, 0))
    return padded_img, new_W - W, new_H - H

def run_inference():
    device = torch.device('cpu') # Ensure CPU execution
    print(f"--- Inference Pipeline ---")
    print(f"Using device: {device}")
    
    checkpoint_path = config.CHECKPOINT_PATH
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint {checkpoint_path} not found! Run train.py first.")
        return
        
    model = NaFlexViTDetector(num_classes=config.NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    
    # Scans data/images_jpg/ for unseen images
    img_paths = glob.glob(os.path.join(config.INFERENCE_IMG_DIR, '*.jpg'))
    if len(img_paths) == 0:
        print(f"No images found in {config.INFERENCE_IMG_DIR}!")
        return
        
    os.makedirs(config.PREDICTIONS_IMG_DIR, exist_ok=True)
    os.makedirs(config.PREDICTIONS_JSON_DIR, exist_ok=True)
    os.makedirs(config.PREDICTIONS_CSV_DIR, exist_ok=True)
    
    csv_path = config.PREDICTIONS_CSV_PATH
    with open(csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['image_name', 'class_id', 'class_name', 'confidence', 'xmin', 'ymin', 'xmax', 'ymax'])
    
    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except IOError:
        font = ImageFont.load_default()
        
    print(f"Running inference on {len(img_paths)} images...")
    
    with torch.no_grad():
        for img_path in img_paths:
            img_name = os.path.basename(img_path)
            print(f"Processing {img_name}...")
            
            orig_img = Image.open(img_path).convert("RGB")
            padded_img, pad_w, pad_h = pad_image_to_multiple(orig_img, 8)
            
            img_np = np.array(padded_img).transpose((2, 0, 1)) # HWC to CHW
            img_tensor = torch.from_numpy(img_np).float() / 255.0
            
            img_tensor = img_tensor.to(device)
            images = [img_tensor]
            
            outputs = model(images)
            cls_logits = outputs["cls_logits"]
            box_preds = outputs["box_preds"]
            iou_pred = outputs["iou_pred"]
            
            centers = NaFlexViTDetector.get_token_centers(images, device)
            
            boxes, labels, scores = decode_and_filter(cls_logits, box_preds, iou_pred, centers, conf_thresh=0.3)
            
            boxes = boxes.cpu().numpy()
            labels = labels.cpu().numpy()
            scores = scores.cpu().numpy()
            
            # Save JSON
            json_preds = []
            
            # Draw Image
            draw_img = orig_img.copy()
            draw = ImageDraw.Draw(draw_img)
            
            with open(csv_path, 'a', newline='') as csvfile:
                writer = csv.writer(csvfile)
                for i in range(len(boxes)):
                    xmin, ymin, xmax, ymax = boxes[i]
                    # Clamp to original image size
                    xmin = max(0, min(xmin, orig_img.width))
                    ymin = max(0, min(ymin, orig_img.height))
                    xmax = max(0, min(xmax, orig_img.width))
                    ymax = max(0, min(ymax, orig_img.height))
                    
                    if xmin >= xmax or ymin >= ymax:
                        continue
                        
                    cls_id = int(labels[i])
                    cls_name = CLASS_NAMES[cls_id]
                    conf = float(scores[i])
                    
                    json_preds.append({
                        'class_id': cls_id,
                        'class_name': cls_name,
                        'confidence': conf,
                        'bbox': [float(xmin), float(ymin), float(xmax), float(ymax)]
                    })
                    
                    writer.writerow([img_name, cls_id, cls_name, conf, xmin, ymin, xmax, ymax])
                    
                    # Draw
                    draw.rectangle([xmin, ymin, xmax, ymax], outline="red", width=2)
                    text = f"{cls_name} {conf:.2f}"
                    # Background for text
                    bbox = draw.textbbox((xmin, ymin), text, font=font)
                    draw.rectangle(bbox, fill="red")
                    draw.text((xmin, ymin), text, fill="white", font=font)
                    
            # Save artifacts
            draw_img.save(os.path.join(config.PREDICTIONS_IMG_DIR, img_name))
            
            # 6. Save JSON
            json_path = os.path.join(config.PREDICTIONS_JSON_DIR, img_name.replace('.jpg', '.json'))
            with open(json_path, 'w') as f:
                json.dump(json_preds, f, indent=4)
                
    print("\n--- Inference Complete ---")
    print("Results saved to predictions/")

if __name__ == "__main__":
    run_inference()
