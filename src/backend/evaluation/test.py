import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config
import torch
from torch.utils.data import DataLoader
from data.dataset import SatelliteDataset, collate_fn
from archi.detector import NaFlexViTDetector
from evaluation.evaluate import decode_and_filter, evaluate_predictions, plot_confusion_matrix

def test(batch_size=config.TEST_BATCH_SIZE):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"--- Testing Pipeline ---")
    print(f"Using device: {device}")
    
    test_dataset = SatelliteDataset(os.path.join(config.DATASET_DIR, "test"))
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    model = NaFlexViTDetector(num_classes=config.NUM_CLASSES).to(device)
    
    checkpoint_path = config.CHECKPOINT_PATH
    if not os.path.exists(checkpoint_path):
        print(f"Checkpoint {checkpoint_path} not found! Run train.py first.")
        return
        
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    
    all_preds = []
    all_targets = []
    
    print("Evaluating on test split...")
    with torch.no_grad():
        for images, targets in test_loader:
            images = [img.to(device) for img in images]
            cls_logits, box_preds, image_ids = model(images)
            centers = NaFlexViTDetector.get_token_centers(images, device)
            
            for b_idx in range(len(images)):
                mask = (image_ids == b_idx)
                b_cls_logits = cls_logits[mask]
                b_box_preds = box_preds[mask]
                b_centers = centers[mask]
                
                boxes, labels, scores = decode_and_filter(b_cls_logits, b_box_preds, b_centers)
                
                all_preds.append({
                    'boxes': boxes,
                    'labels': labels,
                    'scores': scores
                })
                all_targets.append(targets[b_idx])
                
    metrics = evaluate_predictions(all_preds, all_targets)
    
    print("\n--- Test Results ---")
    print(f"mAP@0.5:   {metrics['mAP@0.5']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1']:.4f}")
    print(f"Avg IoU:   {metrics['avg_iou']:.4f}")
    
    os.makedirs(config.DATASET_REPORT_DIR, exist_ok=True)
    plot_confusion_matrix(metrics['cm'], config.DATASET_REPORT_DIR)
    
    report_path = config.TEST_REPORT_PATH
    with open(report_path, 'w') as f:
        f.write("# Satellite Image Detection Test Report\n\n")
        f.write("## Overall Metrics\n")
        f.write(f"- **mAP@0.5**: {metrics['mAP@0.5']:.4f}\n")
        f.write(f"- **Precision**: {metrics['precision']:.4f}\n")
        f.write(f"- **Recall**: {metrics['recall']:.4f}\n")
        f.write(f"- **F1-score**: {metrics['f1']:.4f}\n")
        f.write(f"- **Average IoU**: {metrics['avg_iou']:.4f}\n\n")
        f.write("## Confusion Matrix\n")
        f.write("![Confusion Matrix](confusion_matrix.png)\n")
        
    print(f"\nReport saved to {report_path}")

if __name__ == "__main__":
    test(batch_size=config.TEST_BATCH_SIZE)
