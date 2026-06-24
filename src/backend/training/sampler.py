import torch
from torch.utils.data import WeightedRandomSampler
import numpy as np
from tqdm import tqdm

def create_weighted_sampler(dataset, num_classes=8):
    """
    Creates a WeightedRandomSampler based on the class distribution.
    """
    print("Calculating class weights for WeightedRandomSampler...")
    class_counts = np.zeros(num_classes)
    image_weights = []
    
    for i in tqdm(range(len(dataset)), desc="Counting classes"):
        _, target = dataset[i]
        labels = target['labels'].numpy()
        for label in labels:
            if label < num_classes:
                class_counts[label] += 1
                
    class_counts[class_counts == 0] = 1
    class_weights = 1.0 / class_counts
    
    for i in range(len(dataset)):
        _, target = dataset[i]
        labels = target['labels'].numpy()
        
        weight = 0.0
        for label in labels:
            if label < num_classes:
                weight += class_weights[label]
        
        if weight == 0.0:
            weight = class_weights.min() * 0.1
            
        image_weights.append(weight)
        
    sampler = WeightedRandomSampler(
        weights=image_weights,
        num_samples=len(image_weights),
        replacement=True
    )
    return sampler
