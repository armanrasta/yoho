import numpy as np
from sklearn.cluster import KMeans
import torch

def calculate_optimal_anchors(event_durations, num_anchors=3, audio_duration=4.0):
    """Calculate optimal anchor boxes using k-means clustering"""
    # Normalize event durations
    normalized_durations = np.array(event_durations) / audio_duration
    normalized_durations = normalized_durations.reshape(-1, 1)
    
    # K-means clustering
    kmeans = KMeans(n_clusters=num_anchors, random_state=42, n_init=10)
    anchors = kmeans.fit(normalized_durations).cluster_centers_.flatten()
    
    # Sort anchors by size
    anchors = np.sort(anchors)
    return anchors

def create_default_anchors():
    """Create default anchors for common audio event durations"""
    return {
        13: torch.tensor([[0.1], [0.3], [0.5]]),
        26: torch.tensor([[0.05], [0.15], [0.25]])
    }

def calculate_temporal_iou(box1, box2):
    """Calculate temporal IoU between two time segments"""
    start1, end1 = box1
    start2, end2 = box2
    
    intersection_start = max(start1, start2)
    intersection_end = min(end1, end2)
    
    intersection = max(0, intersection_end - intersection_start)
    union = (end1 - start1) + (end2 - start2) - intersection
    
    return intersection / union if union > 0 else 0.0

def match_anchors_to_events(event_durations, anchors):
    """Match events to best anchor boxes based on IoU"""
    matches = []
    for duration in event_durations:
        iou_scores = []
        for anchor in anchors:
            iou = calculate_temporal_iou([0, duration], [0, anchor])
            iou_scores.append(iou)
        best_anchor_idx = np.argmax(iou_scores)
        matches.append(best_anchor_idx)
    return matches