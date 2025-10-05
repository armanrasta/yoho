import torch
from collections import defaultdict
import numpy as np

class AudioEventEvaluator:
    def __init__(self, tolerance=0.2):
        self.tolerance = tolerance
        
    def calculate_metrics(self, predictions, ground_truth):
        """Calculate segment-based and event-based metrics"""
        metrics = {}
        
        # Event-based metrics (with tolerance)
        event_metrics = self._event_based_metrics(predictions, ground_truth)
        
        metrics.update(event_metrics)
        return metrics
    
    def _event_based_metrics(self, predictions, ground_truth):
        """Event-based evaluation with temporal tolerance"""
        tp = fp = fn = 0
        
        matched_gt = set()
        
        for pred in predictions:
            matched = False
            for i, gt in enumerate(ground_truth):
                if i in matched_gt:
                    continue
                    
                # Check class match
                if pred['class_id'] != gt['class_id']:
                    continue
                    
                # Check temporal overlap with tolerance
                if (abs(pred['start_time'] - gt['start_time']) <= self.tolerance and
                    abs(pred['end_time'] - gt['end_time']) <= self.tolerance):
                    tp += 1
                    matched_gt.add(i)
                    matched = True
                    break
                    
            if not matched:
                fp += 1
                
        fn = len(ground_truth) - len(matched_gt)
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        return {'event_precision': precision, 'event_recall': recall, 'event_f1': f1}

def calculate_segment_based_metrics(predictions, ground_truth, audio_duration, segment_length=0.1):
    """Calculate segment-based metrics by dividing audio into segments"""
    num_segments = int(audio_duration / segment_length)
    pred_segments = np.zeros(num_segments)
    gt_segments = np.zeros(num_segments)
    
    # Mark segments with events
    for pred in predictions:
        start_seg = int(pred['start_time'] / segment_length)
        end_seg = int(pred['end_time'] / segment_length)
        pred_segments[start_seg:min(end_seg+1, num_segments)] = 1
        
    for gt in ground_truth:
        start_seg = int(gt['start_time'] / segment_length)
        end_seg = int(gt['end_time'] / segment_length)
        gt_segments[start_seg:min(end_seg+1, num_segments)] = 1
    
    # Calculate metrics
    tp = np.sum((pred_segments == 1) & (gt_segments == 1))
    fp = np.sum((pred_segments == 1) & (gt_segments == 0))
    fn = np.sum((pred_segments == 0) & (gt_segments == 1))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {'segment_precision': precision, 'segment_recall': recall, 'segment_f1': f1}

def calculate_error_metrics(predictions, ground_truth, tolerance=0.2):
    """Calculate temporal error metrics"""
    matched_pairs = []
    matched_gt = set()
    
    for pred in predictions:
        best_match = None
        best_iou = 0
        
        for i, gt in enumerate(ground_truth):
            if i in matched_gt:
                continue
                
            if pred['class_id'] != gt['class_id']:
                continue
                
            iou = calculate_temporal_iou_from_detections(pred, gt)
            if iou > best_iou and iou > 0:
                best_iou = iou
                best_match = (pred, gt, i)
                
        if best_match and best_iou > 0:
            matched_pairs.append(best_match)
            matched_gt.add(best_match[2])
    
    if not matched_pairs:
        return {'mean_temporal_error': 0, 'std_temporal_error': 0}
    
    temporal_errors = []
    for pred, gt, _ in matched_pairs:
        start_error = abs(pred['start_time'] - gt['start_time'])
        end_error = abs(pred['end_time'] - gt['end_time'])
        temporal_errors.extend([start_error, end_error])
    
    return {
        'mean_temporal_error': np.mean(temporal_errors),
        'std_temporal_error': np.std(temporal_errors)
    }

def calculate_temporal_iou_from_detections(det1, det2):
    """Calculate temporal IoU between two detection dictionaries"""
    start_i = max(det1['start_time'], det2['start_time'])
    end_i = min(det1['end_time'], det2['end_time'])
    
    intersection = max(0, end_i - start_i)
    union = (det1['end_time'] - det1['start_time']) + \
            (det2['end_time'] - det2['start_time']) - intersection
    
    return intersection / union if union > 0 else 0