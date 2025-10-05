import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
from collections import defaultdict
import numpy as np
from .model import YOHO
from .data import AudioFeatureExtractor

class AudioEventDetector:
    def __init__(self, model_path, num_classes, anchors=None, confidence_thresh=0.5, nms_thresh=0.4):
        self.model = YOHO(num_classes=num_classes)
        self.model.load_state_dict(torch.load(model_path, map_location='cpu'))
        self.model.eval()
        self.confidence_thresh = confidence_thresh
        self.nms_thresh = nms_thresh
        self.feature_extractor = AudioFeatureExtractor()
        
        if anchors is None:
            self.anchors = {
                13: torch.tensor([[0.1], [0.3], [0.5]]),
                26: torch.tensor([[0.05], [0.15], [0.25]])
            }
        else:
            self.anchors = anchors
            
    def detect_events(self, audio_path, audio_duration=4.0):
        """Detect events in audio file"""
        # Load and preprocess audio
        waveform, sr = torchaudio.load(audio_path)
        
        if sr != 22050:
            resampler = T.Resample(sr, 22050)
            waveform = resampler(waveform)
            
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
            
        # Extract features
        with torch.no_grad():
            features = self.feature_extractor(waveform, 'mel_spectrogram')
            
        # Run model
        with torch.no_grad():
            predictions = self.model(features.unsqueeze(0))
            
        # Decode predictions
        detections = self._decode_predictions(predictions, audio_duration)
        
        # Apply NMS
        detections = self._non_maximum_suppression(detections)
        
        return detections
    
    def _decode_predictions(self, predictions, audio_duration):
        """Convert model predictions to event detections"""
        all_detections = []
        
        for scale_pred, grid_size in zip(predictions, self.model.grid_sizes):
            batch_size, grid_cells, num_anchors, _ = scale_pred.shape
            anchors = self.anchors[grid_size]
            grid_cell_duration = audio_duration / grid_size
            
            for b in range(batch_size):
                for gc in range(grid_cells):
                    for a in range(num_anchors):
                        pred = scale_pred[b, gc, a]
                        
                        # Extract prediction components
                        x_center = torch.sigmoid(pred[0])
                        width = torch.sigmoid(pred[1]) * anchors[a][0]  # Scale by anchor
                        confidence = torch.sigmoid(pred[2])
                        class_probs = torch.softmax(pred[3:3+self.model.num_classes], dim=0)
                        
                        if confidence < self.confidence_thresh:
                            continue
                            
                        # Calculate absolute times
                        grid_start = gc * grid_cell_duration
                        event_center = grid_start + (x_center * grid_cell_duration)
                        event_width = width * audio_duration
                        
                        start_time = max(0, event_center - event_width/2)
                        end_time = min(audio_duration, event_center + event_width/2)
                        
                        class_id = torch.argmax(class_probs).item()
                        class_confidence = class_probs[class_id].item()
                        
                        all_detections.append({
                            'start_time': start_time.item(),
                            'end_time': end_time.item(),
                            'confidence': confidence.item(),
                            'class_id': class_id,
                            'class_confidence': class_confidence.item(),
                            'grid_scale': grid_size
                        })
                        
        return all_detections
    
    def _non_maximum_suppression(self, detections):
        """Apply Non-Maximum Suppression"""
        if not detections:
            return []
            
        # Group by class
        class_detections = defaultdict(list)
        for det in detections:
            class_detections[det['class_id']].append(det)
            
        # Apply NMS per class
        keep_detections = []
        
        for class_id, class_dets in class_detections.items():
            # Sort by confidence
            class_dets = sorted(class_dets, key=lambda x: x['confidence'], reverse=True)
            
            while class_dets:
                best = class_dets.pop(0)
                keep_detections.append(best)
                
                # Remove overlapping detections
                class_dets = [
                    det for det in class_dets 
                    if self._temporal_iou(best, det) < self.nms_thresh
                ]
                
        return sorted(keep_detections, key=lambda x: x['start_time'])
    
    def _temporal_iou(self, det1, det2):
        """Calculate temporal IoU between two detections"""
        start_i = max(det1['start_time'], det2['start_time'])
        end_i = min(det1['end_time'], det2['end_time'])
        
        intersection = max(0, end_i - start_i)
        union = (det1['end_time'] - det1['start_time']) + \
                (det2['end_time'] - det2['start_time']) - intersection
        
        return intersection / union if union > 0 else 0