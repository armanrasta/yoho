import torch
import torch.nn as nn
import torchaudio
import torchaudio.transforms as T
import numpy as np
from torch.utils.data import Dataset

class AudioFeatureExtractor(nn.Module):
    """Feature extraction using TorchAudio"""
    def __init__(self, sample_rate=22050, n_mels=64, n_mfcc=13, hop_length=512):
        super().__init__()
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        
        # Mel spectrogram transform
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=2048,
            hop_length=hop_length,
            n_mels=n_mels
        )
        
        # MFCC transform
        self.mfcc_transform = T.MFCC(
            sample_rate=sample_rate,
            n_mfcc=n_mfcc,
            melkwargs={
                'n_fft': 2048,
                'hop_length': hop_length,
                'n_mels': 40
            }
        )
        
        # Spectrogram transform
        self.spectrogram = T.Spectrogram(
            n_fft=2048,
            hop_length=hop_length,
            power=2
        )
        
    def forward(self, waveform, feature_type='mel_spectrogram'):
        """Extract features from raw waveform"""
        if feature_type == 'mel_spectrogram':
            features = self.mel_spectrogram(waveform)
            # Convert to log scale
            features = torch.log(features + 1e-8)
            
        elif feature_type == 'mfcc':
            features = self.mfcc_transform(waveform)
            
        elif feature_type == 'spectrogram':
            features = self.spectrogram(waveform)
            features = torch.log(features + 1e-8)
            
        elif feature_type == 'mel_mfcc_combined':
            # Combine multiple feature types
            mel = self.mel_spectrogram(waveform)
            mel = torch.log(mel + 1e-8)
            mfcc = self.mfcc_transform(waveform)
            features = torch.cat([mel, mfcc], dim=1)
            
        else:
            raise ValueError(f"Unknown feature type: {feature_type}")
            
        return features

class AudioAugmentation:
    """Audio data augmentation using TorchAudio"""
    def __init__(self, sample_rate=22050):
        self.sample_rate = sample_rate
        
    def __call__(self, waveform, features=None):
        aug_waveform = waveform.clone()
        aug_features = features.clone() if features is not None else None
        
        # Apply random augmentations
        if torch.rand(1) < 0.3:
            # Add noise
            noise = torch.randn_like(aug_waveform) * 0.005
            aug_waveform += noise
            
        if torch.rand(1) < 0.3:
            # Time masking (for features)
            if aug_features is not None:
                t_mask_width = torch.randint(5, 20, (1,)).item()
                t_mask_start = torch.randint(0, max(1, aug_features.shape[2] - t_mask_width), (1,))
                aug_features[:, :, t_mask_start:t_mask_start+t_mask_width] = 0
                
        if torch.rand(1) < 0.3:
            # Frequency masking (for features)
            if aug_features is not None:
                f_mask_width = torch.randint(5, 15, (1,)).item()
                f_mask_start = torch.randint(0, max(1, aug_features.shape[1] - f_mask_width), (1,))
                aug_features[:, f_mask_start:f_mask_start+f_mask_width, :] = 0
                
        if torch.rand(1) < 0.2:
            # Pitch shifting (using torchaudio)
            try:
                effect = [["pitch", str(torch.randint(-300, 300, (1,)).item())]]
                aug_waveform, _ = torchaudio.sox_effects.apply_effects_tensor(
                    aug_waveform, self.sample_rate, effect
                )
            except:
                # SOX might not be available, skip pitch shift
                pass
            
        return aug_waveform, aug_features

class AudioEventDataset(Dataset):
    """Dataset for audio event detection"""
    def __init__(self, audio_files, annotations, sample_rate=22050, duration=4.0, 
                 feature_type='mel_spectrogram', transform=None, grid_sizes=[13, 26], num_classes=10):
        self.audio_files = audio_files
        self.annotations = annotations
        self.sample_rate = sample_rate
        self.duration = duration
        self.feature_type = feature_type
        self.transform = transform
        self.grid_sizes = grid_sizes
        self.num_classes = num_classes
        self.feature_extractor = AudioFeatureExtractor(sample_rate)
        
        # Calculate target length based on duration and hop length
        self.target_length = int((sample_rate * duration) / 512) + 1
        
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        # Load audio
        audio_path = self.audio_files[idx]
        waveform, sr = torchaudio.load(audio_path)
        
        # Resample if necessary
        if sr != self.sample_rate:
            resampler = T.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)
        
        # Mix to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
            
        # Trim or pad to fixed duration
        target_samples = int(self.sample_rate * self.duration)
        if waveform.shape[1] > target_samples:
            waveform = waveform[:, :target_samples]
        else:
            pad_amount = target_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_amount))
        
        # Extract features
        with torch.no_grad():
            features = self.feature_extractor(waveform, self.feature_type)
            
        # Apply augmentations
        if self.transform:
            waveform, features = self.transform(waveform, features)
            
        # Prepare targets for each grid scale
        targets = []
        annotation = self.annotations[idx] if idx < len(self.annotations) else []
        
        for grid_size in self.grid_sizes:
            target = self._create_yolo_target(annotation, grid_size, self.duration)
            targets.append(target)
            
        return features.squeeze(0), targets
    
    def _create_yolo_target(self, annotations, grid_size, audio_duration):
        """Create YOLO format target for given grid size"""
        num_anchors = 3  # Default number of anchors
        target = torch.zeros(grid_size, num_anchors, 5 + self.num_classes)
        
        for ann in annotations:
            # ann format: [start_time, end_time, class_id, confidence]
            start_time, end_time, class_id, confidence = ann
            
            # Calculate event parameters
            event_center = (start_time + end_time) / 2
            event_width = end_time - start_time
            
            # Find grid cell
            grid_cell_size = audio_duration / grid_size
            grid_idx = int(event_center / grid_cell_size)
            grid_idx = min(grid_idx, grid_size - 1)
            
            # Normalize coordinates
            cell_start = grid_idx * grid_cell_size
            x_center_norm = (event_center - cell_start) / grid_cell_size
            width_norm = event_width / audio_duration
            
            # Use first anchor (you can implement anchor matching)
            anchor_idx = 0
            
            # Create target vector
            target[grid_idx, anchor_idx, 0] = x_center_norm  # x_center
            target[grid_idx, anchor_idx, 1] = width_norm     # width
            target[grid_idx, anchor_idx, 2] = confidence     # confidence
            target[grid_idx, anchor_idx, 3 + int(class_id)] = 1.0  # class
            
        return target

def collate_fn(batch):
    """Custom collate function for variable length targets"""
    features = [item[0] for item in batch]
    targets_list = [item[1] for item in batch]
    
    # Stack features
    features = torch.stack(features)
    
    # Reorganize targets by scale
    batch_targets = []
    num_scales = len(targets_list[0])
    
    for scale_idx in range(num_scales):
        scale_targets = [targets[scale_idx] for targets in targets_list]
        scale_targets = torch.stack(scale_targets)
        batch_targets.append(scale_targets)
        
    return features, batch_targets