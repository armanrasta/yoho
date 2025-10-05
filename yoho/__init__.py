"""
YOHO - You Only Hear Once
Real-time audio event detection inspired by YOLO architecture
"""
from .model import YOHO
from .loss import YOHO_Loss
from .data import (
    AudioEventDataset, 
    AudioFeatureExtractor, 
    AudioAugmentation,
    collate_fn
)
from .trainer import YOHO_Trainer
from .detector import AudioEventDetector

__version__ = "0.1.0"
__author__ = "Arman ROstami"

__all__ = [
    'YOHO',
    'YOHO_Loss', 
    'AudioEventDataset',
    'AudioFeatureExtractor',
    'AudioAugmentation',
    'collate_fn',
    'YOHO_Trainer',
    'AudioEventDetector'
]