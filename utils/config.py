import yaml
from pathlib import Path
import torch

def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config

def save_config(config, config_path):
    """Save configuration to YAML file"""
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

def get_default_config():
    """Get default configuration"""
    return {
        'model': {
            'num_classes': 10,
            'grid_sizes': [13, 26],
            'in_channels': 1
        },
        'training': {
            'epochs': 100,
            'batch_size': 16,
            'learning_rate': 1e-4,
            'weight_decay': 1e-4,
            'feature_type': 'mel_spectrogram'
        },
        'audio': {
            'sample_rate': 22050,
            'duration': 4.0,
            'hop_length': 512,
            'n_fft': 2048,
            'n_mels': 64
        },
        'detection': {
            'confidence_threshold': 0.5,
            'nms_threshold': 0.4,
            'anchors': {
                13: [[0.1], [0.3], [0.5]],
                26: [[0.05], [0.15], [0.25]]
            }
        }
    }

def update_config_from_args(config, args):
    """Update configuration with command line arguments"""
    if hasattr(args, 'num_classes') and args.num_classes is not None:
        config['model']['num_classes'] = args.num_classes
    if hasattr(args, 'epochs') and args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if hasattr(args, 'batch_size') and args.batch_size is not None:
        config['training']['batch_size'] = args.batch_size
    if hasattr(args, 'lr') and args.lr is not None:
        config['training']['learning_rate'] = args.lr
    if hasattr(args, 'feature_type') and args.feature_type is not None:
        config['training']['feature_type'] = args.feature_type
        
    return config

def convert_config_to_torch(config):
    """Convert configuration anchors to torch tensors"""
    if 'detection' in config and 'anchors' in config['detection']:
        anchors = config['detection']['anchors']
        for key in anchors:
            anchors[key] = torch.tensor(anchors[key])
    return config