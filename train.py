import torch
import os
import json
import argparse
from pathlib import Path
from yoho.model import YOHO
from yoho.loss import YOHO_Loss
from yoho.data import AudioEventDataset, collate_fn, AudioAugmentation
from yoho.trainer import YOHO_Trainer
from torch.utils.data import DataLoader, random_split
import matplotlib.pyplot as plt

def load_annotations(annotation_path):
    """Load annotations from JSON file"""
    with open(annotation_path, 'r') as f:
        return json.load(f)

def prepare_data_splits(audio_dir, annotation_path, train_ratio=0.8):
    """Prepare train/validation splits"""
    annotations = load_annotations(annotation_path)
    audio_files = []
    annotation_list = []
    
    for audio_file, annotation in annotations.items():
        audio_path = os.path.join(audio_dir, audio_file)
        if os.path.exists(audio_path):
            audio_files.append(audio_path)
            annotation_list.append(annotation)
    
    # Split data
    split_idx = int(len(audio_files) * train_ratio)
    train_files = audio_files[:split_idx]
    train_annotations = annotation_list[:split_idx]
    val_files = audio_files[split_idx:]
    val_annotations = annotation_list[split_idx:]
    
    return train_files, train_annotations, val_files, val_annotations

def plot_training_history(history, save_path='training_history.png'):
    """Plot training and validation loss"""
    plt.figure(figsize=(10, 6))
    plt.plot(history['train'], label='Training Loss')
    plt.plot(history['val'], label='Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training History')
    plt.legend()
    plt.grid(True)
    plt.savefig(save_path)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description='Train YOHO Model')
    parser.add_argument('--audio_dir', type=str, required=True, help='Directory containing audio files')
    parser.add_argument('--annotations', type=str, required=True, help='Path to annotations JSON file')
    parser.add_argument('--num_classes', type=int, default=10, help='Number of audio event classes')
    parser.add_argument('--epochs', type=int, default=100, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='Directory to save models')
    parser.add_argument('--feature_type', type=str, default='mel_spectrogram', 
                       choices=['mel_spectrogram', 'mfcc', 'spectrogram', 'mel_mfcc_combined'],
                       help='Type of audio features to use')
    args = parser.parse_args()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Prepare data
    print("Loading data...")
    train_files, train_annotations, val_files, val_annotations = prepare_data_splits(
        args.audio_dir, args.annotations
    )
    
    print(f"Training samples: {len(train_files)}")
    print(f"Validation samples: {len(val_files)}")
    
    # Create datasets
    transform = AudioAugmentation(sample_rate=22050)
    train_dataset = AudioEventDataset(
        train_files, train_annotations, 
        num_classes=args.num_classes,
        feature_type=args.feature_type,
        transform=transform
    )
    val_dataset = AudioEventDataset(
        val_files, val_annotations,
        num_classes=args.num_classes,
        feature_type=args.feature_type,
        transform=None  # No augmentation for validation
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, 
        shuffle=True, collate_fn=collate_fn, num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, 
        shuffle=False, collate_fn=collate_fn, num_workers=4, pin_memory=True
    )
    
    # Create model
    print("Creating YOHO model...")
    model = YOHO(num_classes=args.num_classes)
    
    # Create loss function
    anchors = {
        13: torch.tensor([[0.1], [0.3], [0.5]]),
        26: torch.tensor([[0.05], [0.15], [0.25]])
    }
    criterion = YOHO_Loss(anchors, args.num_classes, [13, 26])
    
    # Create optimizer and scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Create trainer
    trainer = YOHO_Trainer(
        model, train_loader, val_loader, criterion, 
        optimizer, device, scheduler=scheduler
    )
    
    # Train model
    print("Starting training...")
    save_path = os.path.join(args.save_dir, 'yoho_best.pth')
    history = trainer.train(args.epochs, save_path)
    
    # Plot training history
    plot_training_history(history, os.path.join(args.save_dir, 'training_history.png'))
    
    print("Training completed!")
    print(f"Best model saved to: {save_path}")

if __name__ == "__main__":
    main()