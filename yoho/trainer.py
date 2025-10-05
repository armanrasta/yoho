import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
from tqdm import tqdm

class YOHO_Trainer:
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, device, scheduler=None):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.loss_history = {'train': [], 'val': []}
        
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        
        for batch_idx, (features, targets) in enumerate(tqdm(self.train_loader, desc="Training")):
            features = features.to(self.device)
            targets = [t.to(self.device) for t in targets]
            
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(features)
            
            # Calculate loss
            loss = self.criterion(predictions, targets)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            if self.scheduler is not None:
                self.scheduler.step()
            
            total_loss += loss.item()
                
        return total_loss / len(self.train_loader)
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for features, targets in tqdm(self.val_loader, desc="Validation"):
                features = features.to(self.device)
                targets = [t.to(self.device) for t in targets]
                
                predictions = self.model(features)
                loss = self.criterion(predictions, targets)
                total_loss += loss.item()
                
        return total_loss / len(self.val_loader)
    
    def train(self, epochs, save_path='yoho_best.pth'):
        best_val_loss = float('inf')
        
        for epoch in range(epochs):
            train_loss = self.train_epoch()
            val_loss = self.validate()
            
            self.loss_history['train'].append(train_loss)
            self.loss_history['val'].append(val_loss)
            
            print(f'Epoch {epoch+1}/{epochs}:')
            print(f'  Train Loss: {train_loss:.4f}')
            print(f'  Val Loss: {val_loss:.4f}')
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), save_path)
                print(f'  New best model saved!')
                
        return self.loss_history