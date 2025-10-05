import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    """Basic convolution block with batch norm and activation"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, 
            stride=stride, padding=padding, bias=False
        )
        self.bn = nn.BatchNorm1d(out_channels)
        self.activation = nn.LeakyReLU(0.1)
        
    def forward(self, x):
        return self.activation(self.bn(self.conv(x)))

class ResidualBlock(nn.Module):
    """Residual block for temporal feature extraction"""
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvBlock(channels, channels//2, kernel_size=1, padding=0)
        self.conv2 = ConvBlock(channels//2, channels, kernel_size=3, padding=1)
        
    def forward(self, x):
        residual = x
        x = self.conv1(x)
        x = self.conv2(x)
        return x + residual

class YOHO(nn.Module):
    """You Only Hear Once - Multi-scale temporal event detection network for audio"""
    def __init__(self, num_classes, in_channels=1, grid_sizes=[13, 26], anchors=None):
        super().__init__()
        self.num_classes = num_classes
        self.grid_sizes = grid_sizes
        self.in_channels = in_channels
        
        # Default temporal anchors (normalized event durations)
        if anchors is None:
            self.anchors = {
                13: torch.tensor([[0.1], [0.3], [0.5]]),  # [num_anchors, 1] for 1D
                26: torch.tensor([[0.05], [0.15], [0.25]])
            }
        else:
            self.anchors = anchors
            
        self.backbone = self._build_backbone()
        self.neck = self._build_neck()
        self.heads = nn.ModuleList([self._build_head(gs) for gs in grid_sizes])
        
    def _build_backbone(self):
        """Temporal feature extraction backbone"""
        return nn.Sequential(
            # Initial conv
            ConvBlock(self.in_channels, 32, kernel_size=3, stride=1),
            nn.MaxPool1d(2, stride=2),
            
            # Stage 1
            ConvBlock(32, 64, kernel_size=3, stride=1),
            nn.MaxPool1d(2, stride=2),
            
            # Stage 2
            ConvBlock(64, 128, kernel_size=3, stride=1),
            nn.MaxPool1d(2, stride=2),
            ResidualBlock(128),
            
            # Stage 3
            ConvBlock(128, 256, kernel_size=3, stride=1),
            nn.MaxPool1d(2, stride=2),
            *[ResidualBlock(256) for _ in range(2)],
            
            # Stage 4
            ConvBlock(256, 512, kernel_size=3, stride=1),
            nn.MaxPool1d(2, stride=2),
            *[ResidualBlock(512) for _ in range(4)],
            
            # Stage 5
            ConvBlock(512, 1024, kernel_size=3, stride=1),
            *[ResidualBlock(1024) for _ in range(2)],
        )
    
    def _build_neck(self):
        """Feature refinement neck"""
        return nn.Sequential(
            ConvBlock(1024, 512, kernel_size=1, padding=0),
            ConvBlock(512, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 512, kernel_size=1, padding=0),
            ConvBlock(512, 1024, kernel_size=3, padding=1),
            ConvBlock(1024, 512, kernel_size=1, padding=0),
        )
    
    def _build_head(self, grid_size):
        """Detection head for specific temporal resolution"""
        return nn.Sequential(
            ConvBlock(512, 1024, kernel_size=3, padding=1),
            nn.Conv1d(1024, len(self.anchors[grid_size]) * (5 + self.num_classes), 
                     kernel_size=1, stride=1, padding=0)
        )
    
    def forward(self, x):
        """x shape: [batch, channels, time_steps]"""
        # Backbone feature extraction
        features = self.backbone(x)
        
        # Feature refinement
        neck_features = self.neck(features)
        
        # Multi-scale detection heads
        outputs = []
        for i, head in enumerate(self.heads):
            grid_size = self.grid_sizes[i]
            
            # Head processing
            head_out = head(neck_features)
            
            # Reshape to [batch, grid_size, num_anchors, 5 + num_classes]
            batch_size = head_out.shape[0]
            head_out = head_out.view(batch_size, len(self.anchors[grid_size]), 
                                   5 + self.num_classes, -1)
            head_out = head_out.permute(0, 3, 1, 2)  # [batch, grid_size, num_anchors, 5+num_classes]
            
            outputs.append(head_out)
            
        return outputs