import torch
import torch.nn as nn

class YOHO_Loss(nn.Module):
    """YOHO loss function for audio event detection"""
    def __init__(self, anchors, num_classes, grid_sizes, lambda_coord=5, lambda_noobj=0.5):
        super().__init__()
        self.anchors = anchors
        self.num_classes = num_classes
        self.grid_sizes = grid_sizes
        self.lambda_coord = lambda_coord
        self.lambda_noobj = lambda_noobj
        self.mse_loss = nn.MSELoss(reduction='sum')
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='sum')
        
    def forward(self, predictions, targets):
        """
        predictions: list of tensors from multiple scales
        targets: list of target tensors for each scale
        """
        total_loss = 0
        batch_size = predictions[0].shape[0]
        
        for i, (pred, target) in enumerate(zip(predictions, targets)):
            grid_size = self.grid_sizes[i]
            num_anchors = len(self.anchors[grid_size])
            
            # Get masks
            obj_mask = target[..., 2] > 0.5  # Objects
            noobj_mask = target[..., 2] < 0.5  # No objects
            
            # Coordinate loss
            pred_xy = torch.sigmoid(pred[..., 0:1])  # Center position
            pred_wh = pred[..., 1:2]  # Width
            
            true_xy = target[..., 0:1]
            true_wh = target[..., 1:2]
            
            xy_loss = self.mse_loss(pred_xy[obj_mask], true_xy[obj_mask])
            wh_loss = self.mse_loss(pred_wh[obj_mask], true_wh[obj_mask])
            
            # Confidence loss
            pred_conf = torch.sigmoid(pred[..., 2:3])
            true_conf = target[..., 2:3]
            
            obj_conf_loss = self.mse_loss(pred_conf[obj_mask], true_conf[obj_mask])
            noobj_conf_loss = self.mse_loss(pred_conf[noobj_mask], true_conf[noobj_mask])
            
            # Class loss
            pred_class = pred[..., 3:3+self.num_classes]
            true_class = target[..., 3:3+self.num_classes]
            
            if obj_mask.any():
                class_loss = self.bce_loss(pred_class[obj_mask.squeeze(-1)], 
                                         true_class[obj_mask.squeeze(-1)])
            else:
                class_loss = torch.tensor(0.0, device=pred.device)
            
            # Total loss for this scale
            scale_loss = (
                self.lambda_coord * (xy_loss + wh_loss) +
                obj_conf_loss +
                self.lambda_noobj * noobj_conf_loss +
                class_loss
            )
            
            total_loss += scale_loss
            
        return total_loss / batch_size