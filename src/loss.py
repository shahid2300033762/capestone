import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    """
    Multi-class Focal Loss with optional class weights and label smoothing.

    Reference:
    Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017.
    """

    def __init__(self, alpha: torch.Tensor = None, gamma: float = 2.0, label_smoothing: float = 0.0, reduction: str = "mean"):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: Logits tensor of shape (N, C)
            targets: Class indices tensor of shape (N,)
        """
        num_classes = inputs.size(1)

        # Apply label smoothing if configured
        if self.label_smoothing > 0.0:
            target_one_hot = torch.zeros_like(inputs).scatter_(1, targets.unsqueeze(1), 1)
            target_one_hot = target_one_hot * (1 - self.label_smoothing) + (self.label_smoothing / num_classes)
            log_probs = F.log_softmax(inputs, dim=1)
            probs = torch.exp(log_probs)
            focal_weights = (1 - probs) ** self.gamma
            loss = - (focal_weights * target_one_hot * log_probs).sum(dim=1)
        else:
            log_probs = F.log_softmax(inputs, dim=1)
            probs = torch.exp(log_probs)
            target_probs = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            target_log_probs = log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
            focal_weights = (1 - target_probs) ** self.gamma
            loss = - focal_weights * target_log_probs

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_weights = self.alpha.gather(0, targets)
            loss = loss * alpha_weights

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        else:
            return loss
