import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionTransferLoss(nn.Module):
    """
    This class implements the loss function based on attention transfer from a teacher 
    network to a student network as described in the paper:
    "Paying More Attention to Attention: Improving the Performance of Convolutional 
    Neural Networks via Attention Transfer" (https://arxiv.org/pdf/1612.03928.pdf).
    """
    
    def __init__(self, alpha: float = 0.5):
        """
        Initializes the AttentionTransferLoss module.
        
        Args:
            alpha (float): Weighting factor for the distillation loss. Default is 0.5.
        """
        super(AttentionTransferLoss, self).__init__()
        self.alpha = alpha

    def forward(self,
                logits_student: torch.Tensor,
                feature_map_student: torch.Tensor, 
                feature_map_teacher: torch.Tensor,
                targets: torch.Tensor) -> torch.Tensor:
        """
        Computes the total loss combining attention transfer loss and cross-entropy loss.

        Args:
            logits_student (torch.Tensor): Logits from the student model.
            feature_map_student (torch.Tensor): Feature maps from the student model.
            feature_map_teacher (torch.Tensor): Feature maps from the teacher model.
            targets (torch.Tensor): Ground truth labels for the cross-entropy loss.
            distill_weight (float): Weight for the attention loss in the total loss.

        Returns:
            torch.Tensor: The computed total loss.
        """
        att_map_student = self.attention_map(feature_map_student)
        att_map_teacher = self.attention_map(feature_map_teacher)
        att_loss = F.mse_loss(att_map_student, att_map_teacher)
        ce_loss = F.cross_entropy(logits_student, targets)
        total_loss = (1 - self.alpha) * ce_loss + self.alpha * att_loss
        return total_loss

    def attention_map(self, feature_map: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        Computes the attention map from the given feature map.

        Args:
            feature_map (torch.Tensor): The feature map from which to compute the attention.
            eps (float, optional): A small constant to avoid division by zero. Default is 1e-6.

        Returns:
            torch.Tensor: The computed attention map, normalized.
        """
        am = torch.pow(torch.abs(feature_map), 2)  # Fixed exponent to 2
        am = torch.sum(am, dim=1, keepdim=True)
        norm = torch.norm(am, dim=(2, 3), keepdim=True)
        am = torch.div(am, norm + eps)
        return am
