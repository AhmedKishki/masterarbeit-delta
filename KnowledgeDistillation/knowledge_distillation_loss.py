import torch
import torch.nn as nn
import torch.nn.functional as F

class KnowledgeDistillationLoss(nn.Module):
    """
    Knowledge Distillation Loss: Implements the knowledge distillation loss 
    as described in the paper "Distilling the Knowledge in a Neural Network".
    This combines the teacher's soft target probabilities with the student's hard target labels.
    
    Attributes:
        temperature (float): Temperature parameter for softening the probabilities.
        alpha (float): Weighting factor for the distillation loss versus the hard label loss.
    """
    
    def __init__(self, temperature: float = 2.0, alpha: float = 0.5):
        """
        Initializes the KnowledgeDistillationLoss module.

        Args:
            temperature (float): Temperature for softening the probabilities. Default is 2.0.
            alpha (float): Weighting factor for the distillation loss. Default is 0.5.
        """
        super(KnowledgeDistillationLoss, self).__init__()
        self.temperature = temperature
        self.alpha = alpha

    def forward(self, 
                student_logits: torch.Tensor, 
                teacher_logits: torch.Tensor, 
                targets: torch.Tensor) -> torch.Tensor:
        """
        Computes the total knowledge distillation loss.

        Args:
            student_logits (torch.Tensor): Logits from the student model.
            teacher_logits (torch.Tensor): Logits from the teacher model.
            targets (torch.Tensor): Ground truth labels for the cross-entropy loss.

        Returns:
            torch.Tensor: The computed total loss combining distillation loss and hard label loss.
        """
        teacher_probs = F.softmax(teacher_logits / self.temperature, dim=1)
        student_probs = F.log_softmax(student_logits / self.temperature, dim=1)
        distillation_loss = F.kl_div(student_probs, teacher_probs, reduction='batchmean') * (self.temperature ** 2)
        hard_label_loss = F.cross_entropy(student_logits, targets)
        total_loss = self.alpha * distillation_loss + (1 - self.alpha) * hard_label_loss
        return total_loss
