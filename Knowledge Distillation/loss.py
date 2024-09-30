import torch
import torch.nn.functional as F

def knowledge_distillation_loss(logits_student, logits_teacher, ground_truth, temperature=20.0, distil_weight=0.5):
    """
    Function to calculate the Knowledge Distillation (KD) loss.
    https://arxiv.org/pdf/1503.02531
    
    Args:
        logits_student (Tensor): Predicted outputs from the student network.
        logits_teacher (Tensor): Predicted outputs from the teacher network.
        ground_truth (Tensor): True labels.
        temperature (float): Temperature for softening the logits.
        distil_weight (float): Weighting factor for the distillation loss.
        
    Returns:
        Tensor: Combined knowledge distillation loss.
    """

    # Student log probabilities (softened)
    s_i = F.log_softmax(logits_student / temperature, dim=1)
    # Teacher probabilities (softened)
    t_i = F.softmax(logits_teacher / temperature, dim=1)
    # Knowledge Distillation Loss (KLDivLoss)
    kd_loss = F.kl_div(s_i, t_i, reduction='batchmean') * (distil_weight * temperature ** 2)
    # Cross-Entropy Loss (Supervised Loss)
    ce_loss = F.cross_entropy(logits_student, ground_truth) * (1.0 - distil_weight)
    # Total Loss (Distillation + Supervised)
    total_loss = kd_loss + ce_loss
    return total_loss

def knowledge_adjustment_loss(logits_student, logits_teacher, ground_truth, temperature=20.0, distil_weight=0.5):
    """
    Implementation of the knowledge adjustment technique from the paper
    "Preparing Lessons: Improve Knowledge Distillation with Better Supervision"
    https://arxiv.org/abs/1911.07471

    Args:
        logits_student (Tensor): Predicted outputs from the student network.
        logits_teacher (Tensor): Predicted outputs from the teacher network.
        ground_truth (Tensor): True labels.
        temperature (float): Temperature for softening the logits.
        distil_weight (float): Weighting factor for the knowledge adaptation loss.

    Returns:
        Tensor: Combined knowledge distillation loss.
    """
    # Softmax probabilities for student
    soft_pred_student = F.softmax(logits_student / temperature, dim=1)

    with torch.no_grad():
        # Softmax probabilities for teacher
        soft_pred_teacher = F.softmax(logits_teacher / temperature, dim=1)
        
        t_labels = torch.argmax(soft_pred_teacher, dim=1)  # Predicted labels from the teacher
        incorrect_mask = t_labels != ground_truth  # Boolean mask for incorrect predictions

        # Swapping probabilities using indexing
        temp_probs = soft_pred_teacher[incorrect_mask, t_labels[incorrect_mask]].clone()
        soft_pred_teacher[incorrect_mask, t_labels[incorrect_mask]] = soft_pred_teacher[incorrect_mask, ground_truth[incorrect_mask]]
        soft_pred_teacher[incorrect_mask, ground_truth[incorrect_mask]] = temp_probs

    # Knowledge adaptation loss
    ka_loss = (temperature ** 2) * F.kl_div(soft_pred_student.log(), soft_pred_teacher, reduction='batchmean')
    ce_loss = temperature * F.cross_entropy(logits_student / temperature, ground_truth)

    return ka_loss * distil_weight + (1 - distil_weight) * ce_loss

def label_smoothing_loss(logits_student, logits_teacher, ground_truth, temperature=20.0, distil_weight=0.5, correct_prob=0.9):
    """
    Implementation of the label smoothing regularization technique from the paper
    "Preparing Lessons: Improve Knowledge Distillation with Better Supervision"
    https://arxiv.org/abs/1911.07471

    Args:
        logits_student (Tensor): Predicted outputs from the student network.
        logits_teacher (Tensor): Predicted outputs from the teacher network.
        ground_truth (Tensor): True labels.
        temperature (float): Temperature for softening the logits.
        distil_weight (float): Weighting factor for the knowledge adaptation loss.
        correct_prob (float): Probability assigned to the correct class in label smoothing.

    Returns:
        Tensor: Combined knowledge distillation loss with label smoothing.
    """
    num_classes = logits_teacher.shape[1]
    # Softmax probabilities for student
    soft_pred_student = F.softmax(logits_student / temperature, dim=1)

    with torch.no_grad():
        # Softmax probabilities for teacher
        soft_pred_teacher = F.softmax(logits_teacher / temperature, dim=1)
        
        # Initialize activated labels
        activated_label = torch.zeros_like(soft_pred_teacher)
        
        for i in range(soft_pred_teacher.shape[0]):
            t_label = torch.argmax(soft_pred_teacher[i])

            if t_label == ground_truth[i]:
                activated_label[i] = soft_pred_teacher[i]
            else:
                activated_label[i] = (1 - correct_prob) / (num_classes - 1) * torch.ones(num_classes, device=soft_pred_teacher.device)
                activated_label[i][ground_truth[i]] = correct_prob

    # Knowledge adaptation loss using KL Divergence
    ka_loss = (temperature ** 2) * F.kl_div(soft_pred_student.log(), activated_label, reduction='batchmean')

    # Cross-Entropy Loss (Supervised Loss)
    ce_loss = temperature * F.cross_entropy(logits_student / temperature, ground_truth)

    # Total Loss (Distillation + Supervised)
    total_loss = (1 - distil_weight) * ce_loss + distil_weight * ka_loss
    
    return total_loss