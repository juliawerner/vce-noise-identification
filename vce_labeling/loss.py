"""Noise-robust losses for the noise-measurement pipeline.

The reference noise-measurement runs (which produced the >70% F1 reference
results) trained the MobileNetV3 measurement model with ``hu_loss``:
a single-task homoscedastic-uncertainty wrapper (HULoss) around a
class-balanced FocalLoss. Plain cross-entropy lets the minority (anomaly)
class accrue extreme per-sample loss, which the downstream GMM noise detector
then mistakes for label noise — over-filtering real anomalies. Focal +
effective-number class balancing keeps the per-sample loss bounded and
balanced, so the recorded noise features behave like the reference pipeline.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Class-balanced focal loss (Cui et al. effective-number reweighting).

    When ``alpha`` is a list it is interpreted as per-class sample counts and
    converted to effective-number weights; otherwise it is used directly (or
    ignored when ``None``). Returns ``(mean_loss, per_sample_loss)``.
    """

    def __init__(self, alpha=None, gamma: float = 2.0, reduction: str = "mean"):
        super().__init__()

        if isinstance(alpha, list):
            beta = 0.999
            effective_num = [1.0 - math.pow(beta, n) for n in alpha]
            weights = [(1.0 - beta) / en for en in effective_num]
            sum_weights = sum(weights)
            weights = [w / sum_weights for w in weights]  # normalize
            self.alpha = torch.tensor(weights, dtype=torch.float32)
        else:
            self.alpha = alpha

        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor):
        log_probs = F.log_softmax(inputs, dim=1)
        targets_one_hot = F.one_hot(targets, num_classes=inputs.size(1)).float()

        log_pt = torch.sum(targets_one_hot * log_probs, dim=1)
        pt = log_pt.exp().clamp(min=1e-6, max=1.0)
        focal_factor = (1 - pt).pow(self.gamma)

        ce_loss = -log_pt

        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            alpha_factor = torch.sum(targets_one_hot * alpha.unsqueeze(0), dim=1)
            loss_per_sample = alpha_factor * focal_factor * ce_loss
        else:
            loss_per_sample = focal_factor * ce_loss

        if self.reduction == "sum":
            return loss_per_sample.sum(), loss_per_sample
        return loss_per_sample.mean(), loss_per_sample


class HULoss(nn.Module):
    """Homoscedastic-uncertainty task weighting (Kendall et al.).

    For a single task this reduces to ``exp(-log_var) * loss + log_var`` with a
    learnable ``log_var``; it self-calibrates the loss scale during training.
    Expects a list of per-task scalar losses.
    """

    def __init__(self, task_num: int = 1):
        super().__init__()
        self.task_num = task_num
        self.log_vars = nn.Parameter(torch.zeros(task_num))

    def forward(self, classifier_losses) -> torch.Tensor:
        precisions = [torch.exp(-log_var) for log_var in self.log_vars]
        losses = [
            precision * cf_loss + log_var
            for precision, cf_loss, log_var in zip(
                precisions, classifier_losses, self.log_vars
            )
        ]
        return sum(losses)
