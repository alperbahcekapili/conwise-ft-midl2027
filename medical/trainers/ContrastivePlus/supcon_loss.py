import torch
import torch.nn as nn


class SupConLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al., 2020).

    Inputs are assumed to already be L2-normalised on the feature dim.
    """

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        device = features.device
        B = features.shape[0]

        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float().to(device)

        logits = (features @ features.T) / self.temperature
        # numerical stability
        logits = logits - logits.max(dim=1, keepdim=True)[0].detach()

        self_mask = torch.eye(B, device=device)
        pos_mask = mask * (1.0 - self_mask)
        neg_mask = 1.0 - self_mask

        exp_logits = torch.exp(logits) * neg_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-12)

        pos_count = pos_mask.sum(dim=1)
        valid = pos_count > 0
        if not valid.any():
            return torch.zeros((), device=device, dtype=features.dtype)

        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1)[valid] / pos_count[valid]
        return -mean_log_prob_pos.mean()
