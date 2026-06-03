from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, class_mask: torch.Tensor, tuple_mask: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.clone()
    masked_logits[class_mask <= 0] = -1e9
    loss = F.cross_entropy(masked_logits.transpose(1, 2), targets, reduction="none")
    loss = loss * tuple_mask
    denom = torch.clamp(tuple_mask.sum(), min=1.0)
    return loss.sum() / denom
