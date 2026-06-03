from __future__ import annotations

import torch
from torch import nn


class DLSOLSTM(nn.Module):
    def __init__(self, state_dim: int, tuple_dim: int, hidden_size: int, num_classes: int, num_layers: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=state_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + tuple_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, state_seq: torch.Tensor, tuple_features: torch.Tensor, tuple_mask: torch.Tensor) -> torch.Tensor:
        _, (hidden, _) = self.lstm(state_seq)
        context = hidden[-1]
        expanded = context.unsqueeze(1).expand(-1, tuple_features.size(1), -1)
        logits = self.head(torch.cat([expanded, tuple_features], dim=-1))
        logits = logits * tuple_mask.unsqueeze(-1) + (1.0 - tuple_mask.unsqueeze(-1)) * 0.0
        return logits
