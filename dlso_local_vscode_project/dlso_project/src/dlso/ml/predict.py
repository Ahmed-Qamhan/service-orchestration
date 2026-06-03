from __future__ import annotations

from pathlib import Path

import torch

from dlso.ml.model import DLSOLSTM


def load_model(path: str | Path) -> tuple[DLSOLSTM, dict]:
    payload = torch.load(path, map_location="cpu")
    model = DLSOLSTM(
        state_dim=int(payload["state_dim"]),
        tuple_dim=int(payload["tuple_dim"]),
        hidden_size=int(payload["hidden_size"]),
        num_classes=int(payload["num_classes"]),
        num_layers=int(payload["num_layers"]),
        dropout=float(payload["dropout"]),
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
