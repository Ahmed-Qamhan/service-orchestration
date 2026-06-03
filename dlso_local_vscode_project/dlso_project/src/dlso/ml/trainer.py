from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from dlso.config import ExperimentConfig
from dlso.data.dataset import OrchestrationDataset, TraceArtifacts
from dlso.ml.loss import masked_cross_entropy
from dlso.ml.model import DLSOLSTM
from dlso.utils.io import dump_json, ensure_dir


@dataclass(slots=True)
class TrainResult:
    model: DLSOLSTM
    train_indices: list[int]
    test_indices: list[int]


def train_model(config: ExperimentConfig, artifacts: TraceArtifacts, out_dir: str | Path) -> TrainResult:
    out_dir = ensure_dir(out_dir)
    torch.set_num_threads(1)
    dataset = OrchestrationDataset(artifacts, sequence_length=config.sequence_length)
    total = len(dataset)
    split = max(1, int(total * config.train_test_split))
    train_indices = list(range(split))
    test_indices = list(range(split, total)) or [split - 1]
    train_loader = DataLoader(Subset(dataset, train_indices), batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(Subset(dataset, test_indices), batch_size=config.batch_size, shuffle=False)

    state_dim = artifacts.history_vectors[0].shape[0]
    tuple_dim = artifacts.tuple_features[0].shape[1]
    num_classes = artifacts.masks[0].shape[1]
    model = DLSOLSTM(
        state_dim=state_dim,
        tuple_dim=tuple_dim,
        hidden_size=config.hidden_size,
        num_classes=num_classes,
        num_layers=config.num_lstm_layers,
        dropout=config.dropout,
    )
    optim = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    history = []
    for epoch in range(config.epochs):
        model.train()
        train_losses = []
        for batch in train_loader:
            logits = model(batch["state_seq"], batch["tuple_features"], batch["tuple_mask"])
            loss = masked_cross_entropy(logits, batch["labels"], batch["class_mask"], batch["tuple_mask"])
            optim.zero_grad()
            loss.backward()
            optim.step()
            train_losses.append(float(loss.item()))

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in test_loader:
                logits = model(batch["state_seq"], batch["tuple_features"], batch["tuple_mask"])
                loss = masked_cross_entropy(logits, batch["labels"], batch["class_mask"], batch["tuple_mask"])
                val_losses.append(float(loss.item()))
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": float(np.mean(train_losses) if train_losses else 0.0),
                "val_loss": float(np.mean(val_losses) if val_losses else 0.0),
            }
        )

    torch.save(
        {
            "state_dict": model.state_dict(),
            "state_dim": state_dim,
            "tuple_dim": tuple_dim,
            "num_classes": num_classes,
            "hidden_size": config.hidden_size,
            "num_layers": config.num_lstm_layers,
            "dropout": config.dropout,
            "node_ids": artifacts.node_ids,
        },
        Path(out_dir) / "model.pt",
    )
    dump_json(history, Path(out_dir) / "train_history.json")
    return TrainResult(model=model, train_indices=train_indices, test_indices=test_indices)
