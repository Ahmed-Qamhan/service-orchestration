from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(slots=True)
class ExperimentConfig:
    raw: dict[str, Any]

    @property
    def sequence_length(self) -> int:
        return int(self.raw["sequence_length"])

    @property
    def batch_size(self) -> int:
        return int(self.raw["batch_size"])

    @property
    def epochs(self) -> int:
        return int(self.raw["epochs"])

    @property
    def learning_rate(self) -> float:
        return float(self.raw["learning_rate"])

    @property
    def hidden_size(self) -> int:
        return int(self.raw["hidden_size"])

    @property
    def num_lstm_layers(self) -> int:
        return int(self.raw["num_lstm_layers"])

    @property
    def dropout(self) -> float:
        return float(self.raw["dropout"])

    @property
    def train_test_split(self) -> float:
        return float(self.raw["train_test_split"])

    @property
    def max_tuples_per_interval(self) -> int:
        return int(self.raw["max_tuples_per_interval"])

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def functionalities(self) -> list[str]:
        return list(self.raw.get("functionalities", []))

    @property
    def service_interval_seconds(self) -> float:
        return float(self.raw.get("runtime", {}).get("service_interval_seconds", 1.0))

    @property
    def release_unused_instances(self) -> bool:
        return bool(self.raw.get("runtime", {}).get("release_unused_instances", True))

    @property
    def throughput_divisor_seconds(self) -> float:
        return float(self.raw.get("runtime", {}).get("throughput_divisor_seconds", self.service_interval_seconds))


def load_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return ExperimentConfig(raw=raw)
