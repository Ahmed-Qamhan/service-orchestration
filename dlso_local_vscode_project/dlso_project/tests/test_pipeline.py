from __future__ import annotations

import pandas as pd

from dlso.config import load_config
from dlso.data.generator import generate_synthetic_trace
from dlso.data.loader import load_scenario
from dlso.data.preparation import build_training_artifacts
from dlso.ml.trainer import train_model


def test_training_pipeline(tmp_path):
    config = load_config("configs/base.yaml")
    generate_synthetic_trace(config, tmp_path / "data")
    data = load_scenario(tmp_path / "data")
    assignments = pd.DataFrame({"interval": data.requests["interval"], "tuple_id": data.requests["tuple_id"], "candidate_id": 0})
    artifacts = build_training_artifacts(config, data.nodes, data.models, data.links, data.requests, assignments)
    result = train_model(config, artifacts, tmp_path / "out")
    assert result.model is not None
