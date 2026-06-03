from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dlso.config import load_config
from dlso.core.candidates import build_candidates
from dlso.core.evaluation import evaluate_algorithms
from dlso.core.orchestrator import OnlineOrchestrator
from dlso.data.loader import load_scenario
from dlso.data.preparation import build_training_artifacts
from dlso.ml.predict import load_model
from dlso.utils.io import ensure_dir
from dlso.utils.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    configure_logging()
    config = load_config(args.config)
    data = load_scenario(args.data_dir)
    assignments = pd.read_csv(Path(args.labels_dir) / "assignments.csv")
    artifacts = build_training_artifacts(config, data.nodes, data.models, data.links, data.requests, assignments)
    model, _ = load_model(Path(args.model_dir) / "model.pt")
    orchestrator = OnlineOrchestrator(model=model, functionalities=config.functionalities, node_ids=artifacts.node_ids)
    candidates = build_candidates(data.nodes, data.models)
    results = evaluate_algorithms(config, data.nodes, data.links, data.requests, candidates, orchestrator)
    out_dir = ensure_dir(args.out_dir)
    results.to_csv(Path(out_dir) / "evaluation.csv", index=False)
    summary = results.groupby("algorithm").mean(numeric_only=True).reset_index()
    summary.to_csv(Path(out_dir) / "evaluation_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
