from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dlso.config import load_config
from dlso.core.candidates import build_candidates
from dlso.core.orchestrator import OnlineOrchestrator
from dlso.data.loader import load_scenario
from dlso.data.preparation import build_training_artifacts
from dlso.ml.predict import load_model
from dlso.runtime.simulator import run_realtime_simulation
from dlso.utils.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    configure_logging()
    config = load_config(args.config)
    data = load_scenario(args.data_dir)
    assignments_path = Path(args.labels_dir) / "assignments.csv"
    model_path = Path(args.model_dir) / "model.pt"

    if not assignments_path.exists():
        raise FileNotFoundError(assignments_path)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    assignments = pd.read_csv(assignments_path)
    artifacts = build_training_artifacts(config, data.nodes, data.models, data.links, data.requests, assignments)
    model, _ = load_model(model_path)
    orchestrator = OnlineOrchestrator(
        model=model,
        functionalities=config.functionalities,
        node_ids=artifacts.node_ids,
    )
    candidates = build_candidates(data.nodes, data.models)
    summary = run_realtime_simulation(
        config=config,
        nodes=data.nodes,
        links=data.links,
        requests=data.requests,
        candidates=candidates,
        orchestrator=orchestrator,
        out_dir=args.out_dir,
        sleep_seconds=args.sleep_seconds,
        verbose=not args.quiet,
    )
    print(summary)


if __name__ == "__main__":
    main()
