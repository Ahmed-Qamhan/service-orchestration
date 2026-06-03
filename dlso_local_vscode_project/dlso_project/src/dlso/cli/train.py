from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dlso.config import load_config
from dlso.data.loader import load_scenario
from dlso.data.preparation import build_training_artifacts
from dlso.ml.trainer import train_model
from dlso.utils.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--labels-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    configure_logging()
    config = load_config(args.config)
    data = load_scenario(args.data_dir)
    assignments = pd.read_csv(Path(args.labels_dir) / "assignments.csv")
    artifacts = build_training_artifacts(config, data.nodes, data.models, data.links, data.requests, assignments)
    train_model(config, artifacts, args.out_dir)
    print(f"Model written to {args.out_dir}")


if __name__ == "__main__":
    main()
