from __future__ import annotations

import argparse
from pathlib import Path
import shutil

from dlso.cli.build_labels import main as build_labels_main
from dlso.cli.evaluate import main as evaluate_main
from dlso.cli.generate_data import main as generate_data_main
from dlso.cli.run_realtime import main as run_realtime_main
from dlso.cli.train import main as train_main


def _call(module_main, argv: list[str]) -> None:
    import sys
    old = sys.argv[:]
    try:
        sys.argv = argv
        module_main()
    finally:
        sys.argv = old


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end local DLSO pipeline for VS Code execution.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--reuse-data", action="store_true")
    parser.add_argument("--sleep-seconds", type=float, default=0.0)
    args = parser.parse_args()

    workspace = Path(args.workspace)
    data_dir = workspace / "data"
    labels_dir = workspace / "labels"
    model_dir = workspace / "model"
    eval_dir = workspace / "eval"
    realtime_dir = workspace / "realtime"
    workspace.mkdir(parents=True, exist_ok=True)

    if not args.reuse_data:
        if data_dir.exists():
            shutil.rmtree(data_dir)
        _call(generate_data_main, ["generate_data", "--config", args.config, "--out", str(data_dir)])
    _call(build_labels_main, ["build_labels", "--config", args.config, "--data-dir", str(data_dir), "--out-dir", str(labels_dir)])
    _call(train_main, ["train", "--config", args.config, "--data-dir", str(data_dir), "--labels-dir", str(labels_dir), "--out-dir", str(model_dir)])
    _call(evaluate_main, ["evaluate", "--config", args.config, "--data-dir", str(data_dir), "--labels-dir", str(labels_dir), "--model-dir", str(model_dir), "--out-dir", str(eval_dir)])
    _call(run_realtime_main, [
        "run_realtime",
        "--config", args.config,
        "--data-dir", str(data_dir),
        "--labels-dir", str(labels_dir),
        "--model-dir", str(model_dir),
        "--out-dir", str(realtime_dir),
        "--sleep-seconds", str(args.sleep_seconds),
    ])


if __name__ == "__main__":
    main()
