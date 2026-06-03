# Local Execution Guide

## Purpose

This guide is for running the DLSO project locally in VS Code on a laptop or workstation.

## Included ready-made dataset

The repository already contains:

- `data/vscode_1000/requests.csv` with 1057 requests
- `data/vscode_1000/dataset_summary.json`

Use that first if you want a zero-setup validation run.

## Minimal commands

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Replay the included demo:

```bash
python -m dlso.cli.run_realtime \
  --config configs/vscode_realtime.yaml \
  --data-dir data/vscode_1000 \
  --labels-dir artifacts/vscode_demo/labels \
  --model-dir artifacts/vscode_demo/model \
  --out-dir artifacts/vscode_demo/replay_again
```

Run the whole pipeline from scratch:

```bash
python -m dlso.cli.run_pipeline --config configs/vscode_realtime.yaml --workspace runs/vscode_full
```

## Expected outputs

- dataset under `runs/vscode_full/data/`
- oracle labels under `runs/vscode_full/labels/`
- trained model under `runs/vscode_full/model/`
- algorithm comparison under `runs/vscode_full/eval/`
- real-time replay logs under `runs/vscode_full/realtime/`

## Real-time replay behavior

The local replay runner iterates interval by interval, applies the LSTM predictor, enforces feasibility masking, commits valid assignments, and writes per-interval metrics plus per-tuple decision logs. That mirrors the chapter’s prediction-plus-action workflow. fileciteturn5file0

## When you replace the synthetic dataset

Your real dataset directory must provide:

- `nodes.csv`
- `models.csv`
- `links.csv`
- `requests.csv`

See `docs/data_contract.md`.
