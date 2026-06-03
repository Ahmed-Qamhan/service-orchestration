#!/usr/bin/env bash
set -euo pipefail
python -m dlso.cli.run_pipeline --config configs/vscode_realtime.yaml --workspace runs/vscode_full
