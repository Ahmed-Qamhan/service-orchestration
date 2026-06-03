# DLSO Local Project

This repository is a complete local implementation of the thesis chapter **Deep Learning-Based Service Orchestration in Edge-Cloud Networks**. It is designed to run on a normal development machine in **VS Code**, not on the Kubernetes testbed. The implementation preserves the thesis structure: a DLSO control plane that jointly decides request admission, model-instance deployment/scaling, and functionality assignment under connectivity, latency, and resource constraints, with an offline MILP oracle and an online LSTM-based decision module using feasibility masking. fileciteturn6file1 fileciteturn5file0

The code also maps the AI-plane and orchestration-plane functions in the chapter into local modules and optional FastAPI services, including DCF/DPPF/MTF/MVF/DPF/MDF/CUF, plus RCF/STF/OE/MSF. fileciteturn6file1

## What is included

- complete Python package under `src/dlso/`
- offline MILP label generation
- LSTM training and inference
- local real-time replay runner for VS Code
- Greedy and Random baselines for comparison
- optional FastAPI service wrappers
- VS Code launch/tasks files
- ready-made synthetic dataset with **1057 requests** and **2635 tuples** in `data/vscode_1000/`
- ready-made labels, trained model, evaluation outputs, and real-time replay outputs in `artifacts/vscode_demo/`

## Engineering assumptions added for executable code

The thesis defines instance deployment limits, deployment-assignment coupling, latency constraints, and node resource limits. fileciteturn6file1 To make the system runnable as software, this implementation adds one practical extension:

- `throughput_capacity_mbps` per active instance

That extension works together with `max_assignments_per_instance`, so an instance must satisfy both the tuple-count capacity and the per-instance throughput capacity before it can reuse load.

## Quick start in VS Code

### Option A: Use the included 1057-request demo immediately

1. Open the repository folder in VS Code.
2. Create and activate a virtual environment.
3. Install the package:

```bash
python -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

4. Run the local real-time replay over the included dataset:

```bash
python -m dlso.cli.run_realtime \
  --config configs/vscode_realtime.yaml \
  --data-dir data/vscode_1000 \
  --labels-dir artifacts/vscode_demo/labels \
  --model-dir artifacts/vscode_demo/model \
  --out-dir artifacts/vscode_demo/replay_again
```

### Option B: Regenerate everything from scratch

```bash
python -m dlso.cli.run_pipeline --config configs/vscode_realtime.yaml --workspace runs/vscode_full
```

That command will:

1. generate a 1000+ request dataset
2. build MILP labels
3. train the LSTM model
4. evaluate DLSO, Greedy, and Random
5. replay the scenario through the local real-time runner

## Main folders

```text
configs/                     Experiment configs
src/dlso/                    Main package
  cli/                       Command line entry points
  core/                      Oracle, feasibility, baselines, orchestrator, metrics
  data/                      Generator, loaders, features, datasets
  ml/                        LSTM model, loss, trainer, predictor loader
  runtime/                   Local real-time replay simulator
  services/                  Optional FastAPI wrappers for thesis functions
docs/                        Architecture, data contract, local execution notes
.vscode/                     Launch and task definitions for VS Code
data/vscode_1000/            Included 1057-request synthetic dataset
artifacts/vscode_demo/       Included labels, trained model, evaluation, replay outputs
```

## Included demo outputs

- `artifacts/vscode_demo/eval/evaluation_summary.csv`
- `artifacts/vscode_demo/realtime/realtime_summary.json`
- `artifacts/vscode_demo/realtime/realtime_metrics.csv`
- `artifacts/vscode_demo/realtime/realtime_decisions.csv`

## Important notes

- This repository is a **local software implementation** of the thesis logic. It does not require Kubernetes to run.
- The optional FastAPI services are included because the thesis architecture is modular and service-oriented. They are not required for local execution. fileciteturn6file1
- The included dataset is synthetic. It is suitable for code validation, reproducible experiments, and reviewer inspection. It is not a claim of real telecom traffic.
- The current predictor learns from MILP-generated supervision exactly as described in the chapter’s two-stage workflow. fileciteturn6file1

## Recommended reviewer path

1. Read `docs/architecture.md`
2. Read `docs/local_execution.md`
3. Run `python -m dlso.cli.run_realtime ...` on the included dataset
4. Inspect `artifacts/vscode_demo/eval/` and `artifacts/vscode_demo/realtime/`
5. Read the tests in `tests/`
