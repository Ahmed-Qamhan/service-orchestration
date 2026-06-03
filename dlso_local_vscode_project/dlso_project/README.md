# DLSO: Deep Learning-Based Service Orchestration

This repository contains a local Python implementation of a **Deep Learning-Based Service Orchestration (DLSO)** framework for edge-cloud networks. The project is designed for development and review in **VS Code** on a normal workstation, without requiring the Kubernetes-based testbed.

The implementation follows the thesis workflow in which a DLSO control plane makes orchestration decisions under connectivity, latency, and resource constraints. The system combines an offline optimization stage, based on MILP-generated supervision, with an online learning-based decision module using an LSTM predictor and feasibility masking.

## Repository scope

This GitHub repository is intended to store the source code and configuration files needed to reproduce the local software workflow. Large generated files are intentionally excluded from version control.

Included in the repository:

- Python source package under `src/dlso/`
- command-line entry points for local execution
- configuration files under `configs/`
- MILP-based label-generation logic
- LSTM training and inference code
- feasibility checking and masking logic
- Greedy and Random baseline methods
- local real-time replay runner
- optional FastAPI service wrappers
- VS Code launch/task configuration files, where available
- documentation files under `docs/`, where available

Excluded from the repository:

- datasets
- generated labels
- trained model checkpoints
- evaluation outputs
- replay outputs
- figures, plots, and reports
- temporary experiment folders

This keeps the repository lightweight and prevents uploading unnecessary research artifacts.

## System overview

The local DLSO workflow is organized around five stages:

1. **Scenario/data preparation**  
   Generate or load service requests, node states, model/function requirements, connectivity information, and latency constraints.

2. **Offline orchestration oracle**  
   Use the MILP-based oracle to produce high-quality orchestration decisions. These decisions are used as supervised labels for the learning module.

3. **Learning-based orchestration**  
   Train an LSTM-based predictor to approximate the MILP decision process and support faster online decision-making.

4. **Feasibility masking and decision correction**  
   Apply feasibility checks so that predicted decisions respect resource capacity, connectivity, deployment-assignment coupling, and latency constraints.

5. **Evaluation and replay**  
   Compare the proposed DLSO method against Greedy and Random baselines, then replay the scenario through a local real-time runner.

## Engineering extension

The thesis formulation defines constraints such as deployment limits, assignment coupling, latency bounds, and node resource capacity. For executable software simulation, this implementation also supports:

- `throughput_capacity_mbps` per active instance

This works together with `max_assignments_per_instance`, meaning that an active instance must satisfy both tuple-count capacity and throughput capacity before additional requests can reuse it.

## Project structure

```text
configs/                     Experiment configuration files
src/dlso/                    Main Python package
  cli/                       Command-line entry points
  core/                      Oracle, feasibility logic, baselines, metrics, orchestrator
  data/                      Data generation, loading, feature construction, datasets
  ml/                        LSTM model, loss functions, trainer, predictor loader
  runtime/                   Local real-time replay simulator
  services/                  Optional FastAPI wrappers for modular thesis functions
docs/                        Architecture and execution documentation, if available
.vscode/                     VS Code launch/tasks configuration, if available
tests/                       Unit or integration tests, if available
