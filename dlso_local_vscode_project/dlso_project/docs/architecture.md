# Architecture Mapping for the Local VS Code Implementation

## Thesis-to-code mapping

The chapter defines DLSO as a modular edge-cloud architecture with AI-plane components for data collection, preprocessing, training, validation, prediction, deployment, and update, plus orchestration-plane components for request intake, service tracking, orchestration, and model serving. fileciteturn6file1

This repository maps those roles as follows.

## AI plane

- **DCF / DCPF** → `src/dlso/data/generator.py`, `src/dlso/data/loader.py`, `src/dlso/services/dcpf.py`
- **DPPF / RDPF** → `src/dlso/data/features.py`, `src/dlso/data/preparation.py`
- **MTF** → `src/dlso/ml/trainer.py`, `src/dlso/services/mtf.py`
- **MVF** → `src/dlso/core/evaluation.py`, `src/dlso/services/mvf.py`
- **DPF** → `src/dlso/ml/predict.py`, `src/dlso/services/dpf.py`
- **MDF** → local deployment/scaling logic in `src/dlso/core/feasibility.py`, optional wrapper `src/dlso/services/mdf.py`
- **CUF** → placeholder update hook `src/dlso/services/cuf.py`
- **Template Selector** → `src/dlso/services/tsf.py`

## Orchestration plane

- **RCF** → `src/dlso/services/rcf.py`
- **STF** → `src/dlso/services/stf.py`
- **OE** → `src/dlso/core/orchestrator.py`, `src/dlso/services/oe.py`
- **MSF** → `src/dlso/services/msf.py`

## Core optimization and learning pipeline

The thesis formalizes joint admission, instance deployment, and assignment, using connectivity feasibility, latency constraints, node resource limits, and deployment-assignment coupling. fileciteturn6file1 That maps to:

- **candidate construction** → `src/dlso/core/candidates.py`
- **MILP oracle** → `src/dlso/core/oracle.py`
- **constraint checks** → `src/dlso/core/feasibility.py`
- **feature extraction** → `src/dlso/data/features.py`
- **training-artifact builder** → `src/dlso/data/preparation.py`
- **LSTM model** → `src/dlso/ml/model.py`
- **masked loss** → `src/dlso/ml/loss.py`
- **online decoding** → `src/dlso/core/orchestrator.py`
- **local real-time replay** → `src/dlso/runtime/simulator.py`

## Local execution model

This project keeps the chapter’s modular logic but runs it as a **single local software system** in VS Code:

1. generate or load a scenario
2. solve offline MILP labels interval by interval
3. train the LSTM predictor
4. run online orchestration with feasibility masking
5. export interval metrics and per-tuple decisions

No cluster is required for that path.

## Added implementation extension

The thesis explicitly limits instance count by node and model. fileciteturn6file1 This implementation adds `throughput_capacity_mbps` per active instance so that local replay can enforce a realistic service-rate bound in addition to the thesis-style assignment-count bound.
