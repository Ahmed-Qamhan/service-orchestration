# Implementation Roadmap

## Scope delivered in this package

### Phase 1: Core mathematical pipeline
- data loading and validation
- candidate construction `(model, node)`
- offline MILP oracle using HiGHS through SciPy
- trace-to-label conversion
- state and tuple feature engineering
- LSTM training with masked decoding space
- online sequential orchestration with feasibility masking

### Phase 2: Runtime system services
- AI-plane microservices: DCPF, MTF, DPF, MVF, MDF, CUF, TSF
- Orchestration-plane microservices: RCF, STF, OE, MSF
- Kubernetes manifests with resource requests/limits aligned to the thesis deployment tables

### Phase 3: Evaluation
- DLSO vs Greedy vs Random
- static and dynamic experiments
- metrics:
  - admitted requests
  - transmission delay
  - computation delay
  - resource utilization
  - throughput (Mbps)
  - active instances by zone

## Recommended integration order for your real project

1. Replace synthetic CSVs with your real traces.
2. Freeze a stable data contract in `docs/data_contract.md`.
3. Verify the MILP oracle on a small real subset.
4. Train LSTM on the oracle labels.
5. Compare DLSO vs Greedy vs Random on the same real trace split.
6. Attach the OE service to your Kubernetes control path.
7. Wire MDF to your real `kubernetes-client/python` deployment logic.

## Review checklist for Claude / Gemini / human reviewers

- Does the oracle enforce connectivity, latency, and resource constraints?
- Is the learning target generated from the oracle and not hand-crafted?
- Is online decoding feasibility-checked before commit?
- Can the whole pipeline be run from CLI?
- Are the services and YAML manifests consistent with the architecture?
- Are assumptions that extend the thesis explicitly documented?
