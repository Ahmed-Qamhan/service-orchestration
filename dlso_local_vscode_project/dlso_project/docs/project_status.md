# Project Status

## Current repository status

The repository is complete for local execution in VS Code.

## Included validated demo

Configuration:

- `configs/vscode_realtime.yaml`

Included dataset summary:

- requests: 1057
- tuples: 2635
- intervals: 96
- nodes: 4 (1 cloud, 3 edge)

Included replay summary:

- mean total delay: 0.2232 s
- mean resource utilization: 12.30 %
- mean throughput: 1745.33 Mbps
- peak active edge instances: 8
- peak active cloud instances: 0

Included algorithm comparison summary:

- DLSO mean total delay: 0.2232 s
- Greedy mean total delay: 0.1831 s
- Random mean total delay: 0.2564 s
- DLSO mean resource utilization: 12.30 %
- Greedy mean resource utilization: 14.44 %
- Random mean resource utilization: 36.77 %

## Verification done in-container

- package install
- end-to-end smoke config run
- 1000+ request config label generation
- 1000+ request config model training
- 1000+ request config evaluation export
- 1000+ request config local real-time replay export
- test suite: 3 tests passed
