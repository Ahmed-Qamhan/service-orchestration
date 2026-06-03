from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(slots=True)
class Candidate:
    candidate_id: int
    model_id: str
    functionality: str
    node_id: str
    zone: str
    input_size_bytes: int
    compute_cycles: int
    cpu_req: float
    memory_req: float
    max_instances: int
    max_assignments_per_instance: int
    throughput_capacity_mbps: float


def build_candidates(nodes: pd.DataFrame, models: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    cid = 0
    for _, n in nodes.iterrows():
        for _, m in models.iterrows():
            rows.append(
                {
                    "candidate_id": cid,
                    "model_id": m["model_id"],
                    "functionality": m["functionality"],
                    "node_id": n["node_id"],
                    "zone": n["zone"],
                    "input_size_bytes": int(m["input_size_bytes"]),
                    "compute_cycles": int(m["compute_cycles"]),
                    "cpu_req": float(m["cpu_req"]),
                    "memory_req": float(m["memory_req"]),
                    "max_instances": int(m["max_instances_per_node"]),
                    "max_assignments_per_instance": int(m["max_assignments_per_instance"]),
                    "throughput_capacity_mbps": float(m["throughput_capacity_mbps"]),
                }
            )
            cid += 1
    return pd.DataFrame(rows)
