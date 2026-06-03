from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from dlso.core.candidates import build_candidates
from dlso.core.feasibility import RuntimeState, candidate_tuple_throughput_mbps, compute_delays


@dataclass(slots=True)
class OracleSolution:
    admitted_requests: list[str]
    assignments: pd.DataFrame
    instance_counts: dict[int, int]
    objective_value: float
    status: int
    success: bool


def solve_interval_milp(
    interval_requests: pd.DataFrame,
    nodes: pd.DataFrame,
    links: pd.DataFrame,
    models: pd.DataFrame,
    existing_instances: dict[int, int] | None = None,
    instance_weight: float = 5e-4,
    latency_weight: float = 1e-4,
    service_interval_seconds: float = 1.0,
) -> OracleSolution:
    """Solve one orchestration interval.

    Label convention used throughout the project:
    - 0   => rejected / no assignment
    - n>0 => candidate_id = n-1
    """
    if interval_requests.empty:
        return OracleSolution([], pd.DataFrame(columns=["tuple_id", "candidate_id"]), {}, 0.0, 0, True)

    candidates = build_candidates(nodes, models)
    state = RuntimeState(
        nodes=nodes,
        candidates=candidates,
        links=links,
        active_instances=existing_instances or {},
        service_interval_seconds=service_interval_seconds,
    )

    request_ids = interval_requests["request_id"].drop_duplicates().tolist()
    tuple_rows = interval_requests.reset_index(drop=True)
    tuple_ids = tuple_rows["tuple_id"].tolist()

    feasible_pairs: list[tuple[int, int, float]] = []  # (tuple_idx, candidate_id, total_delay)
    for q_idx, (_, req) in enumerate(tuple_rows.iterrows()):
        for _, candidate in candidates.iterrows():
            if str(req["functionality"]) != str(candidate["functionality"]):
                continue
            _, _, total = compute_delays(str(req["required_node"]), candidate, state)
            if np.isfinite(total) and total <= float(req["latency_budget_s"]):
                feasible_pairs.append((q_idx, int(candidate["candidate_id"]), float(total)))

    if not feasible_pairs:
        rejected = pd.DataFrame({"tuple_id": tuple_ids, "candidate_id": [0] * len(tuple_ids)})
        return OracleSolution([], rejected, {}, 0.0, 0, True)

    a_index = {rid: i for i, rid in enumerate(request_ids)}
    y_index: dict[tuple[int, int], int] = {}
    z_index: dict[int, int] = {}
    next_idx = len(request_ids)
    for q_idx, cid, _delay in feasible_pairs:
        y_index[(q_idx, cid)] = next_idx
        next_idx += 1
    for cid in candidates["candidate_id"].tolist():
        z_index[int(cid)] = next_idx
        next_idx += 1

    num_vars = next_idx
    objective = np.zeros(num_vars, dtype=float)
    for rid, idx in a_index.items():
        objective[idx] = -1.0
    for q_idx, cid, total_delay in feasible_pairs:
        objective[y_index[(q_idx, cid)]] += latency_weight * total_delay
    for cid, idx in z_index.items():
        objective[idx] += instance_weight

    integrality = np.ones(num_vars, dtype=int)
    lb = np.zeros(num_vars, dtype=float)
    ub = np.ones(num_vars, dtype=float)
    for cid, idx in z_index.items():
        ub[idx] = float(candidates.loc[candidates["candidate_id"] == cid, "max_instances"].iloc[0])

    constraints: list[LinearConstraint] = []

    # Every tuple is assigned iff its request is admitted.
    tuple_request_ids = tuple_rows["request_id"].tolist()
    for q_idx, rid in enumerate(tuple_request_ids):
        row = np.zeros(num_vars, dtype=float)
        for tuple_idx, cid, _delay in feasible_pairs:
            if tuple_idx == q_idx:
                row[y_index[(tuple_idx, cid)]] = 1.0
        row[a_index[str(rid)]] = -1.0
        constraints.append(LinearConstraint(row, 0.0, 0.0))

    # Candidate tuple count load must be supported by deployed instance count.
    for cid in candidates["candidate_id"].tolist():
        row = np.zeros(num_vars, dtype=float)
        per_instance = int(candidates.loc[candidates["candidate_id"] == cid, "max_assignments_per_instance"].iloc[0])
        for tuple_idx, cid2, _delay in feasible_pairs:
            if cid2 == cid:
                row[y_index[(tuple_idx, cid2)]] = 1.0
        row[z_index[int(cid)]] = -float(per_instance)
        constraints.append(LinearConstraint(row, -np.inf, 0.0))

    # Candidate throughput load must be supported by deployed instance count.
    for cid in candidates["candidate_id"].tolist():
        row = np.zeros(num_vars, dtype=float)
        candidate = candidates.loc[candidates["candidate_id"] == cid].iloc[0]
        tuple_mbps = candidate_tuple_throughput_mbps(candidate, service_interval_seconds)
        per_instance_mbps = float(candidate["throughput_capacity_mbps"])
        for tuple_idx, cid2, _delay in feasible_pairs:
            if cid2 == cid:
                row[y_index[(tuple_idx, cid2)]] = tuple_mbps
        row[z_index[int(cid)]] = -per_instance_mbps
        constraints.append(LinearConstraint(row, -np.inf, 0.0))

    # Avoid unused deployments.
    for cid in candidates["candidate_id"].tolist():
        row = np.zeros(num_vars, dtype=float)
        for tuple_idx, cid2, _delay in feasible_pairs:
            if cid2 == cid:
                row[y_index[(tuple_idx, cid2)]] = 1.0
        row[z_index[int(cid)]] = -1.0
        constraints.append(LinearConstraint(row, 0.0, np.inf))

    # Node resource capacities.
    for _, node in nodes.iterrows():
        for node_cap_col, cand_req_col in (("cpu_capacity", "cpu_req"), ("memory_capacity", "memory_req")):
            row = np.zeros(num_vars, dtype=float)
            on_node = candidates.loc[candidates["node_id"] == node["node_id"]]
            for _, candidate in on_node.iterrows():
                row[z_index[int(candidate["candidate_id"])]] = float(candidate[cand_req_col])
            constraints.append(LinearConstraint(row, -np.inf, float(node[node_cap_col])))

    result = milp(
        c=objective,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"disp": False},
    )

    if result.x is None:
        rejected = pd.DataFrame({"tuple_id": tuple_ids, "candidate_id": [0] * len(tuple_ids)})
        return OracleSolution([], rejected, {}, float("nan"), int(result.status), False)

    x = result.x
    admitted = [rid for rid, idx in a_index.items() if x[idx] >= 0.5]

    assignment_rows: list[dict[str, Any]] = []
    for q_idx, tuple_id in enumerate(tuple_ids):
        chosen_class_id = 0
        for tuple_idx, cid, _delay in feasible_pairs:
            if tuple_idx == q_idx and x[y_index[(tuple_idx, cid)]] >= 0.5:
                chosen_class_id = int(cid) + 1
                break
        assignment_rows.append({"tuple_id": tuple_id, "candidate_id": chosen_class_id})

    instance_counts = {cid: int(round(x[idx])) for cid, idx in z_index.items() if int(round(x[idx])) > 0}
    return OracleSolution(
        admitted_requests=admitted,
        assignments=pd.DataFrame(assignment_rows),
        instance_counts=instance_counts,
        objective_value=float(result.fun),
        status=int(result.status),
        success=bool(result.success),
    )
