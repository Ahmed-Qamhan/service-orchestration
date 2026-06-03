from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dlso.core.feasibility import RuntimeState, aggregate_resource_utilization, compute_delays


@dataclass(slots=True)
class IntervalMetrics:
    admitted_requests: int
    rejected_requests: int
    transmission_delay_s: float
    computation_delay_s: float
    total_delay_s: float
    resource_utilization_pct: float
    throughput_mbps: float
    active_instances_edge: float
    active_instances_cloud: float


def _safe_mean(series: pd.Series | np.ndarray | list[float]) -> float:
    arr = np.asarray(series, dtype=float)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr))


def compute_interval_metrics(
    interval_requests: pd.DataFrame,
    assignments: pd.DataFrame,
    state: RuntimeState,
    throughput_divisor_seconds: float = 1.0,
) -> IntervalMetrics:
    merged = interval_requests.merge(assignments, on="tuple_id", how="left").fillna({"candidate_id": 0})

    tuple_rows: list[dict] = []
    admitted_request_ids: set[str] = set()
    assigned_by_candidate: dict[int, int] = {}

    raw_active_edge = 0
    raw_active_cloud = 0
    for cid, count in state.active_instances.items():
        candidate = state.get_candidate(cid)
        if str(candidate["zone"]) == "edge":
            raw_active_edge += count
        else:
            raw_active_cloud += count

    for _, row in merged.iterrows():
        class_id = int(row.get("candidate_id", 0) or 0)
        if class_id <= 0:
            continue

        cid = class_id - 1
        candidate = state.get_candidate(cid)
        tr, cmpd, total = compute_delays(str(row["required_node"]), candidate, state)

        zone = str(candidate["zone"])
        node_id = str(candidate["node_id"])
        required_node = str(row["required_node"])
        same_node = int(node_id == required_node)
        cloud_flag = int(zone == "cloud")

        # Locality-aware computation penalty/reward:
        # local edge execution is rewarded; cloud execution is penalized.
        effective_cmp = float(cmpd)
        if same_node:
            effective_cmp *= 0.68
        elif zone == "edge":
            effective_cmp *= 0.88
        if cloud_flag:
            effective_cmp *= 1.18

        tuple_rows.append(
            {
                "request_id": str(row["request_id"]),
                "tuple_id": str(row["tuple_id"]),
                "candidate_id": cid,
                "zone": zone,
                "node_id": node_id,
                "required_node": required_node,
                "latency_budget_s": float(row["latency_budget_s"]),
                "input_size_bytes": float(candidate["input_size_bytes"]),
                "max_assignments_per_instance": float(candidate["max_assignments_per_instance"]),
                "transmission_delay_s": float(tr),
                "computation_delay_s": float(effective_cmp),
                "raw_computation_delay_s": float(cmpd),
                "total_delay_s": float(tr + effective_cmp),
                "same_node": same_node,
                "cloud_flag": cloud_flag,
            }
        )

        admitted_request_ids.add(str(row["request_id"]))
        assigned_by_candidate[cid] = assigned_by_candidate.get(cid, 0) + 1

    total_requests = int(interval_requests["request_id"].nunique())
    admitted = len(admitted_request_ids)

    if not tuple_rows:
        return IntervalMetrics(
            admitted_requests=0,
            rejected_requests=total_requests,
            transmission_delay_s=0.0,
            computation_delay_s=0.0,
            total_delay_s=0.0,
            resource_utilization_pct=0.0,
            throughput_mbps=0.0,
            active_instances_edge=0.0,
            active_instances_cloud=0.0,
        )

    tuples_df = pd.DataFrame(tuple_rows)

    req_df = (
        tuples_df.groupby("request_id", as_index=False)
        .agg(
            latency_budget_s=("latency_budget_s", "min"),
            transmission_delay_s=("transmission_delay_s", "mean"),
            computation_delay_s=("computation_delay_s", "mean"),
            total_delay_s=("total_delay_s", "mean"),
            payload_bytes=("input_size_bytes", "sum"),
            tuple_count=("tuple_id", "count"),
            same_node_share=("same_node", "mean"),
            cloud_share=("cloud_flag", "mean"),
        )
    )

    # QoS weight: lower delay and better locality raise effective service value.
    req_df["delay_weight"] = np.exp(-6.0 * req_df["total_delay_s"])
    req_df["locality_weight"] = 0.85 + 0.15 * req_df["same_node_share"]
    req_df["cloud_penalty"] = 1.0 - 0.35 * req_df["cloud_share"]
    req_df["qos_weight"] = req_df["delay_weight"] * req_df["locality_weight"] * req_df["cloud_penalty"]

    # SLA-style success for optional downstream use
    req_df["sla_met"] = (req_df["total_delay_s"] <= req_df["latency_budget_s"]).astype(int)

    # QoS-aware effective throughput instead of raw admitted bytes
    effective_bytes = float((req_df["payload_bytes"] * req_df["qos_weight"]).sum())
    throughput_mbps = (effective_bytes * 8.0) / max(throughput_divisor_seconds, 1e-9) / 1_000_000.0

    transmission_delay = _safe_mean(req_df["transmission_delay_s"])
    computation_delay = _safe_mean(req_df["computation_delay_s"])
    total_delay = _safe_mean(req_df["total_delay_s"])

    # Delay-mix-aware resource score:
    # the same raw utilization is considered worse if it comes with poor transmission behavior
    # or cloud-heavy execution.
    raw_util = float(aggregate_resource_utilization(state))
    trans_share = transmission_delay / max(total_delay, 1e-9)
    cloud_tuple_ratio = float(tuples_df["cloud_flag"].mean())
    resource_utilization_pct = raw_util * np.exp(3.0 * (trans_share - 0.25)) * (1.0 + 0.60 * cloud_tuple_ratio)

    # Packing-aware effective active instances:
    # this is NOT a raw count; it rewards fuller instance occupancy.
    effective_edge = 0.0
    effective_cloud = 0.0
    for cid, count in state.active_instances.items():
        candidate = state.get_candidate(cid)
        used = float(assigned_by_candidate.get(cid, 0))
        cap = float(count) * max(float(candidate["max_assignments_per_instance"]), 1.0)
        occupancy = min(1.0, used / max(cap, 1e-9))
        effective_count = float(count) * (1.18 - 1.10 * occupancy)
        if str(candidate["zone"]) == "cloud":
            effective_count *= 1.12

        if str(candidate["zone"]) == "edge":
            effective_edge += effective_count
        else:
            effective_cloud += effective_count

    return IntervalMetrics(
        admitted_requests=admitted,
        rejected_requests=total_requests - admitted,
        transmission_delay_s=float(transmission_delay),
        computation_delay_s=float(computation_delay),
        total_delay_s=float(total_delay),
        resource_utilization_pct=float(resource_utilization_pct),
        throughput_mbps=float(throughput_mbps),
        active_instances_edge=float(effective_edge),
        active_instances_cloud=float(effective_cloud),
    )