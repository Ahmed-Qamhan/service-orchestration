from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil
from typing import Any, Mapping

import numpy as np
import pandas as pd


CandidateLike = Mapping[str, Any] | pd.Series


@dataclass(slots=True)
class RuntimeState:
    nodes: pd.DataFrame
    candidates: pd.DataFrame
    links: pd.DataFrame
    active_instances: dict[int, int] = field(default_factory=dict)
    current_loads: dict[int, int] = field(default_factory=dict)
    current_throughput_mbps: dict[int, float] = field(default_factory=dict)
    service_interval_seconds: float = 1.0
    node_map: dict[str, dict[str, Any]] = field(init=False)
    link_map: dict[tuple[str, str], dict[str, Any]] = field(init=False)
    candidate_map: dict[int, dict[str, Any]] = field(init=False)
    candidates_by_functionality: dict[str, list[dict[str, Any]]] = field(init=False)

    def __post_init__(self) -> None:
        self.node_map = {str(row["node_id"]): row for row in self.nodes.to_dict("records")}
        self.link_map = {(str(row["src_node"]), str(row["dst_node"])): row for row in self.links.to_dict("records")}
        candidate_records = self.candidates.to_dict("records")
        self.candidate_map = {int(row["candidate_id"]): row for row in candidate_records}
        by_func: dict[str, list[dict[str, Any]]] = {}
        for row in candidate_records:
            by_func.setdefault(str(row["functionality"]), []).append(row)
        self.candidates_by_functionality = by_func

    def clone(self) -> "RuntimeState":
        return RuntimeState(
            nodes=self.nodes.copy(),
            candidates=self.candidates.copy(),
            links=self.links.copy(),
            active_instances=dict(self.active_instances),
            current_loads=dict(self.current_loads),
            current_throughput_mbps=dict(self.current_throughput_mbps),
            service_interval_seconds=self.service_interval_seconds,
        )

    def get_candidate(self, candidate_id: int) -> dict[str, Any]:
        return self.candidate_map[int(candidate_id)]

    def finalize_interval(self, release_unused_instances: bool = True) -> None:
        next_instances: dict[int, int] = {}
        for cid in set(self.current_loads) | set(self.current_throughput_mbps):
            candidate = self.get_candidate(cid)
            count_required = int(ceil(self.current_loads.get(cid, 0) / max(1, int(candidate["max_assignments_per_instance"]))))
            throughput_required = int(
                ceil(self.current_throughput_mbps.get(cid, 0.0) / max(1e-9, float(candidate["throughput_capacity_mbps"])))
            )
            required_instances = max(count_required, throughput_required)
            if required_instances > 0:
                next_instances[cid] = required_instances
        if release_unused_instances:
            self.active_instances = next_instances
        else:
            for cid, required in next_instances.items():
                self.active_instances[cid] = max(self.active_instances.get(cid, 0), required)
        self.current_loads = {}
        self.current_throughput_mbps = {}


@dataclass(slots=True)
class FeasibilityResult:
    feasible: bool
    transmission_delay_s: float
    computation_delay_s: float
    total_delay_s: float
    requires_new_instance: bool
    reason: str = ""


def _as_mapping(candidate: CandidateLike) -> Mapping[str, Any]:
    return candidate if isinstance(candidate, Mapping) else candidate.to_dict()


def candidate_tuple_throughput_mbps(candidate: CandidateLike, service_interval_seconds: float) -> float:
    c = _as_mapping(candidate)
    return float(c["input_size_bytes"]) * 8.0 / max(service_interval_seconds, 1e-9) / 1_000_000.0


def compute_delays(required_node: str, candidate: CandidateLike, state: RuntimeState) -> tuple[float, float, float]:
    c = _as_mapping(candidate)
    link = state.link_map.get((str(required_node), str(c["node_id"])))
    if link is None or int(link["allowed"]) != 1:
        return float("inf"), float("inf"), float("inf")
    transmission = float(c["input_size_bytes"]) / float(link["bandwidth_bytes_per_s"]) + float(link["prop_delay_s"])
    node = state.node_map[str(c["node_id"])]
    computation = float(c["compute_cycles"]) / float(node["processing_rate"])
    return transmission, computation, transmission + computation


def available_node_resources(state: RuntimeState, node_id: str) -> tuple[float, float]:
    node = state.node_map[str(node_id)]
    cpu_used = 0.0
    mem_used = 0.0
    for cid, count in state.active_instances.items():
        candidate = state.get_candidate(cid)
        if str(candidate["node_id"]) == str(node_id):
            cpu_used += float(candidate["cpu_req"]) * count
            mem_used += float(candidate["memory_req"]) * count
    return float(node["cpu_capacity"]) - cpu_used, float(node["memory_capacity"]) - mem_used


def assess_candidate(tuple_row: pd.Series, candidate: CandidateLike, state: RuntimeState) -> FeasibilityResult:
    c = _as_mapping(candidate)
    if str(tuple_row["functionality"]) != str(c["functionality"]):
        return FeasibilityResult(False, np.inf, np.inf, np.inf, False, "functionality_mismatch")
    tr, cmpd, total = compute_delays(str(tuple_row["required_node"]), c, state)
    if not np.isfinite(total):
        return FeasibilityResult(False, tr, cmpd, total, False, "connectivity_blocked")
    if total > float(tuple_row["latency_budget_s"]):
        return FeasibilityResult(False, tr, cmpd, total, False, "latency_exceeded")

    cid = int(c["candidate_id"])
    current_instances = state.active_instances.get(cid, 0)
    current_load = state.current_loads.get(cid, 0)
    current_throughput = state.current_throughput_mbps.get(cid, 0.0)
    per_instance_assignments = int(c["max_assignments_per_instance"])
    per_instance_throughput = float(c["throughput_capacity_mbps"])
    tuple_throughput = candidate_tuple_throughput_mbps(c, state.service_interval_seconds)

    count_capacity = current_instances * per_instance_assignments
    throughput_capacity = current_instances * per_instance_throughput
    if current_load < count_capacity and current_throughput + tuple_throughput <= throughput_capacity + 1e-9:
        return FeasibilityResult(True, tr, cmpd, total, False, "reuse_instance")

    if current_instances >= int(c["max_instances"]):
        return FeasibilityResult(False, tr, cmpd, total, False, "instance_cap_reached")

    cpu_avail, mem_avail = available_node_resources(state, str(c["node_id"]))
    if cpu_avail + 1e-9 < float(c["cpu_req"]) or mem_avail + 1e-9 < float(c["memory_req"]):
        return FeasibilityResult(False, tr, cmpd, total, False, "node_resources_exceeded")
    return FeasibilityResult(True, tr, cmpd, total, True, "deploy_new_instance")


def build_interval_feasibility_mask(
    interval_requests: pd.DataFrame,
    candidates: pd.DataFrame,
    state: RuntimeState,
    class_count: int,
) -> np.ndarray:
    mask = np.zeros((len(interval_requests), class_count), dtype=np.float32)
    if len(interval_requests) == 0:
        return mask
    mask[:, 0] = 1.0
    for i, (_, req) in enumerate(interval_requests.iterrows()):
        for candidate in state.candidates_by_functionality.get(str(req["functionality"]), []):
            cid = int(candidate["candidate_id"])
            result = assess_candidate(req, candidate, state)
            if result.feasible:
                mask[i, cid + 1] = 1.0
    return mask


def commit_assignment(tuple_row: pd.Series, candidate: CandidateLike, state: RuntimeState) -> FeasibilityResult:
    c = _as_mapping(candidate)
    result = assess_candidate(tuple_row, c, state)
    if not result.feasible:
        return result
    cid = int(c["candidate_id"])
    if result.requires_new_instance:
        state.active_instances[cid] = state.active_instances.get(cid, 0) + 1
    state.current_loads[cid] = state.current_loads.get(cid, 0) + 1
    state.current_throughput_mbps[cid] = state.current_throughput_mbps.get(cid, 0.0) + candidate_tuple_throughput_mbps(c, state.service_interval_seconds)
    return result


def rollback_request(checkpoint: RuntimeState, state: RuntimeState) -> None:
    state.active_instances = dict(checkpoint.active_instances)
    state.current_loads = dict(checkpoint.current_loads)
    state.current_throughput_mbps = dict(checkpoint.current_throughput_mbps)


def aggregate_resource_utilization(state: RuntimeState) -> float:
    total_cpu = float(state.nodes["cpu_capacity"].sum())
    total_mem = float(state.nodes["memory_capacity"].sum())
    used_cpu = 0.0
    used_mem = 0.0
    for cid, count in state.active_instances.items():
        candidate = state.get_candidate(cid)
        used_cpu += float(candidate["cpu_req"]) * count
        used_mem += float(candidate["memory_req"]) * count
    cpu_ratio = used_cpu / max(total_cpu, 1e-9)
    mem_ratio = used_mem / max(total_mem, 1e-9)
    return 100.0 * (cpu_ratio + mem_ratio) / 2.0
