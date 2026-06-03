from __future__ import annotations

import pandas as pd

from dlso.config import load_config
from dlso.core.candidates import build_candidates
from dlso.core.feasibility import RuntimeState, commit_assignment
from dlso.data.generator import generate_synthetic_trace
from dlso.data.loader import load_scenario


def test_throughput_capacity_triggers_new_instance(tmp_path):
    cfg = load_config('configs/base.yaml')
    generate_synthetic_trace(cfg, tmp_path / 'data')
    data = load_scenario(tmp_path / 'data')
    candidates = build_candidates(data.nodes, data.models)
    state = RuntimeState(nodes=data.nodes, candidates=candidates, links=data.links, service_interval_seconds=cfg.service_interval_seconds)

    interval_requests = data.requests.loc[data.requests['interval'] == 0].copy().reset_index(drop=True)
    tuple_row = interval_requests.iloc[0]
    candidate = next(c for c in state.candidates_by_functionality[str(tuple_row['functionality'])] if str(c['node_id']) == str(tuple_row['required_node']))

    state.active_instances[int(candidate['candidate_id'])] = 1
    state.current_loads[int(candidate['candidate_id'])] = 0
    state.current_throughput_mbps[int(candidate['candidate_id'])] = float(candidate['throughput_capacity_mbps']) * 0.99

    result = commit_assignment(tuple_row, candidate, state)
    assert result.feasible
    assert result.requires_new_instance
