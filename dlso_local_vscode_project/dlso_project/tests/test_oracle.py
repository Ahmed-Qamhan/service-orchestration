from __future__ import annotations

from dlso.config import load_config
from dlso.data.generator import generate_synthetic_trace
from dlso.data.loader import load_scenario
from dlso.core.oracle import solve_interval_milp


def test_oracle_smoke(tmp_path):
    config = load_config("configs/base.yaml")
    generate_synthetic_trace(config, tmp_path)
    data = load_scenario(tmp_path)
    interval_requests = data.requests.loc[data.requests["interval"] == 0].copy()
    solution = solve_interval_milp(interval_requests, data.nodes, data.links, data.models)
    assert solution.success
    assert len(solution.assignments) == len(interval_requests)
