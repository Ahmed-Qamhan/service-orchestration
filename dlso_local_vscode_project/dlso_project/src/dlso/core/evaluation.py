from __future__ import annotations

from dataclasses import asdict

import pandas as pd

from dlso.config import ExperimentConfig
from dlso.core.baselines import run_greedy, run_random
from dlso.core.feasibility import RuntimeState
from dlso.core.metrics import compute_interval_metrics
from dlso.core.orchestrator import OnlineOrchestrator
from dlso.data.features import build_state_vector


def evaluate_algorithms(
    config: ExperimentConfig,
    nodes: pd.DataFrame,
    links: pd.DataFrame,
    requests: pd.DataFrame,
    candidates: pd.DataFrame,
    orchestrator: OnlineOrchestrator,
) -> pd.DataFrame:
    intervals = sorted(requests["interval"].unique().tolist())
    histories = []
    results: list[dict] = []

    states = {
        "DLSO": RuntimeState(nodes=nodes, candidates=candidates, links=links, service_interval_seconds=config.service_interval_seconds),
        "Greedy": RuntimeState(nodes=nodes, candidates=candidates, links=links, service_interval_seconds=config.service_interval_seconds),
        "Random": RuntimeState(nodes=nodes, candidates=candidates, links=links, service_interval_seconds=config.service_interval_seconds),
    }
    for interval in intervals:
        interval_requests = requests.loc[requests["interval"] == interval].copy().reset_index(drop=True)
        histories.append(build_state_vector(interval_requests, states["DLSO"], config.functionalities))
        window = histories[-config.sequence_length :]

        dlso_result = orchestrator.orchestrate(window, interval_requests, states["DLSO"])
        greedy_result = run_greedy(interval_requests, states["Greedy"])
        random_result = run_random(interval_requests, states["Random"], seed=config.seed + interval)

        for name, result in [("DLSO", dlso_result), ("Greedy", greedy_result), ("Random", random_result)]:
            states[name].finalize_interval(release_unused_instances=config.release_unused_instances)
            metrics = compute_interval_metrics(
                interval_requests,
                result.assignments,
                states[name],
                throughput_divisor_seconds=config.throughput_divisor_seconds,
            )
            row = asdict(metrics)
            row["algorithm"] = name
            row["interval"] = interval
            results.append(row)
    return pd.DataFrame(results)
