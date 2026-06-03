from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Mapping, Any

import pandas as pd

from dlso.core.feasibility import RuntimeState, assess_candidate, commit_assignment, rollback_request


@dataclass(slots=True)
class BaselineResult:
    assignments: pd.DataFrame
    accepted_requests: list[str]


def _run_policy(interval_requests: pd.DataFrame, state: RuntimeState, chooser: Callable) -> BaselineResult:
    rows: list[dict] = []
    accepted: list[str] = []
    for request_id, req_df in interval_requests.groupby("request_id", sort=False):
        checkpoint = state.clone()
        request_rows: list[dict] = []
        feasible_request = True
        for _, tuple_row in req_df.sort_values("order_index").iterrows():
            feasible: list[tuple[Mapping[str, Any], float]] = []
            for candidate in state.candidates_by_functionality.get(str(tuple_row["functionality"]), []):
                result = assess_candidate(tuple_row, candidate, state)
                if result.feasible:
                    score = float(result.total_delay_s) + (0.15 if result.requires_new_instance else 0.0)
                    feasible.append((candidate, score))
            if not feasible:
                feasible_request = False
                break
            chosen = chooser(feasible)
            commit_assignment(tuple_row, chosen, state)
            request_rows.append({"tuple_id": tuple_row["tuple_id"], "candidate_id": int(chosen["candidate_id"]) + 1})
        if not feasible_request:
            rollback_request(checkpoint, state)
            for _, tuple_row in req_df.iterrows():
                rows.append({"tuple_id": tuple_row["tuple_id"], "candidate_id": 0})
            continue
        accepted.append(str(request_id))
        rows.extend(request_rows)
    return BaselineResult(pd.DataFrame(rows), accepted)


def run_greedy(interval_requests: pd.DataFrame, state: RuntimeState) -> BaselineResult:
    def chooser(feasible: list[tuple[Mapping[str, Any], float]]) -> Mapping[str, Any]:
        feasible.sort(key=lambda item: item[1])
        return feasible[0][0]
    return _run_policy(interval_requests, state, chooser)


def run_random(interval_requests: pd.DataFrame, state: RuntimeState, seed: int = 42) -> BaselineResult:
    rng = random.Random(seed)
    def chooser(feasible: list[tuple[Mapping[str, Any], float]]) -> Mapping[str, Any]:
        return rng.choice(feasible)[0]
    return _run_policy(interval_requests, state, chooser)
