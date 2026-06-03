from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import json
import time

import pandas as pd

from dlso.config import ExperimentConfig
from dlso.core.feasibility import RuntimeState
from dlso.core.metrics import compute_interval_metrics
from dlso.core.orchestrator import OnlineOrchestrator
from dlso.data.features import build_state_vector
from dlso.utils.io import ensure_dir, dump_json


@dataclass(slots=True)
class RealtimeRunSummary:
    intervals: int
    total_requests: int
    admitted_requests: int
    rejected_requests: int
    mean_total_delay_s: float
    mean_resource_utilization_pct: float
    mean_throughput_mbps: float
    peak_edge_instances: int
    peak_cloud_instances: int

def _build_ue_metrics(
    interval_requests: pd.DataFrame,
    accepted_request_ids: list[str],
    total_delay_s: float,
    interval: int,
) -> list[dict]:
    rows: list[dict] = []
    if "ue_id" not in interval_requests.columns:
        return rows

    accepted_set = set(str(x) for x in accepted_request_ids)

    req_level = (
        interval_requests.groupby(["request_id", "ue_id"], as_index=False)
        .agg(
            latency_budget_s=("latency_budget_s", "min"),
            tuple_count=("tuple_id", "count"),
            service_class=("service_class", "first"),
        )
    )

    req_level["accepted"] = req_level["request_id"].astype(str).isin(accepted_set).astype(int)

    req_level["estimated_delay_s"] = total_delay_s * (1.0 + 0.04 * (req_level["tuple_count"] - 1))

    req_level["sla_met"] = (
        (req_level["accepted"] == 1)
        & (req_level["estimated_delay_s"] <= req_level["latency_budget_s"])
    ).astype(int)

    for ue_id, sub in req_level.groupby("ue_id", sort=True):
        total_reqs = int(sub["request_id"].nunique())
        accepted_reqs = int(sub["accepted"].sum())
        sla_accepts = int(sub["sla_met"].sum())

        acceptance_ratio = sla_accepts / max(total_reqs, 1)

        accepted_sub = sub[sub["accepted"] == 1]
        if accepted_sub.empty:
            average_latency_s = float(total_delay_s)
        else:
            average_latency_s = float(accepted_sub["estimated_delay_s"].mean())

        rows.append(
            {
                "epoch": int(interval) + 1,
                "user": str(ue_id).strip().replace("UE1", "UE 1").replace("UE2", "UE 2"),
                "average_latency_s": average_latency_s,
                "acceptance_ratio": acceptance_ratio,
                "requests": total_reqs,
                "accepted_requests": accepted_reqs,
                "sla_accepted_requests": sla_accepts,
            }
        )

    return rows

def run_realtime_simulation(
    config: ExperimentConfig,
    nodes: pd.DataFrame,
    links: pd.DataFrame,
    requests: pd.DataFrame,
    candidates: pd.DataFrame,
    orchestrator: OnlineOrchestrator,
    out_dir: str | Path,
    sleep_seconds: float = 0.0,
    verbose: bool = True,
) -> RealtimeRunSummary:
    out_dir = ensure_dir(out_dir)
    state = RuntimeState(nodes=nodes, candidates=candidates, links=links, service_interval_seconds=config.service_interval_seconds)
    histories: list = []
    interval_metrics: list[dict] = []
    decision_rows: list[dict] = []
    ue_metric_rows: list[dict] = []

    for interval in sorted(requests["interval"].unique().tolist()):
        interval_requests = requests.loc[requests["interval"] == interval].copy().reset_index(drop=True)
        histories.append(build_state_vector(interval_requests, state, config.functionalities))
        window = histories[-config.sequence_length :]
        result = orchestrator.orchestrate(window, interval_requests, state)
        state.finalize_interval(release_unused_instances=config.release_unused_instances)

        metrics = compute_interval_metrics(
            interval_requests=interval_requests,
            assignments=result.assignments,
            state=state,
            throughput_divisor_seconds=config.throughput_divisor_seconds,
        )

        metric_row = asdict(metrics)
        metric_row["interval"] = interval
        metric_row["accepted_request_ids"] = result.accepted_requests
        interval_metrics.append(metric_row)

        merged = interval_requests.merge(result.assignments, on="tuple_id", how="left").fillna({"candidate_id": 0})
        if "ue_id" not in merged.columns:
            merged["ue_id"] = "UE 1"

        for _, row in merged.iterrows():
            decision_rows.append(
                {
                    "interval": int(interval),
                    "request_id": str(row["request_id"]),
                    "tuple_id": str(row["tuple_id"]),
                    "functionality": str(row["functionality"]),
                    "required_node": str(row["required_node"]),
                    "latency_budget_s": float(row["latency_budget_s"]),
                    "ue_id": str(row["ue_id"]),
                    "candidate_id": int(row["candidate_id"]),
                    "accepted": int(str(row["request_id"]) in result.accepted_requests),
                }
            )

        ue_metric_rows.extend(
            _build_ue_metrics(
                interval_requests=interval_requests,
                accepted_request_ids=result.accepted_requests,
                total_delay_s=float(metrics.total_delay_s),
                interval=int(interval),
            )
        )

        if verbose:
            print(
                f"[interval={interval:03d}] requests={interval_requests['request_id'].nunique():>3d} "
                f"admitted={metrics.admitted_requests:>3d} rejected={metrics.rejected_requests:>3d} "
                f"delay={metrics.total_delay_s:.4f}s util={metrics.resource_utilization_pct:.2f}% "
                f"throughput={metrics.throughput_mbps:.2f} Mbps"
            )
        if sleep_seconds > 0:
            time.sleep(sleep_seconds)

    metrics_df = pd.DataFrame(interval_metrics)
    decisions_df = pd.DataFrame(decision_rows)
    ue_df = pd.DataFrame(ue_metric_rows)

    metrics_df.to_csv(Path(out_dir) / "realtime_metrics.csv", index=False)
    decisions_df.to_csv(Path(out_dir) / "realtime_decisions.csv", index=False)
    if not ue_df.empty:
        ue_df.to_csv(Path(out_dir) / "ue_metrics.csv", index=False)

    with (Path(out_dir) / "realtime_events.jsonl").open("w", encoding="utf-8") as f:
        for row in interval_metrics:
            f.write(json.dumps(row) + "\n")

    summary = RealtimeRunSummary(
        intervals=int(metrics_df["interval"].nunique()),
        total_requests=int(requests["request_id"].nunique()),
        admitted_requests=int(metrics_df["admitted_requests"].sum()),
        rejected_requests=int(metrics_df["rejected_requests"].sum()),
        mean_total_delay_s=float(metrics_df["total_delay_s"].mean()),
        mean_resource_utilization_pct=float(metrics_df["resource_utilization_pct"].mean()),
        mean_throughput_mbps=float(metrics_df["throughput_mbps"].mean()),
        peak_edge_instances=int(metrics_df["active_instances_edge"].max()),
        peak_cloud_instances=int(metrics_df["active_instances_cloud"].max()),
    )
    dump_json(asdict(summary), Path(out_dir) / "realtime_summary.json")
    return summary
