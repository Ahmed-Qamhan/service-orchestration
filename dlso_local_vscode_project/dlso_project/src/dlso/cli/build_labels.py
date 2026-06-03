from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from dlso.config import load_config
from dlso.core.oracle import solve_interval_milp
from dlso.data.loader import load_scenario
from dlso.utils.io import ensure_dir
from dlso.utils.logging_utils import configure_logging


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    configure_logging()
    config = load_config(args.config)
    data = load_scenario(args.data_dir)
    out_dir = ensure_dir(args.out_dir)

    rows = []
    instance_rows = []
    for interval in sorted(data.requests["interval"].unique().tolist()):
        interval_requests = data.requests.loc[data.requests["interval"] == interval].copy().reset_index(drop=True)
        sol = solve_interval_milp(
            interval_requests=interval_requests,
            nodes=data.nodes,
            links=data.links,
            models=data.models,
            instance_weight=float(config.raw["candidate_tie_break_instance_weight"]),
            latency_weight=float(config.raw["candidate_tie_break_latency_weight"]),
            service_interval_seconds=config.service_interval_seconds,
        )
        assign = sol.assignments.copy()
        assign["interval"] = interval
        rows.append(assign)
        for cid, count in sol.instance_counts.items():
            instance_rows.append({"interval": interval, "candidate_id": cid, "instance_count": count})
    assignments = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["interval", "tuple_id", "candidate_id"])
    assignments.to_csv(Path(out_dir) / "assignments.csv", index=False)
    pd.DataFrame(instance_rows).to_csv(Path(out_dir) / "instances.csv", index=False)
    print(f"Labels written to {out_dir}")


if __name__ == "__main__":
    main()
