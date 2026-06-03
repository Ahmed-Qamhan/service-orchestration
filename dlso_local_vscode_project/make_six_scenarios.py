from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import yaml


SCENARIOS = {
    "static_100": {
        "num_trace_intervals": 20,
        "base_per_interval": 5,
        "burst_intervals": [],
        "burst_multiplier": 1.0,
        "target_total_requests": 100,
    },
    "static_200": {
        "num_trace_intervals": 30,
        "base_per_interval": 7,
        "burst_intervals": [],
        "burst_multiplier": 1.0,
        "target_total_requests": 200,
    },
    "static_500": {
        "num_trace_intervals": 50,
        "base_per_interval": 10,
        "burst_intervals": [],
        "burst_multiplier": 1.0,
        "target_total_requests": 500,
    },
    "dynamic_100": {
        "num_trace_intervals": 20,
        "base_per_interval": 5,
        "burst_intervals": [6, 7, 8, 14, 15],
        "burst_multiplier": 1.35,
        "target_total_requests": 100,
    },
    "dynamic_200": {
        "num_trace_intervals": 30,
        "base_per_interval": 7,
        "burst_intervals": [8, 9, 10, 20, 21, 22],
        "burst_multiplier": 1.45,
        "target_total_requests": 200,
    },
    "dynamic_500": {
        "num_trace_intervals": 50,
        "base_per_interval": 10,
        "burst_intervals": [12, 13, 14, 28, 29, 30, 40, 41],
        "burst_multiplier": 1.55,
        "target_total_requests": 500,
    },
}


def _safe_rmtree(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)


def _copy_if_exists(src: Path, dst: Path) -> bool:
    if src.exists():
        shutil.copy2(src, dst)
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 6 thesis scenarios and collect evaluation summaries."
    )
    parser.add_argument("--base-config", required=True, help="Path to base YAML config")
    parser.add_argument("--project-root", required=True, help="Path to dlso_project")
    parser.add_argument("--out-root", required=True, help="Output root for scenario results")
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Delete existing scenario outputs and run workspaces before running",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Continue with remaining scenarios even if one scenario fails",
    )
    args = parser.parse_args()

    base_config = Path(args.base_config).resolve()
    project_root = Path(args.project_root).resolve()
    out_root = Path(args.out_root).resolve()

    if not base_config.exists():
        raise FileNotFoundError(f"Base config not found: {base_config}")

    main_py = project_root / "main.py"
    if not main_py.exists():
        raise FileNotFoundError(f"main.py not found: {main_py}")

    out_root.mkdir(parents=True, exist_ok=True)

    with base_config.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    failures: list[tuple[str, str]] = []

    for scenario_name, spec in SCENARIOS.items():
        print(f"\n{'=' * 80}")
        print(f"Running scenario: {scenario_name}")
        print(f"{'=' * 80}")

        scenario_cfg = deepcopy(cfg)
        scenario_cfg["num_trace_intervals"] = spec["num_trace_intervals"]
        scenario_cfg.setdefault("sample_data", {})
        scenario_cfg["sample_data"]["target_total_requests"] = spec["target_total_requests"]
        scenario_cfg["sample_data"].setdefault("request_load", {})
        scenario_cfg["sample_data"]["request_load"]["base_per_interval"] = spec["base_per_interval"]
        scenario_cfg["sample_data"]["request_load"]["burst_intervals"] = spec["burst_intervals"]
        scenario_cfg["sample_data"]["request_load"]["burst_multiplier"] = spec["burst_multiplier"]
        scenario_cfg["sample_data"]["ue_profiles"] = [
            {"ue_id": "UE 1", "weight": 0.5, "latency_scale": 0.90},
            {"ue_id": "UE 2", "weight": 0.5, "latency_scale": 1.05},
        ]

        cfg_path = out_root / f"{scenario_name}.yaml"
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(scenario_cfg, f, sort_keys=False)

        workspace = project_root / "runs" / scenario_name
        scenario_dir = out_root / scenario_name

        if args.clean:
            _safe_rmtree(workspace)
            _safe_rmtree(scenario_dir)

        scenario_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable,
            str(main_py),
            "--config",
            str(cfg_path),
            "--workspace",
            str(workspace),
        ]

        print("Command:")
        print(" ".join(f'"{x}"' if " " in x else x for x in cmd))

        try:
            subprocess.run(
                cmd,
                check=True,
                cwd=project_root,
            )
        except subprocess.CalledProcessError as e:
            msg = f"Scenario {scenario_name} failed with exit code {e.returncode}"
            print(msg)
            failures.append((scenario_name, msg))
            if not args.continue_on_error:
                raise
            continue

        eval_dir = workspace / "eval"
        realtime_dir = workspace / "realtime"

        required_files = [
            eval_dir / "evaluation.csv",
            eval_dir / "evaluation_summary.csv",
        ]
        missing = [str(p) for p in required_files if not p.exists()]
        if missing:
            msg = f"Scenario {scenario_name} completed but missing files: {missing}"
            print(msg)
            failures.append((scenario_name, msg))
            if not args.continue_on_error:
                raise FileNotFoundError(msg)
            continue

        _copy_if_exists(eval_dir / "evaluation.csv", scenario_dir / "evaluation.csv")
        _copy_if_exists(eval_dir / "evaluation_summary.csv", scenario_dir / "evaluation_summary.csv")
        _copy_if_exists(realtime_dir / "ue_metrics.csv", scenario_dir / "ue_metrics.csv")
        _copy_if_exists(realtime_dir / "realtime_metrics.csv", scenario_dir / "realtime_metrics.csv")
        _copy_if_exists(realtime_dir / "realtime_decisions.csv", scenario_dir / "realtime_decisions.csv")

        print(f"Saved outputs to: {scenario_dir}")

    print(f"\nScenario outputs written to: {out_root}")

    if failures:
        print("\nCompleted with failures:")
        for scenario_name, msg in failures:
            print(f"- {scenario_name}: {msg}")
        if not args.continue_on_error:
            raise RuntimeError("One or more scenarios failed.")
    else:
        print("\nAll scenarios completed successfully.")


if __name__ == "__main__":
    main()