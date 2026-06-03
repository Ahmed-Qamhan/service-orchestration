from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DLSO_COLOR = "#d4a017"
GREEDY_COLOR = "#b14de8"
RANDOM_COLOR = "#2c8ecb"
UE1_COLOR = "#2f7fb8"
UE2_COLOR = "#f2a03d"
GRID_COLOR = "#c9c9c9"
FACE_COLOR = "#f0f0f0"
SPINE_COLOR = "#1e1e1e"

ALGO_DISPLAY = {"DLSO": "DLSO", "Greedy": "Greedy", "Random": "Random", "GR": "GR", "RD": "RD"}
ALGO_COLOR = {"DLSO": DLSO_COLOR, "Greedy": GREEDY_COLOR, "Random": RANDOM_COLOR, "GR": "#2ca02c", "RD": "#4f4f4f"}
ALGO_ORDER = ["DLSO", "Greedy", "Random"]
THESIS_BAR_ORDER = ["RD", "GR", "DLSO"] 
THESIS_BAR_COLOR = {"RD": "#4f4f4f", "GR": "#2ca02c", "DLSO": DLSO_COLOR}
    

@dataclass
class ScenarioSummary:
    scenario: str
    mode: str
    tasks: int
    summary: pd.DataFrame


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "axes.facecolor": FACE_COLOR,
            "figure.facecolor": "white",
            "axes.edgecolor": SPINE_COLOR,
            "axes.linewidth": 1.2,
            "axes.labelsize": 15,
            "axes.titlesize": 15,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.9,
            "grid.alpha": 0.9,
            "savefig.dpi": 300,
        }
    )


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def _read_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    return pd.read_csv(p)


def _prepare_eval_df(eval_df: pd.DataFrame) -> pd.DataFrame:
    needed = {
        "algorithm", "interval", "admitted_requests", "transmission_delay_s",
        "computation_delay_s", "total_delay_s", "resource_utilization_pct",
        "throughput_mbps", "active_instances_edge", "active_instances_cloud",
    }
    missing = needed - set(eval_df.columns)
    if missing:
        raise ValueError(f"evaluation.csv is missing columns: {sorted(missing)}")
    return eval_df.sort_values(["algorithm", "interval"]).reset_index(drop=True).copy()


def _prepare_summary_df(summary_df: pd.DataFrame) -> pd.DataFrame:
    needed = {
        "algorithm", "resource_utilization_pct", "throughput_mbps",
        "active_instances_edge", "active_instances_cloud",
        "transmission_delay_s", "computation_delay_s", "total_delay_s",
    }
    missing = needed - set(summary_df.columns)
    if missing:
        raise ValueError(f"evaluation_summary.csv is missing columns: {sorted(missing)}")
    out = summary_df.copy()
    out["algorithm"] = out["algorithm"].astype(str)
    return out


def _algo_color(algo: str) -> str:
    return ALGO_COLOR.get(algo, "#333333")


def _normalized_request_axis(df_alg: pd.DataFrame) -> np.ndarray:
    n = len(df_alg)
    if n == 0:
        return np.array([])
    return np.linspace(5, 100, n)


def _finish_axes(ax: plt.Axes, xlabel: str, ylabel: str, legend_loc: str = "best") -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--")
    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(1.2)
    leg = ax.legend(loc=legend_loc, frameon=True)
    if leg:
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_edgecolor(SPINE_COLOR)
        leg.get_frame().set_linewidth(1.1)


def plot_delay_curves(eval_df: pd.DataFrame, out_dir: Path) -> None:
    curve_specs = [
        ("computation_delay_s", "Computation Delay (s)", "computation_delay_curve.png"),
        ("transmission_delay_s", "Transmission Delay (s)", "transmission_delay_curve.png"),
    ]
    marker_map = {"DLSO": "+", "Greedy": "s", "Random": "s"}
    marker_face = {"DLSO": None, "Greedy": "none", "Random": "none"}

    for col, ylabel, filename in curve_specs:
        fig, ax = plt.subplots(figsize=(6.2, 6.2))
        for algo in ["DLSO", "Random", "Greedy"]:
            df_alg = eval_df.loc[eval_df["algorithm"] == algo].sort_values("interval")
            if df_alg.empty:
                continue
            x = _normalized_request_axis(df_alg)
            y = df_alg[col].clip(lower=0).cumsum().to_numpy(dtype=float)
            ax.plot(
                x, y, label=ALGO_DISPLAY[algo], color=_algo_color(algo), linewidth=1.7,
                marker=marker_map[algo], markersize=7.5, markerfacecolor=marker_face[algo],
                markeredgewidth=1.3,
            )
        ax.set_xlim(0, 100)
        _finish_axes(ax, "Number of Requests", ylabel, legend_loc="lower right")
        fig.tight_layout()
        fig.savefig(out_dir / filename, bbox_inches="tight")
        plt.close(fig)


def _read_scenario_summaries(root_dir: Path) -> list[ScenarioSummary]:
    scenarios: list[ScenarioSummary] = []
    for child in sorted(root_dir.iterdir()):
        if not child.is_dir():
            continue
        name = child.name.lower()
        if not (name.startswith("static_") or name.startswith("dynamic_")):
            continue
        summary_path = child / "evaluation_summary.csv"
        if not summary_path.exists():
            continue
        mode, tasks_str = name.split("_", 1)
        scenarios.append(ScenarioSummary(child.name, mode, int(tasks_str), _prepare_summary_df(pd.read_csv(summary_path))))
    if not scenarios:
        raise FileNotFoundError("No scenario summaries found under scenario root.")
    return scenarios


def _pivot_metric(scenarios: Iterable[ScenarioSummary], metric: str, algo_map: dict[str, str]) -> pd.DataFrame:
    rows = []
    for sc in scenarios:
        for _, row in sc.summary.iterrows():
            algo = str(row["algorithm"])
            if algo in algo_map:
                rows.append({"mode": sc.mode, "tasks": sc.tasks, "algorithm": algo_map[algo], "value": float(row[metric])})
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError(f"No data found for metric {metric}")
    return out


def plot_thesis_style_grouped_bars(scenario_root: Path, out_dir: Path, active_mode: str = "dynamic") -> None:
    scenarios = _read_scenario_summaries(scenario_root)
    tasks_order = [100, 200, 500]
    algo_map = {"Random": "RD", "Greedy": "GR", "DLSO": "DLSO"}

    for metric, ylabel, filename in [
        ("throughput_mbps", "Throughput (Mbps)", "throughput_bar_thesis_style.png"),
        ("resource_utilization_pct", "Resource Utilization (%)", "resource_utilization_bar_thesis_style.png"),
    ]:
        data = _pivot_metric(scenarios, metric, algo_map)
        fig, ax = plt.subplots(figsize=(8.4, 5.4))
        width = 0.22
        inner_gap = 0.02
        mode_gap = 0.24
        group_gap = 0.72

        xticks, xticklabels = [], []
        start = 0.0
        for tasks in tasks_order:
            static_base = start
            dynamic_base = static_base + 3 * (width + inner_gap) + mode_gap

            for mode, base in [("static", static_base), ("dynamic", dynamic_base)]:
                vals = []
                for algo in THESIS_BAR_ORDER:
                    m = data[(data["tasks"] == tasks) & (data["mode"] == mode) & (data["algorithm"] == algo)]
                    vals.append(float(m["value"].iloc[0]) if not m.empty else np.nan)
                xs = [base + i * (width + inner_gap) for i in range(3)]
                for x, y, algo in zip(xs, vals, THESIS_BAR_ORDER):
                    ax.bar(x, y, width=width, color=THESIS_BAR_COLOR[algo], label=algo if (tasks == 100 and mode == "static") else None)
                xticks.append(base + (width + inner_gap))
                xticklabels.append("Static" if mode == "static" else "Dynamic")

            ax.text((static_base + dynamic_base + 2 * (width + inner_gap)) / 2, -0.11, f"{tasks}", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=12)
            start = dynamic_base + 3 * (width + inner_gap) + group_gap

        ax.set_xticks(xticks, xticklabels)
        ax.set_xlabel("Number of Requests")
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--")
        for spine in ax.spines.values():
            spine.set_color(SPINE_COLOR)
            spine.set_linewidth(1.2)
        leg = ax.legend(loc="upper left", frameon=True)
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_edgecolor(SPINE_COLOR)
        fig.tight_layout()
        fig.savefig(out_dir / filename, bbox_inches="tight")
        plt.close(fig)

    active_rows = []
    for sc in scenarios:
        if sc.mode != active_mode:
            continue
        for _, row in sc.summary.iterrows():
            algo = str(row["algorithm"])
            if algo in {"DLSO", "Greedy", "Random"}:
                active_rows.append({"tasks": sc.tasks, "algorithm": algo, "edge": float(row["active_instances_edge"]), "cloud": float(row["active_instances_cloud"])})
    active_df = pd.DataFrame(active_rows)
    if not active_df.empty:
        fig, ax = plt.subplots(figsize=(8.2, 4.9))
        width = 0.24
        group_gap = 0.55
        xticks, xticklabels = [], []
        start = 0.0
        for tasks in tasks_order:
            subset = active_df[active_df["tasks"] == tasks]
            xs = [start + i * width for i in range(3)]
            for x, algo in zip(xs, ["DLSO", "Greedy", "Random"]):
                row = subset[subset["algorithm"] == algo]
                edge = float(row["edge"].iloc[0]) if not row.empty else np.nan
                cloud = float(row["cloud"].iloc[0]) if not row.empty else np.nan
                ax.bar(x, edge, width=width, color=_algo_color(algo), label="Edge" if (tasks == 100 and algo == "DLSO") else None)
                ax.bar(x, cloud, width=width, bottom=edge, color="#9f9f9f", label="Cloud" if (tasks == 100 and algo == "DLSO") else None)
                xticks.append(x)
                xticklabels.append(ALGO_DISPLAY[algo])
            ax.text(start + width, -0.10, f"{tasks} tasks", ha="center", va="top", transform=ax.get_xaxis_transform(), fontsize=11)
            start += 3 * width + group_gap

        ax.set_xticks(xticks, xticklabels)
        ax.set_ylabel("Active Model Instances")
        ax.grid(True, axis="y", linestyle="--")
        for spine in ax.spines.values():
            spine.set_color(SPINE_COLOR)
            spine.set_linewidth(1.2)
        leg = ax.legend(loc="upper right", frameon=True)
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_edgecolor(SPINE_COLOR)
        fig.tight_layout()
        fig.savefig(out_dir / "active_model_instances_thesis_style.png", bbox_inches="tight")
        plt.close(fig)


def plot_ue_metrics(ue_csv: Path, out_dir: Path) -> None:
    ue_df = pd.read_csv(ue_csv)
    needed = {"epoch", "user", "average_latency_s", "acceptance_ratio"}
    missing = needed - set(ue_df.columns)
    if missing:
        raise ValueError(
            f"ue_metrics.csv is missing columns: {sorted(missing)}. "
            "Expected: epoch,user,average_latency_s,acceptance_ratio"
        )

    ue_df = ue_df.copy()
    ue_df["user"] = (
        ue_df["user"]
        .astype(str)
        .str.strip()
        .str.replace("UE1", "UE 1", regex=False)
        .str.replace("UE2", "UE 2", regex=False)
    )

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 5.8), sharex=True)

    style_map = {
        "UE 1": {"color": UE1_COLOR, "marker": "o", "linestyle": "-",  "zorder": 3},
        "UE 2": {"color": UE2_COLOR, "marker": "s", "linestyle": "--", "zorder": 4},
    }

    for user in ["UE 1", "UE 2"]:
        sub = ue_df[ue_df["user"] == user].sort_values("epoch").copy()
        if sub.empty:
            continue

        sub["average_latency_s"] = sub["average_latency_s"].rolling(2, min_periods=1).mean()
        sub["acceptance_ratio"] = sub["acceptance_ratio"].rolling(2, min_periods=1).mean()

        st = style_map[user]

        axes[0].plot(
            sub["epoch"],
            sub["average_latency_s"],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=1.6,
            markersize=5.5,
            markerfacecolor="none",
            markeredgewidth=1.2,
            markevery=2,
            alpha=0.95,
            zorder=st["zorder"],
            label=user,
        )
        axes[1].plot(
            sub["epoch"],
            sub["acceptance_ratio"],
            color=st["color"],
            marker=st["marker"],
            linestyle=st["linestyle"],
            linewidth=1.6,
            markersize=5.5,
            markerfacecolor="none",
            markeredgewidth=1.2,
            markevery=2,
            alpha=0.95,
            zorder=st["zorder"],
            label=user,
        )

    axes[0].set_ylabel("Task Average Latency (s)")
    axes[1].set_ylabel("Acceptance Ratio (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.4, 1.02)

    for ax in axes:
        ax.grid(True, linestyle="-")
        for spine in ax.spines.values():
            spine.set_color(SPINE_COLOR)
            spine.set_linewidth(1.0)
        leg = ax.legend(loc="best", frameon=True)
        leg.get_frame().set_facecolor("white")
        leg.get_frame().set_edgecolor(SPINE_COLOR)

    fig.tight_layout()
    fig.savefig(out_dir / "ue_latency_acceptance_ratio.png", bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser(description="Create DLSO evaluation figures in thesis-like style.")
    parser.add_argument("--eval-csv", required=True)
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--scenario-root", default=None)
    parser.add_argument("--ue-csv", default=None)
    parser.add_argument("--active-mode", default="dynamic", choices=["static", "dynamic"])
    args = parser.parse_args()

    _apply_style()
    out_dir = _ensure_dir(args.out_dir)

    eval_df = _prepare_eval_df(_read_csv(args.eval_csv))
    _prepare_summary_df(_read_csv(args.summary_csv))

    plot_delay_curves(eval_df, out_dir)
    if args.scenario_root:
        plot_thesis_style_grouped_bars(Path(args.scenario_root), out_dir, active_mode=args.active_mode)
    if args.ue_csv:
        plot_ue_metrics(Path(args.ue_csv), out_dir)

    print(f"Figures written to: {out_dir}")


if __name__ == "__main__":
    main()
