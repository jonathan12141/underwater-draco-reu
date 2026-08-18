#!/usr/bin/env python3
"""Run the final DRACo-SLAM communication experiments.

This is the main user-facing experiment script. It consolidates the experiment
orchestration that previously lived in Files 45 and 47.

Two experiment modes are provided:

``byu``
    Build one balanced HoloOcean distance schedule, run one ideal reference,
    then run the BYU distance-dependent communication model across multiple
    packet-loss seeds.

``breakpoint``
    Sweep fixed graph-delivery probabilities to determine when collaborative
    DRACo-SLAM behavior (loops/merges) and corrected self-trajectory error begin
    to degrade materially.

Every DRACo condition is launched in a separate Python process through
``collaboration_metrics.py`` so runtime monkey patches cannot leak between runs.
Final trajectory metrics always use ``trajectory_analysis.py``'s corrected TUM
self-only methodology.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import trajectory_analysis


HERE = Path(__file__).resolve().parent
COLLABORATION_SCRIPT = HERE / "collaboration_metrics.py"

DEFAULT_REPO = Path("/workspace/DRACO-SLAM2")
DEFAULT_BAG_DIR = Path("/workspace/DRACO2_Datasets/usmma_sim/bag")
DEFAULT_PICKLE_DIR = Path("/workspace/DRACO2_Datasets/usmma_sim/pickle")
DEFAULT_YAML = Path("/workspace/DRACO-SLAM2/config/param.yaml")


def require_file(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def require_dir(path: Path, label: str) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"{label} not found: {path}")
    return path


def parse_ints(text: str | Sequence[int]) -> list[int]:
    if isinstance(text, str):
        raw = [item.strip() for item in text.split(",") if item.strip()]
        values = [int(item) for item in raw]
    else:
        values = [int(item) for item in text]
    result: list[int] = []
    for value in values:
        if value not in result:
            result.append(value)
    if not result:
        raise ValueError("At least one seed/robot ID is required")
    return result


def parse_probabilities(text: str | Sequence[float]) -> list[float]:
    if isinstance(text, str):
        values = [float(item.strip()) for item in text.split(",") if item.strip()]
    else:
        values = [float(item) for item in text]
    result: list[float] = []
    for value in values:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Probability {value} is outside [0, 1]")
        if value not in result:
            result.append(value)
    if 1.0 not in result:
        result.append(1.0)
    return sorted(result, reverse=True)


def safe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def finite_mean(values: Iterable[float]) -> float:
    cleaned = [float(value) for value in values if math.isfinite(float(value))]
    return statistics.fmean(cleaned) if cleaned else math.nan


def finite_sd(values: Iterable[float]) -> float:
    cleaned = [float(value) for value in values if math.isfinite(float(value))]
    return statistics.stdev(cleaned) if len(cleaned) >= 2 else math.nan


def percent_change(value: float, baseline: float) -> float:
    if not math.isfinite(value) or not math.isfinite(baseline) or baseline == 0:
        return math.nan
    return (value - baseline) / baseline * 100.0


def percent_retained(value: float, baseline: float) -> float:
    if not math.isfinite(value) or not math.isfinite(baseline) or baseline == 0:
        return math.nan
    return value / baseline * 100.0


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _tail(path: Path, count: int = 100) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return ""
    return "\n".join(lines[-count:])


def run_logged(command: list[str], log_path: Path, label: str) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[RUN] {label}")
    print(f"      log: {log_path}")
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    if completed.returncode != 0:
        tail = _tail(log_path)
        if tail:
            print("----- failure log tail -----")
            print(tail)
            print("----------------------------")
        raise subprocess.CalledProcessError(completed.returncode, command)
    print(f"[OK ] {label}")


# ---------------------------------------------------------------------------
# Balanced HoloOcean distance schedule (from the final File 45 methodology)
# ---------------------------------------------------------------------------


def read_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    if not fields:
        raise ValueError(f"CSV has no header: {path}")
    if not rows:
        raise ValueError(f"CSV has no data rows: {path}")
    return fields, rows


def largest_remainder_allocations(
    counts: dict[str, int],
    target_total: int,
) -> dict[str, int]:
    original_total = sum(counts.values())
    if original_total <= 0:
        raise ValueError("Cannot allocate from zero rows")

    raw = {
        key: target_total * count / original_total
        for key, count in counts.items()
    }
    allocation = {key: int(math.floor(value)) for key, value in raw.items()}
    remaining = target_total - sum(allocation.values())
    ranked = sorted(
        counts,
        key=lambda key: (-(raw[key] - math.floor(raw[key])), str(key)),
    )
    for key in ranked[:remaining]:
        allocation[key] += 1
    return allocation


def construct_balanced_schedule(
    *,
    original_rows: list[dict[str, str]],
    fieldnames: list[str],
    exchange_count: int,
    schedule_seed: int,
    distance_column: str,
    group_column: str,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Construct one fixed, reproducible schedule reused for every BYU seed."""

    if exchange_count <= 0:
        raise ValueError("exchange_count must be positive")
    if distance_column not in fieldnames:
        raise ValueError(
            f"Distance column {distance_column!r} not found. Columns: {fieldnames}"
        )

    use_groups = (
        group_column in fieldnames
        and all(str(row.get(group_column, "")).strip() for row in original_rows)
    )
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    if use_groups:
        for row in original_rows:
            groups[str(row[group_column]).strip()].append(row)
    else:
        groups["__ALL__"] = list(original_rows)

    target_counts = largest_remainder_allocations(
        {key: len(rows) for key, rows in groups.items()},
        exchange_count,
    )

    rng = random.Random(schedule_seed)
    scheduled: list[dict[str, str]] = []
    replication_audit: dict[str, dict[str, Any]] = {}

    for group_key in sorted(groups, key=str):
        source_rows = groups[group_key]
        target_count = target_counts[group_key]
        quotient, remainder = divmod(target_count, len(source_rows))
        selected_indices: list[int] = []

        for index, row in enumerate(source_rows):
            for _ in range(quotient):
                scheduled.append(dict(row))
                selected_indices.append(index)

        if remainder:
            for index in rng.sample(range(len(source_rows)), remainder):
                scheduled.append(dict(source_rows[index]))
                selected_indices.append(index)

        repeats = Counter(selected_indices)
        replication_audit[group_key] = {
            "original_rows": len(source_rows),
            "scheduled_rows": target_count,
            "minimum_row_repetitions": min(repeats.values()) if repeats else 0,
            "maximum_row_repetitions": max(repeats.values()) if repeats else 0,
        }

    if len(scheduled) != exchange_count:
        raise RuntimeError(f"Schedule-size error: {len(scheduled)} != {exchange_count}")

    rng.shuffle(scheduled)
    for index, row in enumerate(scheduled):
        row["schedule_index"] = str(index)
        row["schedule_seed"] = str(schedule_seed)

    original_distances = [safe_float(row.get(distance_column)) for row in original_rows]
    scheduled_distances = [safe_float(row.get(distance_column)) for row in scheduled]
    legacy_rows = [original_rows[index % len(original_rows)] for index in range(exchange_count)]
    legacy_distances = [safe_float(row.get(distance_column)) for row in legacy_rows]

    group_name = group_column if use_groups else "__GLOBAL__"
    original_groups = Counter(
        str(row[group_column]).strip() if use_groups else "__ALL__"
        for row in original_rows
    )
    scheduled_groups = Counter(
        str(row[group_column]).strip() if use_groups else "__ALL__"
        for row in scheduled
    )

    audit = {
        "schedule_seed": schedule_seed,
        "exchange_count": exchange_count,
        "distance_column": distance_column,
        "effective_group_column": group_name,
        "original_rows": len(original_rows),
        "original_distance_min": min(original_distances),
        "original_distance_mean": finite_mean(original_distances),
        "original_distance_max": max(original_distances),
        "legacy_sequential_distance_mean": finite_mean(legacy_distances),
        "balanced_distance_min": min(scheduled_distances),
        "balanced_distance_mean": finite_mean(scheduled_distances),
        "balanced_distance_max": max(scheduled_distances),
        "original_group_counts": dict(original_groups),
        "balanced_group_counts": dict(scheduled_groups),
        "replication_by_group": replication_audit,
    }
    return scheduled, audit


def write_balanced_schedule(
    *,
    source_csv: Path,
    output_csv: Path,
    exchange_count: int = 360,
    schedule_seed: int = 4501,
    distance_column: str = "measured_distance_m",
    group_column: str = "target_distance_m",
) -> dict[str, Any]:
    source_csv = require_file(source_csv, "HoloOcean distance CSV")
    fields, rows = read_csv_rows(source_csv)
    scheduled, audit = construct_balanced_schedule(
        original_rows=rows,
        fieldnames=fields,
        exchange_count=exchange_count,
        schedule_seed=schedule_seed,
        distance_column=distance_column,
        group_column=group_column,
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_fields = list(fields)
    for extra in ("schedule_index", "schedule_seed"):
        if extra not in output_fields:
            output_fields.append(extra)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=output_fields)
        writer.writeheader()
        writer.writerows(scheduled)

    (output_csv.parent / "distance_schedule_audit.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return audit


# ---------------------------------------------------------------------------
# Shared condition runner
# ---------------------------------------------------------------------------


def condition_command(
    *,
    condition: str,
    repo: Path,
    model_csv: Path,
    bag_dir: Path,
    pickle_dir: Path,
    yaml_path: Path,
    output_dir: Path,
    mission_dir: Path,
    seed: int,
    expected_robot_ids: str,
    distance_csv: Optional[Path] = None,
    distance_column: Optional[str] = None,
    fixed_probability: Optional[float] = None,
    filter_methods: str = "Robot.receive_graph_from_neighbor",
) -> list[str]:
    command = [
        sys.executable,
        str(COLLABORATION_SCRIPT),
        "--condition", condition,
        "--repo", str(repo),
        "--model-csv", str(model_csv),
        "--bag-dir", str(bag_dir),
        "--pickle-dir", str(pickle_dir),
        "--yaml", str(yaml_path),
        "--output-dir", str(output_dir),
        "--mission-dir", str(mission_dir),
        "--seed", str(seed),
        "--expected-robot-ids", expected_robot_ids,
        "--filter-methods", filter_methods,
    ]
    if distance_csv is not None:
        command.extend(["--distance-csv", str(distance_csv)])
    if distance_column:
        command.extend(["--distance-column", distance_column])
    if fixed_probability is not None:
        command.extend(["--fixed-probability", str(fixed_probability)])
    return command


def result_dir(mission_dir: Path) -> Path:
    return mission_dir / "result_usmma"


def load_collaboration_metrics(run_dir: Path) -> dict[str, Any]:
    return read_json(run_dir / "metrics" / "collaboration_metrics.json")


def analyze_against_ideal(
    *,
    ideal_mission: Path,
    test_mission: Path,
    output_dir: Path,
    robots: Sequence[int],
    self_length: int,
    label: str,
    make_plot: bool,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    rows = trajectory_analysis.compare_conditions(
        ideal_dir=result_dir(ideal_mission),
        test_dir=result_dir(test_mission),
        robots=robots,
        self_length=self_length,
    )
    summary = trajectory_analysis.write_condition_report(
        rows=rows,
        output_dir=output_dir,
        label=label,
        make_plot=make_plot,
    )
    return rows, summary


# ---------------------------------------------------------------------------
# BYU distance-dependent multi-seed experiment
# ---------------------------------------------------------------------------


def run_byu_experiment(args: argparse.Namespace) -> int:
    repo = require_dir(args.repo, "DRACo-SLAM2 repository")
    model_csv = require_file(args.model_csv, "BYU model CSV")
    holocean_csv = require_file(args.holocean_csv, "HoloOcean distance CSV")
    bag_dir = require_dir(args.bag_dir, "DRACo bag directory")
    pickle_dir = require_dir(args.pickle_dir, "DRACo pickle directory")
    yaml_path = require_file(args.yaml_path, "DRACo YAML")
    require_file(COLLABORATION_SCRIPT, "collaboration_metrics.py")

    seeds = parse_ints(args.seeds)
    robots = parse_ints(args.robots)
    output_root = args.output_root.expanduser().resolve()
    mission_root = args.mission_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    mission_root.mkdir(parents=True, exist_ok=True)
    logs_dir = output_root / "logs"

    schedule_csv = output_root / "balanced_distance_schedule.csv"
    schedule_audit = write_balanced_schedule(
        source_csv=holocean_csv,
        output_csv=schedule_csv,
        exchange_count=args.exchange_count,
        schedule_seed=args.schedule_seed,
        distance_column=args.distance_column,
        group_column=args.group_column,
    )

    print("BYU MULTI-SEED DRACO-SLAM EXPERIMENT")
    print("=" * 76)
    print(f"Seeds: {seeds}")
    print(f"Fixed balanced schedule: {schedule_csv}")
    print(
        f"Distance mean: original={schedule_audit['original_distance_mean']:.3f}, "
        f"legacy={schedule_audit['legacy_sequential_distance_mean']:.3f}, "
        f"balanced={schedule_audit['balanced_distance_mean']:.3f}"
    )

    ideal_run = output_root / "ideal_reference"
    ideal_mission = mission_root / "ideal_reference"
    ideal_metrics_path = ideal_run / "metrics" / "collaboration_metrics.json"

    if not (args.resume and ideal_metrics_path.is_file() and result_dir(ideal_mission).is_dir()):
        run_logged(
            condition_command(
                condition="ideal",
                repo=repo,
                model_csv=model_csv,
                distance_csv=schedule_csv,
                distance_column=args.distance_column,
                bag_dir=bag_dir,
                pickle_dir=pickle_dir,
                yaml_path=yaml_path,
                output_dir=ideal_run,
                mission_dir=ideal_mission,
                seed=seeds[0],
                expected_robot_ids=args.expected_robot_ids,
                filter_methods=args.filter_methods,
            ),
            logs_dir / "ideal_reference.log",
            "ideal reference",
        )
    else:
        print("[SKIP] ideal reference already exists")

    ideal_metrics = load_collaboration_metrics(ideal_run)
    ideal_loops = safe_float(ideal_metrics.get("gcm_valid_loops_returned"))
    ideal_merges = safe_float(ideal_metrics.get("merge_slam_nonempty_calls"))

    seed_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for seed in seeds:
        run_dir = output_root / "seeds" / f"seed_{seed}"
        mission_dir = mission_root / f"seed_{seed}"
        metrics_path = run_dir / "metrics" / "collaboration_metrics.json"

        try:
            if not (args.resume and metrics_path.is_file() and result_dir(mission_dir).is_dir()):
                run_logged(
                    condition_command(
                        condition="byu",
                        repo=repo,
                        model_csv=model_csv,
                        distance_csv=schedule_csv,
                        distance_column=args.distance_column,
                        bag_dir=bag_dir,
                        pickle_dir=pickle_dir,
                        yaml_path=yaml_path,
                        output_dir=run_dir,
                        mission_dir=mission_dir,
                        seed=seed,
                        expected_robot_ids=args.expected_robot_ids,
                        filter_methods=args.filter_methods,
                    ),
                    logs_dir / f"seed_{seed}.log",
                    f"BYU seed {seed}",
                )
            else:
                print(f"[SKIP] BYU seed {seed} already exists")

            metrics = load_collaboration_metrics(run_dir)
            trajectory_rows, trajectory_summary = analyze_against_ideal(
                ideal_mission=ideal_mission,
                test_mission=mission_dir,
                output_dir=run_dir / "trajectory",
                robots=robots,
                self_length=args.self_length,
                label=f"BYU seed {seed}",
                make_plot=not args.skip_plots,
            )

            row: dict[str, Any] = {
                "seed": seed,
                "graph_delivery_rate": safe_float(metrics.get("graph_filter_delivery_rate")),
                "graph_filter_delivered": safe_float(metrics.get("graph_filter_delivered")),
                "graph_filter_dropped": safe_float(metrics.get("graph_filter_dropped")),
                "requested_keyframe_ids": safe_float(metrics.get("graph_match_requested_keyframe_ids")),
                "valid_gcm_loops": safe_float(metrics.get("gcm_valid_loops_returned")),
                "valid_loops_retained_percent": percent_retained(
                    safe_float(metrics.get("gcm_valid_loops_returned")), ideal_loops
                ),
                "nonempty_merge_calls": safe_float(metrics.get("merge_slam_nonempty_calls")),
                "merge_events_retained_percent": percent_retained(
                    safe_float(metrics.get("merge_slam_nonempty_calls")), ideal_merges
                ),
                "scan_messages": safe_float(metrics.get("receive_scan_messages")),
                "partner_trajectory_updates": safe_float(metrics.get("partner_trajectory_update_calls")),
                "ideal_team_bestfit_rmse_m": trajectory_summary["ideal_team_bestfit_rmse_m"],
                "team_bestfit_rmse_m": trajectory_summary["test_team_bestfit_rmse_m"],
                "team_bestfit_change_percent": trajectory_summary["team_bestfit_change_percent"],
                "mean_robot_bestfit_rmse_m": trajectory_summary["mean_robot_bestfit_rmse_m"],
                "mean_robot_bestfit_change_percent": trajectory_summary[
                    "mean_robot_bestfit_change_percent"
                ],
            }
            for trajectory_row in trajectory_rows:
                robot_id = int(trajectory_row["robot_id"])
                row[f"robot_{robot_id}_bestfit_change_percent"] = safe_float(
                    trajectory_row["bestfit_change_percent"]
                )
                row[f"robot_{robot_id}_test_bestfit_rmse_m"] = safe_float(
                    trajectory_row["test_bestfit_se2_xy_rmse_m"]
                )
            seed_rows.append(row)
        except Exception as exc:
            failures.append({"seed": seed, "error": f"{type(exc).__name__}: {exc}"})
            if not args.continue_on_error:
                raise
            print(f"[FAIL] seed {seed}: {exc}")

    if not seed_rows:
        raise RuntimeError("No BYU seed completed successfully")

    write_csv(output_root / "byu_seed_summary.csv", seed_rows)
    if failures:
        write_csv(output_root / "failed_runs.csv", failures)

    aggregate = {
        "n_successful_seeds": len(seed_rows),
        "delivery_rate_mean": finite_mean(row["graph_delivery_rate"] for row in seed_rows),
        "delivery_rate_sd": finite_sd(row["graph_delivery_rate"] for row in seed_rows),
        "valid_gcm_loops_mean": finite_mean(row["valid_gcm_loops"] for row in seed_rows),
        "valid_gcm_loops_sd": finite_sd(row["valid_gcm_loops"] for row in seed_rows),
        "nonempty_merge_calls_mean": finite_mean(row["nonempty_merge_calls"] for row in seed_rows),
        "nonempty_merge_calls_sd": finite_sd(row["nonempty_merge_calls"] for row in seed_rows),
        "team_rmse_mean_m": finite_mean(row["team_bestfit_rmse_m"] for row in seed_rows),
        "team_rmse_sd_m": finite_sd(row["team_bestfit_rmse_m"] for row in seed_rows),
        "trajectory_change_mean_percent": finite_mean(
            row["team_bestfit_change_percent"] for row in seed_rows
        ),
        "trajectory_change_sd_percent": finite_sd(
            row["team_bestfit_change_percent"] for row in seed_rows
        ),
        "ideal_valid_gcm_loops": ideal_loops,
        "ideal_nonempty_merge_calls": ideal_merges,
    }
    (output_root / "byu_aggregate.json").write_text(
        json.dumps(aggregate, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "FINAL BYU DISTANCE-DEPENDENT MULTI-SEED RESULTS",
        "=" * 76,
        f"Successful packet-loss seeds: {len(seed_rows)}",
        f"Seeds: {[int(row['seed']) for row in seed_rows]}",
        f"Balanced schedule seed: {args.schedule_seed}",
        f"Graph exchanges per run: {args.exchange_count}",
        "",
        "IDEAL REFERENCE",
        f"- Valid GCM loops: {ideal_loops:.0f}",
        f"- Nonempty merges: {ideal_merges:.0f}",
        "",
        "BYU AGGREGATE",
        f"- Graph delivery rate: {aggregate['delivery_rate_mean']:.3f} ± {aggregate['delivery_rate_sd']:.3f}",
        f"- Valid GCM loops: {aggregate['valid_gcm_loops_mean']:.1f} ± {aggregate['valid_gcm_loops_sd']:.1f}",
        f"- Nonempty merges: {aggregate['nonempty_merge_calls_mean']:.1f} ± {aggregate['nonempty_merge_calls_sd']:.1f}",
        f"- Team mean best-fit self-trajectory RMSE: {aggregate['team_rmse_mean_m']:.4f} ± {aggregate['team_rmse_sd_m']:.4f} m",
        f"- Team RMSE change vs ideal: {aggregate['trajectory_change_mean_percent']:+.2f}% ± {aggregate['trajectory_change_sd_percent']:.2f}%",
        "",
        "INTERPRETATION RULES",
        "- The BYU condition uses the distance-dependent model, not a fixed mean probability.",
        "- The same balanced HoloOcean distance schedule is reused for every seed.",
        "- Graph delivery, valid loops, and merge activity quantify collaboration.",
        "- Best-fit SE(2) XY RMSE uses only the local/self TUM trajectory segment.",
        "- A seed where loss outperforms ideal does not imply packet loss improves SLAM.",
        "- Default loss is applied only to Robot.receive_graph_from_neighbor.",
    ]
    (output_root / "FINAL_RESULTS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    if not args.skip_plots:
        _plot_byu(seed_rows, output_root)

    print("\n".join(lines))
    return 0


def _plot_byu(seed_rows: Sequence[dict[str, Any]], output_root: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"WARNING: plots skipped: {exc}")
        return

    seeds = [int(row["seed"]) for row in seed_rows]
    changes = [safe_float(row["mean_robot_bestfit_change_percent"]) for row in seed_rows]
    delivery = [100.0 * safe_float(row["graph_delivery_rate"]) for row in seed_rows]
    loops = [safe_float(row["valid_gcm_loops"]) for row in seed_rows]

    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    ax.axhline(0.0, linestyle="--")
    ax.plot(seeds, changes, marker="o")
    ax.set_xlabel("Packet-loss seed")
    ax.set_ylabel("Mean robot best-fit RMSE change vs ideal (%)")
    ax.set_title("Corrected trajectory degradation by packet-loss realization")
    fig.tight_layout()
    fig.savefig(output_root / "01_trajectory_change_by_seed.png", dpi=250)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(delivery, changes)
    for seed, x, y in zip(seeds, delivery, changes):
        ax.annotate(str(seed), (x, y), xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Realized graph delivery rate (%)")
    ax.set_ylabel("Mean robot best-fit RMSE change vs ideal (%)")
    ax.set_title("Graph delivery vs corrected trajectory degradation")
    fig.tight_layout()
    fig.savefig(output_root / "02_delivery_vs_trajectory_change.png", dpi=250)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.scatter(loops, changes)
    for seed, x, y in zip(seeds, loops, changes):
        ax.annotate(str(seed), (x, y), xytext=(5, 5), textcoords="offset points")
    ax.set_xlabel("Valid inter-robot GCM loops")
    ax.set_ylabel("Mean robot best-fit RMSE change vs ideal (%)")
    ax.set_title("Loop closures vs corrected trajectory degradation")
    fig.tight_layout()
    fig.savefig(output_root / "03_loops_vs_trajectory_change.png", dpi=250)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fixed-probability communication breakpoint experiment
# ---------------------------------------------------------------------------


def probability_tag(probability: float) -> str:
    return f"{probability:.3f}".replace(".", "p")


def run_breakpoint_experiment(args: argparse.Namespace) -> int:
    repo = require_dir(args.repo, "DRACo-SLAM2 repository")
    model_csv = require_file(args.model_csv, "BYU model CSV")
    bag_dir = require_dir(args.bag_dir, "DRACo bag directory")
    pickle_dir = require_dir(args.pickle_dir, "DRACo pickle directory")
    yaml_path = require_file(args.yaml_path, "DRACo YAML")
    require_file(COLLABORATION_SCRIPT, "collaboration_metrics.py")

    probabilities = parse_probabilities(args.probabilities)
    seeds = parse_ints(args.seeds)
    robots = parse_ints(args.robots)
    output_root = args.output_root.expanduser().resolve()
    mission_root = args.mission_root.expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    mission_root.mkdir(parents=True, exist_ok=True)
    logs_dir = output_root / "logs"

    print("DRACO COMMUNICATION BREAKPOINT SWEEP")
    print("=" * 76)
    print(f"Probabilities: {probabilities}")
    print(f"Seeds: {seeds}")
    print(f"Filtered methods: {args.filter_methods}")

    condition_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    ideal_mission: Optional[Path] = None

    # Run p=1 first so a corrected ideal trajectory baseline exists.
    ordered_pairs = [
        (probability, seed)
        for probability in probabilities
        for seed in seeds
    ]

    for probability, seed in ordered_pairs:
        tag = probability_tag(probability)
        run_dir = output_root / f"p_{tag}_seed_{seed}"
        mission_dir = mission_root / f"p_{tag}_seed_{seed}"
        metrics_path = run_dir / "metrics" / "collaboration_metrics.json"

        try:
            if not (args.resume and metrics_path.is_file() and result_dir(mission_dir).is_dir()):
                run_logged(
                    condition_command(
                        condition="byu",
                        repo=repo,
                        model_csv=model_csv,
                        bag_dir=bag_dir,
                        pickle_dir=pickle_dir,
                        yaml_path=yaml_path,
                        output_dir=run_dir,
                        mission_dir=mission_dir,
                        seed=seed,
                        expected_robot_ids=args.expected_robot_ids,
                        fixed_probability=probability,
                        filter_methods=args.filter_methods,
                    ),
                    logs_dir / f"p_{tag}_seed_{seed}.log",
                    f"p={probability:.3f}, seed={seed}",
                )
            else:
                print(f"[SKIP] p={probability:.3f}, seed={seed} already exists")

            if probability == 1.0 and ideal_mission is None:
                ideal_mission = mission_dir

            if ideal_mission is None:
                raise RuntimeError("Internal error: p=1 ideal baseline has not been created")

            metrics = load_collaboration_metrics(run_dir)
            trajectory_rows, trajectory_summary = analyze_against_ideal(
                ideal_mission=ideal_mission,
                test_mission=mission_dir,
                output_dir=run_dir / "trajectory",
                robots=robots,
                self_length=args.self_length,
                label=f"p={probability:.3f}, seed={seed}",
                make_plot=not args.skip_plots,
            )

            row: dict[str, Any] = {
                "requested_probability": probability,
                "seed": seed,
                "realized_delivery_rate": safe_float(metrics.get("graph_filter_delivery_rate")),
                "graph_filter_delivered": safe_float(metrics.get("graph_filter_delivered")),
                "graph_filter_dropped": safe_float(metrics.get("graph_filter_dropped")),
                "requested_keyframe_ids": safe_float(metrics.get("graph_match_requested_keyframe_ids")),
                "gcm_nonzero_calls": safe_float(metrics.get("gcm_calls_with_nonzero_output")),
                "valid_gcm_loops": safe_float(metrics.get("gcm_valid_loops_returned")),
                "nonempty_merge_calls": safe_float(metrics.get("merge_slam_nonempty_calls")),
                "merge_slam_loops": safe_float(metrics.get("merge_slam_loops")),
                "scan_messages": safe_float(metrics.get("receive_scan_messages")),
                "partner_trajectory_updates": safe_float(metrics.get("partner_trajectory_update_calls")),
                "ideal_team_bestfit_rmse_m": trajectory_summary["ideal_team_bestfit_rmse_m"],
                "team_bestfit_rmse_m": trajectory_summary["test_team_bestfit_rmse_m"],
                "team_bestfit_change_percent": trajectory_summary["team_bestfit_change_percent"],
                "mean_robot_bestfit_rmse_m": trajectory_summary["mean_robot_bestfit_rmse_m"],
                "mean_robot_bestfit_change_percent": trajectory_summary[
                    "mean_robot_bestfit_change_percent"
                ],
            }
            for trajectory_row in trajectory_rows:
                robot_id = int(trajectory_row["robot_id"])
                row[f"robot_{robot_id}_bestfit_change_percent"] = safe_float(
                    trajectory_row["bestfit_change_percent"]
                )
            condition_rows.append(row)
        except Exception as exc:
            failures.append(
                {
                    "requested_probability": probability,
                    "seed": seed,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            if not args.continue_on_error:
                raise
            print(f"[FAIL] p={probability:.3f}, seed={seed}: {exc}")

    if not condition_rows:
        raise RuntimeError("No breakpoint condition completed successfully")

    write_csv(output_root / "breakpoint_condition_results.csv", condition_rows)
    if failures:
        write_csv(output_root / "failed_runs.csv", failures)

    summaries = summarize_probabilities(condition_rows)
    write_csv(output_root / "breakpoint_probability_summary.csv", summaries)
    write_breakpoint_summary(
        output_root / "BREAKPOINT_RESULTS.txt",
        summaries=summaries,
        byu_reference_rate=args.byu_reference_rate,
        trajectory_break_percent=args.trajectory_break_percent,
        collaboration_break_percent=args.collaboration_retained_break_percent,
        filter_methods=args.filter_methods,
    )
    if not args.skip_plots:
        _plot_breakpoint(summaries, output_root, args.byu_reference_rate)

    print((output_root / "BREAKPOINT_RESULTS.txt").read_text(encoding="utf-8"))
    return 0


def summarize_probabilities(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    grouped: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[float(row["requested_probability"])].append(dict(row))

    ideal_rows = grouped.get(1.0, [])
    ideal_loops = finite_mean(safe_float(row.get("valid_gcm_loops")) for row in ideal_rows)
    ideal_merges = finite_mean(safe_float(row.get("nonempty_merge_calls")) for row in ideal_rows)

    metric_keys = [
        "realized_delivery_rate",
        "requested_keyframe_ids",
        "gcm_nonzero_calls",
        "valid_gcm_loops",
        "nonempty_merge_calls",
        "merge_slam_loops",
        "scan_messages",
        "partner_trajectory_updates",
        "team_bestfit_rmse_m",
        "team_bestfit_change_percent",
        "mean_robot_bestfit_rmse_m",
        "mean_robot_bestfit_change_percent",
    ]

    summaries: list[dict[str, Any]] = []
    for probability in sorted(grouped, reverse=True):
        group = grouped[probability]
        summary: dict[str, Any] = {
            "requested_probability": probability,
            "n_seeds": len(group),
        }
        for key in metric_keys:
            values = [safe_float(row.get(key)) for row in group]
            summary[f"{key}_mean"] = finite_mean(values)
            summary[f"{key}_sd"] = finite_sd(values)
        summary["valid_loops_retained_percent"] = percent_retained(
            safe_float(summary["valid_gcm_loops_mean"]), ideal_loops
        )
        summary["merge_events_retained_percent"] = percent_retained(
            safe_float(summary["nonempty_merge_calls_mean"]), ideal_merges
        )
        summaries.append(summary)
    return summaries


def write_breakpoint_summary(
    path: Path,
    *,
    summaries: Sequence[dict[str, Any]],
    byu_reference_rate: float,
    trajectory_break_percent: float,
    collaboration_break_percent: float,
    filter_methods: str,
) -> None:
    lines = [
        "FINAL DRACO COMMUNICATION BREAKPOINT SWEEP",
        "=" * 76,
        f"BYU mean-delivery reference: {byu_reference_rate:.3f}",
        f"Filtered methods: {filter_methods}",
        "",
        "IMPORTANT",
        "- Fixed-probability conditions are diagnostic stress tests.",
        "- The BYU reference rate is an annotation; it does not replace the distance-dependent model.",
        "- Trajectory results use corrected TUM self-only best-fit SE(2) XY RMSE.",
        "",
        "PROBABILITY SWEEP",
    ]
    for row in summaries:
        lines.append(
            f"- p={safe_float(row['requested_probability']):.3f}: "
            f"delivery={safe_float(row['realized_delivery_rate_mean']):.3f}, "
            f"valid_loops={safe_float(row['valid_gcm_loops_mean']):.1f} "
            f"({safe_float(row['valid_loops_retained_percent']):.1f}% retained), "
            f"nonempty_merges={safe_float(row['nonempty_merge_calls_mean']):.1f} "
            f"({safe_float(row['merge_events_retained_percent']):.1f}% retained), "
            f"trajectory_change={safe_float(row['team_bestfit_change_percent_mean']):+.2f}%"
        )

    collaborative = [
        row for row in summaries
        if safe_float(row.get("valid_loops_retained_percent")) <= collaboration_break_percent
    ]
    trajectory = [
        row for row in summaries
        if safe_float(row.get("team_bestfit_change_percent_mean")) >= trajectory_break_percent
    ]
    zero_loops = [
        row for row in summaries
        if safe_float(row.get("valid_gcm_loops_mean")) <= 0.0
    ]
    zero_merges = [
        row for row in summaries
        if safe_float(row.get("nonempty_merge_calls_mean")) <= 0.0
    ]

    def highest(rows: Sequence[dict[str, Any]]) -> str:
        if not rows:
            return "not reached in tested conditions"
        return f"{max(safe_float(row['requested_probability']) for row in rows):.3f}"

    lines.extend(
        [
            "",
            "OPERATIONAL BREAKPOINT REPORT",
            f"- Collaboration threshold: <= {collaboration_break_percent:.1f}% of ideal valid loops.",
            f"- Trajectory threshold: >= +{trajectory_break_percent:.1f}% corrected self RMSE.",
            f"- Highest tested probability meeting collaboration threshold: {highest(collaborative)}",
            f"- Highest tested probability with zero valid loops: {highest(zero_loops)}",
            f"- Highest tested probability with zero nonempty merges: {highest(zero_merges)}",
            f"- Highest tested probability meeting trajectory threshold: {highest(trajectory)}",
            "",
            "INTERPRETATION",
            "- Collaboration can collapse before local/self trajectory RMSE changes dramatically.",
            "- That pattern means this graph pathway is important for collaborative activity, not that DRACo is immune to acoustic loss.",
            "- Thresholds above are operational reporting choices, not universal definitions of SLAM failure.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_breakpoint(
    summaries: Sequence[dict[str, Any]],
    output_root: Path,
    byu_reference_rate: float,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"WARNING: plots skipped: {exc}")
        return

    ordered = sorted(summaries, key=lambda row: safe_float(row["requested_probability"]))
    p = [safe_float(row["requested_probability"]) for row in ordered]
    delivery = [safe_float(row["realized_delivery_rate_mean"]) for row in ordered]
    loops = [safe_float(row["valid_gcm_loops_mean"]) for row in ordered]
    merges = [safe_float(row["nonempty_merge_calls_mean"]) for row in ordered]
    trajectory_change = [
        safe_float(row["team_bestfit_change_percent_mean"]) for row in ordered
    ]

    plots = [
        (delivery, "Realized graph delivery rate", "01_delivery_probability_sweep.png"),
        (loops, "Valid GCM loops", "02_valid_loops_probability_sweep.png"),
        (merges, "Nonempty merge_slam calls", "03_merge_events_probability_sweep.png"),
        (trajectory_change, "Corrected self RMSE change vs ideal (%)", "04_trajectory_probability_sweep.png"),
    ]
    for values, ylabel, filename in plots:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(p, values, marker="o")
        ax.axvline(byu_reference_rate, linestyle=":", label="BYU mean-rate reference")
        if "change" in ylabel.lower():
            ax.axhline(0.0, linestyle="--")
        ax.set_xlabel("Requested fixed graph-delivery probability")
        ax.set_ylabel(ylabel)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_root / filename, dpi=250)
        plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--model-csv", type=Path, default=HERE / "simulation_distance_parameters.csv")
    parser.add_argument("--bag-dir", type=Path, default=DEFAULT_BAG_DIR)
    parser.add_argument("--pickle-dir", type=Path, default=DEFAULT_PICKLE_DIR)
    parser.add_argument("--yaml", dest="yaml_path", type=Path, default=DEFAULT_YAML)
    parser.add_argument("--robots", default="1,2,3")
    parser.add_argument("--expected-robot-ids", default="1,2,3")
    parser.add_argument("--self-length", type=int, default=61)
    parser.add_argument("--filter-methods", default="Robot.receive_graph_from_neighbor")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="experiment", required=True)

    byu = subparsers.add_parser("byu", help="Run the distance-dependent BYU multi-seed experiment")
    add_common_arguments(byu)
    byu.add_argument("--holocean-csv", type=Path, default=HERE / "two_robot_distance_capture.csv")
    byu.add_argument("--seeds", default="38,39,40,41,42")
    byu.add_argument("--schedule-seed", type=int, default=4501)
    byu.add_argument("--exchange-count", type=int, default=360)
    byu.add_argument("--distance-column", default="measured_distance_m")
    byu.add_argument("--group-column", default="target_distance_m")
    byu.add_argument("--output-root", type=Path, default=HERE / "results" / "byu_multiseed")
    byu.add_argument(
        "--mission-root",
        type=Path,
        default=Path("/workspace/DRACO-SLAM2/output/reu_byu_multiseed"),
    )

    breakpoint = subparsers.add_parser("breakpoint", help="Run the fixed-probability stress sweep")
    add_common_arguments(breakpoint)
    breakpoint.add_argument("--probabilities", default="1.0,0.14,0.10,0.05,0.02,0.01,0.0")
    breakpoint.add_argument("--seeds", default="38")
    breakpoint.add_argument("--byu-reference-rate", type=float, default=0.139)
    breakpoint.add_argument("--trajectory-break-percent", type=float, default=5.0)
    breakpoint.add_argument("--collaboration-retained-break-percent", type=float, default=10.0)
    breakpoint.add_argument("--output-root", type=Path, default=HERE / "results" / "breakpoint")
    breakpoint.add_argument(
        "--mission-root",
        type=Path,
        default=Path("/workspace/DRACO-SLAM2/output/reu_breakpoint"),
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.experiment == "byu":
        return run_byu_experiment(args)
    if args.experiment == "breakpoint":
        return run_breakpoint_experiment(args)
    raise RuntimeError(f"Unknown experiment: {args.experiment}")


if __name__ == "__main__":
    raise SystemExit(main())
