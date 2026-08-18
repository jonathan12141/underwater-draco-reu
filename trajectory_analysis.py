#!/usr/bin/env python3
"""Corrected trajectory analysis for the DRACo-SLAM communication experiments.

This module consolidates the useful parts of Files 43, 48, and 54 while using
only the final corrected trajectory methodology.

Important correction
--------------------
DRACo exports TUM-format rows::

    timestamp tx ty tz qx qy qz qw

Earlier exploratory scripts treated the first numeric columns as ``x, y, theta``.
The final analysis instead parses the TUM format explicitly and evaluates only
the robot's local/self segment (the first ``self_length`` rows). Rows appended
for partner trajectories are audited separately and are never included in the
reported self-localization RMSE.

Primary metric
--------------
Best-fit rigid SE(2) XY RMSE (rotation + translation, no scale) between the
robot's estimated self trajectory and ground truth.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np


@dataclass
class TUMTrajectory:
    path: Path
    timestamp: np.ndarray
    xyz: np.ndarray
    yaw: np.ndarray

    @property
    def xy(self) -> np.ndarray:
        return self.xyz[:, :2]

    def head(self, count: int) -> "TUMTrajectory":
        if len(self.timestamp) < count:
            raise ValueError(f"{self.path}: only {len(self.timestamp)} poses; need {count}")
        return TUMTrajectory(
            path=self.path,
            timestamp=self.timestamp[:count].copy(),
            xyz=self.xyz[:count].copy(),
            yaw=self.yaw[:count].copy(),
        )


@dataclass
class AlignmentResult:
    aligned_xy: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    rotation_radians: float


@dataclass
class SelfTrajectoryMetrics:
    start_aligned_xy_rmse_m: float
    bestfit_se2_xy_rmse_m: float
    bestfit_heading_rmse_deg: float
    matched_poses: int


def parse_int_list(text: str | Sequence[int]) -> list[int]:
    if isinstance(text, str):
        values = [int(item.strip()) for item in text.split(",") if item.strip()]
    else:
        values = [int(item) for item in text]
    result: list[int] = []
    for value in values:
        if value not in result:
            result.append(value)
    if not result:
        raise ValueError("At least one integer is required")
    return result


def wrap_angle(value: np.ndarray | float) -> np.ndarray | float:
    return (value + np.pi) % (2.0 * np.pi) - np.pi


def quaternion_to_yaw(qx: float, qy: float, qz: float, qw: float) -> float:
    return math.atan2(
        2.0 * (qw * qz + qx * qy),
        1.0 - 2.0 * (qy * qy + qz * qz),
    )


def read_tum(path: Path) -> TUMTrajectory:
    """Read a DRACo TUM trajectory without making assumptions about row count."""

    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)

    timestamps: list[float] = []
    xyz: list[list[float]] = []
    yaw: list[float] = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip() or raw.lstrip().startswith("#"):
                continue

            values: list[float] = []
            for token in raw.replace(",", " ").split():
                try:
                    value = float(token)
                except ValueError:
                    continue
                if math.isfinite(value):
                    values.append(value)

            if len(values) < 8:
                raise ValueError(
                    f"{path}:{line_number}: expected TUM row with >=8 numeric values; "
                    f"found {len(values)}"
                )

            timestamp, tx, ty, tz, qx, qy, qz, qw = values[:8]
            timestamps.append(timestamp)
            xyz.append([tx, ty, tz])
            yaw.append(quaternion_to_yaw(qx, qy, qz, qw))

    if not timestamps:
        raise ValueError(f"No TUM trajectory rows found in {path}")

    return TUMTrajectory(
        path=path,
        timestamp=np.asarray(timestamps, dtype=float),
        xyz=np.asarray(xyz, dtype=float),
        yaw=np.asarray(yaw, dtype=float),
    )


def start_align(
    estimate_xy: np.ndarray,
    estimate_yaw: np.ndarray,
    ground_truth_xy: np.ndarray,
    ground_truth_yaw: np.ndarray,
) -> AlignmentResult:
    """Align using the initial ground-truth position and heading."""

    angle = float(wrap_angle(ground_truth_yaw[0] - estimate_yaw[0]))
    c, s = math.cos(angle), math.sin(angle)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    translation = ground_truth_xy[0] - rotation @ estimate_xy[0]
    aligned = (rotation @ estimate_xy.T).T + translation
    return AlignmentResult(aligned, rotation, translation, angle)


def bestfit_se2_align(
    estimate_xy: np.ndarray,
    ground_truth_xy: np.ndarray,
) -> AlignmentResult:
    """Rigid 2D best-fit alignment with rotation/translation and no scaling."""

    if estimate_xy.shape != ground_truth_xy.shape:
        raise ValueError(
            f"Trajectory shapes must match for final self analysis: "
            f"{estimate_xy.shape} vs {ground_truth_xy.shape}"
        )
    if len(estimate_xy) < 2:
        raise ValueError("At least two poses are required for SE(2) alignment")

    estimate_center = estimate_xy.mean(axis=0)
    truth_center = ground_truth_xy.mean(axis=0)
    x = estimate_xy - estimate_center
    y = ground_truth_xy - truth_center
    h = x.T @ y
    u, _, vt = np.linalg.svd(h)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1, :] *= -1
        rotation = vt.T @ u.T

    translation = truth_center - rotation @ estimate_center
    aligned = (rotation @ estimate_xy.T).T + translation
    angle = math.atan2(rotation[1, 0], rotation[0, 0])
    return AlignmentResult(aligned, rotation, translation, angle)


def xy_rmse(aligned_xy: np.ndarray, ground_truth_xy: np.ndarray) -> float:
    error = np.linalg.norm(aligned_xy - ground_truth_xy, axis=1)
    return float(np.sqrt(np.mean(error ** 2)))


def percent_change(value: float, baseline: float) -> float:
    if not math.isfinite(value) or not math.isfinite(baseline) or baseline == 0:
        return math.nan
    return (value - baseline) / baseline * 100.0


def compute_self_metrics(
    estimate_path: Path,
    ground_truth_path: Path,
    *,
    self_length: int,
) -> SelfTrajectoryMetrics:
    """Compute corrected metrics using only the local/self trajectory segment."""

    estimate = read_tum(estimate_path).head(self_length)
    truth = read_tum(ground_truth_path).head(self_length)

    start = start_align(estimate.xy, estimate.yaw, truth.xy, truth.yaw)
    best = bestfit_se2_align(estimate.xy, truth.xy)

    aligned_yaw = wrap_angle(estimate.yaw + best.rotation_radians)
    heading_error = wrap_angle(aligned_yaw - truth.yaw)
    heading_rmse_deg = float(
        np.degrees(np.sqrt(np.mean(np.asarray(heading_error) ** 2)))
    )

    return SelfTrajectoryMetrics(
        start_aligned_xy_rmse_m=xy_rmse(start.aligned_xy, truth.xy),
        bestfit_se2_xy_rmse_m=xy_rmse(best.aligned_xy, truth.xy),
        bestfit_heading_rmse_deg=heading_rmse_deg,
        matched_poses=self_length,
    )


def audit_export_tail(
    estimate_path: Path,
    *,
    self_length: int,
    zero_tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Audit rows appended after the self trajectory without using them as RMSE data."""

    trajectory = read_tum(estimate_path)
    total_rows = len(trajectory.timestamp)
    tail_xyz = trajectory.xyz[self_length:]
    if len(tail_xyz):
        zero_mask = np.all(np.abs(tail_xyz) <= zero_tolerance, axis=1)
        zero_rows = int(zero_mask.sum())
        zero_fraction = zero_rows / len(tail_xyz)
    else:
        zero_rows = 0
        zero_fraction = math.nan

    return {
        "estimate_total_rows": total_rows,
        "self_length": self_length,
        "partner_tail_rows": len(tail_xyz),
        "partner_tail_zero_rows": zero_rows,
        "partner_tail_zero_fraction": zero_fraction,
    }


def resolve_result_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.name == "result_usmma" and path.is_dir():
        return path
    candidate = path / "result_usmma"
    if candidate.is_dir():
        return candidate
    if path.is_dir() and any(path.glob("usmma_*_self.txt")):
        return path
    raise FileNotFoundError(f"Could not find result_usmma under {path}")


def compare_conditions(
    *,
    ideal_dir: Path,
    test_dir: Path,
    robots: Sequence[int] = (1, 2, 3),
    self_length: int = 61,
    zero_tolerance: float = 1e-10,
) -> list[dict[str, Any]]:
    """Compare one test condition against the ideal reference robot by robot."""

    ideal_dir = resolve_result_dir(ideal_dir)
    test_dir = resolve_result_dir(test_dir)
    rows: list[dict[str, Any]] = []

    for robot_id in robots:
        ideal_est_path = ideal_dir / f"usmma_{robot_id}_self.txt"
        ideal_gt_path = ideal_dir / f"usmma_{robot_id}_self_gt.txt"
        test_est_path = test_dir / f"usmma_{robot_id}_self.txt"
        test_gt_path = test_dir / f"usmma_{robot_id}_self_gt.txt"

        ideal_metrics = compute_self_metrics(
            ideal_est_path, ideal_gt_path, self_length=self_length
        )
        test_metrics = compute_self_metrics(
            test_est_path, test_gt_path, self_length=self_length
        )
        test_audit = audit_export_tail(
            test_est_path,
            self_length=self_length,
            zero_tolerance=zero_tolerance,
        )

        ideal_truth = read_tum(ideal_gt_path).head(self_length)
        test_truth = read_tum(test_gt_path).head(self_length)
        gt_max_xy_difference = float(
            np.max(np.abs(test_truth.xy - ideal_truth.xy))
        )

        rows.append(
            {
                "robot_id": robot_id,
                "matched_self_poses": self_length,
                "gt_max_xy_difference_vs_ideal_m": gt_max_xy_difference,
                "ideal_start_aligned_xy_rmse_m": ideal_metrics.start_aligned_xy_rmse_m,
                "test_start_aligned_xy_rmse_m": test_metrics.start_aligned_xy_rmse_m,
                "start_aligned_change_percent": percent_change(
                    test_metrics.start_aligned_xy_rmse_m,
                    ideal_metrics.start_aligned_xy_rmse_m,
                ),
                "ideal_bestfit_se2_xy_rmse_m": ideal_metrics.bestfit_se2_xy_rmse_m,
                "test_bestfit_se2_xy_rmse_m": test_metrics.bestfit_se2_xy_rmse_m,
                "bestfit_change_percent": percent_change(
                    test_metrics.bestfit_se2_xy_rmse_m,
                    ideal_metrics.bestfit_se2_xy_rmse_m,
                ),
                "ideal_heading_rmse_deg": ideal_metrics.bestfit_heading_rmse_deg,
                "test_heading_rmse_deg": test_metrics.bestfit_heading_rmse_deg,
                **test_audit,
            }
        )

    return rows


def finite_mean(values: Iterable[float]) -> float:
    cleaned = [float(value) for value in values if math.isfinite(float(value))]
    return statistics.fmean(cleaned) if cleaned else math.nan


def finite_sd(values: Iterable[float]) -> float:
    cleaned = [float(value) for value in values if math.isfinite(float(value))]
    return statistics.stdev(cleaned) if len(cleaned) >= 2 else math.nan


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


def write_condition_report(
    *,
    rows: Sequence[dict[str, Any]],
    output_dir: Path,
    label: str,
    make_plot: bool = True,
) -> dict[str, float]:
    """Write a concise CSV/text report for one ideal-vs-test comparison."""

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "trajectory_metrics.csv", rows)

    changes = [float(row["bestfit_change_percent"]) for row in rows]
    ideal_rmse = [float(row["ideal_bestfit_se2_xy_rmse_m"]) for row in rows]
    test_rmse = [float(row["test_bestfit_se2_xy_rmse_m"]) for row in rows]
    ideal_team_rmse = finite_mean(ideal_rmse)
    test_team_rmse = finite_mean(test_rmse)
    team_change_percent = percent_change(test_team_rmse, ideal_team_rmse)
    tail_rows = sum(int(row["partner_tail_rows"]) for row in rows)
    zero_rows = sum(int(row["partner_tail_zero_rows"]) for row in rows)
    zero_fraction = zero_rows / tail_rows if tail_rows else math.nan

    summary = {
        "ideal_team_bestfit_rmse_m": ideal_team_rmse,
        "test_team_bestfit_rmse_m": test_team_rmse,
        "team_bestfit_change_percent": team_change_percent,
        # Secondary diagnostics retained for transparency.  The primary
        # experiment-level percentage is computed from the team mean RMSE
        # values above, rather than averaging robot-specific percentages.
        "mean_robot_bestfit_rmse_m": test_team_rmse,
        "mean_robot_bestfit_change_percent": finite_mean(changes),
        "robot_change_sd_percent": finite_sd(changes),
        "total_partner_tail_rows": float(tail_rows),
        "total_partner_tail_zero_rows": float(zero_rows),
        "partner_tail_zero_fraction": zero_fraction,
    }
    (output_dir / "trajectory_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        f"CORRECTED DRACO TRAJECTORY ANALYSIS: {label}",
        "=" * 76,
        "Parser: TUM timestamp tx ty tz qx qy qz qw",
        f"Self-only segment length: {rows[0]['matched_self_poses'] if rows else 'n/a'}",
        "",
        "ROBOT RESULTS",
    ]
    for row in rows:
        lines.append(
            f"- Robot {row['robot_id']}: "
            f"ideal={float(row['ideal_bestfit_se2_xy_rmse_m']):.4f} m, "
            f"test={float(row['test_bestfit_se2_xy_rmse_m']):.4f} m, "
            f"change={float(row['bestfit_change_percent']):+.2f}%, "
            f"tail_rows={row['partner_tail_rows']}"
        )
    lines.extend(
        [
            "",
            "OVERALL",
            f"- Team mean best-fit RMSE: {summary['ideal_team_bestfit_rmse_m']:.4f} m ideal -> {summary['test_team_bestfit_rmse_m']:.4f} m test",
            f"- Team RMSE change vs ideal: {summary['team_bestfit_change_percent']:+.2f}%",
            f"- Mean of robot-specific percentage changes (secondary): {summary['mean_robot_bestfit_change_percent']:+.2f}%",
            f"- Across-robot SD of robot-specific changes: {summary['robot_change_sd_percent']:.2f}%",
            (
                f"- Appended partner-tail zero fraction: {100.0 * zero_fraction:.1f}%"
                if math.isfinite(zero_fraction)
                else "- No appended partner-tail rows were present."
            ),
            "",
            "INTERPRETATION",
            "- Only the local/self segment is used for localization RMSE.",
            "- Appended partner rows are audited but excluded from self RMSE.",
            "- Best-fit SE(2) XY RMSE is a trajectory/localization metric, not landmark-map accuracy.",
            "- A lossy seed outperforming ideal does not imply packet loss improves SLAM.",
        ]
    )
    (output_dir / "trajectory_summary.txt").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    if make_plot:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            robot_ids = [int(row["robot_id"]) for row in rows]
            ideal = [float(row["ideal_bestfit_se2_xy_rmse_m"]) for row in rows]
            test = [float(row["test_bestfit_se2_xy_rmse_m"]) for row in rows]
            x = np.arange(len(robot_ids))
            width = 0.36
            fig, ax = plt.subplots(figsize=(8.5, 5.5))
            ax.bar(x - width / 2, ideal, width, label="Ideal")
            ax.bar(x + width / 2, test, width, label=label)
            ax.set_xticks(x)
            ax.set_xticklabels([f"Robot {robot_id}" for robot_id in robot_ids])
            ax.set_ylabel("Best-fit SE(2) XY RMSE (m)")
            ax.set_title("Corrected self-trajectory RMSE")
            ax.legend()
            fig.tight_layout()
            fig.savefig(output_dir / "trajectory_rmse.png", dpi=250)
            plt.close(fig)
        except Exception as exc:
            (output_dir / "plot_warning.txt").write_text(
                f"Plot skipped: {type(exc).__name__}: {exc}\n", encoding="utf-8"
            )

    return summary


def _parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ideal-dir", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--robots", default="1,2,3")
    parser.add_argument("--self-length", type=int, default=61)
    parser.add_argument("--label", default="test condition")
    parser.add_argument("--skip-plot", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_cli()
    rows = compare_conditions(
        ideal_dir=args.ideal_dir,
        test_dir=args.test_dir,
        robots=parse_int_list(args.robots),
        self_length=args.self_length,
    )
    summary = write_condition_report(
        rows=rows,
        output_dir=args.output_dir,
        label=args.label,
        make_plot=not args.skip_plot,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
