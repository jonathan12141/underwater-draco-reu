#!/usr/bin/env python3
"""Communication loss model for the HoloOcean/BYU/DRACo-SLAM experiments.

This module consolidates the logic that previously lived in the numbered
communication scripts (primarily Files 38 and 41).

What it does
------------
1. Load the BYU-derived distance-to-delivery model.
2. Optionally load an explicit HoloOcean distance schedule.
3. Monkey-patch selected DRACo-SLAM receive methods at runtime.
4. Decide whether each inter-robot message is delivered or dropped.
5. Write a per-message audit CSV and a human-readable summary.

The default experiment filters only ``Robot.receive_graph_from_neighbor``.
Local sensor processing is never filtered, and the DRACo-SLAM source tree is
not modified.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import importlib
import json
import math
import random
import runpy
import statistics
import sys
import time
import traceback
from collections import Counter
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional, Sequence


SUPPORTED_METHODS = {
    "Robot.receive_graph_from_neighbor",
    "Robot.receive_keyframes_from_neighbor",
    "Robot.receive_scans_from_neighbor",
    "Robot.update_partner_trajectory",
    "Robot.receive_latest_states_from_neighbor",
    "Robot.receive_loops_from_neighbor",
    "Robot.receive_factors_from_neighbor",
}

PROBABILITY_COLUMNS = [
    "recommended_exploratory_probability",
    "smoothed_delivery_probability",
    "delivery_probability",
    "expected_delivery_probability",
    "expected_probability",
    "model_probability",
    "probability",
    "smoothed_rate",
    "delivery_rate",
    "matched_delivery_rate",
    "matched_rate",
    "success_probability",
]

WEIGHT_COLUMNS = [
    "attempts",
    "source_attempts",
    "total_attempts",
    "message_count",
    "messages",
    "count",
    "n",
]

LOWER_COLUMNS = [
    "distance_bin_start",
    "distance_lower",
    "distance_min",
    "min_distance",
    "bin_lower",
    "lower_bound",
    "distance_bin_left",
]

UPPER_COLUMNS = [
    "distance_bin_end",
    "distance_upper",
    "distance_max",
    "max_distance",
    "bin_upper",
    "upper_bound",
    "distance_bin_right",
]

CENTER_COLUMNS = [
    "mean_distance",
    "distance_midpoint",
    "distance_center",
    "bin_midpoint",
    "average_distance",
    "distance",
]

DISTANCE_COLUMNS = [
    "measured_distance_m",
    "distance_m",
    "distance",
    "range_m",
    "range",
]


@dataclass(frozen=True)
class ModelRow:
    """One distance bin from the BYU-derived delivery model."""

    probability: float
    weight: float
    lower: Optional[float]
    upper: Optional[float]
    center: Optional[float]
    csv_row: int


@dataclass(frozen=True)
class DistanceSchedule:
    """Ordered HoloOcean distances applied to DRACo graph exchanges."""

    values: tuple[float, ...]
    source: Path
    column: str


def _number(value: Any) -> Optional[float]:
    try:
        result = float(str(value).strip())
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _choose_column(fields: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lookup = {field.strip().lower(): field for field in fields}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def load_probability_model(path: Path) -> tuple[list[ModelRow], dict[str, str]]:
    """Load the BYU delivery-probability CSV using flexible column names."""

    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Model CSV not found: {path}")

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        raw_rows = list(reader)

    probability_column = _choose_column(fields, PROBABILITY_COLUMNS)
    if probability_column is None:
        for field in fields:
            low = field.lower()
            if any(token in low for token in ("prob", "rate", "delivery", "success")):
                if any(_number(row.get(field)) is not None for row in raw_rows):
                    probability_column = field
                    break
    if probability_column is None:
        raise ValueError(f"No probability column found in {path}. Columns: {fields}")

    weight_column = _choose_column(fields, WEIGHT_COLUMNS)
    lower_column = _choose_column(fields, LOWER_COLUMNS)
    upper_column = _choose_column(fields, UPPER_COLUMNS)
    center_column = _choose_column(fields, CENTER_COLUMNS)

    rows: list[ModelRow] = []
    for csv_row, raw in enumerate(raw_rows, start=2):
        probability = _number(raw.get(probability_column))
        if probability is None:
            continue

        weight = _number(raw.get(weight_column)) if weight_column else 1.0
        if weight is None or weight <= 0:
            weight = 1.0

        lower = _number(raw.get(lower_column)) if lower_column else None
        upper = _number(raw.get(upper_column)) if upper_column else None
        center = _number(raw.get(center_column)) if center_column else None
        if center is None and lower is not None and upper is not None:
            center = (lower + upper) / 2.0

        rows.append(
            ModelRow(
                probability=max(0.0, min(1.0, probability)),
                weight=weight,
                lower=lower,
                upper=upper,
                center=center,
                csv_row=csv_row,
            )
        )

    if not rows:
        raise ValueError(f"Model CSV contained no usable rows: {path}")

    columns = {
        "probability": probability_column,
        "weight": weight_column or "<uniform>",
        "lower": lower_column or "<none>",
        "upper": upper_column or "<none>",
        "center": center_column or "<none/derived>",
    }
    return rows, columns


def load_distance_schedule(
    path: Path,
    distance_column: Optional[str] = None,
) -> DistanceSchedule:
    """Load an ordered distance schedule from a HoloOcean CSV."""

    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Distance CSV not found: {path}")

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        rows = list(reader)

    column = distance_column
    if column and column not in fields:
        raise ValueError(
            f"Distance column {column!r} not found in {path}. Columns: {fields}"
        )
    if not column:
        column = _choose_column(fields, DISTANCE_COLUMNS)
    if not column:
        for field in fields:
            if "distance" in field.lower() and any(
                _number(row.get(field)) is not None for row in rows
            ):
                column = field
                break
    if not column:
        raise ValueError(f"No distance column found in {path}. Columns: {fields}")

    values = tuple(
        value
        for row in rows
        if (value := _number(row.get(column))) is not None
    )
    if not values:
        raise ValueError(f"Distance CSV contained no usable values in {column!r}")

    return DistanceSchedule(values=values, source=path, column=column)


def model_row_for_distance(model: Sequence[ModelRow], distance: float) -> ModelRow:
    """Map a measured distance to the matching model bin.

    Bin boundaries are used when available. If the distance falls outside all
    explicit bins, the nearest bin center is used. This is the deterministic
    distance-conditioned behavior that replaces File 38's random row sampling.
    """

    bounded: list[ModelRow] = []
    for row in model:
        if row.lower is None or row.upper is None:
            continue
        low, high = sorted((row.lower, row.upper))
        if low <= distance <= high:
            bounded.append(row)
    if bounded:
        return min(
            bounded,
            key=lambda row: abs((row.center if row.center is not None else distance) - distance),
        )

    centered = [row for row in model if row.center is not None]
    if centered:
        return min(centered, key=lambda row: abs(float(row.center) - distance))

    return model[0]


def _get_attr(value: Any, name: str) -> Any:
    try:
        return getattr(value, name)
    except Exception:
        return None


def _get_robot_id(value: Any) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        pass
    for name in ("robot_id", "source_robot_id", "target_robot_id"):
        try:
            return int(getattr(value, name))
        except Exception:
            continue
    return None


def _has_content(value: Any, depth: int = 0) -> bool:
    if value is None:
        return False
    if isinstance(value, (str, bytes)):
        return len(value) > 0
    if isinstance(value, dict):
        if not value:
            return False
        return any(
            _has_content(key, depth + 1) or _has_content(item, depth + 1)
            for key, item in value.items()
        )
    if isinstance(value, (list, tuple, set)):
        return bool(value) and any(_has_content(item, depth + 1) for item in value)

    shape = _get_attr(value, "shape")
    if shape is not None:
        try:
            return math.prod(int(size) for size in shape) > 0
        except Exception:
            return True

    if isinstance(value, (int, float, bool)):
        return True
    if depth >= 3:
        return True

    try:
        return len(value) > 0
    except Exception:
        return True


def _payload_nonempty(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    # args[0] is normally the source robot ID.
    payloads = list(args[1:]) + list(kwargs.values())
    return any(_has_content(payload) for payload in payloads)


def _describe(value: Any, depth: int = 0) -> Any:
    if depth >= 2:
        return {"type": type(value).__name__}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        keys = list(value)
        return {
            "type": type(value).__name__,
            "length": len(value),
            "sample_keys": [str(key) for key in keys[:6]],
        }
    if isinstance(value, (list, tuple, set)):
        values = list(value)
        return {
            "type": type(value).__name__,
            "length": len(values),
            "sample": [_describe(item, depth + 1) for item in values[:2]],
        }
    shape = _get_attr(value, "shape")
    if shape is not None:
        try:
            shape = list(shape)
        except Exception:
            shape = str(shape)
        return {"type": type(value).__name__, "shape": shape}
    try:
        length = len(value)
    except Exception:
        length = None
    result = {"type": type(value).__name__}
    if length is not None:
        result["length"] = length
    return result


def _drop_fallback(method_name: str) -> Any:
    if method_name == "receive_keyframes_from_neighbor":
        return set()
    if method_name == "update_partner_trajectory":
        return 0
    return None


class CommunicationFilter:
    """Runtime packet filter and communication audit logger."""

    fields = [
        "event",
        "elapsed_seconds",
        "mode",
        "method",
        "source_robot",
        "receiving_robot",
        "payload_nonempty",
        "status",
        "delivered",
        "probability",
        "random_draw",
        "sampled_distance",
        "model_csv_row",
        "distance_schedule_index",
        "arguments_json",
        "result_json",
        "duration_seconds",
        "error",
    ]

    def __init__(
        self,
        *,
        output_dir: Path,
        mode: str,
        seed: int,
        model: Sequence[ModelRow],
        model_columns: dict[str, str],
        model_path: Path,
        fixed_probability: Optional[float] = None,
        filter_empty: bool = False,
        distance_schedule: Optional[DistanceSchedule] = None,
    ) -> None:
        self.output_dir = output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.events_path = self.output_dir / "communication_events.csv"
        self.summary_path = self.output_dir / "communication_summary.txt"

        self.handle = self.events_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.fields)
        self.writer.writeheader()

        self.mode = mode
        self.seed = seed
        self.rng = random.Random(seed)
        self.model = list(model)
        self.model_columns = model_columns
        self.model_path = model_path.expanduser().resolve()
        self.fixed_probability = fixed_probability
        self.filter_empty = filter_empty
        self.distance_schedule = distance_schedule
        self.distance_index = 0
        self.start = time.monotonic()
        self.event = 0

        self.attempts = Counter()
        self.deliveries = Counter()
        self.drops = Counter()
        self.bypasses = Counter()
        self.routes = Counter()
        self.probabilities: list[float] = []
        self.distances: list[float] = []
        self.errors = Counter()
        atexit.register(self.close)

    def _decision(self) -> tuple[bool, float, float, Optional[float], int, Optional[int]]:
        schedule_index: Optional[int] = None

        if self.distance_schedule is not None:
            schedule_index = self.distance_index % len(self.distance_schedule.values)
            distance = self.distance_schedule.values[schedule_index]
            self.distance_index += 1
            row = model_row_for_distance(self.model, distance)
        else:
            row = self.rng.choices(
                self.model,
                weights=[entry.weight for entry in self.model],
                k=1,
            )[0]
            if row.lower is not None and row.upper is not None:
                distance = self.rng.uniform(
                    min(row.lower, row.upper),
                    max(row.lower, row.upper),
                )
            else:
                distance = row.center

        probability = (
            self.fixed_probability
            if self.fixed_probability is not None
            else row.probability
        )
        probability = max(0.0, min(1.0, float(probability)))
        draw = self.rng.random()
        delivered = True if self.mode == "ideal" else draw < probability
        return delivered, probability, draw, distance, row.csv_row, schedule_index

    def call(
        self,
        instance: Any,
        method_name: str,
        original: Callable[..., Any],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        self.event += 1
        qualified = f"Robot.{method_name}"
        source = _get_robot_id(args[0]) if args else None
        receiver = _get_robot_id(_get_attr(instance, "robot_id"))
        nonempty = _payload_nonempty(args, kwargs)
        started = time.monotonic()

        status = "filtered"
        delivered_value: Optional[bool] = None
        probability: Optional[float] = None
        draw: Optional[float] = None
        distance: Optional[float] = None
        csv_row: Optional[int] = None
        schedule_index: Optional[int] = None
        result: Any = None
        error = ""

        if source is not None and receiver is not None and source == receiver:
            status = "bypassed_same_robot"
        elif not nonempty and not self.filter_empty:
            status = "bypassed_empty"

        try:
            if status.startswith("bypassed"):
                self.bypasses[status] += 1
                result = original(instance, *args, **kwargs)
                return result

            (
                delivered_value,
                probability,
                draw,
                distance,
                csv_row,
                schedule_index,
            ) = self._decision()

            self.attempts[qualified] += 1
            self.probabilities.append(probability)
            if distance is not None:
                self.distances.append(distance)
            self.routes[(source, receiver, qualified, "attempt")] += 1

            if delivered_value:
                self.deliveries[qualified] += 1
                self.routes[(source, receiver, qualified, "delivered")] += 1
                result = original(instance, *args, **kwargs)
                return result

            self.drops[qualified] += 1
            result = _drop_fallback(method_name)
            return result

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self.errors[qualified] += 1
            raise

        finally:
            self.writer.writerow(
                {
                    "event": self.event,
                    "elapsed_seconds": f"{time.monotonic() - self.start:.6f}",
                    "mode": self.mode,
                    "method": qualified,
                    "source_robot": source if source is not None else "",
                    "receiving_robot": receiver if receiver is not None else "",
                    "payload_nonempty": int(nonempty),
                    "status": status,
                    "delivered": "" if delivered_value is None else int(delivered_value),
                    "probability": "" if probability is None else f"{probability:.10f}",
                    "random_draw": "" if draw is None else f"{draw:.10f}",
                    "sampled_distance": "" if distance is None else f"{distance:.10f}",
                    "model_csv_row": "" if csv_row is None else csv_row,
                    "distance_schedule_index": "" if schedule_index is None else schedule_index,
                    "arguments_json": json.dumps(
                        {
                            "positional": [_describe(item) for item in args],
                            "keyword": {key: _describe(item) for key, item in kwargs.items()},
                        },
                        sort_keys=True,
                    ),
                    "result_json": json.dumps(_describe(result), sort_keys=True),
                    "duration_seconds": f"{time.monotonic() - started:.6f}",
                    "error": error[:500],
                }
            )
            self.handle.flush()

    def close(self) -> None:
        if self.handle.closed:
            return
        self.handle.flush()
        self.handle.close()

        attempts = sum(self.attempts.values())
        delivered = sum(self.deliveries.values())
        dropped = sum(self.drops.values())
        expected = statistics.fmean(self.probabilities) if self.probabilities else None
        observed = delivered / attempts if attempts else None

        lines = [
            "DRACO COMMUNICATION FILTER SUMMARY",
            "=" * 72,
            f"Mode: {self.mode}",
            f"Seed: {self.seed}",
            f"Model CSV: {self.model_path}",
            f"Model rows: {len(self.model)}",
            f"Model columns: {json.dumps(self.model_columns, sort_keys=True)}",
            f"Fixed probability: {self.fixed_probability if self.fixed_probability is not None else '<distance-dependent>'}",
            (
                f"Distance schedule: {self.distance_schedule.source} "
                f"({len(self.distance_schedule.values)} rows, column={self.distance_schedule.column})"
                if self.distance_schedule is not None
                else "Distance schedule: <model-weighted random sampling>"
            ),
            "",
            "OVERALL",
            f"Filtered non-empty exchange attempts: {attempts}",
            f"Delivered exchange attempts: {delivered}",
            f"Dropped exchange attempts: {dropped}",
            (
                f"Expected mean probability: {expected:.6f}"
                if expected is not None
                else "Expected mean probability: unavailable"
            ),
            (
                f"Simulated delivery rate: {observed:.6f}"
                if observed is not None
                else "Simulated delivery rate: unavailable"
            ),
            f"Empty calls bypassed: {self.bypasses['bypassed_empty']}",
            f"Same-robot calls bypassed: {self.bypasses['bypassed_same_robot']}",
            f"Errors: {sum(self.errors.values())}",
            "",
            "BY METHOD",
        ]

        methods = sorted(set(self.attempts) | set(self.deliveries) | set(self.drops))
        if not methods:
            lines.append("- No selected non-empty method was called.")
        for method in methods:
            attempt_count = self.attempts[method]
            delivered_count = self.deliveries[method]
            dropped_count = self.drops[method]
            rate = delivered_count / attempt_count if attempt_count else 0.0
            lines.append(
                f"- {method}: attempts={attempt_count}, delivered={delivered_count}, "
                f"dropped={dropped_count}, rate={rate:.6f}"
            )

        lines.extend(["", "BY SOURCE -> RECEIVER"])
        route_keys = {
            (source, receiver, method)
            for source, receiver, method, _kind in self.routes
        }
        for source, receiver, method in sorted(
            route_keys,
            key=lambda item: (str(item[0]), str(item[1]), item[2]),
        ):
            attempt_count = self.routes[(source, receiver, method, "attempt")]
            delivered_count = self.routes[(source, receiver, method, "delivered")]
            lines.append(f"- {source} -> {receiver}, {method}: {delivered_count}/{attempt_count}")

        if self.distances:
            lines.extend(
                [
                    "",
                    "DISTANCE",
                    f"- minimum: {min(self.distances):.6f}",
                    f"- mean: {statistics.fmean(self.distances):.6f}",
                    f"- maximum: {max(self.distances):.6f}",
                ]
            )

        lines.extend(
            [
                "",
                "EXPERIMENT SCOPE",
                "- By default only Robot.receive_graph_from_neighbor is filtered.",
                "- Local onboard sensor processing is not filtered.",
                "- Structurally empty calls are bypassed by default.",
                "- A fixed-probability sweep is a stress test, not the BYU distance model.",
            ]
        )
        self.summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def install_communication_filter(
    robot_class: type,
    *,
    model_csv: Path,
    output_dir: Path,
    mode: str = "byu",
    seed: int = 38,
    distance_csv: Optional[Path] = None,
    distance_column: Optional[str] = None,
    fixed_probability: Optional[float] = None,
    filter_methods: str | Sequence[str] = "Robot.receive_graph_from_neighbor",
    filter_empty: bool = False,
) -> CommunicationFilter:
    """Patch selected DRACo receive methods and return the active controller."""

    if mode not in {"ideal", "byu"}:
        raise ValueError("mode must be 'ideal' or 'byu'")
    if fixed_probability is not None and not 0.0 <= fixed_probability <= 1.0:
        raise ValueError("fixed_probability must be in [0, 1]")

    selected = (
        [value.strip() for value in filter_methods.split(",") if value.strip()]
        if isinstance(filter_methods, str)
        else [str(value).strip() for value in filter_methods if str(value).strip()]
    )
    invalid = [method for method in selected if method not in SUPPORTED_METHODS]
    if invalid:
        raise ValueError("Unsupported filter methods: " + ", ".join(invalid))

    model, columns = load_probability_model(model_csv)
    schedule = (
        load_distance_schedule(distance_csv, distance_column)
        if distance_csv is not None
        else None
    )
    controller = CommunicationFilter(
        output_dir=output_dir,
        mode=mode,
        seed=seed,
        model=model,
        model_columns=columns,
        model_path=model_csv,
        fixed_probability=fixed_probability,
        filter_empty=filter_empty,
        distance_schedule=schedule,
    )

    patched: list[str] = []
    missing: list[str] = []
    for qualified in selected:
        _, method_name = qualified.split(".", 1)
        original = getattr(robot_class, method_name, None)
        if original is None or not callable(original):
            missing.append(qualified)
            continue

        @wraps(original)
        def wrapper(
            instance: Any,
            *args: Any,
            __method_name: str = method_name,
            __original: Callable[..., Any] = original,
            **kwargs: Any,
        ) -> Any:
            return controller.call(instance, __method_name, __original, args, kwargs)

        setattr(robot_class, method_name, wrapper)
        patched.append(qualified)

    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "patched_methods.txt").write_text(
        "\n".join(
            [
                "PATCHED",
                *[f"- {value}" for value in patched],
                "",
                "MISSING",
                *([f"- {value}" for value in missing] or ["- None"]),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return controller


def run_filtered_mission(
    *,
    repo: Path,
    model_csv: Path,
    output_dir: Path,
    mission_args: Sequence[str],
    run_script: Path = Path("scripts/run_mission.py"),
    mode: str = "byu",
    seed: int = 38,
    distance_csv: Optional[Path] = None,
    distance_column: Optional[str] = None,
    fixed_probability: Optional[float] = None,
    filter_methods: str = "Robot.receive_graph_from_neighbor",
    filter_empty: bool = False,
) -> int:
    """Run DRACo-SLAM once with the communication filter installed."""

    repo = repo.expanduser().resolve()
    if not repo.is_dir():
        raise FileNotFoundError(f"DRACo-SLAM2 repository not found: {repo}")

    run_script = run_script if run_script.is_absolute() else repo / run_script
    run_script = run_script.expanduser().resolve()
    if not run_script.is_file():
        raise FileNotFoundError(f"Mission script not found: {run_script}")
    if not mission_args:
        raise ValueError("mission_args cannot be empty")

    sys.path.insert(0, str(repo))
    robot_module = importlib.import_module("slam.robot")
    robot_class = getattr(robot_module, "Robot")

    controller = install_communication_filter(
        robot_class,
        model_csv=model_csv,
        output_dir=output_dir,
        mode=mode,
        seed=seed,
        distance_csv=distance_csv,
        distance_column=distance_column,
        fixed_probability=fixed_probability,
        filter_methods=filter_methods,
        filter_empty=filter_empty,
    )

    old_argv = sys.argv[:]
    try:
        sys.argv = [str(run_script), *map(str, mission_args)]
        try:
            runpy.run_path(str(run_script), run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
    except Exception:
        output_dir = output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "mission_exception.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise
    finally:
        sys.argv = old_argv
        controller.close()

    return 0


def _parse_cli() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model-csv", type=Path, required=True)
    parser.add_argument("--distance-csv", type=Path)
    parser.add_argument("--distance-column")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--run-script", type=Path, default=Path("scripts/run_mission.py"))
    parser.add_argument("--mode", choices=["ideal", "byu"], default="byu")
    parser.add_argument("--seed", type=int, default=38)
    parser.add_argument("--fixed-probability", type=float)
    parser.add_argument("--filter-methods", default="Robot.receive_graph_from_neighbor")
    parser.add_argument("--filter-empty", action="store_true")
    args, mission_args = parser.parse_known_args()
    if mission_args and mission_args[0] == "--":
        mission_args = mission_args[1:]
    return args, mission_args


def main() -> int:
    args, mission_args = _parse_cli()
    return run_filtered_mission(
        repo=args.repo,
        model_csv=args.model_csv,
        distance_csv=args.distance_csv,
        distance_column=args.distance_column,
        output_dir=args.output_dir,
        run_script=args.run_script,
        mode=args.mode,
        seed=args.seed,
        fixed_probability=args.fixed_probability,
        filter_methods=args.filter_methods,
        filter_empty=args.filter_empty,
        mission_args=mission_args,
    )


if __name__ == "__main__":
    raise SystemExit(main())
