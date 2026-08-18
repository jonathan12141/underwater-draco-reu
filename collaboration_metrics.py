#!/usr/bin/env python3
"""DRACo-SLAM collaboration instrumentation and safe trajectory export.

This module consolidates the runtime instrumentation that previously lived in
Files 40 and 44.

It performs one isolated DRACo-SLAM run and records:
- graph-message delivery/drop counts,
- graph matching and requested keyframes,
- GCM loop-closure output,
- accepted inter-robot loops,
- graph merge activity,
- downstream keyframe/scan traffic,
- partner-trajectory updates,
- missing-partner conditions encountered by the trajectory exporter.

The module does not edit the DRACo-SLAM source repository. All changes are
runtime monkey patches that disappear when the Python process exits.
"""

from __future__ import annotations

import argparse
import os
import atexit
import csv
import importlib
import json
import runpy
import sys
import time
import traceback
from collections import Counter
from functools import wraps
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import communication_model


METRIC_NAMES = [
    "graph_filter_attempts",
    "graph_filter_delivered",
    "graph_filter_dropped",
    "graph_filter_delivery_rate",
    "graph_match_calls",
    "graph_match_calls_with_requests",
    "graph_match_requested_source_groups",
    "graph_match_requested_keyframe_ids",
    "gcm_calls",
    "gcm_calls_with_nonzero_output",
    "gcm_valid_loops_returned",
    "loop_accept_calls",
    "loop_accept_input_loops",
    "loop_accept_output_loops",
    "merge_slam_calls",
    "merge_slam_nonempty_calls",
    "merge_slam_loops",
    "receive_keyframes_calls",
    "receive_keyframe_ids",
    "receive_keyframe_pose_messages",
    "receive_scans_calls",
    "receive_scan_request_ids",
    "receive_scan_messages",
    "partner_trajectory_update_calls",
]


def parse_robot_ids(text: str | Sequence[int]) -> list[int]:
    if not isinstance(text, str):
        values = [int(value) for value in text]
    else:
        values = [int(value.strip()) for value in text.split(",") if value.strip()]
    result: list[int] = []
    for value in values:
        if value not in result:
            result.append(value)
    if not result:
        raise ValueError("At least one robot ID is required")
    return result


def robot_id_of(instance: Any) -> Any:
    for name in ("robot_id", "robot_ns"):
        try:
            value = getattr(instance, name)
        except Exception:
            continue
        if value is not None:
            return value
    return None


def safe_len(value: Any) -> int:
    if value is None:
        return 0
    try:
        return len(value)
    except Exception:
        return 0


def count_nested_ids(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, dict):
        return sum(count_nested_ids(item) for item in value.values())
    if isinstance(value, (set, list, tuple)):
        return len(value)
    return 1


class CollaborationAudit:
    """Event-level audit for collaborative DRACo-SLAM behavior."""

    fields = [
        "event_number",
        "event_type",
        "robot_id",
        "partner_robot_id",
        "count_1",
        "count_2",
        "count_3",
        "note",
    ]

    def __init__(self, output_dir: Path, condition: str) -> None:
        self.output_dir = output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.condition = condition
        self.events_path = self.output_dir / "collaboration_events.csv"
        self.summary_path = self.output_dir / "collaboration_summary.txt"
        self.metrics_path = self.output_dir / "collaboration_metrics.json"

        self.handle = self.events_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.fields)
        self.writer.writeheader()
        self.event_number = 0
        self.metrics: Counter[str] = Counter()
        atexit.register(self.close)

    def record(
        self,
        event_type: str,
        *,
        robot_id: Any = "",
        partner_robot_id: Any = "",
        count_1: int | float = 0,
        count_2: int | float = 0,
        count_3: int | float = 0,
        note: str = "",
    ) -> None:
        self.event_number += 1
        self.writer.writerow(
            {
                "event_number": self.event_number,
                "event_type": event_type,
                "robot_id": robot_id,
                "partner_robot_id": partner_robot_id,
                "count_1": count_1,
                "count_2": count_2,
                "count_3": count_3,
                "note": note,
            }
        )
        self.handle.flush()

    def close(self) -> None:
        if self.handle.closed:
            return
        self.handle.flush()
        self.handle.close()


def _patch_method(
    robot_class: type,
    method_name: str,
    wrapper_builder: Callable[[Callable[..., Any]], Callable[..., Any]],
) -> bool:
    original = getattr(robot_class, method_name, None)
    if original is None or not callable(original):
        return False
    setattr(robot_class, method_name, wrapper_builder(original))
    return True


def install_collaboration_instrumentation(
    robot_class: type,
    audit: CollaborationAudit,
) -> list[str]:
    """Patch collaborative methods and return the names successfully patched."""

    patched: list[str] = []

    def graph_match_builder(original: Callable[..., Any]):
        @wraps(original)
        def wrapped(instance: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(instance, *args, **kwargs)
            request_dict = {}
            if isinstance(result, tuple) and len(result) >= 2 and isinstance(result[1], dict):
                request_dict = result[1]

            source_groups = len(request_dict)
            keyframe_ids = count_nested_ids(request_dict)
            audit.metrics["graph_match_calls"] += 1
            audit.metrics["graph_match_requested_source_groups"] += source_groups
            audit.metrics["graph_match_requested_keyframe_ids"] += keyframe_ids
            if source_groups > 0 or keyframe_ids > 0:
                audit.metrics["graph_match_calls_with_requests"] += 1
            audit.record(
                "perform_graph_match",
                robot_id=robot_id_of(instance),
                count_1=source_groups,
                count_2=keyframe_ids,
                note="count_1=source_groups,count_2=requested_keyframe_ids",
            )
            return result
        return wrapped

    def gcm_builder(original: Callable[..., Any]):
        @wraps(original)
        def wrapped(instance: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(instance, *args, **kwargs)
            loops = safe_len(result)
            audit.metrics["gcm_calls"] += 1
            audit.metrics["gcm_valid_loops_returned"] += loops
            if loops > 0:
                audit.metrics["gcm_calls_with_nonzero_output"] += 1
            audit.record(
                "perform_gcm",
                robot_id=robot_id_of(instance),
                count_1=loops,
                note="count_1=valid_loops_returned",
            )
            return result
        return wrapped

    def accept_builder(original: Callable[..., Any]):
        @wraps(original)
        def wrapped(instance: Any, valid_loops: Any, *args: Any, **kwargs: Any) -> Any:
            input_count = safe_len(valid_loops)
            result = original(instance, valid_loops, *args, **kwargs)
            output_count = safe_len(result)
            audit.metrics["loop_accept_calls"] += 1
            audit.metrics["loop_accept_input_loops"] += input_count
            audit.metrics["loop_accept_output_loops"] += output_count
            audit.record(
                "add_inter_robot_loop_closure_draco",
                robot_id=robot_id_of(instance),
                count_1=input_count,
                count_2=output_count,
                note="count_1=input_loops,count_2=output_loops",
            )
            return result
        return wrapped

    def merge_builder(original: Callable[..., Any]):
        @wraps(original)
        def wrapped(instance: Any, loops: Any, *args: Any, **kwargs: Any) -> Any:
            loop_count = safe_len(loops)
            audit.metrics["merge_slam_calls"] += 1
            audit.metrics["merge_slam_loops"] += loop_count
            if loop_count > 0:
                audit.metrics["merge_slam_nonempty_calls"] += 1
            audit.record(
                "merge_slam",
                robot_id=robot_id_of(instance),
                count_1=loop_count,
                note="count_1=loops",
            )
            return original(instance, loops, *args, **kwargs)
        return wrapped

    def receive_keyframes_builder(original: Callable[..., Any]):
        @wraps(original)
        def wrapped(
            instance: Any,
            id_source: Any,
            id_to_request: Any,
            pose_msgs: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            requested = safe_len(id_to_request)
            pose_count = safe_len(pose_msgs)
            audit.metrics["receive_keyframes_calls"] += 1
            audit.metrics["receive_keyframe_ids"] += requested
            audit.metrics["receive_keyframe_pose_messages"] += pose_count
            audit.record(
                "receive_keyframes_from_neighbor",
                robot_id=robot_id_of(instance),
                partner_robot_id=id_source,
                count_1=requested,
                count_2=pose_count,
                note="count_1=requested_ids,count_2=pose_messages",
            )
            return original(instance, id_source, id_to_request, pose_msgs, *args, **kwargs)
        return wrapped

    def receive_scans_builder(original: Callable[..., Any]):
        @wraps(original)
        def wrapped(
            instance: Any,
            id_source: Any,
            scan_request_msg: Any,
            scan_msgs: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            request_count = safe_len(scan_request_msg)
            scan_count = safe_len(scan_msgs)
            audit.metrics["receive_scans_calls"] += 1
            audit.metrics["receive_scan_request_ids"] += request_count
            audit.metrics["receive_scan_messages"] += scan_count
            audit.record(
                "receive_scans_from_neighbor",
                robot_id=robot_id_of(instance),
                partner_robot_id=id_source,
                count_1=request_count,
                count_2=scan_count,
                note="count_1=request_ids,count_2=scan_messages",
            )
            return original(instance, id_source, scan_request_msg, scan_msgs, *args, **kwargs)
        return wrapped

    def partner_update_builder(original: Callable[..., Any]):
        @wraps(original)
        def wrapped(
            instance: Any,
            id_source: Any,
            state_estimate: Any,
            *args: Any,
            **kwargs: Any,
        ) -> Any:
            result = original(instance, id_source, state_estimate, *args, **kwargs)
            audit.metrics["partner_trajectory_update_calls"] += 1
            audit.record(
                "update_partner_trajectory",
                robot_id=robot_id_of(instance),
                partner_robot_id=id_source,
                count_1=safe_len(state_estimate),
                count_2=result if isinstance(result, (int, float)) else 0,
                note="count_1=state_estimate_len,count_2=reported_cost_if_numeric",
            )
            return result
        return wrapped

    builders = {
        "perform_graph_match": graph_match_builder,
        "perform_gcm": gcm_builder,
        "add_inter_robot_loop_closure_draco": accept_builder,
        "merge_slam": merge_builder,
        "receive_keyframes_from_neighbor": receive_keyframes_builder,
        "receive_scans_from_neighbor": receive_scans_builder,
        "update_partner_trajectory": partner_update_builder,
    }

    for name, builder in builders.items():
        if _patch_method(robot_class, name, builder):
            patched.append(f"Robot.{name}")
    return patched


class ExportAudit:
    """Audit the temporary empty-dictionary workaround used during export."""

    fields = [
        "event_number",
        "elapsed_seconds",
        "self_robot_id",
        "output_path",
        "partner_robot_id",
        "action",
        "status",
        "placeholder_type",
        "error_type",
        "error_message",
    ]

    def __init__(self, output_dir: Path, expected_ids: Sequence[int]) -> None:
        self.output_dir = output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.expected_ids = list(expected_ids)
        self.events_path = self.output_dir / "tolerant_export_events.csv"
        self.summary_path = self.output_dir / "tolerant_export_summary.txt"
        self.handle = self.events_path.open("w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.fields)
        self.writer.writeheader()
        self.start = time.monotonic()
        self.event = 0
        self.export_calls = 0
        self.successful_exports = 0
        self.failed_exports = 0
        self.missing_pairs: Counter[tuple[Any, Any]] = Counter()
        self.status_counts: Counter[str] = Counter()
        atexit.register(self.close)

    def record(
        self,
        self_robot_id: Any,
        output_path: str,
        partner_robot_id: Any,
        action: str,
        status: str,
        placeholder_type: str = "",
        error_type: str = "",
        error_message: str = "",
    ) -> None:
        self.event += 1
        self.status_counts[status] += 1
        self.writer.writerow(
            {
                "event_number": self.event,
                "elapsed_seconds": f"{time.monotonic() - self.start:.6f}",
                "self_robot_id": "" if self_robot_id is None else self_robot_id,
                "output_path": output_path,
                "partner_robot_id": "" if partner_robot_id is None else partner_robot_id,
                "action": action,
                "status": status,
                "placeholder_type": placeholder_type,
                "error_type": error_type,
                "error_message": error_message[:500],
            }
        )
        self.handle.flush()

    def close(self) -> None:
        if self.handle.closed:
            return
        self.handle.flush()
        self.handle.close()
        lines = [
            "DRACO LOSS-TOLERANT TRAJECTORY EXPORT",
            "=" * 76,
            f"Expected robot IDs: {self.expected_ids}",
            f"Exporter calls: {self.export_calls}",
            f"Successful exporter calls: {self.successful_exports}",
            f"Failed exporter calls: {self.failed_exports}",
            "",
            "MISSING PARTNER TRAJECTORIES",
        ]
        if not self.missing_pairs:
            lines.append("- None")
        else:
            for (self_id, partner_id), count in sorted(
                self.missing_pairs.items(), key=lambda item: (str(item[0][0]), str(item[0][1]))
            ):
                lines.append(
                    f"- Robot {self_id} lacked partner trajectory for robot {partner_id}: "
                    f"{count} encounter(s)"
                )
        lines.extend(
            [
                "",
                "PLACEHOLDER BEHAVIOR",
                "- Missing partner entries are represented temporarily as {}.",
                "- No trajectory values are fabricated.",
                "- Temporary entries are removed immediately after export.",
            ]
        )
        self.summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def install_tolerant_exporter(
    robot_class: type,
    *,
    output_dir: Path,
    expected_robot_ids: Sequence[int],
) -> ExportAudit:
    """Patch Robot.write_all_trajectories to tolerate absent partner dictionaries."""

    original = getattr(robot_class, "write_all_trajectories", None)
    if original is None or not callable(original):
        raise AttributeError("Robot.write_all_trajectories was not found")

    audit = ExportAudit(output_dir, expected_robot_ids)

    @wraps(original)
    def wrapper(instance: Any, output_path: str, *args: Any, **kwargs: Any) -> Any:
        audit.export_calls += 1
        self_id = robot_id_of(instance)
        estimates = getattr(instance, "partner_robot_state_estimates", None)
        if not isinstance(estimates, dict):
            audit.failed_exports += 1
            audit.record(
                self_id,
                str(output_path),
                None,
                "validate_partner_container",
                "error",
                error_type="TypeError",
                error_message=(
                    f"partner_robot_state_estimates is {type(estimates).__name__}, expected dict"
                ),
            )
            return original(instance, output_path, *args, **kwargs)

        inserted: list[int] = []
        try:
            for partner_id in expected_robot_ids:
                if str(partner_id) == str(self_id):
                    continue
                if partner_id not in estimates:
                    estimates[partner_id] = {}
                    inserted.append(partner_id)
                    audit.missing_pairs[(self_id, partner_id)] += 1
                    audit.record(
                        self_id,
                        str(output_path),
                        partner_id,
                        "insert_empty_dictionary",
                        "missing_partner_preserved",
                        placeholder_type="dict",
                    )

            result = original(instance, output_path, *args, **kwargs)
            audit.successful_exports += 1
            audit.record(self_id, str(output_path), None, "original_exporter", "success")
            return result
        except Exception as exc:
            audit.failed_exports += 1
            audit.record(
                self_id,
                str(output_path),
                None,
                "original_exporter",
                "error",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            raise
        finally:
            for partner_id in inserted:
                estimates.pop(partner_id, None)

    setattr(robot_class, "write_all_trajectories", wrapper)
    return audit


def parse_communication_events(path: Path) -> dict[str, float]:
    """Extract filtered-attempt counts from communication_model's event CSV."""

    attempts = delivered = dropped = 0
    if not path.is_file():
        return {
            "graph_filter_attempts": 0,
            "graph_filter_delivered": 0,
            "graph_filter_dropped": 0,
            "graph_filter_delivery_rate": 0.0,
        }

    with path.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if str(row.get("status", "")).strip() != "filtered":
                continue
            attempts += 1
            text = str(row.get("delivered", "")).strip().lower()
            if text in {"1", "true", "yes", "delivered"}:
                delivered += 1
            else:
                dropped += 1

    return {
        "graph_filter_attempts": attempts,
        "graph_filter_delivered": delivered,
        "graph_filter_dropped": dropped,
        "graph_filter_delivery_rate": delivered / attempts if attempts else 0.0,
    }


def finalize_collaboration_metrics(
    audit: CollaborationAudit,
    communication_output_dir: Path,
    *,
    metadata: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Write metrics JSON/text after one run and return the metrics mapping."""

    filter_metrics = parse_communication_events(
        communication_output_dir / "communication_events.csv"
    )
    metrics: dict[str, Any] = {"condition": audit.condition}
    if metadata:
        metrics.update(metadata)

    for name in METRIC_NAMES:
        if name in filter_metrics:
            metrics[name] = filter_metrics[name]
        else:
            metrics[name] = int(audit.metrics[name])

    audit.metrics_path.write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        f"DRACO COLLABORATION AUDIT: {audit.condition.upper()}",
        "=" * 76,
        "",
        "GRAPH FILTER",
        f"- Attempts: {metrics['graph_filter_attempts']}",
        f"- Delivered: {metrics['graph_filter_delivered']}",
        f"- Dropped: {metrics['graph_filter_dropped']}",
        f"- Delivery rate: {float(metrics['graph_filter_delivery_rate']):.6f}",
        "",
        "GRAPH MATCHING / REQUESTS",
        f"- Graph-match calls: {metrics['graph_match_calls']}",
        f"- Calls with requests: {metrics['graph_match_calls_with_requests']}",
        f"- Requested source groups: {metrics['graph_match_requested_source_groups']}",
        f"- Requested keyframe IDs: {metrics['graph_match_requested_keyframe_ids']}",
        "",
        "GCM / INTER-ROBOT LOOPS",
        f"- GCM calls: {metrics['gcm_calls']}",
        f"- GCM calls with nonzero output: {metrics['gcm_calls_with_nonzero_output']}",
        f"- Valid loops returned by GCM: {metrics['gcm_valid_loops_returned']}",
        f"- Loop-accept calls: {metrics['loop_accept_calls']}",
        f"- Loop-accept input loops: {metrics['loop_accept_input_loops']}",
        f"- Loop-accept output loops: {metrics['loop_accept_output_loops']}",
        f"- merge_slam calls: {metrics['merge_slam_calls']}",
        f"- Nonempty merge_slam calls: {metrics['merge_slam_nonempty_calls']}",
        f"- Loops passed to merge_slam: {metrics['merge_slam_loops']}",
        "",
        "DOWNSTREAM COMMUNICATION",
        f"- receive_keyframes calls: {metrics['receive_keyframes_calls']}",
        f"- Requested keyframe IDs received: {metrics['receive_keyframe_ids']}",
        f"- Keyframe pose messages received: {metrics['receive_keyframe_pose_messages']}",
        f"- receive_scans calls: {metrics['receive_scans_calls']}",
        f"- Scan request IDs: {metrics['receive_scan_request_ids']}",
        f"- Scan messages received: {metrics['receive_scan_messages']}",
        f"- Partner-trajectory update calls: {metrics['partner_trajectory_update_calls']}",
        "",
        "SCOPE",
        "- Default packet loss is applied only to Robot.receive_graph_from_neighbor.",
        "- Keyframe, scan, and partner-trajectory exchanges remain unfiltered unless explicitly selected.",
    ]
    audit.summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


def run_condition(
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
    expected_robot_ids: Sequence[int] = (1, 2, 3),
    distance_csv: Optional[Path] = None,
    distance_column: Optional[str] = None,
    fixed_probability: Optional[float] = None,
    filter_methods: str = "Robot.receive_graph_from_neighbor",
    run_script: Path = Path("scripts/run_mission.py"),
) -> dict[str, Any]:
    """Execute one instrumented DRACo-SLAM condition in the current process.

    Call this only once per Python process. ``draco_experiments.py`` launches
    each condition in its own subprocess so runtime monkey patches never leak
    between conditions.
    """

    repo = repo.expanduser().resolve()
    model_csv = model_csv.expanduser().resolve()
    bag_dir = bag_dir.expanduser().resolve()
    pickle_dir = pickle_dir.expanduser().resolve()
    yaml_path = yaml_path.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    mission_dir = mission_dir.expanduser().resolve()
    mission_dir.mkdir(parents=True, exist_ok=True)

    for path, label, is_dir in [
        (repo, "DRACo-SLAM2 repository", True),
        (model_csv, "BYU model CSV", False),
        (bag_dir, "DRACo bag directory", True),
        (pickle_dir, "DRACo pickle directory", True),
        (yaml_path, "DRACo YAML", False),
    ]:
        if is_dir and not path.is_dir():
            raise FileNotFoundError(f"{label} not found: {path}")
        if not is_dir and not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")

    expected_ids = parse_robot_ids(expected_robot_ids)
    metrics_dir = output_dir / "metrics"
    communication_dir = output_dir / "communication"
    export_dir = output_dir / "export"
    for directory in (metrics_dir, communication_dir, export_dir):
        directory.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(repo))
    robot_module = importlib.import_module("slam.robot")
    robot_class = getattr(robot_module, "Robot")

    collaboration_audit = CollaborationAudit(metrics_dir, condition)
    patched_metrics = install_collaboration_instrumentation(robot_class, collaboration_audit)
    export_audit = install_tolerant_exporter(
        robot_class,
        output_dir=export_dir,
        expected_robot_ids=expected_ids,
    )
    communication_filter = communication_model.install_communication_filter(
        robot_class,
        model_csv=model_csv,
        output_dir=communication_dir,
        mode="ideal" if condition == "ideal" else "byu",
        seed=seed,
        distance_csv=distance_csv,
        distance_column=distance_column,
        fixed_probability=fixed_probability,
        filter_methods=filter_methods,
    )

    script_path = run_script if run_script.is_absolute() else repo / run_script
    script_path = script_path.expanduser().resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"Mission script not found: {script_path}")

    mission_args = [
        "-b", str(bag_dir) + "/",
        "-p", str(pickle_dir) + "/",
        "-y", str(yaml_path),
        "-o", str(mission_dir) + "/",
    ]

    metadata = {
        "seed": seed,
        "fixed_probability": fixed_probability,
        "filter_methods": filter_methods,
        "distance_csv": str(distance_csv.expanduser().resolve()) if distance_csv else None,
        "instrumented_methods": patched_metrics,
    }
    (output_dir / "run_configuration.json").write_text(
        json.dumps(
            {
                **metadata,
                "condition": condition,
                "repo": str(repo),
                "model_csv": str(model_csv),
                "bag_dir": str(bag_dir),
                "pickle_dir": str(pickle_dir),
                "yaml": str(yaml_path),
                "mission_dir": str(mission_dir),
                "expected_robot_ids": expected_ids,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    old_argv = sys.argv[:]
    old_cwd = Path.cwd()
    try:
        # DRACo-SLAM resolves several configuration files (for example
        # ``config/feature.yaml``) relative to the repository root.  Match the
        # original workflow by running the mission from ``repo`` and restore
        # the caller's working directory afterward.
        os.chdir(repo)
        sys.argv = [str(script_path), *mission_args]
        try:
            runpy.run_path(str(script_path), run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
    except Exception:
        (output_dir / "run_exception.txt").write_text(
            traceback.format_exc(), encoding="utf-8"
        )
        raise
    finally:
        sys.argv = old_argv
        os.chdir(old_cwd)
        communication_filter.close()
        export_audit.close()
        try:
            metrics = finalize_collaboration_metrics(
                collaboration_audit,
                communication_dir,
                metadata=metadata,
            )
        finally:
            collaboration_audit.close()

    return metrics


def _parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["ideal", "byu"], required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--model-csv", type=Path, required=True)
    parser.add_argument("--distance-csv", type=Path)
    parser.add_argument("--distance-column")
    parser.add_argument("--bag-dir", type=Path, required=True)
    parser.add_argument("--pickle-dir", type=Path, required=True)
    parser.add_argument("--yaml", dest="yaml_path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mission-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=38)
    parser.add_argument("--expected-robot-ids", default="1,2,3")
    parser.add_argument("--fixed-probability", type=float)
    parser.add_argument("--filter-methods", default="Robot.receive_graph_from_neighbor")
    parser.add_argument("--run-script", type=Path, default=Path("scripts/run_mission.py"))
    return parser.parse_args()


def main() -> int:
    args = _parse_cli()
    metrics = run_condition(
        condition=args.condition,
        repo=args.repo,
        model_csv=args.model_csv,
        distance_csv=args.distance_csv,
        distance_column=args.distance_column,
        bag_dir=args.bag_dir,
        pickle_dir=args.pickle_dir,
        yaml_path=args.yaml_path,
        output_dir=args.output_dir,
        mission_dir=args.mission_dir,
        seed=args.seed,
        expected_robot_ids=parse_robot_ids(args.expected_robot_ids),
        fixed_probability=args.fixed_probability,
        filter_methods=args.filter_methods,
        run_script=args.run_script,
    )
    print(json.dumps(metrics, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
