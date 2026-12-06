"""Summarize saved runs in runs.csv and summary.md without simulating or plotting."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import mkdtemp
from zipfile import BadZipFile

import numpy as np
import yaml

from evaluation.metrics import DIAGNOSTIC_METRICS, evaluate_saved_run, joint_signal_peak
from evaluation.report import (
    EVENTS as EVENTS, RunObservation, event_value as event_value, finite_pairs as finite_pairs,
    metric_statistics as metric_statistics, write_summary,
)
from evaluation.run_artifacts import open_trajectory, read_config, read_object, sha256, write_csv, write_json
from sim.robot_models import ROBOTS

TRACKING_METRICS = (
    # Historical full-world, full-duration measurements retain their own names.
    "mse_sync_m2", "dtw_mean_m", "max_err_sync_m", "geom_dev_max_m",
    "mse_sync_plane_m2",
    "rmse_sync_plane_m",
    "max_err_sync_plane_m",
    "geom_dev_mean_plane_m",
    "geom_dev_max_plane_m",
    "chamfer_mean_plane_m",
    "hausdorff_plane_m",
    "frechet_plane_m",
    "dtw_mean_plane_m",
    "perp_rms_m",
    "perp_max_m",
)
METRICS = (
    "sigma_min_start",
    "sigma_min_run",
    "max_ori_err_rad",
    "final_ori_err_rad",
    "final_distance_m",
    "t_reach_s",
    "t_reach_ideal_s",
    "mse_window_end_s",
    "reach_delay_s",
    *TRACKING_METRICS,
    "t_max_err_sync_plane_s",
    "min_clearance_m",
    "domain_exit",
    "peak_applied_torque_ratio",
    "torque_saturation_steps",
)
PULSE_METRICS = (
    "pulse_start_s", "pulse_end_s", "pulse_amplitude_N", "recovery_window_end_s",
    "recovery_epsilon_m", "recovery_max_deflection_m", "recovery_time_s",
    "recovery_peak_applied_torque_Nm", "recovery_peak_qacc_rad_s2",
    "recovery_saturation_steps", "recovery_saturation_fraction",
    "original_ideal_mse_xy_m2", "original_ideal_dtw_xy_m",
    "post_pulse_ideal_mse_xy_m2", "post_pulse_ideal_dtw_xy_m",
    "domain_exit_time_s", "domain_exit_duration_s", "domain_exit_depth_m", "min_box_clearance_m",
    "barrier_exit_time_s", "barrier_exit_duration_s", "barrier_exit_depth_m", "min_green_clearance_m",
    "calibration_target_clearance_m", "calibration_achieved_clearance_m",
)
FIELDS = (
    "start_id",
    "pair_id",
    "member",
    "initialization_status",
    "initialization_mode",
    "approach_reason",
    "approach_duration_s",
    "position_error_m",
    "x0_margin_m",
    "termination_reason",
    "duration_s",
    "hold_window_max_abs_qdot_rad_s",
    "mse_window_complete",
    "task_orientation",
    "task_position_mode",
    "fixed_joints_rad",
    "sigma_rotation_length_m",
    "config_sha256",
    "run_id",
    "run_dir",
    "status",
    "model",
    "robot",
    "controller",
    "pulse",
    "metrics_status",
    "finite",
    *METRICS,
    "goal_failure",
    "goal_success",
    "goal_criterion",
    "goal_threshold_m",
    "goal_entry_status",
    "tracking_failure",
    "tracking_thresholds",
    "obstacle_entry",
    "barrier_exit",
    "barrier_exit_status",
    "sampled_barrier_exit",
    "peak_abs_qacc_rad_s2",
    "qacc_intervals",
    "qacc_status",
    "notes",
)


def load_evaluation(path):
    """Only explicit, unit-bearing evaluation thresholds may change task decisions."""
    if path is None:
        return {}
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or set(cfg) - {"goal_threshold_m", "tracking_thresholds", "diagnostics"}:
        raise ValueError("Evaluation YAML accepts goal_threshold_m, tracking_thresholds and diagnostics")
    if not isinstance(cfg.get("diagnostics", False), bool):
        raise ValueError("diagnostics must be a boolean")
    thresholds = cfg.get("tracking_thresholds", {})
    if not isinstance(thresholds, dict) or set(thresholds) - set(TRACKING_METRICS):
        raise ValueError(f"Tracking thresholds must use saved metrics: {sorted(TRACKING_METRICS)}")
    values = list(thresholds.items())
    if "goal_threshold_m" in cfg:
        values.append(("goal_threshold_m", cfg["goal_threshold_m"]))
    for key, value in values:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            or (key == "goal_threshold_m" and value == 0)
        ):
            raise ValueError(f"Invalid evaluation threshold {key}: {value!r}")
    return cfg


def run_entries(batch_dir, starts):
    """Select a single run first; otherwise use the batch plan or discover runs."""
    if (batch_dir / "manifest.json").is_file():
        return [(batch_dir.name, batch_dir)], False
    if starts is None and (batch_dir / "starts.csv").is_file():
        starts = batch_dir / "starts.csv"
    if starts is not None:
        with Path(starts).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not {"start_id", "run_dir"} <= set(reader.fieldnames or ()):
                raise ValueError("Start CSV requires start_id and run_dir columns")
            entries, ids, paths = [], set(), set()
            for number, item in enumerate(reader, 2):
                start_id, directory = item.get("start_id", ""), item.get("run_dir", "")
                if not start_id or not start_id.strip() or not directory or not directory.strip():
                    raise ValueError(f"Empty start_id or run_dir in start CSV line {number}")
                path = (batch_dir / directory).resolve()
                identity = (start_id, item.get("member"))
                if identity in ids or path in paths:
                    raise ValueError(f"Duplicate start_id or run_dir in start CSV line {number}")
                ids.add(identity)
                paths.add(path)
                entries.append((start_id, path))
            return entries, True
    # Include damaged runs even when their manifest alone is absent.
    names = {"manifest.json", "metrics.json", "config_resolved.yaml", "traj.npz", "error.txt"}
    paths = sorted({p.parent for p in batch_dir.rglob("*") if p.is_file() and p.name in names})
    return [(str(p.relative_to(batch_dir)) if p != batch_dir else p.name, p) for p in paths], False


def scalar(metrics, key, notes, boolean=False):
    value = metrics.get(key)
    if value is None:
        return None
    valid = (
        isinstance(value, bool)
        if boolean
        else (
            not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)
        )
    )
    if not valid:
        notes.append(f"Invalid metric {key}")
        return None
    return value


def raw_diagnostics(directory, manifest, override, notes):
    """Read logged physics peaks and, if requested, sampled goal entry."""
    result = {"qacc_status": "not_logged"}
    path = directory / "traj.npz"
    if not path.is_file():
        result["qacc_status"] = "missing_trajectory"
        return result
    try:
        with open_trajectory(directory, manifest, allow_unhashed=True) as tr:
            t = tr["t"]
            min_states = 1 if manifest.get("termination", {}).get("reason") == "goal_entry" else 2
            if t.ndim != 1 or len(t) < min_states or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
                raise ValueError(f"expected at least {min_states} finite, increasing timestamps")
            n = len(t) - 1
            try:
                result["torque_peak"] = joint_signal_peak(tr.get("tau_applied"), (n, n + 1), n)
            except (OSError, ValueError, TypeError, EOFError, BadZipFile) as exc:
                notes.append(f"Invalid applied torque: {exc}")
            if not n:
                result["qacc_status"] = "no_intervals"
            elif "qacc" in tr:
                qacc = tr["qacc"]
                if (
                    qacc.ndim != 2
                    or qacc.shape[0] not in (n, n + 1)
                    or qacc.shape[1] == 0
                    or not np.isfinite(qacc[:n]).all()
                ):
                    raise ValueError("qacc must contain N or N+1 finite joint-acceleration rows")
                # PIC logs N executed intervals followed by a terminal padding row.
                result.update(
                    peak_abs_qacc_rad_s2=float(np.abs(qacc[:n]).max()),
                    qacc_intervals=n,
                    qacc_status="available",
                )
            if override is not None:
                if "dist_goal" in tr:
                    distances = tr["dist_goal"]
                else:
                    emb = manifest["embedding"]
                    goal = np.asarray(emb["origin"]) - emb["L_m"] * (
                        np.asarray(emb["axes"]) @ np.asarray(emb["anchor_n"])
                    )
                    P = tr["P"]
                    if P.shape != (len(t), 3):
                        raise ValueError("P must contain one world position per timestamp")
                    distances = np.linalg.norm(P - goal, axis=1)
                if distances.shape != t.shape or not np.isfinite(distances).all():
                    raise ValueError("goal distances must be finite and aligned with t")
                entered = np.flatnonzero(distances < override)
                result.update(
                    t_reach_s=float(t[entered[0]]) if len(entered) else None,
                    goal_entry_status="entered" if len(entered) else "not_entered",
                )
    except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as exc:
        notes.append(f"Invalid trajectory diagnostics: {exc}")
        # Do not discard an acceleration result if only goal reconstruction failed.
        if result["qacc_status"] != "available":
            result["qacc_status"] = "invalid"
    return result


def observed_torque_peak(directory):
    """Return the verified peak applied torque, excluding terminal padding."""
    directory = Path(directory)
    manifest, status = read_object(directory / "manifest.json", [])
    if status == "invalid":
        return None
    return raw_diagnostics(directory, manifest, None, []).get("torque_peak")


def _acceleration_reference(manifest, robot_name):
    model = manifest.get("robot_model")
    if isinstance(model, dict) and "acceleration_reference_rad_s2" in model:
        return model["acceleration_reference_rad_s2"]
    # Older archives predate the recorded acceleration reference.
    robot = ROBOTS.get(robot_name)
    return robot.acceleration_reference_rad_s2 if robot is not None else None


def summarize_run(start_id, directory, evaluation, *, recompute=False, window_radius_m=None):
    row, _ = _summarize_run(start_id, directory, evaluation, recompute=recompute,
                           window_radius_m=window_radius_m)
    return row


def _summarize_run(start_id, directory, evaluation, *, recompute=False, window_radius_m=None):
    notes = []
    row = dict.fromkeys(FIELDS)
    row.update(
        start_id=start_id,
        run_id=str(directory),
        run_dir=str(directory),
        status="missing",
        goal_criterion="saved_success",
        goal_entry_status="unavailable",
        metrics_status="missing",
        barrier_exit_status="not_evaluated",
        qacc_status="missing_trajectory",
    )
    thresholds = evaluation.get("tracking_thresholds", {})
    row["tracking_thresholds"] = json.dumps(thresholds, sort_keys=True) if thresholds else None
    override = evaluation.get("goal_threshold_m")
    if override is not None:
        row.update(goal_criterion="final_distance_m < goal_threshold_m", goal_threshold_m=override)
    if not directory.is_dir():
        row["notes"] = "Run directory is missing"
        return row, RunObservation()
    manifest, manifest_state = read_object(directory / "manifest.json", notes)
    if manifest.get("error"):
        notes.append(f"{manifest.get('failure_stage', 'run')}: {manifest['error']}")
    metrics, row["metrics_status"] = read_object(directory / "metrics.json", notes)
    metrics_hash = manifest.get("artifact_sha256", {}).get("metrics.json")
    if row["metrics_status"] == "available" and metrics_hash is not None:
        if sha256(directory / "metrics.json") != metrics_hash:
            metrics = {}
            row["metrics_status"] = "invalid"
            notes.append("Saved metrics hash does not match the run")
    status = manifest.get("status")
    row["status"] = (
        status
        if isinstance(status, str)
        else ("missing_status" if manifest_state == "available" else f"{manifest_state}_manifest")
    )
    diagnostics = evaluation.get("diagnostics", False)
    if status == "complete" and (recompute or diagnostics or row["metrics_status"] == "missing") and (
        "evaluation_schema" in manifest or "trajectory_sha256" in manifest or "artifact_sha256" in manifest
    ):
        try:
            metrics = evaluate_saved_run(directory, manifest, window_radius_m=window_radius_m,
                                         diagnostics=diagnostics)
            row["metrics_status"] = "recomputed"
        except (OSError, KeyError, ValueError, TypeError, EOFError, BadZipFile, yaml.YAMLError) as exc:
            metrics = {}
            row["metrics_status"] = "invalid"
            notes.append(f"Cannot evaluate saved run: {exc}")
    row["start_id"] = manifest.get("start_id", start_id)
    for key in ("pair_id", "member", "initialization_status", "initialization_mode", "task_orientation", "task_position_mode",
                "sigma_rotation_length_m", "config_sha256"):
        row[key] = manifest.get(key)
    locks = manifest.get("fixed_joints_rad", manifest.get("robot_model", {}).get("fixed_joints_rad"))
    if locks is not None:
        row["fixed_joints_rad"] = json.dumps(locks, sort_keys=True)
    initialization = manifest.get("initialization") or {}
    row["approach_reason"] = initialization.get("reason")
    row["approach_duration_s"] = scalar(initialization, "duration_s", notes)
    for key in ("position_error_m", "x0_margin_m"):
        row[key] = scalar(manifest, key, notes)
    termination = manifest.get("termination") or {}
    row["termination_reason"] = termination.get("reason")
    row["duration_s"] = scalar(termination, "duration_s", notes)
    row["hold_window_max_abs_qdot_rad_s"] = scalar(termination, "hold_window_max_abs_qdot_rad_s", notes)
    row["mse_window_complete"] = scalar(metrics, "mse_window_complete", notes, boolean=True)
    saved_config = manifest.get("config", {})
    for key in ("model", "robot", "controller"):
        row[key] = manifest.get(key, saved_config.get(key))
    pulse = manifest.get("disturbance", saved_config.get("disturbance"))
    if pulse is not None:
        row["pulse"] = json.dumps(pulse, sort_keys=True)
    for key in METRICS:
        row[key] = scalar(metrics, key, notes, boolean=(key == "domain_exit"))
    # An ordinary metrics file already contains torque_saturation_fraction.
    if diagnostics or "t_sigma_min_s" in metrics or "peak_abs_qd_rad_s" in metrics:
        row.update({key: scalar(metrics, key, notes) for key in DIAGNOSTIC_METRICS})
    if row["sigma_min_start"] is None:
        row["sigma_min_start"] = scalar(manifest, "sigma_min_start", notes)
    row["finite"] = scalar(metrics, "finite", notes, boolean=True)
    row["barrier_exit"] = scalar(metrics, "barrier_exit", notes, boolean=True)
    if row["barrier_exit"] is not None:
        row["barrier_exit_status"] = "evaluated"
    if "perturbation" in manifest:
        plan = manifest["perturbation"]
        calibration = plan.get("calibration") or {}
        for key in PULSE_METRICS:
            if key.startswith("calibration_"):
                row[key] = scalar(calibration, key.removeprefix("calibration_"), notes)
            else:
                row[key] = scalar(metrics, key, notes)
        row.update(barrier_exit_status=plan["barrier_status"],
                   calibration_region=calibration.get("region"),
                   calibration_status=calibration.get("status"))

    if override is not None:
        row["t_reach_s"] = None
    else:
        # The saved success flag remains authoritative; this only records its radius.
        path = directory / "config_resolved.yaml"
        if (path.is_file() or saved_config) and "embedding" in manifest:
            try:
                cfg = read_config(directory, manifest)
                radius = cfg["sim"]["success_frac"] * manifest["embedding"]["L_m"]
                if not isinstance(radius, bool) and math.isfinite(radius) and radius > 0:
                    row["goal_threshold_m"] = radius
            except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
                notes.append(f"Cannot read saved goal radius: {exc}")
    raw = raw_diagnostics(directory, manifest, override, notes)
    observation = RunObservation(raw.pop("torque_peak", None), _acceleration_reference(manifest, row["robot"]))
    row.update(raw)
    if row["status"] == "complete" and row["finite"] is not False:
        if override is not None:
            if row["final_distance_m"] is not None:
                row["goal_failure"] = not row["final_distance_m"] < override
            reached, ideal_reached = row["t_reach_s"], row["t_reach_ideal_s"]
            row["reach_delay_s"] = reached - ideal_reached if None not in (reached, ideal_reached) else None
        else:
            success = scalar(metrics, "success", notes, boolean=True)
            row["goal_failure"] = None if success is None else not success
            if "t_reach_s" in metrics:
                row["goal_entry_status"] = (
                    "not_entered"
                    if metrics["t_reach_s"] is None
                    else ("entered" if row["t_reach_s"] is not None else "unavailable")
                )
        if thresholds:
            comparisons = [
                row[key] > limit if row[key] is not None else None
                for key, limit in thresholds.items()
            ]
            row["tracking_failure"] = (
                True
                if True in comparisons
                else (False if all(value is False for value in comparisons) else None)
            )
        if row["min_clearance_m"] is not None:
            # The source unsafe-level convention includes its boundary (level <= 0).
            row["obstacle_entry"] = row["min_clearance_m"] <= 0
    else:
        notes.append("Task decisions unavailable: run is not complete or has nonfinite states")
        row.update(t_reach_s=None, reach_delay_s=None, goal_entry_status="unavailable")
        if row["qacc_status"] == "available":
            row["qacc_status"] = "available_partial"
    if not thresholds:
        notes.append("Tracking failure not evaluated: no threshold supplied")
    evaluation_notes = metrics.get("evaluation_notes")
    if isinstance(evaluation_notes, list):
        notes.extend(note for note in evaluation_notes if isinstance(note, str))
    row["goal_success"] = None if row["goal_failure"] is None else not row["goal_failure"]
    row["notes"] = "; ".join(notes) or None
    return row, observation


def aggregate(batch_dir, *, starts=None, evaluation=None, output=None, barrier_model=None,
              recompute=False, window_radius_mm=None):
    batch_dir = Path(batch_dir).resolve()
    if not batch_dir.is_dir():
        raise ValueError(f"Input directory does not exist: {batch_dir}")
    window_radius_m = None
    if window_radius_mm is not None:
        if not recompute:
            raise ValueError("--window-radius-mm requires --recompute")
        window_radius_m = window_radius_mm / 1000
        if isinstance(window_radius_mm, bool) or not math.isfinite(window_radius_m) or window_radius_m <= 0:
            raise ValueError("--window-radius-mm must be finite and positive")
        if output is not None:
            parent = Path(output).resolve().parent
            if parent.is_relative_to(batch_dir) or parent.exists():
                raise ValueError("--window-radius-mm requires a new output directory outside the input directory")
    cfg = load_evaluation(evaluation)
    if barrier_model is not None and not Path(barrier_model).is_file():
        raise ValueError(f"Barrier model does not exist: {barrier_model}")
    entries, planned = run_entries(batch_dir, starts)
    study_runs = batch_dir / "study_runs.csv"
    planned_study = {}
    if starts is None and not planned and study_runs.is_file():
        with study_runs.open(newline="", encoding="utf-8") as handle:
            planned_study = {(batch_dir / row["run_dir"]).resolve(): row for row in csv.DictReader(handle)}
        present = {path for _, path in entries}
        entries.extend((row["start_id"], path) for path, row in planned_study.items() if path not in present)
        planned = True
    elif planned:
        with Path(starts or batch_dir / "starts.csv").open(newline="", encoding="utf-8") as handle:
            planned_study = {(batch_dir / row["run_dir"]).resolve(): row for row in csv.DictReader(handle)}
    rows = []
    observations = {}
    for start_id, directory in entries:
        row, observation = _summarize_run(start_id, directory, cfg, recompute=recompute,
                                          window_radius_m=window_radius_m)
        rows.append(row)
        observations[row["run_dir"]] = observation
    batch_manifest = batch_dir / "batch.json"
    batch_settings, _ = read_object(batch_manifest, []) if planned and batch_manifest.is_file() else ({}, "missing")
    for row in rows:
        plan = {**batch_settings, **planned_study.get(Path(row["run_dir"]), {})}
        if plan and row["status"] == "missing":
            for name in ("start_id", "robot", "model", "controller", "pulse", "pair_id", "member", "initialization_mode"):
                if plan.get(name) not in (None, "", "NA"):
                    row[name] = plan[name]
            row["notes"] = "Planned run has not been executed"
    if output is None:
        path = (Path(mkdtemp(prefix="plane-metrics-")) if recompute else batch_dir) / "runs.csv"
    else:
        path = Path(output)
    if path.resolve().suffix != ".csv" or path.resolve().name in {"starts.csv", "study_runs.csv", "planned_starts.csv"}:
        raise ValueError("Derived run tables must be written to a .csv file")
    path.parent.mkdir(parents=True, exist_ok=window_radius_mm is None or output is None)
    reports = []
    for row in rows:
        report = {"start_id": row["start_id"], "status": "not_evaluated"}
        if barrier_model is not None:
            from evaluation.barrier import evaluate_run

            try:
                report = evaluate_run(row["run_dir"], barrier_model, row["start_id"])
            except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, BadZipFile) as exc:
                report.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
        elif "calibration_region" in row:
            status = ("recorded_in_metrics" if row["barrier_exit"] is not None
                      else "unavailable" if row["barrier_exit_status"] == "unavailable"
                      else "not_evaluated")
            report.update(status=status, box_exit=row["domain_exit"], barrier_exit=row["barrier_exit"])
            row["sampled_barrier_exit"] = row["barrier_exit"]
        if row.get("member"):
            report.update(member=row["member"], pair_id=row.get("pair_id"))
        reports.append(report)
        if report["status"] == "evaluated":
            row["sampled_barrier_exit"] = report["paths"]["tcp"]["positive_samples_inside"] > 0
    fields = FIELDS
    if any("calibration_region" in row for row in rows):
        fields += (*PULSE_METRICS, "calibration_region", "calibration_status")
    if cfg.get("diagnostics") or any("t_sigma_min_s" in row for row in rows):
        fields += DIAGNOSTIC_METRICS
    write_csv(path, fields, rows)
    write_json(path.with_name("barrier.json"), {"runs": reports})
    write_summary(path.with_name("summary.md"), rows, observations, reports, window_radius_mm=window_radius_mm)
    return path, rows, planned


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch_dir", type=Path, help="saved run directory or batch directory")
    parser.add_argument(
        "--starts",
        type=Path,
        help="CSV with unique start_id,run_dir; default: batch_dir/starts.csv if present",
    )
    parser.add_argument(
        "--evaluation", type=Path, help="YAML with explicit goal/tracking thresholds or saved-signal diagnostics"
    )
    parser.add_argument(
        "--output", type=Path,
        help="output CSV; defaults to batch_dir/runs.csv or a new temporary directory with --recompute",
    )
    parser.add_argument(
        "--barrier-model", type=Path,
        help="trusted local model_b.pth for separate ideal/TCP sampled checks; default: NA",
    )
    parser.add_argument("--recompute", action="store_true", help="calculate metrics from verified raw trajectories")
    parser.add_argument("--window-radius-mm", type=float,
                        help="ideal goal radius for the MSE window; requires --recompute and a new output directory")
    args = parser.parse_args(argv)
    try:
        path, rows, planned = aggregate(
            args.batch_dir, starts=args.starts, evaluation=args.evaluation, output=args.output,
            barrier_model=args.barrier_model, recompute=args.recompute, window_radius_mm=args.window_radius_mm,
        )
    except (OSError, ValueError, yaml.YAMLError) as exc:
        parser.exit(2, f"Aggregation error: {exc}\n")
    print(f"Saved table: {path.resolve()}")
    print(f"Saved summary: {path.with_name('summary.md').resolve()}")
    print(f"Saved Barrier checks: {path.with_name('barrier.json').resolve()}")
    source = (
        "single run"
        if (args.batch_dir / "manifest.json").is_file()
        else ("planned starts" if planned else "discovered runs")
    )
    print(f"Rows: {len(rows)}; source: {source}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
