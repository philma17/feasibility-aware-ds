"""Statistics and Markdown sections for evaluated simulation runs."""

from collections import Counter
from dataclasses import dataclass
import math

import numpy as np

from evaluation.run_artifacts import write_text


EVENTS = (
    "goal_failure",
    "tracking_failure",
    "obstacle_entry",
    "domain_exit",
    "barrier_exit",
    "torque_saturation",
    "nonfinite",
)


@dataclass(frozen=True)
class RunObservation:
    torque_peak: float | None = None
    acceleration_reference: float | None = None


def event_value(row, event):
    """Read existing flags from typed rows or CSV; unavailable is never false."""
    if event not in EVENTS:
        raise ValueError(f"Unknown event: {event}")
    key = {"torque_saturation": "torque_saturation_steps", "nonfinite": "finite"}.get(
        event, event
    )
    value = row.get(key)
    if event == "torque_saturation":
        if isinstance(value, bool):
            return None
        try:
            steps = float(value)
        except (TypeError, ValueError):
            return None
        return steps > 0 if math.isfinite(steps) and steps >= 0 else None
    if isinstance(value, str):
        value = {"true": True, "false": False}.get(value.lower())
    if not isinstance(value, bool):
        return None
    return not value if event == "nonfinite" else value


def finite_pairs(rows, key):
    """Use only available finite numeric observations; zero remains a valid value."""
    return [
        (row["start_id"], row[key])
        for row in rows
        if not isinstance(row.get(key), bool)
        and isinstance(row.get(key), (int, float))
        and math.isfinite(row[key])
    ]


def metric_statistics(rows, key):
    """Describe saved per-run values, using sample SD and linear-interpolated quartiles."""
    pairs = finite_pairs(rows, key)
    result = dict.fromkeys(("mean", "sd", "median", "q1", "q3", "minimum", "maximum"))
    result.update(n=len(pairs), min_ids=[], max_ids=[])
    if pairs:
        values = np.array([value for _, value in pairs])
        q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75], method="linear")
        maximum = float(values.max())
        minimum = float(values.min())
        result.update(
            mean=float(values.mean()),
            sd=float(values.std(ddof=1)) if len(values) > 1 else None,
            median=float(median),
            q1=float(q1),
            q3=float(q3),
            maximum=maximum,
            minimum=minimum,
            min_ids=[start_id for start_id, value in pairs if value == minimum],
            max_ids=[start_id for start_id, value in pairs if value == maximum],
        )
    return result


def _number(value):
    return "NA" if value is None else f"{value:.9g}"

def _ids(values, checked=True):
    return ", ".join(f"`{value}`" for value in values) or ("keine" if checked else "NA")


def _tracking_section(rows, window_radius_mm):
    tracking = (("mse_sync_plane_m2", "Windowed task-space MSE", "mm²", 1e6),
                ("dtw_mean_plane_m", "Task-space DTW", "mm", 1e3),
                ("geom_dev_max_plane_m", "Max task-space geometric deviation", "mm", 1e3))
    goal = (("final_distance_m", "Final goal distance", "mm", 1e3),
            ("t_reach_s", "Goal entry time", "s", 1),
            ("reach_delay_s", "Reach delay", "s", 1))
    radius = "`success_frac * L`" if window_radius_mm is None else f"{window_radius_mm:g} mm"
    statuses = Counter(row["status"] for row in rows)
    window_policy = ("configured horizon when the ideal path never enters. Incomplete windows are unavailable."
                     if any(row.get("mse_window_complete") is not None for row in rows)
                     else "final sample when there is no entry.")
    lines = [
        "# Run summary", "",
        f"Rows: {len(rows)}. Technical status: "
        + ", ".join(f"{status}={count}" for status, count in sorted(statuses.items())) + ".",
        f"MSE, RMSE and perpendicular RMS use samples from time zero through the first ideal "
        f"sample inside the goal radius ({radius}), or through the {window_policy}",
        "Tracking n counts complete runs with finite=true and all three tracking metrics available. "
        "Goal statistics use available values from complete runs with finite=true. "
        "Reached n counts runs with a recorded goal entry time. "
        "Values are mean ± sample SD (SD=NA for n<2).", "",
        "| Model | Robot | Controller | Tracking n | Windowed task-space MSE [mm²] | Task-space DTW [mm] | "
        "Max task-space geometric deviation [mm] | Final goal distance [mm] | Reached n | Goal entry time [s] | Reach delay [s] |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    def group_for(row):
        label = row.get("controller") or "NA"
        if row.get("member"):
            label += " / " + row["member"]
        return row.get("model") or "NA", row.get("robot") or "NA", label

    groups = sorted({group_for(row) for row in rows if row.get("model")}) or [("NA", "NA", "NA")]
    extrema = []
    for group in groups:
        complete = [row for row in rows
                    if group_for(row) == group
                    and row["status"] == "complete" and row.get("finite") is True]
        valid = [row for row in complete if all(finite_pairs([row], key) for key, _, _, _ in tracking)]
        values = [str(len(valid))]
        for metric in (*tracking, *goal):
            key, label, unit, scale = metric
            stats = metric_statistics(valid if metric in tracking else complete, key)
            mean = None if stats["mean"] is None else scale * stats["mean"]
            sd = None if stats["sd"] is None else scale * stats["sd"]
            if key == "t_reach_s":
                values.append(str(stats["n"]))
            if mean is None:
                values.append("NA")
            elif sd is None:
                values.append(f"{mean:.3f} ± NA")
            else:
                values.append(f"{mean:.3f} ± {sd:.3f}")
            extrema.append((group, label, unit, scale, stats))
        lines.append("| " + " | ".join((*group, *values)) + " |")
    lines += ["", "| Metric | Unit | Minimum | Start ID(s) | Maximum | Start ID(s) |",
              "| --- | --- | ---: | --- | ---: | --- |"]
    for group, label, unit, scale, stats in extrema:
        if len(groups) > 1:
            label = " / ".join(group) + ": " + label
        minimum = None if stats["minimum"] is None else scale * stats["minimum"]
        maximum = None if stats["maximum"] is None else scale * stats["maximum"]
        lines.append(f"| {label} | {unit} | {_number(minimum)} | "
                     f"{_ids(stats['min_ids'], bool(stats['n']))} | {_number(maximum)} | "
                     f"{_ids(stats['max_ids'], bool(stats['n']))} |")

    legacy = [r for r in rows if r.get("mse_sync_m2") is not None and r.get("mse_sync_plane_m2") is None]
    if legacy:
        lines += ["", "Historical full-duration world-coordinate tracking (saved metric names)", "",
                  "| Model / robot / controller | MSE [mm²] | DTW [mm] |",
                  "| --- | ---: | ---: |"]
        for group in sorted({group_for(r) for r in legacy}):
            complete = [r for r in legacy if group_for(r) == group and r["status"] == "complete" and r["finite"]]
            values = []
            for key, factor in (("mse_sync_m2", 1e6), ("dtw_mean_m", 1e3)):
                mean = metric_statistics(complete, key)["mean"]
                values.append(_number(None if mean is None else mean * factor))
            lines.append("| " + " | ".join([" / ".join(group), *values]) + " |")
    return lines


def _peak_section(rows, observations):
    lines = []
    torque_rows = [dict(row, torque_peak=observations[row["run_dir"]].torque_peak) for row in rows]
    lines += ["", "| Observed peak | Unit | n | Maximum | Start ID(s) |",
              "| --- | --- | ---: | ---: | --- |"]
    for source, key, unit, scale in (
        (torque_rows, "torque_peak", "N·m", 1),
        (rows, "peak_applied_torque_ratio", "% of joint limit", 100),
        (rows, "peak_abs_qacc_rad_s2", "rad/s²", 1),
    ):
        pairs = finite_pairs(source, key)
        maximum = max((value for _, value in pairs), default=None)
        peak_ids = [start_id for start_id, value in pairs if value == maximum]
        label = "peak_abs_applied_torque_nm" if key == "torque_peak" else key
        value = None if maximum is None else scale * maximum
        lines.append(f"| `{label}` | {unit} | {len(pairs)} | {_number(value)} | "
                     f"{_ids(peak_ids, bool(pairs))} |")
    lines += ["", "Applied torque ratio is max over joints and executed intervals of "
              "|tau_applied,j| / tau_limit,j. This observed ratio is separate from commanded "
              "torque saturation. Torque and acceleration peaks exclude terminal padding; "
              "available partial-run peaks remain observations."]
    return lines


def _event_section(rows, observations):
    lines = []
    goal_criteria = sorted({
        f"{row['goal_criterion']}; radius={_number(row.get('goal_threshold_m'))} m"
        for row in rows if row.get("goal_criterion")
    })
    tracking = sorted({row["tracking_thresholds"] for row in rows if row.get("tracking_thresholds")})
    lines += ["", "Goal criterion: " + ("; ".join(goal_criteria) or "NA") + ".",
              "Explicit tracking thresholds: "
              + ("; ".join(f"`{v}`" for v in tracking) if tracking else "NA (not configured)")
              + ".", "",
              "| Event | Count | Evaluated denominator | NA | Affected start IDs |",
              "| --- | ---: | ---: | ---: | --- |"]
    for event in EVENTS:
        if event == "barrier_exit" and all(event_value(row, event) is None for row in rows):
            continue  # With no saved flag, use the explicit ideal/TCP sampled checks below.
        checks = [(row["start_id"], event_value(row, event)) for row in rows]
        evaluated = sum(value is not None for _, value in checks)
        affected = [start_id for start_id, value in checks if value is True]
        count = str(len(affected)) if evaluated else "NA"
        lines.append(f"| `{event}` | {count} | {evaluated} | {len(rows) - evaluated} | "
                     f"{_ids(affected, bool(evaluated))} |")
    references = {
        directory: observation.acceleration_reference for directory, observation in observations.items()
        if type(observation.acceleration_reference) in (int, float)
        and math.isfinite(observation.acceleration_reference)
        and observation.acceleration_reference > 0
    }
    accelerations = [
        (start_id, value, references[row["run_dir"]])
        for row in rows if row["run_dir"] in references
        for start_id, value in finite_pairs([row], "peak_abs_qacc_rad_s2")
    ]
    exceeded = [start_id for start_id, value, limit in accelerations if value > limit]
    label = ("FR3 acceleration reference exceeded in simulation (>10 rad/s²)"
             if all(value == 10.0 for value in references.values())
             else "Saved acceleration reference exceeded in simulation")
    lines += [f"| {label} | "
              f"{len(exceeded) if accelerations else 'NA'} | {len(accelerations)} | "
              f"{len(rows) - len(accelerations)} | {_ids(exceeded, bool(accelerations))} |", "",
              "Obstacle entry: clearance ≤ 0. Box exit: saved domain_exit. "
              "Torque saturation: saved torque_saturation_steps > 0. "
              "The acceleration reference is a simulation diagnostic. For historical FR3 runs "
              "without a recorded reference, use 10 rad/s². Runs without a configured reference are NA.", "",
              "| Trajectory | Event | Runs | Evaluated | NA | Samples | Affected start IDs | First sample |",
              "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |"]
    return lines


def _barrier_section(rows, barrier_reports):
    lines = []
    evaluated = [report for report in (barrier_reports or []) if report["status"] == "evaluated"]
    for name, label in (("ideal", "Ideal DS"), ("tcp", "TCP")):
        for event, count_key, time_key in (
            ("B>0 inside X", "positive_samples_inside", "first_positive_inside_s"),
            ("Box exit", "box_exit_samples", "first_box_exit_s"),
        ):
            affected = [report["start_id"] for report in evaluated
                        if report["paths"][name][count_key] > 0]
            samples = sum(report["paths"][name][count_key] for report in evaluated)
            firsts = sorted((report["paths"][name][time_key], report["start_id"])
                            for report in evaluated if report["paths"][name][time_key] is not None)
            first = (f"`{firsts[0][1]}` at {_number(firsts[0][0])} s" if firsts
                     else ("keine" if evaluated else "NA"))
            lines.append(f"| {label} | {event} | {len(affected) if evaluated else 'NA'} | "
                         f"{len(evaluated)} | {len(rows) - len(evaluated)} | "
                         f"{samples if evaluated else 'NA'} | {_ids(affected, bool(evaluated))} | {first} |")
    barrier_statuses = Counter(report["status"] for report in (barrier_reports or []))
    lines += ["", "X is the closed box domain.range. B>0 is strict and uses float32 model "
              "evaluation. Samples outside X are counted only as box exits. First sample "
              "means the minimum logged time across runs (ties use start-ID order); "
              "no crossing-time interpolation or continuous-time safety claim is made. "
              "Per-run counts, first times and input hashes are in barrier.json.",
              "Barrier evaluation status: " + (", ".join(f"{k}={v}" for k, v in sorted(barrier_statuses.items()))
              or "NA") + "."]
    return lines


def _posture_section(rows):
    lines = []
    posture = [r for r in rows if r.get("member") in ("nominal", "lower_sigma") and r.get("pair_id")]
    if posture:
        lines += ["", "### Paired posture differences", "",
                  "Differences are lower-sigma minus nominal for complete pairs with matching run settings.", "",
                  "| Pair | Robot | Orientation | Rotation scale [m/rad] | Δ start σ | Δ minimum σ | "
                  "Δ MSE [mm²] | Δ DTW [mm] | Goal success (nominal/lower) |",
                  "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
        comparisons = {}
        for r in posture:
            key = (r["pair_id"], r["config_sha256"], r["robot"], r["task_orientation"], r["sigma_rotation_length_m"])
            comparisons.setdefault(key, []).append(r)
        for (pair, _, robot, task, scale), members in comparisons.items():
            complete = {r["member"]: r for r in members if r["status"] == "complete" and r["finite"]}
            values = ["NA"] * 5
            if len(members) == len(complete) == 2:
                a, b = complete["nominal"], complete["lower_sigma"]
                keys = (("sigma_min_start", 1), ("sigma_min_run", 1),
                        ("mse_sync_plane_m2", 1e6), ("dtw_mean_plane_m", 1e3))
                values = [_number((b[k] - a[k]) * factor) if None not in (a[k], b[k]) else "NA"
                          for k, factor in keys]
                values.append(f"{a['goal_success']}/{b['goal_success']}")
            lines.append("| " + " | ".join([pair, robot or "NA", task or "NA", _number(scale), *values]) + " |")
    return lines


def write_summary(path, rows, observations, barrier_reports=None, *, window_radius_mm=None):
    """Render tracking, peaks, events, and comparisons for the evaluated runs."""
    lines = _tracking_section(rows, window_radius_mm)
    lines.extend(_peak_section(rows, observations))
    lines.extend(_event_section(rows, observations))
    lines.extend(_barrier_section(rows, barrier_reports))
    lines.extend(_posture_section(rows))
    technical = [row["start_id"] for row in rows if row["status"] != "complete"]
    lines.extend(["", "Runs with technical status other than complete: " + _ids(technical) + ".", ""])
    write_text(path, "\n".join(lines))
