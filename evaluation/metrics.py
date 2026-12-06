"""Tracking in task coordinates and clearance in the model domain."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from evaluation.barrier import saved_model_inputs
from evaluation.run_artifacts import read_config, read_trajectory, sha256
from sim.geometry import UnsafeSet
from sim.trajectory import arclength as arclength, point_to_polyline, pulse_interval, resample_arclength


DIAGNOSTIC_METRICS = (
    "t_sigma_min_s",
    "task_rank_min", "task_rank_max", "task_rank_changes",
    "pic_projector_rank_min", "pic_projector_rank_max", "pic_projector_rank_changes",
    "servo_dls_min_sigma_unscaled", "servo_dls_active_steps", "servo_dls_active_fraction",
    "servo_dls_first_active_s",
    "peak_abs_qd_rad_s", "peak_abs_commanded_torque_nm", "peak_abs_applied_torque_nm",
    "torque_saturation_fraction", "actuator_saturation_steps",
)


def joint_signal_peak(signal, row_counts, stop):
    if (signal is not None and signal.ndim == 2 and signal.shape[0] in row_counts
            and signal.shape[1] > 0 and stop > 0 and np.isfinite(signal[:stop]).all()):
        return float(np.abs(signal[:stop]).max())
    return None


def peak_torque_ratio(torque, limits):
    magnitude = np.abs(torque)
    zero = np.asarray(limits) == 0
    if not magnitude.size or np.any(magnitude[..., zero] > 0):
        return None
    ratios = np.zeros_like(magnitude, dtype=float)
    np.divide(magnitude, limits, out=ratios, where=~zero)
    return float(ratios.max())


def chamfer(P: np.ndarray, Q: np.ndarray, n: int = 1000):
    Pr, Qr = (resample_arclength(P, n), resample_arclength(Q, n))
    d1 = point_to_polyline(Pr, Qr)
    d2 = point_to_polyline(Qr, Pr)
    return (0.5 * (d1.mean() + d2.mean()), max(d1.max(), d2.max()))


def frechet_discrete(P: np.ndarray, Q: np.ndarray, n: int = 400) -> float:
    Pr, Qr = (resample_arclength(P, n), resample_arclength(Q, n))
    D = np.linalg.norm(Pr[:, None] - Qr[None], axis=2).tolist()
    prev = np.maximum.accumulate(np.asarray(D[0])).tolist()
    for i in range(1, n):
        Di = D[i]
        row = [max(prev[0], Di[0])] + [0.0] * (n - 1)
        for j in range(1, n):
            a = prev[j] if prev[j] < prev[j - 1] else prev[j - 1]
            if row[j - 1] < a:
                a = row[j - 1]
            row[j] = a if a > Di[j] else Di[j]
        prev = row
    return float(prev[-1])


def dtw_mean(P: np.ndarray, Q: np.ndarray, n: int = 400) -> float:
    Pr, Qr = (resample_arclength(P, n), resample_arclength(Q, n))
    D = np.linalg.norm(Pr[:, None] - Qr[None], axis=2).tolist()
    inf = float("inf")
    Cp = [0.0] + [inf] * n
    Kp = [0] * (n + 1)
    for i in range(1, n + 1):
        Di = D[i - 1]
        Cr = [inf] * (n + 1)
        Kr = [0] * (n + 1)
        for j in range(1, n + 1):
            c, k = (Cp[j - 1], Kp[j - 1])
            if Cp[j] < c:
                c, k = (Cp[j], Kp[j])
            if Cr[j - 1] < c:
                c, k = (Cr[j - 1], Kr[j - 1])
            Cr[j] = Di[j - 1] + c
            Kr[j] = k + 1
        Cp, Kp = (Cr, Kr)
    return float(Cp[n] / Kp[n])


def tracking_metrics(
    P, P_id, goal, L, times, success_frac, origin, axes, *, window_radius_m=None,
    ideal_full=None, dt=None,
) -> tuple[dict, np.ndarray, np.ndarray]:
    """Measure task-coordinate tracking through ideal goal entry.

    Supply the ideal sampling interval `dt` when the window can extend beyond
    the measured timestamps.
    """
    if times is None or len(times) != len(P):
        raise ValueError("Tracking requires one timestamp per trajectory sample")
    plane, ideal_plane = (P - origin) @ axes, (P_id - origin) @ axes
    e = np.linalg.norm(plane - ideal_plane, axis=1)
    g = point_to_polyline(plane, ideal_plane)
    ch_mean, ch_max = chamfer(plane, ideal_plane)
    dist_goal = np.linalg.norm(P - goal, axis=1)
    radius = success_frac * L
    reached = np.flatnonzero(dist_goal < radius)
    ideal_radius = radius if window_radius_m is None else window_radius_m
    ideal_reference = P_id if ideal_full is None else ideal_full
    ideal_reached = np.flatnonzero(np.linalg.norm(ideal_reference - goal, axis=1) < ideal_radius)
    window_end = ideal_reached[0] if len(ideal_reached) else len(ideal_reference) - 1
    complete = window_end < len(times)
    if not complete and (dt is None or not np.isfinite(dt) or dt <= 0):
        raise ValueError("An incomplete tracking window requires a finite, positive ideal dt")
    end_time = float(times[window_end]) if complete else float(window_end * dt)
    window = slice(0, window_end + 1)
    t_reach = float(times[reached[0]]) if len(reached) else None
    t_reach_ideal = end_time if len(ideal_reached) else None
    reach_delay = t_reach - t_reach_ideal if None not in (t_reach, t_reach_ideal) else None
    mse = float(np.mean(e[window] ** 2)) if complete else None
    metrics = {
        "final_goal_err_m": float(dist_goal[-1]),
        "mse_sync_plane_m2": mse,
        "rmse_sync_plane_m": float(np.sqrt(mse)) if complete else None,
        "max_err_sync_plane_m": float(e.max()),
        "t_max_err_sync_plane_s": float(times[np.argmax(e)]),
        "geom_dev_mean_plane_m": float(g.mean()),
        "geom_dev_max_plane_m": float(g.max()),
        "chamfer_mean_plane_m": float(ch_mean),
        "hausdorff_plane_m": float(ch_max),
        "frechet_plane_m": frechet_discrete(plane, ideal_plane),
        "dtw_mean_plane_m": dtw_mean(plane, ideal_plane),
        "t_reach_s": t_reach,
        "t_reach_ideal_s": t_reach_ideal,
        "mse_window_end_s": end_time,
        "reach_delay_s": reach_delay,
    }
    if ideal_full is not None:
        metrics["mse_window_complete"] = bool(complete)
    if axes.shape[1] == 2:
        normal = np.cross(axes[:, 0], axes[:, 1])
        perp = (P - P_id) @ normal
        metrics.update(perp_rms_m=float(np.sqrt(np.mean(perp[window] ** 2))) if complete else None,
                       perp_max_m=float(np.max(np.abs(perp))))
    return metrics, e, g


def perturbation_metrics(tr, manifest):
    """Compare the matched TCP control and both ideal references on their own windows."""

    plan = manifest["perturbation"]
    times = tr["t"]
    k, end = pulse_interval(plan["pulse"], float(times[1] - times[0]), len(times) - 1)
    position = tr["P"]
    epsilon = plan["recovery_epsilon_m"]
    paired_error = np.linalg.norm(position[k:] - tr["P_control"][k:], axis=1)
    recovered = np.flatnonzero(paired_error[end - k:] <= epsilon)
    intervals = slice(k, len(times) - 1)
    saturated = tr.get("torque_saturated")
    if saturated is None:
        saturated = np.any(tr["tau_cmd"][:len(times) - 1] != tr["tau_applied"][:len(times) - 1], axis=1)
    result = {
        "pulse_start_s": float(times[k]),
        "pulse_end_s": float(times[end]),
        "pulse_amplitude_N": plan["amplitude_N"],
        "recovery_window_end_s": float(times[-1]),
        "recovery_epsilon_m": epsilon,
        "recovery_max_deflection_m": float(paired_error.max()),
        "recovery_time_s": float(times[end + recovered[0]] - times[end]) if len(recovered) else None,
        "recovery_peak_applied_torque_Nm": float(np.abs(tr["tau_applied"][intervals]).max()),
        "recovery_peak_qacc_rad_s2": float(np.abs(tr["qacc"][intervals]).max()),
        "recovery_saturation_steps": int(saturated[intervals].sum()),
        "recovery_saturation_fraction": float(saturated[intervals].mean()),
        "barrier_exit_status": plan["barrier_status"],
        "calibration": plan["calibration"],
    }
    axes = np.asarray(manifest["embedding"]["axes"])[:, :2]
    actual = position[end:] @ axes
    for label, reference in (("original_ideal", tr["P_ideal"][end:]),
                             ("post_pulse_ideal", tr["P_ideal_post_pulse"])):
        target = reference @ axes
        result[f"{label}_mse_xy_m2"] = float(np.mean(np.sum((actual - target) ** 2, axis=1)))
        result[f"{label}_dtw_xy_m"] = dtw_mean(actual, target)

    box_m = tr["clearance_box_m"]
    result.update(min_box_clearance_m=float(box_m.min()),
                  domain_exit_duration_s=float(np.diff(times)[box_m[:-1] < 0].sum()),
                  domain_exit_depth_m=float(max(0.0, -box_m.min())))
    if "barrier_B_in_X" in tr:
        outside = tr["barrier_B_in_X"] > 0
        indices = np.flatnonzero(outside)
        barrier_m = tr["clearance_barrier_m"]
        green_m = np.minimum(box_m, barrier_m).min()
        depth = -barrier_m[outside].min() if len(indices) else 0.0
        result.update(
            min_green_clearance_m=float(green_m) if np.isfinite(green_m) else None,
            barrier_exit=bool(len(indices)),
            barrier_exit_time_s=float(times[indices[0]]) if len(indices) else None,
            barrier_exit_duration_s=float(np.diff(times)[outside[:-1]].sum()),
            barrier_exit_depth_m=float(depth) if np.isfinite(depth) else None,
        )
    return result


def diagnostic_metrics(tr, times, controller, servo_report):
    """Summarize measured states and executed intervals with their original definitions."""
    if times.ndim != 1 or not times.size:
        raise ValueError("Diagnostics require at least one timestamp in a one-dimensional array")
    n = len(times) - 1
    metrics = {}
    sigma = tr.get("sigma_min_task")
    if sigma is not None and sigma.shape == times.shape and np.isfinite(sigma).all():
        metrics["t_sigma_min_s"] = float(times[np.argmin(sigma)])

    def ranks(prefix, values, rows):
        if values is not None and values.shape == (rows,) and np.isfinite(values).all():
            metrics.update({
                f"{prefix}_rank_min": int(values.min()),
                f"{prefix}_rank_max": int(values.max()),
                f"{prefix}_rank_changes": int(np.count_nonzero(np.diff(values))),
            })

    ranks("task", tr.get("task_rank"), n + 1)
    q, null_dim = tr.get("Q"), tr.get("null_dim")
    if controller == "pic" and q is not None and q.ndim == 2 and null_dim is not None:
        if null_dim.shape in ((n,), (n + 1,)):
            ranks("pic_projector", q.shape[1] - null_dim[:n], n)

    commanded, applied = tr.get("tau_cmd"), tr.get("tau_applied")
    metrics.update(
        peak_abs_qd_rad_s=joint_signal_peak(tr.get("QD"), (n + 1,), n + 1),
        peak_abs_commanded_torque_nm=joint_signal_peak(commanded, (n, n + 1), n),
        peak_abs_applied_torque_nm=joint_signal_peak(applied, (n, n + 1), n),
    )
    if controller == "pic":
        if (metrics["peak_abs_commanded_torque_nm"] is not None
                and metrics["peak_abs_applied_torque_nm"] is not None
                and commanded.shape[1] == applied.shape[1]):
            metrics["actuator_saturation_steps"] = int(np.any(commanded[:n] != applied[:n], axis=1).sum())
    elif controller == "servo":
        raw_sigma = tr.get("servo_dls_sigma_min_unscaled")
        if raw_sigma is not None and raw_sigma.shape == (n,) and np.isfinite(raw_sigma).all():
            metrics["servo_dls_min_sigma_unscaled"] = float(raw_sigma.min())
        else:
            saved_sigma = servo_report.get("min_sigma_min")
            if type(saved_sigma) in (int, float) and np.isfinite(saved_sigma):
                metrics["servo_dls_min_sigma_unscaled"] = saved_sigma
        count = servo_report.get("n_damped_steps")
        lam2 = tr.get("servo_dls_lambda2")
        if lam2 is not None and lam2.shape == (n,) and np.isfinite(lam2).all():
            active = np.flatnonzero(lam2 > 0)
            count = len(active)
            metrics["servo_dls_first_active_s"] = float(times[active[0]]) if count else None
        if type(count) is int and 0 <= count <= n:
            metrics.update(servo_dls_active_steps=count, servo_dls_active_fraction=count / n)
        saturated = servo_report.get("n_force_sat_steps")
        if type(saturated) is int and 0 <= saturated <= n:
            metrics["actuator_saturation_steps"] = saturated
    return metrics


def summarize_trajectory(tr, cfg, manifest, tracking=None, *, window_radius_m=None, diagnostics=None):
    """Evaluate logged samples using the coordinates and limits recorded by the producer."""
    metrics = {}
    times = tr.get("t")
    if times is not None and (times.ndim != 1 or not times.size):
        raise ValueError("Saved trajectory timestamps must be a nonempty one-dimensional array")
    n = len(times) - 1 if times is not None else None
    measured, ideal = tr.get("P"), tr.get("P_ideal")
    embedding = manifest.get("embedding")
    inputs = manifest.get("evaluation_inputs", {})
    if n is not None:
        metrics.update(n_intervals=n, n_states=len(times))
    sigma = tr.get("sigma_min_task")
    if sigma is not None and times is not None and sigma.shape == times.shape and np.isfinite(sigma).all():
        metrics.update(sigma_min_start=float(sigma[0]), sigma_min_run=float(sigma.min()))
    if cfg.get("task", {}).get("orientation") in ("axis5", "hold") and "ori_err" in tr:
        error = tr["ori_err"]
        if len(error) and np.isfinite(error).all():
            metrics.update(max_ori_err_rad=float(error.max()), final_ori_err_rad=float(error[-1]))
    if "Q" in tr and "QD" in tr:
        metrics["finite"] = bool(np.isfinite(tr["Q"]).all() and np.isfinite(tr["QD"]).all())
    if measured is not None and len(measured) and np.isfinite(measured).all() and embedding is not None:
        scale = embedding["L_m"]
        anchor = np.asarray(embedding["anchor_n"], float)
        axes = np.asarray(embedding["axes"], float)
        origin = np.asarray(embedding["origin"], float)
        goal = origin - scale * (anchor @ axes.T)
        distance = np.linalg.norm(measured - goal, axis=1)
        sim = cfg["sim"]
        radius = sim["success_frac"] * scale
        metrics.update(success=bool(distance[-1] < radius), final_distance_m=float(distance[-1]))
        shortened_mode = manifest.get("termination", {}).get("mode") in ("goal_entry", "goal_settled")
        if (ideal is not None and ideal.shape == measured.shape and (len(ideal) > 1 or shortened_mode)
                and np.isfinite(ideal).all()):
            if tracking is None or window_radius_m is not None:
                reference = tr.get("P_ideal_full", ideal) if shortened_mode else None
                tracking, _, _ = tracking_metrics(
                    measured, ideal, goal, scale, times, sim["success_frac"], origin, axes,
                    window_radius_m=window_radius_m, ideal_full=reference, dt=sim.get("dt"),
                )
            metrics.update(tracking)
            if (not shortened_mode and sim.get("start_criterion") != "closest_to_reference"
                    and cfg.get("task", {}).get("orientation") != "axis5"):
                # Preserve the original full-horizon, world-coordinate measures for legacy configs.
                error = np.linalg.norm(measured - ideal, axis=1)
                deviation = point_to_polyline(measured, ideal)
                chamfer_mean, hausdorff = chamfer(measured, ideal)
                mse = float(np.mean(error**2))
                metrics.update(mse_sync_m2=mse, rmse_sync_m=float(np.sqrt(mse)),
                               max_err_sync_m=float(error.max()), t_max_err_sync_s=float(times[error.argmax()]),
                               geom_dev_mean_m=float(deviation.mean()), geom_dev_max_m=float(deviation.max()),
                               chamfer_mean_m=float(chamfer_mean), hausdorff_m=float(hausdorff),
                               frechet_m=frechet_discrete(measured, ideal), dtw_mean_m=dtw_mean(measured, ideal))
        elif times is not None and len(times) == len(distance):
            reached = np.flatnonzero(distance < radius)
            metrics["t_reach_s"] = float(times[reached[0]]) if len(reached) else None

    limits = inputs.get("torque_limit_Nm", tr.get("tau_limit"))
    if n is not None and n > 0 and limits is not None:
        limits = np.asarray(limits)
        for name in ("tau_cmd", "tau_applied"):
            torque = tr.get(name)
            if torque is None or torque.shape not in ((n, len(limits)), (n + 1, len(limits))):
                continue
            if not np.isfinite(torque[:n]).all():
                continue
            if name == "tau_cmd":
                saturated = np.any(np.abs(torque[:n]) > limits + 1e-9, axis=1)
                metrics.update(torque_saturation_steps=int(saturated.sum()),
                               torque_saturation_fraction=float(saturated.mean()))
            else:
                metrics["peak_applied_torque_ratio"] = peak_torque_ratio(torque[:n], limits)

    normalized = tr.get("Xn")
    domain = inputs.get("domain")
    if normalized is not None and len(normalized) and np.isfinite(normalized).all():
        if domain is not None:
            domain = np.asarray(domain)
            outside = np.any((normalized < domain[:, 0]) | (normalized > domain[:, 1]), axis=1)
            metrics["domain_exit"] = bool(outside.any())
            if times is not None and len(times) == len(outside):
                metrics["domain_exit_time_s"] = float(times[np.argmax(outside)]) if outside.any() else None
        if inputs.get("unsafe") is not None and embedding is not None:
            unsafe = UnsafeSet(inputs["unsafe"], normalized.shape[1])
            if unsafe.supported:
                metrics["min_clearance_m"] = float((embedding["L_m"] * unsafe.signed_distance(normalized)).min())
    clearance = tr.get("clearance_m")
    if "min_clearance_m" not in metrics and clearance is not None and len(clearance) and np.isfinite(clearance).all():
        metrics["min_clearance_m"] = float(clearance.min())
    metrics.setdefault("min_clearance_m", None)
    metrics["clearance_status"] = inputs.get("clearance_status")
    if "P_control" in tr:
        metrics.update(perturbation_metrics(tr, manifest))
    if diagnostics is not None and n is not None and times.ndim == 1 and n > 0 and np.isfinite(times).all():
        metrics.update(diagnostic_metrics(tr, times, cfg.get("controller", manifest.get("controller")), diagnostics))
    return metrics


def evaluate_saved_run(directory, manifest=None, *, tracking=None, window_radius_m=None, diagnostics=False):
    """Compute derived metrics without constructing a live simulation case."""
    directory = Path(directory)
    if manifest is None:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    trajectory = read_trajectory(directory, manifest)
    cfg = read_config(directory, manifest)
    servo_report = None
    notes = []
    if diagnostics or cfg.get("diagnostics"):
        servo_report = {}
        if cfg.get("controller", manifest.get("controller")) == "servo":
            path = directory / "controller.json"
            expected = manifest.get("artifact_sha256", {}).get(path.name)
            try:
                if expected is not None and sha256(path) != expected:
                    raise ValueError("controller.json hash does not match the run")
                saved = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(saved, dict):
                    raise ValueError("controller.json must contain a JSON object")
                servo_report = saved
            except (OSError, ValueError) as exc:
                notes.append(f"Saved servo controller diagnostics unavailable: {exc}")
    if "evaluation_inputs" not in manifest and ("config" in manifest or "input_sha256" in manifest):
        try:
            _, _, spec = saved_model_inputs(directory, manifest)
        except (OSError, KeyError, ValueError) as exc:
            # Historical runs can still provide tracking and recorded clearance.
            notes.append(f"Saved model inputs unavailable for recomputing clearance: {exc}")
        else:
            unsafe = UnsafeSet(spec.get("unsafe"), len(manifest["embedding"]["anchor_n"]))
            manifest = {**manifest, "evaluation_inputs": {
                "domain": spec["domain"]["range"],
                "unsafe": spec.get("unsafe"),
                "clearance_status": unsafe.describe(),
            }}
    metrics = summarize_trajectory(trajectory, cfg, manifest, tracking, window_radius_m=window_radius_m,
                                   diagnostics=servo_report)
    if notes:
        metrics["evaluation_notes"] = notes
    return metrics
