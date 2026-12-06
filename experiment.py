"""Resolve experiment inputs, run the selected controller, and record its output."""

from datetime import datetime, timezone
from dataclasses import replace
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import yaml

from evaluation.barrier import RegionClearance, resolve_barrier_model
from evaluation.metrics import evaluate_saved_run
from evaluation.run_artifacts import sha256, write_json, write_text, write_trajectory
from sim.approach import approach_home
from sim.disturbance import calibrate_pulse, number, perturbation_settings, plan_pulse, pulse_interval
from sim.ds import ROOT, demo_files, input_path, model_catalog, restart_ideal
from sim.plant import gravity_artifact_path
from sim.robot_models import MENAGERIE_DIR, ROBOTS
from sim.sim import build_resolved_case, replay_config, sim_params, termination_mode
from sim.starts import STATIC_UNHOLDABLE, StartProblem, StartUnavailable, initialization_settings
from sim.controllers import ControllerResult, pic, servo


CONTROLLERS = {"pic": (pic, pic.validate_config), "servo": (servo, None)}


def select_controller(cfg):
    """Return the selected controller module and its optional configuration validator."""
    try:
        return CONTROLLERS[cfg["controller"]]
    except KeyError as exc:
        raise ValueError(f"controller must be one of {', '.join(CONTROLLERS)}") from exc


def load_config(path, overrides=()):
    with Path(path).open(encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise ValueError("Experiment configuration must be a mapping")
    cfg.setdefault("disturbance", {"enabled": False, "pulses": []})
    # Historical YAMLs can be reused with the model's native velocity.
    cfg.pop("time_rate", None)
    cfg.pop("ds_speed_factor", None)
    allowed = {
        "model",
        "model_catalog",
        "controller",
        "robot",
        "sim",
        "task",
        "plant",
        "pic",
        "disturbance",
        "diagnostics",
        "perturbation",
        "spatial",
        "multistart",
        "pairing",
        "initialization",
        "failure_analysis",
        "placement_search",
        "model_source",
    }
    unknown = set(cfg) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
    optional_overrides = {
        "failure_analysis", "initialization", "sim.termination",
        "sim.goal_settle_speed_m_s", "sim.goal_settle_hold_s",
    }
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Expected KEY=VALUE, received {item!r}")
        key, text = item.split("=", 1)
        parts = key.split(".")
        perturbation_override = parts[0] == "perturbation"
        current = cfg
        for part in parts[:-1]:
            if not isinstance(current, dict) or (part not in current and not perturbation_override):
                raise ValueError(f"Unknown configuration key: {key}")
            if perturbation_override and current.get(part) is None:
                current[part] = {}
            current = current[part]
        if not isinstance(current, dict) or (
            parts[-1] not in current and not perturbation_override and key not in optional_overrides
        ):
            raise ValueError(f"Unknown configuration key: {key}")
        current[parts[-1]] = yaml.safe_load(text)
    _, validate = select_controller(cfg)
    if validate is not None:
        validate(cfg)
    for key in ("dt", "T_max"):
        value = cfg["sim"][key]
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"sim.{key} must be finite and positive")
    steps = cfg["sim"]["T_max"] / cfg["sim"]["dt"]
    if not np.isfinite(steps) or steps < 1 or not np.isclose(steps, round(steps)):
        raise ValueError("T_max must be a positive integer multiple of dt")
    if not isinstance(cfg["disturbance"]["enabled"], bool):
        raise ValueError("disturbance.enabled must be a boolean")
    if not isinstance(cfg.get("diagnostics", False), bool):
        raise ValueError("diagnostics must be a boolean")
    if not isinstance(cfg.get("failure_analysis", False), bool):
        raise ValueError("failure_analysis must be a boolean")
    perturbation_settings(cfg)
    initialization_settings(cfg)
    termination_mode(cfg)
    # Keep legacy clear_every and pic.torque_limit.source in the YAML for provenance.
    return cfg


def input_hashes(cfg):
    package = model_catalog(cfg["model_catalog"])[cfg["model"]]
    if not package["selectable"]:
        raise ValueError(package["reason"])
    files = [
        package["checkpoint"],
        package["metadata"],
        *demo_files(package),
        cfg["model_catalog"],
        "asset_manifest.json",
        "vendor/S2NNDS/NNModels.py",
    ]
    spec = ROBOTS[cfg["robot"]]
    if (cfg.get("plant") or {}).get("torque_limit_mode") == "headroom":
        files.append(str(gravity_artifact_path(spec.name).relative_to(ROOT)))
    asset_dir = Path(MENAGERIE_DIR) / Path(spec.mjcf).parent
    files += [
        str(p.relative_to(ROOT))
        for p in sorted(asset_dir.rglob("*"))
        if p.is_file()
    ]
    expected = {
        a["path"]: a["sha256"]
        for a in json.loads((ROOT / "asset_manifest.json").read_text())["assets"]
    }
    hashes = {str(path): sha256(input_path(path)) for path in files}
    for path, digest in hashes.items():
        if path in expected and digest != expected[path]:
            raise ValueError(f"Asset hash mismatch: {path}")
    return hashes


def git_state():
    executable = shutil.which("git")
    if executable is None:
        return {"commit": None, "status": None}
    executable = str(Path(executable).resolve())

    def git(*args):
        try:
            result = subprocess.run(
                [executable, "--no-optional-locks", "-C", str(ROOT), *args],
                capture_output=True, encoding="utf-8", errors="replace", timeout=10, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    return {
        "commit": git("rev-parse", "HEAD"),
        "status": git("status", "--porcelain=v1", "--untracked-files=all"),
    }


def simulate(case, controller, compute_tracking, *, log_recovery=False) -> ControllerResult:
    return controller.run(case, compute_tracking=compute_tracking, log_recovery=log_recovery)


def run_perturbation(case, controller, settings, saved, manifest, compute_tracking):
    """Use the normal controller for the matched control, calibration trials and saved run."""
    if case.disturbance_enabled:
        raise ValueError("Enable either disturbance or perturbation for a run")
    if case.sp.termination != "time_limit":
        raise ValueError("Matched perturbation trials require sim.termination: time_limit")
    barrier_path = settings.get("barrier_checkpoint")
    if saved is not None:
        barrier_path = saved["barrier_checkpoint"]
    package = case.scenario["package"]
    candidate = (input_path(barrier_path) if barrier_path is not None
                 else input_path(package["checkpoint"]).with_name("model_b.pth"))
    provenance = dict(manifest)
    if barrier_path is not None:
        provenance["barrier_sha256"] = sha256(candidate) if candidate.is_file() else None
    if saved is not None:
        provenance["barrier_sha256"] = saved["barrier_sha256"]
    checkpoint = candidate.relative_to(ROOT) if candidate.is_relative_to(ROOT) else candidate
    plan = {"barrier_status": "unavailable", "barrier_checkpoint": str(checkpoint),
            "barrier_sha256": None}
    manifest["perturbation"] = plan
    try:
        if not candidate.is_file():
            raise FileNotFoundError(f"Matching Barrier checkpoint missing: {checkpoint}")
        barrier = resolve_barrier_model(package, provenance, candidate)
        region = RegionClearance(case.scenario["domain"], case.emb.L, barrier)
        plan.update(barrier_status="evaluated", barrier_sha256=provenance["barrier_sha256"])
        manifest["barrier_sha256"] = plan["barrier_sha256"]
    except (OSError, ValueError, RuntimeError, EOFError) as exc:
        plan["barrier_reason"] = str(exc)
        region = RegionClearance(case.scenario["domain"], case.emb.L, None)
    calibration = settings.get("calibration")
    if (saved is None and isinstance(calibration, dict)
            and calibration.get("region", "green") == "green" and region.checkpoint is None):
        plan["calibration"] = {"region": "green", "status": "unavailable"}
        raise ValueError("Green-region calibration unavailable: " + plan["barrier_reason"])

    plan["barrier_grid_step_m"] = region.grid_step_m
    control = simulate(replace(case), controller, False)["traj"]

    def disturbed_case(pulse):
        return replace(case, pulses=(pulse,))

    if saved is None:
        pulse, direction = plan_pulse(case, control, settings)
        epsilon = number(settings.get("recovery_epsilon_m", 0.001), "recovery_epsilon_m", minimum=1e-12)
        if calibration is None:
            amplitude = number(settings.get("amplitude_N"), "amplitude_N", minimum=1e-12)
        else:
            def trial(candidate):
                return simulate(disturbed_case(candidate), controller, False)["traj"]

            amplitude, calibration = calibrate_pulse(pulse, direction, calibration, control, trial, region)
        pulse["force_N"] = (amplitude * direction).tolist()
    else:
        pulse, calibration = saved["pulse"], saved["calibration"]
        amplitude = number(saved["amplitude_N"], "saved amplitude_N", minimum=1e-12)
        epsilon = number(saved["recovery_epsilon_m"], "saved recovery_epsilon_m", minimum=1e-12)
        if not np.isclose(np.linalg.norm(pulse["force_N"]), amplitude, rtol=1e-12, atol=0):
            raise ValueError("Saved perturbation force does not match its amplitude")
    k, end = pulse_interval(pulse, case.sp.dt, len(control["t"]) - 1)
    plan.update(pulse=pulse, amplitude_N=amplitude, recovery_epsilon_m=epsilon, calibration=calibration)
    manifest["disturbance"] = {"enabled": True, "pulses": [pulse]}

    effective = disturbed_case(pulse)
    result = simulate(effective, controller, compute_tracking, log_recovery=True)
    case.initial_state = effective.initial_state
    tr = result["traj"]
    if any(not np.array_equal(tr[key][:k + 1], control[key][:k + 1]) for key in ("P", "Q", "QD")):
        raise ValueError("Disturbed trajectory and paired control differ before the pulse response")
    post, _ = restart_ideal(case.ds, manifest["embedding"], tr["P"][end], case.sp.dt,
                            len(tr["t"]) - 1 - end)
    box_m, B, barrier_m = region.measure(tr["Xn"])
    if saved is None and calibration is not None:
        final_clearance = box_m if calibration["region"] == "box" else np.minimum(box_m, barrier_m)
        achieved = float(final_clearance.min())
        if achieved < calibration["target_clearance_m"] or (
            calibration["region"] == "green" and np.any(B > 0)
        ):
            raise ValueError("Applied pulse failed the calibrated clearance target")
        calibration["achieved_clearance_m"] = achieved
    tr.update(P_control=control["P"], P_ideal_post_pulse=post, clearance_box_m=box_m)
    if B is not None:
        tr.update(barrier_B_in_X=B, clearance_barrier_m=barrier_m)
    return result, plan


def _run_provenance(cfg, hashes, command_line, start_id, study, pair_member):
    """Record effective inputs and implementation identity for replay."""
    ignored = []
    if "clear_every" in cfg["sim"]:
        ignored.append("sim.clear_every")
    pic_config = cfg.get("pic")
    torque_config = pic_config.get("torque_limit") if isinstance(pic_config, dict) else None
    if isinstance(torque_config, dict) and "source" in torque_config:
        ignored.append("pic.torque_limit.source")
    start = cfg["task"].get("start")
    simulation = sim_params(cfg)
    sampling_seed = ((cfg.get("multistart") or {}).get("seed", 0)
                     if isinstance(start, dict) and "index" in start else None)
    manifest = {
        "status": "incomplete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution": "dynamic MuJoCo simulation",
        "controller": cfg["controller"],
        "model": cfg["model"],
        "robot": cfg["robot"],
        "seed": simulation.seed,
        "seeds": {"ik": simulation.seed, "start_sampling": sampling_seed},
        "disturbance": cfg["disturbance"],
        "ignored_config_keys": ignored,
        "evaluation_schema": 2,
        "task_orientation": cfg["task"].get("orientation", "none"),
        "task_position_mode": cfg["task"].get("position_mode", "xyz"),
        "sigma_rotation_length_m": simulation.sigma_rotation_length_m,
        "git": git_state(),
        "command_line": list(sys.argv if command_line is None else command_line),
        "python": platform.python_version(),
        "versions": {
            name: version(name)
            for name in ("numpy", "scipy", "mujoco", "torch", "pandas", "PyYAML", "pyLasaDataset")
        },
        "input_sha256": hashes,
        "implementation_sha256": {
            str(p.relative_to(ROOT)): sha256(p)
            for folder in (ROOT / "sim", ROOT / "evaluation")
            for p in sorted(folder.rglob("*.py"))
        },
        "config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
    }
    package = model_catalog(cfg["model_catalog"])[cfg["model"]]
    barrier = input_path(package["checkpoint"]).with_name("model_b.pth")
    if barrier.is_file():
        manifest["barrier_sha256"] = sha256(barrier)
    if study is not None:
        manifest["study"] = study
        manifest["seeds"]["start_sampling"] = study.get("sampling_seed")
    if start_id is not None:
        manifest["start_id"] = start_id
    if "initialization" in cfg:
        manifest["initialization_mode"] = cfg["initialization"]["mode"]
    if pair_member is not None:
        manifest.update(pair_member)
    for filename in ("main.py", "experiment.py"):
        manifest["implementation_sha256"][filename] = sha256(ROOT / filename)
    return manifest, sampling_seed


def _save_start(output, manifest, row, sampling_seed, pair_member):
    if pair_member is not None:
        row.update(pair_member)
    manifest["start_id"] = row["start_id"]
    manifest["seeds"]["ik"] = row["ik_seed"]
    row.setdefault("start_seed", sampling_seed)
    manifest["seeds"]["start_sampling"] = row["start_seed"]
    for key in ("member", "pair_id"):
        if row.get(key):
            manifest[key] = row[key]
    manifest["initialization_status"] = row["status"]
    manifest["sigma_min_start"] = row.get("sigma_min_start")
    if "initialization_mode" in manifest:
        manifest["fixed_joints_rad"] = row["compatibility"]["fixed_joints_rad"]
        for key in ("position_error_m", "x0_margin_m"):
            manifest[key] = row.get(key)
    if "initialization" in row:
        manifest["initialization"] = row["initialization"]
        manifest["qd_start_rad_s"] = row["qd_start_rad_s"]
    write_json(output / "starts.json", [row])
    manifest["artifact_sha256"]["starts.json"] = sha256(output / "starts.json")


def _record_case(manifest, case):
    manifest.update(
        robot_model={
            "mjcf": str(Path("vendor") / case.robot.spec.mjcf),
            "joint_names": list(case.robot.spec.joints),
            "fixed_joints_rad": dict(case.robot.spec.fixed_joints),
            "tcp_site": case.robot.spec.site,
            "arm_dof": case.robot.n,
            "q_min_rad": case.robot.q_min.tolist(),
            "q_max_rad": case.robot.q_max.tolist(),
            "qd_max_rad_s": case.robot.qd_max.tolist(),
            "acceleration_reference_rad_s2": case.robot.spec.acceleration_reference_rad_s2,
        },
        q_start_rad=case.q_start.tolist(),
        evaluation_inputs={
            "domain": case.scenario["domain"],
            "unsafe": case.unsafe.spec if case.unsafe is not None else None,
            "clearance_status": case.scenario["unsafe_info"],
            "torque_limit_Nm": case.tau_limit,
        },
        x0_n=case.x0_n.tolist(),
        plant=case.plant_report,
        scenario_warnings=case.scenario["warnings"],
        normalization={
            "ps_mm": case.sc.ps_mm,
            "vs_mm_s": case.sc.vs_mm_s,
            "rate_per_s": 1.0,
        },
        embedding={
            "origin": case.emb.origin.tolist(),
            "axes": case.emb.E.tolist(),
            "L_m": case.emb.L,
            "anchor_n": case.emb.anchor_n.tolist(),
        },
    )


def _write_rollout(output, manifest, case, result):
    trajectory = result["traj"]
    write_trajectory(output, trajectory)
    manifest["artifact_sha256"]["traj.npz"] = sha256(output / "traj.npz")
    manifest["initial_state"] = case.initial_state
    if case.initial_state is not None and "position_error_m" in case.initial_state:
        for key in ("position_error_m", "x0_margin_m"):
            manifest[key] = case.initial_state[key]
    manifest["termination"] = {
        "mode": case.sp.termination,
        "reason": result["termination_reason"],
        "duration_s": float(trajectory["t"][-1]),
        "first_goal_entry_s": result["t_reach_s"],
        "final_distance_m": result["final_dist_m"],
        "final_state": {"q_rad": trajectory["Q"][-1], "qd_rad_s": trajectory["QD"][-1],
                        "tcp_m": trajectory["P"][-1]},
    }
    if result["termination_reason"] == "goal_settled":
        window = slice(-case.sp.goal_settle_steps - 1, None)
        manifest["termination"].update(
            hold_window_start_s=float(trajectory["t"][window][0]),
            hold_window_max_abs_qdot_rad_s=float(np.abs(trajectory["QD"][window]).max()),
        )
    write_json(output / "controller.json", {k: v for k, v in result.items() if k != "traj"})
    manifest["artifact_sha256"]["controller.json"] = sha256(output / "controller.json")


def run_single(cfg, output, *, hashes=None, command_line=None, start_id=None,
               study=None, compute_tracking=True, start_row=None, pair_member=None):
    """Build and simulate one experiment, then record raw and optional derived outputs."""
    output = Path(output)
    hashes = input_hashes(cfg) if hashes is None else hashes
    controller, _ = select_controller(cfg)
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        print(f"Output directory already exists: {output}", file=sys.stderr)
        return 2
    started = time.perf_counter()
    stage = "run_setup"
    manifest = {"status": "incomplete", "model": cfg.get("model"), "robot": cfg.get("robot"),
                "controller": cfg.get("controller"), "start_id": start_id}
    case = None
    row = None
    try:
        if start_row is not None:
            start_id = start_row["start_id"] if start_id is None else start_id
            cfg = replay_config(cfg, start_row)
        approach = initialization_settings(cfg)
        if approach is not None:
            cfg = {**cfg, "initialization": approach}
        if cfg.get("failure_analysis"):
            cfg = {**cfg, "sim": {**cfg["sim"], "termination": termination_mode(cfg)}}
        manifest, sampling_seed = _run_provenance(cfg, hashes, command_line, start_id, study, pair_member)
        # Save provenance before resolving the start, including for unsuccessful runs.
        write_json(output / "manifest.json", manifest)
        config_path = output / "config_resolved.yaml"
        write_text(config_path, yaml.safe_dump(cfg, sort_keys=False))
        manifest["artifact_sha256"] = {config_path.name: sha256(config_path)}
        stage = "approach" if approach is not None else "start_ik"

        def save_start(record):
            _save_start(output, manifest, record, sampling_seed, pair_member)

        if approach is not None and start_row is None:
            case = build_resolved_case(cfg, start_id=start_id)
            row = approach_home(case)
            save_start(row)
            stage = "controller_initialization"
            case.set_start(row["start_id"], row["q_start_rad"], qd=row["qd_start_rad_s"], start_row=row)
        elif start_row is None and cfg["sim"].get("start_criterion") != "closest_to_reference":
            case = build_resolved_case(cfg)
        else:
            case = build_resolved_case(cfg, start_id=start_id, start_row=start_row)
            row = case.starts.build_start_row(case.q_start) if start_row is None else dict(start_row)
            if row["status"] == STATIC_UNHOLDABLE:
                row["status"] = "valid"
                row.pop("static_hold", None)
            save_start(row)
        _record_case(manifest, case)
        write_json(output / "manifest.json", manifest)
        horizon = "up to " if case.sp.termination != "time_limit" else ""
        print(
            f"Running {cfg['model']} / {cfg['robot']} / {cfg['controller']}: "
            f"{horizon}{case.sp.T_max:g} s at dt={case.sp.dt:g} s",
            flush=True,
        )
        stage = "perturbation_setup"
        start = cfg["task"].get("start")
        index = start.get("index", 0) if isinstance(start, dict) else 0
        identity = start_id or (row or {}).get("start_id") or f"start_{int(index):03d}"
        settings = perturbation_settings(cfg, identity)
        frozen = (start_row or {}).get("perturbation")
        if settings.get("enabled") is not False and (frozen is not None or settings.get("enabled")):
            stage = "perturbation"
            result, plan = run_perturbation(case, controller, settings, frozen, manifest, compute_tracking)
            if row is None:
                row = StartProblem(case, identity).build_start_row(case.q_start)
            # Preserve the originally recorded calibration and checkpoint on replay.
            save_start({**row, "perturbation": frozen if frozen is not None else plan})
        else:
            if frozen is not None:
                row.pop("perturbation")
                save_start(row)
            stage = "simulation"
            result = simulate(case, controller, compute_tracking)
        stage = "artifacts"
        _write_rollout(output, manifest, case, result)
        stage = "evaluation"
        if compute_tracking:
            metrics = evaluate_saved_run(output, manifest, tracking=result.get("tracking"))
            write_json(output / "metrics.json", metrics)
            manifest["artifact_sha256"]["metrics.json"] = sha256(output / "metrics.json")
        manifest.update(status="complete", wall_time_s=time.perf_counter() - started)
        write_json(output / "manifest.json", manifest)
    except StartUnavailable as exc:
        save_start(dict(exc.row))
        if exc.row["status"] == STATIC_UNHOLDABLE:
            stage = "static_hold"
            manifest.update(q_start_rad=exc.row["q_start_rad"], static_hold=exc.row["static_hold"])
        manifest.update(status=exc.row["status"], failure_stage=stage,
                        wall_time_s=time.perf_counter() - started)
        write_json(output / "manifest.json", manifest)
        print(f"{exc.row['start_id']}: {exc}", file=sys.stderr)
        return 1
    except BaseException as exc:
        if case is not None and case.initial_state is not None:
            manifest["initial_state"] = case.initial_state
        manifest.update(
            status="incomplete" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "error",
            error=f"{type(exc).__name__}: {exc}",
            failure_stage=stage,
            wall_time_s=time.perf_counter() - started,
        )
        if stage in ("start_ik", "approach"):
            manifest.setdefault("initialization_status", "error")
        write_json(output / "manifest.json", manifest)
        write_text(output / "error.txt", traceback.format_exc())
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        print(f"Run failed; details in {output / 'error.txt'}", file=sys.stderr)
        return 1
    print(f"Saved run: {output.resolve()}")
    if not compute_tracking:
        return 0
    print(f"Status: complete; success: {metrics.get('success', 'NA')}")
    for key, label in (("final_distance_m", "Final distance [m]"),
                       ("mse_sync_plane_m2", "Windowed task-space MSE [m^2]"),
                       ("dtw_mean_plane_m", "Task-space DTW [m]")):
        value = metrics.get(key)
        print(f"{label}: {value:.9g}" if value is not None else f"{label}: NA")
    return 0
