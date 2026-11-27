"""Generate the unloaded gravity references used by headroom torque limits."""

import mujoco
import numpy as np


GRAVITY_MODELS = {
    "FR3": None,
    "FR3_fixed_J3": None,
    "FR3_fixed_J6": {"fr3_joint6": 1.57079},
    "FR3_fixed_J3_J7": {"fr3_joint3": 0.0, "fr3_joint7": -0.7853},
    "UR5e": None,
}


def _refine_gravity(q_samples, g_samples, lower, upper, measure):
    from scipy.optimize import minimize

    span = upper - lower
    bounds = [(0.0, 1.0)] * len(lower)
    worst, poses = [], []
    for joint, gravity in enumerate(g_samples.T):
        order = np.argsort(np.abs(gravity), kind="stable")
        best = abs(gravity[order[-1]])
        best_q = q_samples[order[-1]].copy()

        def objective(x):
            nonlocal best, best_q
            q = np.clip(lower + x * span, lower, upper)
            g = measure(q)
            if g is None:
                return 1.0
            value = abs(g[joint])
            if value > best:
                best, best_q = value, q
            return -value

        # Keep the best feasible evaluation even if Powell stops near a contact boundary.
        for q in q_samples[order[-3:]]:
            minimize(objective, (q - lower) / span, method="Powell", bounds=bounds,
                     options={"xtol": 1e-7, "ftol": 1e-10, "maxiter": 60})
        step = 0.125
        directions = np.concatenate((np.eye(len(lower)), -np.eye(len(lower))))
        while step >= 1e-7:
            previous = best
            center = (best_q - lower) / span
            for direction in directions:
                objective(np.clip(center + step * direction, 0.0, 1.0))
            if best <= previous + 1e-12:
                step *= 0.5
        worst.append(float(best))
        poses.append(best_q.tolist())
    return worst, poses


def _gravity_search(robot, seeds, sizes):
    from sim.robot import gravity_torque

    if not robot.contact_check_available:
        raise ValueError(f"Contact checking unavailable for {robot.spec.name}")
    data = mujoco.MjData(robot.model)
    lo, hi = robot.q_min, robot.q_max

    def measure(q):
        g = gravity_torque(robot, q, data=data)
        return None if robot.has_contact(data) else g

    trials, all_poses = [], []
    for seed in seeds:
        points = np.random.default_rng(seed).uniform(lo, hi, size=(max(sizes), robot.n))
        values = [measure(q) for q in points]
        for count in sizes:
            accepted = [i for i, value in enumerate(values[:count]) if value is not None]
            sampled = np.asarray([values[i] for i in accepted])
            refined, poses = _refine_gravity(points[accepted], sampled, lo, hi, measure)
            trials.append({"seed": seed, "samples": count, "collision_free": len(accepted),
                           "sample_max_Nm": np.abs(sampled).max(axis=0).tolist(),
                           "refined_max_Nm": refined})
            all_poses.append(poses)
    results = np.asarray([trial["refined_max_Nm"] for trial in trials])
    joints = np.arange(robot.n)
    winners = results.argmax(axis=0)
    return results[winners, joints].tolist(), np.asarray(all_poses)[winners, joints].tolist(), trials


def _gravity_at_config_starts(name, locks):
    from experiment import load_config
    from sim.batch import start_config
    from sim.robot import gravity_torque
    from sim.sim import build_case
    from sim.starts import StartProblem, StartUnavailable

    comparisons = {}
    for config in ("worm_axis5_pic", "five_obstacle_pic"):
        cfg = load_config(f"configs/{config}.yaml")
        cfg["robot"] = name
        if locks is not None:
            cfg["task"]["fixed_joints_rad"] = locks
        count = cfg["multistart"]["n_starts"]
        torques, unavailable = {}, []
        for index in range(-1, count):
            identifier = "nominal" if index < 0 else f"start_{index:03d}"
            selected = cfg if index < 0 else start_config(cfg, count, index)
            try:
                case = build_case(selected, start_id=identifier)
            except StartUnavailable:
                unavailable.append(identifier)
                continue
            except RuntimeError as exc:
                if not str(exc).startswith("start IK did not converge"):
                    raise
                unavailable.append(identifier)
                continue
            problem = case.starts or StartProblem(case, identifier)
            if problem.valid_candidate(case.q_start):
                torques[identifier] = np.abs(gravity_torque(case.robot, case.q_start))
            else:
                unavailable.append(identifier)
        values = np.asarray(list(torques.values()))
        comparisons[config] = {
            "valid_count": len(torques), "unavailable_ids": unavailable,
            "max_Nm": values.max(axis=0).tolist() if torques else None,
            "max_start_ids": [list(torques)[i] for i in values.argmax(axis=0)] if torques else None,
        }
    return comparisons


def generate_gravity_artifacts(names=GRAVITY_MODELS):
    """Write the static, unloaded gravity references. No physics steps are executed."""
    from importlib.metadata import version

    from evaluation.run_artifacts import write_json
    from sim.robot import (
        ROBOTS, Robot, gravity_artifact_digest, gravity_artifact_path, gravity_model_identity,
        torque_limit,
    )

    for name in names:
        locks = GRAVITY_MODELS[name]
        robot = Robot(ROBOTS[name], fixed_joints_rad=locks)
        worst, poses, trials = _gravity_search(robot, (527, 1729), (8192, 32768))
        payload = {
            "version": 1,
            "model": gravity_model_identity(robot),
            "payload_kg": 0,
            "versions": {pkg: version(pkg) for pkg in ("mujoco", "numpy", "scipy")},
            "nominal_Nm": torque_limit(name, 1.0).tolist(),
            "worst_Nm": worst,
            "worst_q_rad": poses,
            "trials": trials,
            "start_comparisons": _gravity_at_config_starts(name, locks),
        }
        path = gravity_artifact_path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, {"sha256": gravity_artifact_digest(payload), "data": payload})
        print(f"Wrote {path}: {worst}", flush=True)
