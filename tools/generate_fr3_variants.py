"""Generate the additional FR3 MJCFs from the original arm.

Run ``python -B -m tools.generate_fr3_variants`` to write, or add ``--check`` to verify.
The variants use the existing shared assets/ meshes.
"""

import argparse
from decimal import Decimal
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from sim.fr3_variants import FIXED_VARIANTS, MASS_VARIANTS


MODEL_DIR = Path(__file__).resolve().parents[1] / "vendor" / "franka_fr3"
GRAVITY_MODELS = {
    "FR3": None,
    "FR3_fixed_J3": None,
    "FR3_fixed_J6": {"fr3_joint6": 1.57079},
    "FR3_fixed_J3_J7": {"fr3_joint3": 0.0, "fr3_joint7": -0.7853},
    "UR5e": None,
}


def preserve_self_contacts(text, locked):
    """Preserve the full FR3's non-neighbour collision pairs after welding links."""
    # Link 0 is welded to the world. Each retained hinge starts a new rigid body.
    group = np.cumsum([0] + [joint not in locked for joint in range(1, 8)])
    rules = []
    for i in range(7):
        for j in range(i + 1, 8):
            # MuJoCo skips same-group pairs and adjacent non-world groups.
            filtered = group[i] == group[j] or (group[i] > 0 and group[j] == group[i] + 1)
            if j > i + 1 and filtered:
                rules.append(f'    <pair geom1="fr3_link{i}_collision" geom2="fr3_link{j}_collision"/>')
            elif j == i + 1 and i > 0 and not filtered:
                rules.append(f'    <exclude body1="fr3_link{i}" body2="fr3_link{j}"/>')
    return text.replace("  </contact>", "\n".join([*rules, "  </contact>"]))


def fixed_xml(source, model, name, locked):
    """Bake hinge midpoint rotations about their local anchors before removal."""
    text = source.replace('model="fr3"', f'model="{name}"', 1)
    for number in locked:
        joint = f"fr3_joint{number}"
        jid = model.joint(joint).id
        angle = float(model.jnt_range[jid].mean() - model.qpos0[model.jnt_qposadr[jid]])
        if angle != 0:
            bid = int(model.jnt_bodyid[jid])
            delta, quat, matrix = np.zeros(4), np.zeros(4), np.zeros(9)
            mujoco.mju_axisAngle2Quat(delta, model.jnt_axis[jid], angle)
            # Joint rotation is local to the body: compose it after the body rotation.
            mujoco.mju_mulQuat(quat, model.body_quat[bid], delta)
            mujoco.mju_quat2Mat(matrix, model.body_quat[bid])
            original_rotation = matrix.reshape(3, 3).copy()
            mujoco.mju_quat2Mat(matrix, delta)
            anchor = model.jnt_pos[jid]
            # Rotate about the hinge anchor, which need not be the body origin.
            pos = model.body_pos[bid] + original_rotation @ (anchor - matrix.reshape(3, 3) @ anchor)

            def transform(match):
                body = ET.fromstring(match[0] + "</body>")
                body.set("pos", " ".join(format(v, ".17g") for v in pos))
                body.set("quat", " ".join(format(v, ".17g") for v in quat))
                return ET.tostring(body, encoding="unicode", short_empty_elements=False).split("</body>")[0]

            text = re.sub(rf'<body\b[^>]*name="{model.body(bid).name}"[^>]*>', transform, text, count=1)
        text = re.sub(rf'\n[ \t]*<joint\b[^>]*name="{joint}"[^>]*/>', "", text, count=1)
        text = re.sub(rf'\n[ \t]*<position\b[^>]*joint="{joint}"[^>]*/>', "", text, count=1)
    keep = [i for i in range(7) if i + 1 not in locked]

    def keyframe(match):
        return match[1] + " ".join(match[2].split()[i] for i in keep) + '"'

    return preserve_self_contacts(re.sub(r'((?:qpos|ctrl)=")([^"]*)"', keyframe, text), locked)


def mass_xml(source, name, link, factor):
    """Change exactly one inertial's density, retaining its COM frame verbatim."""
    text = source.replace('model="fr3"', f'model="{name}"', 1)

    def scale(match):
        # Preserve exact decimal products of the source MJCF's mass and inertia.
        return match[1] + " ".join(
            str(Decimal(v) * Decimal(str(factor))) for v in match[2].split()
        ) + '"'

    def inertial(match):
        return re.sub(r'((?:mass|diaginertia)=")([^"]*)"', scale, match[0])

    return re.sub(rf'<body\b[^>]*name="{link}"[^>]*>\s*<inertial\b[^>]*/>',
                  inertial, text, count=1)


def generated_models():
    source = (MODEL_DIR / "fr3.xml").read_text()
    model = mujoco.MjModel.from_xml_path(str(MODEL_DIR / "fr3.xml"))
    variants = {
        filename: fixed_xml(source, model, name, locked)
        for name, (filename, locked) in FIXED_VARIANTS.items()
    }
    variants.update({
        filename: mass_xml(source, name, link, factor)
        for name, (filename, link, factor) in MASS_VARIANTS.items()
    })
    return variants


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for filename, text in generated_models().items():
        path = MODEL_DIR / filename
        if args.check:
            if not path.is_file() or path.read_text() != text:
                raise ValueError(f"Generated MJCF differs: {path}")
        else:
            path.write_text(text)
        print(f"{'Verified' if args.check else 'Wrote'} {path}")


if __name__ == "__main__":
    main()
