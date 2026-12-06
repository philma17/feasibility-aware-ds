"""MuJoCo plant parameters, actuator mapping, and torque references."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import mujoco
import numpy as np

from .kinematics import ORIENTATION_MODES, desired_rotation
from .robot_models import FR3, MENAGERIE_DIR, ROBOTS, TAU_MAX_DOC

ORIENT_DEFAULTS = {"K_r": 50.0, "zeta": 1.414}


@dataclass
class ServoMap:
    """Position-servo actuators, indexed in Robot joint order (robot.spec.joints)."""

    act: np.ndarray
    kp: np.ndarray
    kv: np.ndarray
    ctrl_lo: np.ndarray
    ctrl_hi: np.ndarray
    force_limited: np.ndarray
    force_lo: np.ndarray
    force_hi: np.ndarray

    def as_dict(self) -> dict:
        return {k: getattr(self, k).tolist() for k in self.__dataclass_fields__}


def position_servo_map(robot) -> ServoMap:
    """Read and verify the actuator model. Raises NotImplementedError for anything that is
    not a 1:1 joint-space PD position servo (then the controller design must be revisited)."""
    m = robot.model
    jids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in robot.spec.joints]
    act = np.full(robot.n, -1)
    for a in range(m.nu):
        name = m.actuator(a).name
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            raise NotImplementedError(f"{name}: transmission is not a joint")
        j = int(m.actuator_trnid[a, 0])
        if j not in jids:
            raise NotImplementedError(f"{name}: drives joint {m.joint(j).name} outside the arm")
        i = jids.index(j)
        if act[i] >= 0:
            raise NotImplementedError(f"joint {robot.spec.joints[i]} has several actuators")
        act[i] = a
        kp, b = (m.actuator_gainprm[a, 0], m.actuator_biasprm[a, :3])
        ok = (
            m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED
            and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_AFFINE
            and (m.actuator_dyntype[a] == mujoco.mjtDyn.mjDYN_NONE)
            and (m.actuator_gear[a, 0] == 1.0)
            and (b[0] == 0.0)
            and (b[1] == -kp)
            and (b[2] <= 0.0)
            and (kp > 0)
        )
        if not ok:
            raise NotImplementedError(f"{name}: not a PD position servo (gain/bias/gear differ)")
    if np.any(act < 0) or m.nu != robot.n:
        raise NotImplementedError("actuators do not cover every arm joint exactly once")
    return ServoMap(
        act=act,
        kp=m.actuator_gainprm[act, 0].copy(),
        kv=-m.actuator_biasprm[act, 2].copy(),
        ctrl_lo=np.where(m.actuator_ctrllimited[act], m.actuator_ctrlrange[act, 0], -np.inf),
        ctrl_hi=np.where(m.actuator_ctrllimited[act], m.actuator_ctrlrange[act, 1], np.inf),
        force_limited=m.actuator_forcelimited[act].astype(bool),
        force_lo=m.actuator_forcerange[act, 0].copy(),
        force_hi=m.actuator_forcerange[act, 1].copy(),
    )


def gravity_torque(robot, q, *, data=None) -> np.ndarray:
    """Generalized gravity force g(q) (qfrc_bias at q_dot = 0) in robot joint order."""
    d = mujoco.MjData(robot.model) if data is None else data
    d.qpos[robot.qadr] = q
    d.qvel[:] = 0.0
    # Fresh data has zero velocity, so qfrc_bias contains no Coriolis contribution.
    mujoco.mj_forward(robot.model, d)
    return d.qfrc_bias[robot.dadr].copy()


def mjcf_sha256(filename, *, normalize_line_endings=False):
    contents = (Path(MENAGERIE_DIR) / filename).read_bytes()
    if normalize_line_endings:
        contents = contents.replace(b"\r\n", b"\n")
    return sha256(contents).hexdigest()


def gravity_model_identity(robot, *, normalize_line_endings=True):
    spec = robot.spec
    primary = mjcf_sha256(spec.mjcf, normalize_line_endings=normalize_line_endings)
    lock_source = (
        mjcf_sha256(FR3.mjcf, normalize_line_endings=normalize_line_endings)
        if spec.fixed_joints else None
    )
    return {
        "robot": spec.name,
        "mjcf": spec.mjcf,
        "mjcf_sha256": primary,
        "lock_source_mjcf_sha256": lock_source,
        "fixed_joints_rad": dict(spec.fixed_joints),
        "joint_names": list(spec.joints),
        "q_min_rad": robot.q_min.tolist(),
        "q_max_rad": robot.q_max.tolist(),
        "gravity_m_s2": robot.model.opt.gravity.tolist(),
    }


def gravity_artifact_path(robot_name):
    return Path(MENAGERIE_DIR).parent / "configs" / "headroom" / f"{robot_name}.json"


def gravity_artifact_digest(payload):
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode()).hexdigest()


HEADROOM_DEFAULTS = {
    "torque_limit_mode": "uniform",
    "headroom_k": 1.0,
    "headroom_margin": 0.05,
}


PLANT_DEFAULTS = {
    "friction_enabled": True,
    "dof_frictionloss_scale": 1.0,
    "dof_damping_scale": 1.0,
    "gravity_scale": 1.0,
    "mass_scale": 1.0,
    "inertia_scale": 1.0,
    "torque_limit_scale": 1.0,
    "servo_enforce_torque_limit": True,
    "synthetic_friction": None,
    "com_shift": None,
    **HEADROOM_DEFAULTS,
}
FR3_REF = ("FR3", np.array([1.137, 1.137, 1.137, 1.137, 0.763, 0.44, 0.248]))


def resolve_plant(plant: dict | None) -> dict:
    """Defaults + unknown-key check (a typo in a YAML file must not be silently ignored)."""
    plant = dict(plant or {})
    unknown = sorted(set(plant) - set(PLANT_DEFAULTS))
    if unknown:
        raise ValueError(f"unknown plant keys {unknown}; allowed: {sorted(PLANT_DEFAULTS)}")
    out = {**PLANT_DEFAULTS, **plant}
    for k, v in out.items():
        if k == "torque_limit_mode":
            if v not in ("uniform", "headroom"):
                raise ValueError("plant.torque_limit_mode must be uniform or headroom")
            continue
        if k in ("servo_enforce_torque_limit", "friction_enabled"):
            if not isinstance(v, bool):
                raise ValueError(f"plant.{k} must be true or false, got {v!r}")
            out[k] = v
            continue
        if k == "synthetic_friction":
            if v not in (None, "none", "relative", "absolute"):
                raise ValueError("plant.synthetic_friction must be none | relative | absolute")
            out[k] = v
            continue
        if k == "com_shift":
            if v is not None:
                if set(v) - {"link", "dxyz_m"} or len(v.get("dxyz_m", [])) != 3:
                    raise ValueError("plant.com_shift needs {link: ..., dxyz_m: [dx, dy, dz]}")
                v = {"link": str(v.get("link", "last")), "dxyz_m": [float(x) for x in v["dxyz_m"]]}
            out[k] = v
            continue
        if k in ("headroom_k", "headroom_margin") and type(v) not in (int, float):
            raise ValueError(f"plant.{k} must be a number")
        v = float(v)
        if not np.isfinite(v) or v < 0:
            raise ValueError(f"plant.{k} must be finite and >= 0, got {v}")
        if k in ("mass_scale", "inertia_scale", "torque_limit_scale") and v <= 0:
            raise ValueError(f"plant.{k} must be > 0, got {v}")
        out[k] = v
    if out["headroom_k"] > 1.0:
        raise ValueError("plant.headroom_k must be in [0, 1]")
    if out["torque_limit_mode"] == "headroom":
        if out["torque_limit_scale"] != 1.0:
            raise ValueError("headroom requires plant.torque_limit_scale=1")
        if not out["servo_enforce_torque_limit"]:
            raise ValueError("headroom requires plant.servo_enforce_torque_limit=true")
        if out["mass_scale"] != 1.0 or out["gravity_scale"] != 1.0 or out["com_shift"] is not None:
            raise ValueError("headroom artifacts require the nominal mass, gravity and center of mass")
    return out


def synthetic_frictionloss(robot_name: str, mode: str) -> np.ndarray:
    """Explicit FR3-only diagnostic reference, indexed by original joint names."""
    spec = ROBOTS[robot_name]
    if spec.family != "FR3":
        raise ValueError("FR3 synthetic friction is not defined for this robot")
    indices = [FR3.joints.index(joint) for joint in spec.joints]
    ref = FR3_REF[1][indices]
    if mode == "absolute":
        return ref.copy()
    return ref / TAU_MAX_DOC["FR3"][0][indices] * TAU_MAX_DOC[robot_name][0]


def torque_limit(robot_name: str, scale: float) -> np.ndarray:
    return TAU_MAX_DOC[robot_name][0] * float(scale)


def load_gravity_artifact(robot, *, path=None):
    path = gravity_artifact_path(robot.spec.name) if path is None else Path(path)
    envelope = json.loads(path.read_text(encoding="utf-8"))
    payload = envelope["data"]
    if envelope["sha256"] != gravity_artifact_digest(payload):
        raise ValueError(f"Gravity artifact hash mismatch: {path}")
    if payload["version"] != 1 or payload["payload_kg"] != 0:
        raise ValueError(f"Unsupported gravity artifact version or payload: {path}")
    # Older generators could hash a Windows checkout's original line endings.
    if (payload["model"] != gravity_model_identity(robot)
            and payload["model"] != gravity_model_identity(robot, normalize_line_endings=False)):
        raise ValueError(f"Gravity artifact does not match the current MJCF or lock angles: {path}")
    nominal = torque_limit(robot.spec.name, 1.0)
    worst = np.asarray(payload["worst_Nm"], dtype=float)
    if (not np.array_equal(payload["nominal_Nm"], nominal) or worst.shape != nominal.shape
            or not np.isfinite(worst).all() or np.any(worst < 0)):
        raise ValueError(f"Invalid torque values in gravity artifact: {path}")
    return payload, envelope["sha256"]


def _plant_torque_limit(robot, plant, frictionloss):
    nominal = torque_limit(robot.spec.name, plant["torque_limit_scale"])
    if plant["torque_limit_mode"] == "uniform":
        return nominal, None
    artifact, digest = load_gravity_artifact(robot)
    hold = (1.0 + plant["headroom_margin"]) * np.asarray(artifact["worst_Nm"])
    base = hold + frictionloss
    invalid = np.flatnonzero(base >= nominal)
    if invalid.size:
        details = ", ".join(f"{robot.spec.joints[j]} ({base[j]:.6g} >= {nominal[j]:.6g} Nm)"
                            for j in invalid)
        raise ValueError(f"Headroom base torque is at or above nominal torque: {details}")
    k = plant["headroom_k"]
    limits = nominal if k == 1.0 else base + k * (nominal - base)
    return limits, {"sha256": digest, "holding_torque_Nm": hold.tolist(),
                    "base_torque_Nm": base.tolist()}


def apply_plant(robot, plant: dict | None) -> dict:
    """Modify robot.model in memory; return the report. Call once per freshly built Robot."""
    p = resolve_plant(plant)
    m = robot.model
    nominal = {"gravity": m.opt.gravity.copy()}
    frictionloss = m.dof_frictionloss.copy()
    syn = None
    if np.all(frictionloss[robot.dadr] == 0.0):
        syn = p["synthetic_friction"] or "none"
        if syn != "none":
            frictionloss[robot.dadr] = synthetic_frictionloss(robot.spec.name, syn)
    elif p["synthetic_friction"] not in (None, "none"):
        raise ValueError(
            f"{robot.spec.name} MJCF already has joint friction; synthetic_friction would overwrite a real model value"
        )
    eff_friction_scale = p["dof_frictionloss_scale"] if p["friction_enabled"] else 0.0
    frictionloss *= eff_friction_scale
    lim, headroom = _plant_torque_limit(robot, p, frictionloss[robot.dadr])
    requested = dict(p)
    if headroom is None:
        for key in HEADROOM_DEFAULTS.keys() - (plant or {}).keys():
            del requested[key]
    m.dof_frictionloss[:] = frictionloss
    m.dof_damping[:] *= p["dof_damping_scale"]
    m.opt.gravity[:] = m.opt.gravity * p["gravity_scale"]
    m.body_mass[:] *= p["mass_scale"]
    # mass_scale also scales inertia; inertia_scale adds an independent perturbation.
    m.body_inertia[:] *= p["mass_scale"] * p["inertia_scale"]
    com = None
    if p["com_shift"] is not None:
        link = p["com_shift"]["link"]
        b = (
            robot.site_body
            if link == "last"
            else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, link)
        )
        if b < 0:
            raise ValueError(f"plant.com_shift: body '{link}' not found")
        m.body_ipos[b] += np.asarray(p["com_shift"]["dxyz_m"], float)
        com = {
            "body": m.body(b).name,
            "dxyz_m": p["com_shift"]["dxyz_m"],
            "ipos_after_m": m.body_ipos[b].tolist(),
        }
    # Refresh MuJoCo's derived constants after changing mass, inertia or COM.
    mujoco.mj_setConst(m, mujoco.MjData(m))
    if p["servo_enforce_torque_limit"]:
        sv = position_servo_map(robot)
        m.actuator_forcelimited[sv.act] = 1
        m.actuator_forcerange[sv.act, 0] = -lim
        m.actuator_forcerange[sv.act, 1] = lim
    robot.friction_scale = eff_friction_scale
    return {
        "requested": requested,
        "nominal_gravity_m_s2": nominal["gravity"].tolist(),
        **({"headroom": headroom} if headroom is not None else {}),
        "applied": {
            "friction_enabled": p["friction_enabled"],
            "effective_frictionloss_scale": eff_friction_scale,
            "dof_frictionloss_Nm": m.dof_frictionloss[robot.dadr].tolist(),
            "dof_damping_Nms_rad": m.dof_damping[robot.dadr].tolist(),
            "gravity_m_s2": m.opt.gravity.tolist(),
            "total_mass_kg": float(m.body_mass.sum()),
            "torque_limit_Nm": lim.tolist(),
            "servo_forcelimited": bool(p["servo_enforce_torque_limit"]),
            "synthetic_friction": syn,
            "com_shift": com,
            "armature_kg_m2": m.dof_armature[robot.dadr].tolist(),
        },
    }


@dataclass
class OrientParams:
    """PIC angular gains in world coordinates, with isotropic stiffness in Nm/rad."""

    mode: str
    R_des: np.ndarray | None
    K_r: float
    zeta: float | None
    D_r: np.ndarray
    Lambda_r: np.ndarray | None

    def torque(self, omega, error, basis=None):
        if basis is not None:
            return self.K_r * error - self.D_r @ (basis @ (basis.T @ omega))
        torque = -self.D_r @ omega
        return torque + self.K_r * error if self.mode == "hold" else torque


def rotational_inertia(robot, q) -> np.ndarray:
    """Lambda_r = (Jr M^-1 Jr^T)^-1 [kg m^2] of the TCP frame at q (world axes)."""
    m = robot.model
    d = mujoco.MjData(m)
    d.qpos[robot.qadr] = q
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    angular_jacobian = np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, None, angular_jacobian, robot.site)
    Jr = angular_jacobian[:, robot.dadr]
    mobility = Jr @ np.linalg.solve(M, Jr.T)
    if np.linalg.matrix_rank(mobility) < 3:
        raise ValueError(f"{robot.spec.name}: PIC rotational inertia is undefined at this start "
                         "(angular mobility has rank below three)")
    return np.linalg.inv(mobility)


def orientation_params(robot, q, task_cfg: dict) -> OrientParams | None:
    mode = task_cfg.get("orientation", "none")
    if mode not in ORIENTATION_MODES:
        raise ValueError(f"task.orientation must be one of {ORIENTATION_MODES}, got {mode!r}")
    if mode == "none":
        return None
    g = {**ORIENT_DEFAULTS, **(task_cfg.get("orientation_gains") or {})}
    K_r, zeta = (float(g["K_r"]), float(g["zeta"]))
    if mode == "axis5":
        damping = float(g.get("D_tilt", 5.0))
        if not (np.isfinite(K_r) and K_r > 0 and np.isfinite(damping) and damping >= 0):
            raise ValueError("axis5 needs positive K_r and finite nonnegative D_tilt")
        return OrientParams(mode, None, K_r, None, damping * np.eye(3), None)
    if not (K_r > 0 and zeta > 0):
        raise ValueError("orientation gains K_r and zeta must be > 0")
    Lam = rotational_inertia(robot, q)
    w, V = np.linalg.eigh(0.5 * (Lam + Lam.T))
    # Fixed damping from the square root of the rotational inertia at q.
    D = 2.0 * zeta * np.sqrt(K_r) * (V * np.sqrt(w)) @ V.T
    return OrientParams(mode, desired_rotation(task_cfg), K_r, zeta, D, Lam)
