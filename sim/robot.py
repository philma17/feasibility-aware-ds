"""MuJoCo arm construction and access to its layout and kinematics."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .robot_models import FR3, MENAGERIE_DIR, RobotSpec

# Keep the original module imports available for existing experiment consumers.
from .kinematics import (
    IKParams as IKParams, IKResult as IKResult, ORIENTATION_MODES as ORIENTATION_MODES,
    R_DES_DEFAULT as R_DES_DEFAULT, Target as Target, axis_error as axis_error, dls as dls,
    ik_pose as ik_pose, linear_velocity as linear_velocity, multistart_ik as multistart_ik,
    nullspace_projector as nullspace_projector, orientation_target as orientation_target,
    perp_basis as perp_basis, plane_component as plane_component, rot_error as rot_error,
    task_spectrum, servo_task_rows as servo_task_rows,
    solve_qdot as solve_qdot, svd_pinv as svd_pinv, task_rows as task_rows,
    task_sigma_min as task_sigma_min, validate_position_mode as validate_position_mode,
)
from .plant import (
    FR3_REF as FR3_REF, HEADROOM_DEFAULTS as HEADROOM_DEFAULTS, ORIENT_DEFAULTS as ORIENT_DEFAULTS,
    PLANT_DEFAULTS as PLANT_DEFAULTS, OrientParams as OrientParams, ServoMap as ServoMap,
    apply_plant as apply_plant, gravity_artifact_digest as gravity_artifact_digest,
    gravity_artifact_path as gravity_artifact_path, gravity_model_identity as gravity_model_identity,
    gravity_torque as gravity_torque, load_gravity_artifact as load_gravity_artifact,
    mjcf_sha256 as mjcf_sha256, orientation_params as orientation_params,
    position_servo_map as position_servo_map, resolve_plant as resolve_plant,
    rotational_inertia as rotational_inertia, synthetic_frictionloss as synthetic_frictionloss,
    torque_limit as torque_limit,
)
from .robot_models import (
    FR3_FIXED_J3 as FR3_FIXED_J3, FR3_FIXED_J3_J5 as FR3_FIXED_J3_J5,
    FR3_FIXED_J5 as FR3_FIXED_J5, ROBOTS as ROBOTS, TAU_MAX_DOC as TAU_MAX_DOC, UR5E as UR5E,
)


def scaled_sigma_min(rows, rotation_length_m=1.0, *, with_rank=False):
    """Retain the original robot module's singular-value interface for callers."""
    spectrum = task_spectrum(rows, rotation_length_m)
    return spectrum if with_rank else spectrum[0]


def _quat_z_to(a: np.ndarray) -> np.ndarray:
    """Quaternion rotating the z axis onto the given unit direction."""
    a = np.asarray(a, float) / np.linalg.norm(a)
    z = np.array([0.0, 0.0, 1.0])
    c = np.cross(z, a)
    s, d = (np.linalg.norm(c), float(z @ a))
    if s < 1e-12:
        return np.array([1.0, 0, 0, 0]) if d > 0 else np.array([0.0, 1.0, 0, 0])
    ang = np.arctan2(s, d)
    ax = c / s
    return np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * ax])


class Robot:
    """MuJoCo FK and world-frame Jacobians evaluated on a separate kinematic data object."""

    def __init__(self, spec: RobotSpec, tcp_offset=None, tool_radius: float = 0.0, obstacles=None,
                 *, fixed_joints_rad=None):
        self.spec = spec
        path = str(Path(MENAGERIE_DIR) / spec.mjcf)
        self.lock_frames = {}
        if fixed_joints_rad is not None:
            if tool_radius > 0 or obstacles:
                raise ValueError("Custom lock angles require the registered arm geometry")
            self.model = self._fixed_model(path, fixed_joints_rad)
        elif tool_radius > 0 or obstacles:
            self.model = self._build(path, spec, tcp_offset, tool_radius, obstacles or [])
        else:
            self.model = mujoco.MjModel.from_xml_path(path)
        self.data = mujoco.MjData(self.model)
        self.p_off = None if tcp_offset is None else np.asarray(tcp_offset[0], float)
        self.R_off = None if tcp_offset is None else np.asarray(tcp_offset[1], float)
        self._p_tcp = np.zeros(3)
        jids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in spec.joints]
        if min(jids) < 0:
            raise ValueError(f"{spec.name}: joint not found in MJCF")
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in jids])
        self.dadr = np.array([self.model.jnt_dofadr[j] for j in jids])
        self.n = len(jids)
        self.periodic = (~self.model.jnt_limited[jids].astype(bool)
                         & (self.model.jnt_type[jids] == mujoco.mjtJoint.mjJNT_HINGE))
        rng = np.array([self.model.jnt_range[j] for j in jids])
        self.q_min, self.q_max = (rng[:, 0].copy(), rng[:, 1].copy())
        self.qd_max = np.asarray(spec.qd_max, float)
        self.site = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, spec.site)
        if self.site < 0:
            raise ValueError(f"{spec.name}: Site {spec.site} is missing")
        self.site_body = int(self.model.site_bodyid[self.site])
        g = self.model
        self.obstacle_geoms = [
            i for i in range(g.ngeom) if (g.geom(i).name or "").startswith("obstacle")
        ]
        self.obstacle_tags = {}
        for i in self.obstacle_geoms:
            tag = g.geom(i).name.split("|")[1] if "|" in g.geom(i).name else ""
            self.obstacle_tags.setdefault(tag, []).append(i)
        self.tool_geoms = [i for i in range(g.ngeom) if g.geom(i).name == "tool"]
        self.link_geoms = [
            i
            for i in range(g.ngeom)
            if g.geom_group[i] == 3 and g.geom_bodyid[i] != 0 and (i not in self.tool_geoms)
        ]
        key = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_KEY, "home")
        self.q_home = self.model.key_qpos[key][self.qadr].copy() if key >= 0 else np.zeros(self.n)
        self._jp = np.zeros((3, self.model.nv))
        self._jr = np.zeros((3, self.model.nv))

    def reference_posture(self):
        """Read the named home keyframe in the arm's declared joint order."""
        key = self.model.key("home")
        names = tuple(self.model.joint(j).name for j in np.argsort(self.model.jnt_qposadr))
        if names != self.spec.joints:
            raise ValueError(f"Unexpected joint layout for {self.spec.name}: {names}")
        q = key.qpos[self.qadr].copy()
        if not self.valid_angles(q):
            raise ValueError(f"Invalid home keyframe in {self.spec.mjcf}")
        return q

    def valid_angles(self, q):
        return (q.shape == (self.n,) and np.isfinite(q).all()
                and np.all(self.periodic | ((q >= self.q_min) & (q <= self.q_max))))

    @property
    def contact_check_available(self):
        m = self.model
        enabled = not m.opt.disableflags & int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        return bool(enabled and (m.npair or np.any(m.geom_contype)))

    def has_contact(self, data):
        """Apply the start contact rule to data after mj_forward."""
        return self.contact_check_available and data.ncon > 0

    def full_angles(self, q):
        order = FR3.joints if self.spec.family == "FR3" else self.spec.joints
        angles = {**dict(zip(self.spec.joints, q)), **dict(self.spec.fixed_joints)}
        return [float(angles[j]) for j in order]

    def distance_squared(self, q, ref):
        delta = q - ref
        delta[self.periodic] = (delta[self.periodic] + np.pi) % (2 * np.pi) - np.pi
        return float(delta @ delta)

    def _fixed_model(self, path, angles):
        """Place the reduced MJCF's rigid bodies at the prescribed full-arm angles."""
        if not angles or set(angles) != dict(self.spec.fixed_joints).keys():
            raise ValueError("task.fixed_joints_rad must name the removed joints of the FR3 variant")
        full = Robot(FR3)
        q = full.reference_posture()
        for joint, angle in angles.items():
            i = FR3.joints.index(joint)
            if isinstance(angle, bool) or not full.q_min[i] <= angle <= full.q_max[i]:
                raise ValueError(f"Lock angle outside model limits: {joint}={angle}")
            q[i] = angle
        full.set_q(q)
        reduced = mujoco.MjSpec.from_file(path)
        for joint in angles:
            j = full.model.joint(joint).id
            b = full.model.jnt_bodyid[j]
            parent = full.model.body_parentid[b]
            parent_R = full.data.xmat[parent].reshape(3, 3)
            body = reduced.body(full.model.body(b).name)
            body.pos = parent_R.T @ (full.data.xpos[b] - full.data.xpos[parent])
            body_R = parent_R.T @ full.data.xmat[b].reshape(3, 3)
            body.quat = Rotation.from_matrix(body_R).as_quat(scalar_first=True)
            rest = Rotation.from_quat(full.model.body_quat[b], scalar_first=True)
            self.lock_frames[joint] = (body.name, rest, full.model.jnt_axis[j].copy(),
                                       full.model.qpos0[full.model.jnt_qposadr[j]])
        self.spec = replace(self.spec, fixed_joints=tuple(angles.items()))
        return reduced.compile()

    def effective_locks(self, q):
        """Measure configured rigid joint angles from initialized body frames."""
        angles = dict(self.spec.fixed_joints)
        self.set_q(q)
        for joint, (name, rest, axis, zero) in self.lock_frames.items():
            b = self.model.body(name).id
            parent = self.model.body_parentid[b]
            relative = self.data.xmat[parent].reshape(3, 3).T @ self.data.xmat[b].reshape(3, 3)
            principal = (rest.inv() * Rotation.from_matrix(relative)).as_rotvec() @ axis + zero
            angle = principal + 2 * np.pi * round((angles[joint] - principal) / (2 * np.pi))
            if not np.isclose(angles[joint], angle, rtol=0, atol=1e-10):
                raise ValueError(f"Initialized {joint} angle {angle} differs from {angles[joint]}")
            angles[joint] = float(angle)
        return angles

    def set_q(self, q: np.ndarray) -> None:
        self.data.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    @staticmethod
    def _build(path, spec, tcp_offset, tool_radius, obstacles):
        """Build the existing optional tool and obstacle geometry in memory."""
        base = mujoco.MjModel.from_xml_path(path)
        sid = mujoco.mj_name2id(base, mujoco.mjtObj.mjOBJ_SITE, spec.site)
        bname = base.body(int(base.site_bodyid[sid])).name
        s_pos = base.site_pos[sid].copy()
        s_R = np.zeros(9)
        mujoco.mju_quat2Mat(s_R, base.site_quat[sid])
        s_R = s_R.reshape(3, 3)
        ms = mujoco.MjSpec.from_file(path)
        if tool_radius > 0:
            p_off = np.zeros(3) if tcp_offset is None else np.asarray(tcp_offset[0], float)
            a, b = (s_pos, s_pos + s_R @ p_off)
            ms.body(bname).add_geom(
                name="tool",
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                pos=0.5 * (a + b),
                quat=_quat_z_to(b - a),
                size=[tool_radius, 0.5 * np.linalg.norm(b - a), 0.0],
                group=3,
                contype=0,
                conaffinity=0,
                rgba=[0.2, 0.2, 0.8, 1.0],
            )
        for i, ob in enumerate(obstacles):
            ax = np.asarray(ob["axis"], float) / np.linalg.norm(ob["axis"])
            c = np.asarray(ob["center"], float) + 0.5 * ob["height"] * ax
            tag = f"|{ob['tag']}" if ob.get("tag") else ""
            ms.worldbody.add_geom(
                name=f"obstacle{i}{tag}",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                pos=c,
                quat=_quat_z_to(ax),
                size=[ob["radius"], 0.5 * ob["height"], 0.0],
                group=4,
                contype=0,
                conaffinity=0,
                rgba=[0.9, 0.1, 0.1, 0.6],
            )
        return ms.compile()

    def fk(self, q: np.ndarray):
        self.set_q(q)
        p = self.data.site_xpos[self.site].copy()
        R = self.data.site_xmat[self.site].reshape(3, 3).copy()
        if self.p_off is None:
            return (p, R)
        self._p_tcp = p + R @ self.p_off
        return (self._p_tcp.copy(), R @ self.R_off)

    def jac(self) -> np.ndarray:
        """World-frame geometric Jacobian [Jp; Jr] at the TCP after FK."""
        if self.p_off is None:
            mujoco.mj_jacSite(self.model, self.data, self._jp, self._jr, self.site)
        else:
            mujoco.mj_jac(self.model, self.data, self._jp, self._jr, self._p_tcp, self.site_body)
        return np.vstack([self._jp[:, self.dadr], self._jr[:, self.dadr]])

    def clearance(self, geoms, distmax: float = 1.0, tag=None) -> np.ndarray:
        out = np.full(len(geoms), distmax)
        ft = np.zeros(6)
        obs = self.obstacle_geoms if tag is None else self.obstacle_tags[tag]
        for k, g in enumerate(geoms):
            for o in obs:
                out[k] = min(
                    out[k], mujoco.mj_geomDistance(self.model, self.data, g, o, distmax, ft)
                )
        return out

    def limit_margin_pct(self, q: np.ndarray) -> np.ndarray:
        margin = 100.0 * np.minimum(q - self.q_min, self.q_max - q)
        return np.divide(margin, self.q_max - self.q_min, where=~self.periodic,
                         out=np.full(self.n, np.inf))
