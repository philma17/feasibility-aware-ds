"""Validated nominal IK candidates and replayable initial states."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256

import mujoco
import numpy as np
from .geometry import box_clearance

from .kinematics import IKResult, multistart_ik, scaled_sigma_min, servo_task_rows
from .plant import gravity_torque, mjcf_sha256
from .robot_models import FR3

NO_IK = "keine gültige IK-Lösung gefunden"
NO_PAIR = "kein ausreichend verschiedenes gültiges Paar gefunden"
STATIC_UNHOLDABLE = "statisch nicht haltbar"
APPROACH_FAILED = "approach_failed"
OUTSIDE_X0 = "start_outside_x0"

APPROACH_DEFAULTS = {
    "position_tol_m": 0.001,
    "orientation_tol_rad": 0.01,
    "tcp_speed_tol_m_s": 0.005,
    "joint_speed_tol_rad_s": 0.02,
    "settle_s": 0.05,
    "timeout_s": 5.0,
    "position_gain_per_s": 3.0,
    "max_tcp_speed_m_s": 0.10,
}


def initialization_settings(cfg):
    """Resolve the start mode for the selected experiment protocol."""
    default_mode = "approach" if cfg.get("failure_analysis", False) else "direct_ik"
    block = cfg.get("initialization", {"mode": default_mode})
    if not isinstance(block, dict) or block.get("mode") not in ("approach", "direct_ik"):
        raise ValueError("initialization.mode must be approach or direct_ik")
    if block["mode"] == "direct_ik":
        if block.keys() != {"mode"}:
            raise ValueError("direct_ik accepts only initialization.mode")
        return None
    if block.keys() - APPROACH_DEFAULTS.keys() - {"mode"}:
        raise ValueError("Unknown initialization settings")
    settings = {**APPROACH_DEFAULTS, **block}
    for key in APPROACH_DEFAULTS:
        value = settings[key]
        if type(value) not in (int, float) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"initialization.{key} must be finite and positive")
    return settings


def x0_margin_m(scenario, x):
    box = scenario["init_box"]
    if box is None:
        return None
    return float(scenario["emb"].L * box_clearance(x, box))


class StartUnavailable(ValueError):
    def __init__(self, row):
        self.row = row
        super().__init__(row["status"])


class StartProblem:
    def __init__(self, case, start_id):
        cfg, robot, scenario = case.cfg, case.robot, case.scenario
        target, p0, sp = case.tgt, case.p0_world, case.sp
        self.approach = case.approach
        if not np.isfinite(p0).all():
            raise ValueError("A finite TCP target is required")
        if self.approach is None and (type(sp.n_starts) is not int or sp.n_starts < 1):
            raise ValueError("Nominal IK needs a positive integer number of seeds")
        self.robot = robot
        self.scenario = scenario
        self.target = target
        self.p0 = p0
        self.sp = sp
        self.start_id = start_id
        self.q_ref = robot.reference_posture()
        self.position_mode = case.position_mode
        self.orientation = case.orientation
        self.rotational_damping_task = self.orientation == "damped" and case.controller == "pic"
        self.seed = None
        if self.approach is None:
            digest = sha256(start_id.encode()).digest()
            self.seed = int(np.random.SeedSequence([sp.seed, int.from_bytes(digest[:8], "big")])
                            .generate_state(1)[0])
        elif not self.in_initial_set(scenario["x0"]):
            raise ValueError("The approach target must be inside plotting.init_range (X0)")
        spec, emb = robot.spec, case.emb
        tcp = robot.model.site(spec.site)
        self.check_contacts = robot.contact_check_available
        self.compatibility = {
            "robot": spec.name, "mjcf": spec.mjcf,
            "mjcf_sha256": mjcf_sha256(spec.mjcf),
            "joint_names": list(spec.joints), "q_min_rad": robot.q_min.tolist(),
            "q_max_rad": robot.q_max.tolist(), "fixed_joints_rad": dict(spec.fixed_joints),
            "tcp_site": spec.site, "tcp_body": robot.model.body(robot.site_body).name,
            "site_pos_m": tcp.pos.tolist(), "site_quat_wxyz": tcp.quat.tolist(),
            "model": cfg["model"], "embedding": {"origin": emb.origin.tolist(), "axes": emb.E.tolist(),
                                                "L_m": emb.L, "anchor_n": emb.anchor_n.tolist()},
            "out_of_plane_offset_m": cfg["task"].get("out_of_plane_offset_m", 0.0),
            "position_mode": self.position_mode, "orientation": self.orientation,
            "axis_local": target.axis_local.tolist() if target.mode == "axis5" else None,
            "direction_world": None if target.a_des is None else target.a_des.tolist(),
            "R_des": None if target.R_des is None else target.R_des.tolist(),
            "position_tol_m": sp.start_position_tol_m, "orientation_tol_rad": sp.start_orientation_tol_rad,
            "sigma_rotation_length_m": sp.sigma_rotation_length_m,
            "rotational_damping_task": self.rotational_damping_task,
            "collision_check": "MuJoCo contacts" if self.check_contacts else "unavailable",
            "tcp_unsafe_set": scenario["unsafe_info"],
            "tcp_obstacle_check": "level > 0" if scenario["obstacle_level"] else "unavailable",
        }

    def valid_candidate(self, q):
        if not self.robot.valid_angles(q):
            return False
        p, _ = self.robot.fk(q)
        if self.check_contacts:
            mujoco.mj_forward(self.robot.model, self.robot.data)
            if self.robot.has_contact(self.robot.data):
                return False
        if self.scenario["obstacle_level"] is None:
            return True
        x, _ = self.scenario["emb"].world_to_model_with_offset(p)
        return self.tcp_outside_obstacle(x)

    def in_initial_set(self, x):
        box = self.scenario["init_box"]
        return box is not None and bool(np.all((box[:, 0] <= x) & (x <= box[:, 1])))

    def tcp_outside_obstacle(self, x):
        level = self.scenario["obstacle_level"]
        return level is None or bool(level(np.atleast_2d(x))[0] > 0)

    def measure(self, q):
        p, R = self.robot.fk(q)
        delta = self.p0 - p
        J6 = self.robot.jac()
        rows, _, ori = servo_task_rows(J6, R, self.target, delta, 1.0,
                                       self.scenario["emb"], self.position_mode)
        rows = J6 if self.rotational_damping_task else rows
        sigma = scaled_sigma_min(rows, self.sp.sigma_rotation_length_m)
        return p, float(np.linalg.norm(delta)), ori, sigma

    def build_start_row(self, q=None, *, qd=None, status="valid", initialization=None):
        """Build a replay row from a measured posture or an unavailable status."""
        row = {
            "version": 1, "start_id": self.start_id, "status": status,
            "x0_n": self.scenario["x0"].tolist(), "tcp_start_m": self.p0.tolist(),
            "tcp_actual_m": None, "q_start_rad": None, "qd_start_rad_s": None,
            "q_ref_rad": self.q_ref.tolist(), "q_ref_source": self.robot.spec.mjcf + "#home",
            "ik_seed": self.seed, "base_ik_seed": self.sp.seed, "ik_n_starts": self.sp.n_starts,
            "start_criterion": "closest_to_reference", "compatibility": deepcopy(self.compatibility),
        }
        if self.approach is not None:
            row.update(version=2, base_ik_seed=None, ik_n_starts=0, start_criterion="approach",
                       initialization=initialization)
        if q is not None:
            p, pe, oe, sigma = self.measure(q)
            x, _ = self.scenario["emb"].world_to_model_with_offset(p)
            full_order = FR3.joints if self.robot.spec.family == "FR3" else self.robot.spec.joints
            row.update(q_start_rad=q.tolist(), qd_start_rad_s=(np.zeros_like(q) if qd is None else qd).tolist(),
                       full_joint_names=list(full_order), q_start_full_rad=self.robot.full_angles(q),
                       effective_fixed_joints_rad=self.robot.effective_locks(q), tcp_actual_m=p.tolist(),
                       position_error_m=pe, orientation_error_rad=oe, sigma_min_start=sigma,
                       x0_margin_m=x0_margin_m(self.scenario, x))
        return row

    record = build_start_row

    @staticmethod
    def check_static_hold(case, start_id, start_row):
        """Check the chosen physical start without searching for another pose."""
        demand = np.abs(gravity_torque(case.robot, case.q_start))
        exceeded = np.flatnonzero(demand > case.tau_limit)
        if exceeded.size:
            problem = case.starts or StartProblem(case, start_id)
            row = problem.build_start_row(case.q_start) if start_row is None else dict(start_row)
            row.update(status=STATIC_UNHOLDABLE, static_hold={
                "gravity_abs_Nm": demand.tolist(),
                "torque_limit_Nm": case.tau_limit.tolist(),
                "exceeded_joints": [case.robot.spec.joints[j] for j in exceeded],
            })
            raise StartUnavailable(row)

    def from_angles(self, q, *, approach=None):
        q = np.asarray(q, float)
        if not self.valid_candidate(q):
            raise ValueError("Invalid start angles or start in collision")
        p, pe, oe, sigma = self.measure(q)
        if approach is not None:
            x, _ = self.scenario["emb"].world_to_model_with_offset(p)
            if not self.in_initial_set(x):
                raise ValueError("The saved handoff is outside X0")
            outside_tolerance = pe > approach["position_tol_m"] or oe > approach["orientation_tol_rad"]
        else:
            outside_tolerance = pe >= self.sp.start_position_tol_m or oe >= self.sp.start_orientation_tol_rad
        if outside_tolerance:
            raise ValueError(f"Start violates task tolerance ({pe:g} m, {oe:g} rad)")
        return IKResult(q, pe, oe, True, 1, 0, sigma, float(self.robot.limit_margin_pct(q).min()))

    def replay(self, row):
        expected_version = 1 if self.approach is None else 2
        if row["version"] != expected_version or row["compatibility"] != self.compatibility:
            raise ValueError("Start row is incompatible with the current robot, placement or task")
        if row["start_id"] != self.start_id or not np.array_equal(row["q_ref_rad"], self.q_ref):
            raise ValueError("Start identity or reference posture differs")
        if not np.array_equal(row["tcp_start_m"], self.p0):
            raise ValueError("Stored TCP target differs from placed start")
        self.seed = row["ik_seed"]
        unavailable = (NO_IK, NO_PAIR) if self.approach is None else (APPROACH_FAILED,)
        if row["status"] in unavailable or row["status"] == OUTSIDE_X0:
            raise StartUnavailable(row)
        if row["status"] not in ("valid", STATIC_UNHOLDABLE):
            raise ValueError(f"Unknown saved start status: {row['status']!r}")
        qd = np.asarray(row["qd_start_rad_s"], float)
        if self.approach is None:
            if not np.array_equal(qd, np.zeros(self.robot.n)):
                raise ValueError("Only zero initial joint velocity is supported for direct starts")
        elif (qd.shape != (self.robot.n,) or not np.isfinite(qd).all()
                or np.any(np.abs(qd) > np.minimum(self.robot.qd_max, self.approach["joint_speed_tol_rad_s"]))):
            raise ValueError("Saved handoff violates the joint speed tolerance")
        result = self.from_angles(row["q_start_rad"], approach=self.approach)
        if self.approach is not None:
            if np.linalg.norm(self.robot.jac()[:3] @ qd) > self.approach["tcp_speed_tol_m_s"]:
                raise ValueError("Saved handoff violates the TCP speed tolerance")
            report = row["initialization"]
            if report["reason"] != "settled" or np.nextafter(report["settled_s"], np.inf) < self.approach["settle_s"]:
                raise ValueError("Saved handoff did not settle")
            for start_key, measured_key in (("q_start_rad", "q_rad"), ("qd_start_rad_s", "qd_rad_s"),
                                            ("tcp_actual_m", "tcp_m")):
                if not np.array_equal(row[start_key], report["last_state"][measured_key]):
                    raise ValueError(f"Saved handoff differs from the final approach state: {start_key}")
        measured = self.build_start_row(result.q, qd=qd)
        for field in ("full_joint_names", "effective_fixed_joints_rad"):
            if row[field] != measured[field]:
                raise ValueError(f"Start row differs from current model: {field}")
        for field in ("tcp_actual_m", "sigma_min_start", "q_start_full_rad"):
            if np.shape(row[field]) != np.shape(measured[field]) or not np.allclose(
                row[field], measured[field], atol=1e-12, rtol=0
            ):
                raise ValueError(f"Start row differs from current model: {field}")
        angles = dict(zip(measured["full_joint_names"], measured["q_start_full_rad"]))
        for joint, prescribed in row.get("prescribed_joints_rad", {}).items():
            if angles.get(joint) != prescribed:
                raise ValueError(f"Start violates prescribed angle for {joint}")
        return result

    def solve(self, also_valid=None, *, extra_starts=0):
        s = self.sp
        def valid(q):
            return self.valid_candidate(q) and (also_valid is None or also_valid(q))

        result = multistart_ik(self.robot, self.p0, self.target, self.q_ref, s.n_starts,
                               self.seed, "closest_to_reference", tol_conv=s.start_position_tol_m,
                               ori_tol=s.start_orientation_tol_rad, valid_candidate=valid,
                               extra_starts=extra_starts)
        if not result.converged:
            raise StartUnavailable(self.build_start_row(status=NO_IK))
        result.sigma_min = self.measure(result.q)[-1]
        return result

    def lower_sigma(self, result, gap, *, min_sigma_drop_fraction=None, max_sigma_min=None):
        """Select the lowest measured candidate before applying the configured thresholds."""
        distinct = [q for q in result.solutions if self.robot.distance_squared(q, result.q) > 1e-16]
        if not distinct:
            return self.build_start_row(status=NO_PAIR)
        best = min(distinct, key=lambda q: self.measure(q)[-1])
        sigma = self.measure(best)[-1]
        drop = result.sigma_min - sigma
        if (drop > 0 and (gap is None or drop >= gap)
                and (min_sigma_drop_fraction is None or drop >= min_sigma_drop_fraction * result.sigma_min)
                and (max_sigma_min is None or sigma <= max_sigma_min)):
            return self.build_start_row(best)
        return {**self.build_start_row(status=NO_PAIR), "lowest_distinct_candidate_sigma_min": sigma}
