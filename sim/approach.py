"""Drive the configured plant from home and validate the measured DS handoff."""

import mujoco
import numpy as np

from .controllers.position_target import PositionTarget
from .kinematics import servo_task_rows
from .sim import execute_intervals, first_contact_at
from .starts import APPROACH_FAILED, StartUnavailable, x0_margin_m


def approach_home(case):
    """Drive the configured plant from home and capture the measured handoff."""
    problem, settings = case.starts, case.approach
    robot, sp = case.robot, case.sp
    model = robot.model
    data = mujoco.MjData(model)
    data.qpos[robot.qadr] = problem.q_ref
    target = PositionTarget(robot, sp, problem.q_ref, gravity_ff=True)
    data.ctrl[target.servo.act] = target.q
    max_steps = int(np.floor(np.nextafter(settings["timeout_s"] / sp.dt, np.inf)))
    settle_steps = int(np.ceil(np.nextafter(settings["settle_s"] / sp.dt, -np.inf)))
    settled_since = None
    contact = None
    bad_state_warnings = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL,
                          mujoco.mjtWarning.mjWARN_BADQACC, mujoco.mjtWarning.mjWARN_BADCTRL)

    def observe(_):
        q = data.qpos[robot.qadr].copy()
        qd = data.qvel[robot.dadr].copy()
        if not np.isfinite(q).all() or not np.isfinite(qd).all():
            return q, qd, None, None, None, None
        p, R = robot.fk(q)
        J = robot.jac()
        delta = case.p0_world - p
        position_error = np.linalg.norm(delta)
        velocity = settings["position_gain_per_s"] * delta
        speed = np.linalg.norm(velocity)
        if speed > settings["max_tcp_speed_m_s"]:
            velocity *= settings["max_tcp_speed_m_s"] / speed
        rows, command, orientation_error = servo_task_rows(J, R, case.tgt, velocity, sp.k_rot, case.emb)
        errors = position_error, orientation_error, np.linalg.norm(J[:3] @ qd)
        return q, qd, p, rows, command, errors

    def stop(k, state):
        nonlocal settled_since, contact
        q, qd, p, _, _, errors = state
        if (errors is None or not np.isfinite(errors).all()
                or any(data.warning[i].number for i in bad_state_warnings)):
            return "nonfinite_state"
        if not robot.valid_angles(q) or np.any(np.abs(qd) > robot.qd_max):
            return "joint_limit"
        if robot.has_contact(data):
            contact = first_contact_at(model, data, k * sp.dt)
            return "contact"
        pe, oe, speed = errors
        if (pe <= settings["position_tol_m"] and oe <= settings["orientation_tol_rad"]
                and speed <= settings["tcp_speed_tol_m_s"]
                and np.all(np.abs(qd) <= settings["joint_speed_tol_rad_s"])):
            x, _ = case.emb.world_to_model_with_offset(p)
            if problem.in_initial_set(x) and problem.tcp_outside_obstacle(x):
                if settled_since is None:
                    settled_since = k
                if k - settled_since >= settle_steps:
                    return "settled"
                return None
        settled_since = None
        return None

    def command(_, state):
        q, _, _, rows, velocity, _ = state
        return target.advance(q, rows, velocity)[0]

    k, (q, qd, p, _, _, errors), reason = execute_intervals(
        model, data, max_steps, observe=observe, command=command, stop=stop, forward_before_observe=True,
    )
    reason = reason or "timeout"

    def finite_list(values):
        return None if values is None else [float(v) if np.isfinite(v) else None for v in values]

    pe, oe, speed = (None, None, None) if errors is None else finite_list(errors)
    margin = x0_margin_m(case.scenario, case.emb.world_to_model_with_offset(p)[0]) if pe is not None else None
    report = {
        "settings": settings, "reason": reason, "duration_s": k * sp.dt,
        "settled_s": 0.0 if settled_since is None else (k - settled_since) * sp.dt,
        "last_state": {"q_rad": finite_list(q), "qd_rad_s": finite_list(qd), "tcp_m": finite_list(p),
                       "position_error_m": pe, "orientation_error_rad": oe, "tcp_speed_m_s": speed,
                       "x0_margin_m": margin},
        "first_contact": contact,
    }
    if reason != "settled":
        raise StartUnavailable(problem.build_start_row(status=APPROACH_FAILED, initialization=report))
    return problem.build_start_row(q, qd=qd, initialization=report)
