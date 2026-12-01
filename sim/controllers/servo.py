"""Measured-state DS feedback with the source persistent position target."""

from __future__ import annotations
import mujoco
import numpy as np
from evaluation.metrics import peak_torque_ratio
from sim.ds import check_dims, ideal_rollout
from sim.robot import (
    rot_error,
    solve_qdot,
    servo_task_rows,
    scaled_sigma_min,
    validate_position_mode,
    position_servo_map,
    gravity_torque,
    TAU_MAX_DOC,
)
from sim.sim import execute_intervals, first_contact_at, goal_stop
from sim.starts import APPROACH_FAILED, StartUnavailable, x0_margin_m
from . import Command
from sim.disturbance import TCPForceEnvironment


class _PositionTarget:
    """Persistent joint targets driven by Cartesian rates."""

    def __init__(self, robot, sp, q, free=None, q_null=None, gravity_ff=False):
        self.robot = robot
        self.sp = sp
        self.servo = servo = position_servo_map(robot)
        self.free = np.ones(robot.n, bool) if free is None else np.asarray(free, bool)
        self.mid = 0.5 * (robot.q_min + robot.q_max) if q_null is None else np.asarray(q_null, float)
        self.span = robot.q_max - robot.q_min
        self.lo = np.maximum(robot.q_min, servo.ctrl_lo)
        self.hi = np.minimum(robot.q_max, servo.ctrl_hi)
        target = q + gravity_torque(robot, q) / servo.kp if gravity_ff else q
        self.q = np.clip(target, self.lo, self.hi)

    def advance(self, q, rows, velocity):
        qd, info = solve_qdot(rows, velocity, self.free, self.robot.qd_max, self.sp.ik,
                              q, self.mid, self.span)
        # Integrate the persistent target in both phases.
        target = self.q + qd * self.sp.dt
        self.q = np.clip(target, self.lo, self.hi)
        return Command("joint_position", self.q, self.servo.act), qd, info, self.q != target


def approach(case):
    """Drive the configured plant from home and capture the measured handoff."""
    problem, settings = case.starts, case.approach
    robot, sp = case.robot, case.sp
    model = robot.model
    data = mujoco.MjData(model)
    data.qpos[robot.qadr] = problem.q_ref
    target = _PositionTarget(robot, sp, problem.q_ref, gravity_ff=True)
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
            x, _ = case.emb.to_plane(p)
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
    margin = x0_margin_m(case.scenario, case.emb.to_plane(p)[0]) if pe is not None else None
    report = {
        "settings": settings, "reason": reason, "duration_s": k * sp.dt,
        "settled_s": 0.0 if settled_since is None else (k - settled_since) * sp.dt,
        "last_state": {"q_rad": finite_list(q), "qd_rad_s": finite_list(qd), "tcp_m": finite_list(p),
                       "position_error_m": pe, "orientation_error_rad": oe, "tcp_speed_m_s": speed,
                       "x0_margin_m": margin},
        "first_contact": contact,
    }
    if reason != "settled":
        raise StartUnavailable(problem.record(status=APPROACH_FAILED, initialization=report))
    return problem.record(q, qd=qd, initialization=report)


def _run_source(
    robot,
    ds,
    emb,
    x0_n,
    tgt,
    sp,
    q_start,
    free=None,
    q_null=None,
    n_substeps: int = 1,
    contact_check: bool = True,
    gravity_ff: bool = False,
    tau_limit=None,
    position_mode="xyz",
    pulses=(),
    observe_start=None,
    log_recovery=False,
    log_diagnostics=False,
    qd_start=None,
) -> dict:
    """Execute the native position servo from the resolved joint start.

    gravity_ff: start the servo target at q_start + g(q_start)/kp (static equilibrium of the
    PD servo at q_start), so the robot does not sag at t = 0.
    qd_start defaults to zero joint velocity.
    tau_limit: joint torque limits used for REPORTING only [Nm]; default TAU_MAX_DOC."""
    m = robot.model
    n = robot.n
    environment = TCPForceEnvironment(robot, pulses) if pulses else None
    validate_position_mode(position_mode, emb, "none" if tgt.mode == "pos" else "hold")
    if not np.isclose(sp.dt, n_substeps * m.opt.timestep):
        raise ValueError(f"controller dt {sp.dt} != n_substeps * timestep {m.opt.timestep}")
    N = int(round(sp.T_max / sp.dt))
    x0_n = np.asarray(x0_n, float)
    dim = check_dims(ds, emb, x0_n)
    X_id = ideal_rollout(ds, x0_n, sp.dt, N)
    P_id = emb.to_world(X_id)
    v_peak = emb.L
    goal = emb.to_world(np.zeros(dim))
    thr = sp.success_frac * emb.L
    tau_doc = (
        TAU_MAX_DOC.get(robot.spec.name, (np.full(n, np.inf), "none"))[0]
        if tau_limit is None
        else np.asarray(tau_limit, float)
    )
    d = mujoco.MjData(m)
    q0 = np.asarray(q_start, float)
    d.qpos[robot.qadr] = q0
    d.qvel[:] = 0.0
    if qd_start is not None:
        d.qvel[robot.dadr] = qd_start
    target = _PositionTarget(robot, sp, q0, free, q_null, gravity_ff)
    sv = target.servo
    qdes0 = target.q.copy()
    d.ctrl[sv.act] = target.q
    mujoco.mj_forward(m, d)
    P = np.empty((N + 1, 3))
    Xn = np.empty((N + 1, dim))
    Q = np.empty((N + 1, n))
    QD = np.empty((N + 1, n))
    XD = np.empty_like(P) if sp.termination == "goal_settled" else None
    QDES = np.empty((N + 1, n))
    QD_CMD = np.zeros((N, n))
    TAU_CMD = np.zeros((N, n))
    TAU_APP = np.zeros((N, n))
    QACC = np.zeros_like(TAU_APP) if log_recovery else None
    ori = np.zeros(N + 1)
    dperp = np.zeros(N + 1)
    smin = np.full(N, np.inf)
    task_sigma = np.empty(N + 1)
    task_rank = np.empty(N + 1, dtype=int) if log_diagnostics else None
    dls_lam2 = np.empty(N) if log_diagnostics else None
    vscale = np.zeros(N)
    ncon = np.zeros(N, int)
    n_vel_scale = n_qdes_clip = n_damped = 0
    qdes_clip_joints = set()
    first_contact = None
    R0 = None

    def observe(k):
        nonlocal R0
        q = d.qpos[robot.qadr].copy()
        qd_meas = d.qvel[robot.dadr].copy()
        p, R = robot.fk(q)
        if k == 0 and observe_start is not None:
            observe_start(q, qd_meas, p)
        R0 = R if R0 is None else R0
        x_n, dp = emb.to_plane(p)
        P[k], Xn[k], Q[k], QD[k], QDES[k], dperp[k] = (p, x_n, q, qd_meas, target.q, dp)
        v_lin = v_peak * emb.vel_to_world(ds.f_n(x_n))
        if position_mode == "xyz":
            v_lin = v_lin - sp.k_perp * dp * emb.normal
        J = robot.jac()
        if XD is not None:
            XD[k] = J[:3] @ qd_meas
        Jt, vt, oe = servo_task_rows(J, R, tgt, v_lin, sp.k_rot, emb, position_mode)
        sigma = scaled_sigma_min(Jt[:, target.free], sp.sigma_rotation_length_m, with_rank=log_diagnostics)
        if log_diagnostics:
            task_sigma[k], task_rank[k] = sigma
        else:
            task_sigma[k] = sigma
        ori[k] = oe if tgt.mode != "pos" else float(np.linalg.norm(rot_error(R, R0)))
        return (q, qd_meas, Jt, vt)

    def command(k, state):
        nonlocal n_vel_scale, n_damped, n_qdes_clip
        q, qd_meas, Jt, vt = state
        output, qd_cmd, info, hit = target.advance(q, Jt, vt)
        smin[k] = info["sigma_min"]
        vscale[k] = info["vel_scale"]
        n_vel_scale += info["vel_scale"] > 1.0
        n_damped += info["lam2"] > 0.0
        if log_diagnostics:
            dls_lam2[k] = info["lam2"]
        if np.any(hit):
            n_qdes_clip += 1
            qdes_clip_joints.update((int(j) for j in np.flatnonzero(hit)))
        QD_CMD[k] = qd_cmd
        TAU_CMD[k] = sv.kp * (target.q - q) - sv.kv * qd_meas
        return output

    def after_step(k):
        nonlocal first_contact
        TAU_APP[k] = d.qfrc_actuator[robot.dadr]
        if QACC is not None:
            QACC[k] = d.qacc[robot.dadr]
        if contact_check:
            ncon[k] = d.ncon
            if d.ncon and first_contact is None:
                first_contact = first_contact_at(m, d, (k + 1) * sp.dt)
        if not np.all(np.isfinite(d.qpos)):
            raise FloatingPointError(f"{robot.spec.name}: non-finite qpos at step {k}")

    stop = goal_stop(sp, P, goal, thr, ideal=P_id, velocity=XD)
    last = execute_intervals(
        m,
        d,
        N,
        observe=observe,
        command=command,
        after_step=after_step,
        n_substeps=n_substeps,
        environment=environment,
        stop=stop,
    )
    end = N if stop is None else last[0]
    reason = "time_limit" if stop is None else last[2] or "time_limit"
    ideal_full = P_id if sp.termination != "time_limit" else None
    if end < N:
        states, intervals = slice(end + 1), slice(end)
        P, Xn, Q, QD, QDES = P[states], Xn[states], Q[states], QD[states], QDES[states]
        P_id, X_id, ori, dperp = P_id[states], X_id[states], ori[states], dperp[states]
        task_sigma = task_sigma[states]
        QD_CMD, TAU_CMD, TAU_APP = QD_CMD[intervals], TAU_CMD[intervals], TAU_APP[intervals]
        smin, vscale, ncon = smin[intervals], vscale[intervals], ncon[intervals]
        if QACC is not None:
            QACC = QACC[intervals]
        if log_diagnostics:
            task_rank, dls_lam2 = task_rank[states], dls_lam2[intervals]
    N = end
    t = np.arange(N + 1) * sp.dt
    L = emb.L
    dist_goal = np.linalg.norm(P - goal, axis=1)
    reached = np.flatnonzero(dist_goal < thr)
    success = bool(dist_goal[-1] < thr)
    gap = QDES - Q
    k_gap = int(np.argmax(np.max(np.abs(gap), axis=1)))
    pos_exc = np.maximum(robot.q_min - Q, Q - robot.q_max)
    vel_ratio = np.abs(QD) / robot.qd_max
    sat = sv.force_limited & ((TAU_CMD < sv.force_lo) | (TAU_CMD > sv.force_hi))
    # MuJoCo also clamps the transmitted torque at each force-limited joint.
    joints = m.actuator_trnid[sv.act, 0]
    joint_lo, joint_hi = m.jnt_actfrcrange[joints].T
    sat |= m.jnt_actfrclimited[joints].astype(bool) & ((TAU_CMD < joint_lo) | (TAU_CMD > joint_hi))
    warn = {
        mujoco.mjtWarning(i).name: int(d.warning[i].number)
        for i in range(len(d.warning))
        if d.warning[i].number
    }
    res = {
        "robot": robot.spec.name,
        "joint_names": list(robot.spec.joints),
        "mode": tgt.mode,
        "execution": "dynamic",
        "control_interface": "MuJoCo joint position servo (ctrl = q_des), tau = kp (ctrl - q) - kv q_dot",
        "servo": sv.as_dict(),
        "n_substeps": n_substeps,
        "timestep": m.opt.timestep,
        "L_m": L,
        "v_peak_m_s": v_peak,
        "dt": sp.dt,
        "T_max": sp.T_max,
        "n_steps": N,
        "success": success,
        "termination_reason": reason,
        "final_dist_m": float(dist_goal[-1]),
        "t_reach_s": float(reached[0] * sp.dt) if len(reached) else None,
        "max_out_of_plane_m": float(np.max(np.abs(dperp))),
        "max_ori_err_rad": float(np.max(ori)),
        "min_sigma_min": float(np.min(smin)) if N else None,
        "n_damped_steps": int(n_damped),
        "n_vel_scale_steps": int(n_vel_scale),
        "n_qdes_clip_steps": int(n_qdes_clip),
        "qdes_clip_joints": sorted(qdes_clip_joints),
        "n_force_sat_steps": int(np.sum(np.any(sat, axis=1))),
        "force_sat_steps_per_joint": np.sum(sat, axis=0).tolist(),
        "n_pos_limit_viol_steps": int(np.sum(np.any(pos_exc > 0, axis=1))),
        "max_pos_limit_exceed_rad": float(max(0.0, pos_exc.max())),
        "n_vel_limit_viol_steps": int(np.sum(np.any(vel_ratio > 1.0, axis=1))),
        "max_vel_ratio": float(vel_ratio.max()),
        "max_abs_qd_rad_s": np.abs(QD).max(0).tolist(),
        "max_abs_tau_cmd_Nm": np.abs(TAU_CMD).max(0, initial=0.0).tolist(),
        "max_abs_tau_applied_Nm": np.abs(TAU_APP).max(0, initial=0.0).tolist(),
        "tau_doc_Nm": tau_doc.tolist(),
        "n_tau_doc_exceed_steps": int(np.sum(np.any(np.abs(TAU_APP) > tau_doc, axis=1))),
        "peak_tau_ratio": peak_torque_ratio(TAU_APP, tau_doc),
        "gravity_ff": bool(gravity_ff),
        "qdes0_minus_q0_rad": (qdes0 - q0).tolist(),
        "min_limit_margin_pct": float(min((robot.limit_margin_pct(qq).min() for qq in Q))),
        "q_final_rad": Q[-1].tolist(),
        "max_abs_gap_rad": float(np.abs(gap).max()),
        "max_abs_gap_per_joint_rad": np.abs(gap).max(0).tolist(),
        "t_max_gap_s": float(k_gap * sp.dt),
        "final_gap_rad": gap[-1].tolist(),
        "n_contact_steps": int(np.sum(ncon > 0)),
        "first_contact": first_contact,
        "mujoco_warnings": warn,
        "finite": bool(np.all(np.isfinite(Q)) and np.all(np.isfinite(QD))),
    }
    res["traj"] = {
        "t": t,
        "P": P,
        "P_ideal": P_id,
        "Xn": Xn,
        "X_ideal": X_id,
        "Q": Q,
        "QD": QD,
        "Q_des": QDES,
        "QD_cmd": QD_CMD,
        "tau_cmd": TAU_CMD,
        "tau_applied": TAU_APP,
        "vel_scale": vscale,
        "ncon": ncon,
        "ori_err": ori,
        "sigma_min_task": task_sigma,
        "tau_limit": tau_doc,
    }
    if XD is not None:
        res["traj"]["xd"] = XD[:N + 1]
    res["traj"]["F_ext"] = np.asarray([
        environment.force_at_step(k * n_substeps)
        if environment is not None and k < N
        else np.zeros(3)
        for k in range(N + 1)
    ])
    if ideal_full is not None and len(ideal_full) > len(P_id):
        res["traj"]["P_ideal_full"] = ideal_full
    if environment is not None:
        res["traj"].update(environment.trajectory(m, d))
    if QACC is not None:
        res["traj"].update(qacc=QACC, torque_saturated=np.any(sat, axis=1))
    if log_diagnostics:
        res["traj"].update(task_rank=task_rank, servo_dls_sigma_min_unscaled=smin, servo_dls_lambda2=dls_lam2)
    return res


def run(case, *, log_recovery=False):
    """Run the native position servo without extra gravity feedforward."""
    return _run_source(
        case.robot,
        case.ds,
        case.emb,
        case.x0_n,
        case.tgt,
        case.sp,
        q_start=case.q_start,
        qd_start=case.qd_start,
        n_substeps=1,
        tau_limit=case.tau_limit,
        position_mode=case.position_mode,
        observe_start=case.observe_start,
        pulses=case.cfg["disturbance"]["pulses"] if case.cfg["disturbance"]["enabled"] else (),
        log_recovery=log_recovery,
        log_diagnostics=case.cfg.get("diagnostics", False),
    )
