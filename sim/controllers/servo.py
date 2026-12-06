"""Measured-state DS feedback with the source persistent position target."""

from __future__ import annotations

from typing import cast

import mujoco
import numpy as np
from evaluation.metrics import peak_torque_ratio
from sim.ds import check_dims, ideal_rollout
from sim.kinematics import (
    rot_error,
    servo_task_rows,
    task_spectrum,
    validate_position_mode,
)
from sim.robot_models import TAU_MAX_DOC
from sim.sim import Case, execute_intervals, first_contact_at, goal_stop
from sim.approach import approach_home
from . import ControllerResult, joint_limit_report
from .position_target import PositionTarget
from sim.disturbance import TCPForceEnvironment


approach = approach_home


def run(case: Case, *, compute_tracking: bool = True, log_recovery: bool = False) -> ControllerResult:
    """Run native position control. Saved-run evaluation computes its tracking metrics."""
    robot, ds, emb, tgt, sp = case.robot, case.ds, case.emb, case.tgt, case.sp
    position_mode = case.position_mode
    log_diagnostics = case.diagnostics
    m = robot.model
    n = robot.n
    environment = TCPForceEnvironment(robot, case.pulses) if case.pulses else None
    validate_position_mode(position_mode, emb, "none" if tgt.mode == "pos" else "hold")
    if not np.isclose(sp.dt, m.opt.timestep):
        raise ValueError(f"controller dt {sp.dt} != timestep {m.opt.timestep}")
    N = int(round(sp.T_max / sp.dt))
    x0_n = np.asarray(case.x0_n, float)
    dim = check_dims(ds, emb, x0_n)
    X_id = ideal_rollout(ds, x0_n, sp.dt, N)
    P_id = emb.to_world(X_id)
    v_peak = emb.L
    goal = emb.to_world(np.zeros(dim))
    thr = sp.success_frac * emb.L
    tau_doc = (
        TAU_MAX_DOC.get(robot.spec.name, (np.full(n, np.inf), "none"))[0]
        if case.tau_limit is None
        else np.asarray(case.tau_limit, float)
    )
    d = mujoco.MjData(m)
    q0 = np.asarray(case.q_start, float)
    d.qpos[robot.qadr] = q0
    d.qvel[:] = 0.0
    if case.qd_start is not None:
        d.qvel[robot.dadr] = case.qd_start
    target = PositionTarget(robot, sp, q0)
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
        if k == 0:
            case.observe_start(q, qd_meas, p)
        R0 = R if R0 is None else R0
        x_n, dp = emb.world_to_model_with_offset(p)
        P[k], Xn[k], Q[k], QD[k], QDES[k], dperp[k] = (p, x_n, q, qd_meas, target.q, dp)
        v_lin = v_peak * emb.rotate_velocity_to_world(ds.f_n(x_n))
        if position_mode == "xyz":
            v_lin = v_lin - sp.k_perp * dp * emb.normal
        J = robot.jac()
        if XD is not None:
            XD[k] = J[:3] @ qd_meas
        Jt, vt, oe = servo_task_rows(J, R, tgt, v_lin, sp.k_rot, emb, position_mode)
        task_sigma[k], rank = task_spectrum(Jt[:, target.free], sp.sigma_rotation_length_m)
        if task_rank is not None:
            task_rank[k] = rank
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
        ncon[k] = d.ncon
        if d.ncon and first_contact is None:
            first_contact = first_contact_at(m, d, (k + 1) * sp.dt)
        if not np.all(np.isfinite(d.qpos)):
            raise FloatingPointError(f"{robot.spec.name}: non-finite qpos at step {k}")

    stop = goal_stop(sp, P, goal, thr, ideal=P_id, velocity=XD)
    end, _, reason = execute_intervals(
        m,
        d,
        N,
        observe=observe,
        command=command,
        after_step=after_step,
        environment=environment,
        stop=stop,
    )
    reason = reason or "time_limit"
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
        "n_substeps": 1,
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
        **joint_limit_report(robot, Q, QD),
        "max_abs_qd_rad_s": np.abs(QD).max(0).tolist(),
        "max_abs_tau_cmd_Nm": np.abs(TAU_CMD).max(0, initial=0.0).tolist(),
        "max_abs_tau_applied_Nm": np.abs(TAU_APP).max(0, initial=0.0).tolist(),
        "tau_doc_Nm": tau_doc.tolist(),
        "n_tau_doc_exceed_steps": int(np.sum(np.any(np.abs(TAU_APP) > tau_doc, axis=1))),
        "peak_tau_ratio": peak_torque_ratio(TAU_APP, tau_doc),
        "gravity_ff": False,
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
        environment.force_at_step(k)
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
    return cast(ControllerResult, res)
