"""Cartesian task geometry, Jacobian operations, and inverse kinematics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.spatial.transform import Rotation

R_DES_DEFAULT = [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]]
ORIENTATION_MODES = ("none", "damped", "hold", "axis5")


def svd_pinv(J: np.ndarray, rcond: float = 1e-10) -> np.ndarray:
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    keep = S > rcond * max(S.max(initial=0.0), 1e-300)
    Sinv = np.where(keep, 1.0 / np.where(keep, S, 1.0), 0.0)
    return Vt.T * Sinv @ U.T


def nullspace_projector(J: np.ndarray) -> np.ndarray:
    return np.eye(J.shape[1]) - svd_pinv(J) @ J


def dls(J: np.ndarray, v: np.ndarray, eps: float, lam_max: float):
    U, S, Vt = np.linalg.svd(J, full_matrices=False)
    smin = float(S[-1])
    # Damping grows below eps to limit amplification near a kinematic singularity.
    lam2 = 0.0 if smin >= eps else (1.0 - (smin / eps) ** 2) * lam_max**2
    denom = S**2 + lam2
    coef = np.where(denom > 0, S / np.where(denom > 0, denom, 1.0), 0.0)
    return (Vt.T @ (coef * (U.T @ v)), smin, lam2)


def perp_basis(a: np.ndarray) -> np.ndarray:
    a = a / np.linalg.norm(a)
    h = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    b1 = np.cross(a, h)
    b1 /= np.linalg.norm(b1)
    return np.stack([b1, np.cross(a, b1)], axis=1)


def rot_error(R: np.ndarray, R_des: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(R_des @ R.T).as_rotvec()


def axis_error(R: np.ndarray, a_des: np.ndarray, axis_local=(0.0, 0.0, 1.0)) -> np.ndarray:
    a = R @ np.asarray(axis_local, float)
    c = np.cross(a, a_des)
    s = np.linalg.norm(c)
    cosine = float(a @ a_des)
    if cosine < 0 and s < 1e-6:
        # Cancel the opposed axes before multiplying so roundoff is relative to the tilt.
        c = np.cross(a, a_des + a)
        s = np.linalg.norm(c)
    th = np.arctan2(s, cosine)
    if s < 1e-15:
        return np.zeros(3) if th < 1.0 else perp_basis(a)[:, 0] * th
    return c / s * th


@dataclass
class Target:
    mode: Literal["pos", "full6", "axis5"] = "pos"
    R_des: np.ndarray | None = None
    a_des: np.ndarray | None = None
    axis_local: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))

    def __post_init__(self):
        self.axis_local = np.asarray(self.axis_local, float)

    def tilt(self, R):
        """World-frame tilt error and the two angular directions it controls."""
        if self.a_des is None:
            raise ValueError("An axis5 target needs a desired tool direction")
        return axis_error(R, self.a_des, self.axis_local), perp_basis(R @ self.axis_local)


def task_rows(J6: np.ndarray, R: np.ndarray, tgt: Target, v_lin: np.ndarray, k_rot: float):
    if tgt.mode == "pos":
        return (J6[:3], v_lin, 0.0)
    if tgt.mode == "full6":
        if tgt.R_des is None:
            raise ValueError("A full6 target needs a desired rotation")
        e = rot_error(R, tgt.R_des)
        return (J6, np.concatenate([v_lin, k_rot * e]), float(np.linalg.norm(e)))
    if tgt.mode == "axis5":
        e, B = tgt.tilt(R)
        Jt = np.vstack([J6[:3], B.T @ J6[3:]])
        return (Jt, np.concatenate([v_lin, k_rot * (B.T @ e)]), float(np.linalg.norm(e)))
    raise ValueError(tgt.mode)


def desired_rotation(task):
    R = np.asarray(task.get("R_des", R_DES_DEFAULT), float)
    if R.shape != (3, 3) or not (np.allclose(R @ R.T, np.eye(3), atol=1e-9) and np.linalg.det(R) > 0):
        raise ValueError("task.R_des must be a rotation matrix")
    return R


def orientation_target(task, emb):
    mode = task.get("orientation", "none")
    if mode == "axis5":
        def unit_vector(value, name):
            vector = np.asarray(value, float)
            if vector.shape != (3,) or not np.isclose(np.linalg.norm(vector), 1.0, rtol=0, atol=1e-9):
                raise ValueError(f"task.{name} must be a finite unit 3-vector")
            return vector / np.linalg.norm(vector)

        direction = task.get("tool_direction_world", "inward_plane_normal")
        if isinstance(direction, str):
            if direction != "inward_plane_normal" or emb.E.shape[1] != 2:
                raise ValueError("inward_plane_normal requires a planar embedding")
            direction = -emb.normal
        return Target(mode, a_des=unit_vector(direction, "tool_direction_world"),
                      axis_local=unit_vector(task["tool_axis_local"], "tool_axis_local"))
    if mode == "hold":
        return Target("full6", R_des=desired_rotation(task))
    if mode not in ORIENTATION_MODES:
        raise ValueError(f"Unknown task.orientation: {mode!r}")
    return Target("pos")


def task_spectrum(rows: np.ndarray, rotation_length_m: float = 1.0) -> tuple[float, int]:
    """Return the smallest required singular value and rank with scaled angular rows."""
    if rows.size == 0:
        return 0.0, 0
    if len(rows) > 3:
        rows = rows.copy()
        rows[3:] *= rotation_length_m
    values = np.linalg.svd(rows, compute_uv=False)
    cutoff = values[0] * max(rows.shape) * np.finfo(float).eps
    rank = int(np.sum(values > cutoff))
    return (float(values[-1]) if rank == rows.shape[0] else 0.0), rank


def scaled_sigma_min(rows: np.ndarray, rotation_length_m: float = 1.0) -> float:
    """Return the scaled task singular value, including zero for missing directions."""
    return task_spectrum(rows, rotation_length_m)[0]


@dataclass
class IKParams:
    eps: float = 0.02
    lam_max: float = 0.05
    k_null: float = 0.0


def solve_qdot(
    J_task: np.ndarray,
    v_task: np.ndarray,
    free: np.ndarray,
    qd_max: np.ndarray,
    p: IKParams,
    q: np.ndarray | None = None,
    q_mid: np.ndarray | None = None,
    q_rng: np.ndarray | None = None,
):
    n = J_task.shape[1]
    idx = np.flatnonzero(free)
    Jf = J_task[:, idx]
    qd_f, smin, lam2 = dls(Jf, v_task, p.eps, p.lam_max)
    if p.k_null > 0 and q is not None:
        grad = -p.k_null * (q[idx] - q_mid[idx]) / (0.5 * q_rng[idx])
        qd_f = qd_f + nullspace_projector(Jf) @ grad
    qd = np.zeros(n)
    qd[idx] = qd_f
    scale = float(np.max(np.abs(qd) / qd_max))
    if scale > 1.0:
        # Uniform scaling preserves direction; clipping each joint would distort it.
        qd = qd / scale
    return (
        qd,
        {
            "sigma_min": smin,
            "lam2": lam2,
            "vel_scale": scale,
        },
    )


@dataclass
class IKResult:
    q: np.ndarray
    pos_err: float
    ori_err: float
    converged: bool
    n_converged: int
    n_starts: int
    sigma_min: float = float("nan")
    margin_pct: float = float("nan")
    margin_ok: bool = True
    solutions: list = field(default_factory=list)


def ik_pose(
    robot,
    p_des,
    tgt: Target,
    q_init,
    free=None,
    iters: int = 400,
    tol: float = 1e-09,
    lam: float = 0.001,
    max_step: float = 0.2,
):
    lo = np.where(robot.periodic, -np.inf, robot.q_min)
    hi = np.where(robot.periodic, np.inf, robot.q_max)
    q = np.clip(np.array(q_init, float), lo, hi)
    free = np.ones(robot.n, bool) if free is None else free
    idx = np.flatnonzero(free)
    for _ in range(iters):
        pc, R = robot.fk(q)
        J6 = robot.jac()
        e_p = p_des - pc
        Jt, err, ori = task_rows(J6, R, tgt, e_p, 1.0)
        if np.linalg.norm(e_p) < tol and ori < tol:
            break
        A = Jt[:, idx]
        dq = A.T @ np.linalg.solve(A @ A.T + lam**2 * np.eye(A.shape[0]), err)
        nrm = np.linalg.norm(dq)
        if nrm > max_step:
            dq *= max_step / nrm
        q[idx] = np.clip(q[idx] + dq, lo[idx], hi[idx])
    pc, R = robot.fk(q)
    _, _, ori = task_rows(robot.jac(), R, tgt, p_des - pc, 1.0)
    pe = float(np.linalg.norm(p_des - pc))
    return (q, pe, ori)


def task_sigma_min(robot, q, tgt: Target, free) -> float:
    _, R = robot.fk(q)
    Jt, _, _ = task_rows(robot.jac(), R, tgt, np.zeros(3), 1.0)
    return scaled_sigma_min(Jt[:, free])


def _legacy_sigma_score(robot, q, tgt, free):
    # Prior max_sigma_margin experiments used the shortest returned singular value
    # even for a task with fewer movable axes than required rows.
    _, R = robot.fk(q)
    rows, _, _ = task_rows(robot.jac(), R, tgt, np.zeros(3), 1.0)
    return float(np.linalg.svd(rows[:, free], compute_uv=False)[-1])


def multistart_ik(
    robot,
    p_des,
    tgt: Target,
    q_ref,
    n_starts: int,
    seed: int,
    criterion: str = "nearest_ref",
    free=None,
    tol_conv: float = 1e-06,
    min_margin_pct: float = 5.0,
    *,
    ori_tol=None,
    valid_candidate=None,
    extra_starts=0,
) -> IKResult:
    rng = np.random.default_rng(seed)
    q_ref = np.asarray(q_ref, float)
    free = np.ones(robot.n, bool) if free is None else np.asarray(free, bool)
    lo = np.where(robot.periodic, q_ref - np.pi, robot.q_min)
    hi = np.where(robot.periodic, q_ref + np.pi, robot.q_max)
    starts = [q_ref] + list(rng.uniform(lo, hi, size=(n_starts - 1, robot.n)))
    ori_tol = tol_conv if ori_tol is None else ori_tol
    solver_tol = min(1e-9, tol_conv, ori_tol) if criterion == "closest_to_reference" else 1e-9

    def solve_seeds(seeds):
        for seed_q in seeds:
            yield ik_pose(robot, p_des, tgt, np.where(free, seed_q, q_ref), free=free, tol=solver_tol)

    def valid(solution):
        q, pe, oe = solution
        return pe < tol_conv and oe < ori_tol and (valid_candidate is None or valid_candidate(q))

    sols = list(solve_seeds(starts))
    conv = [s for s in sols if valid(s)]
    margin_ok = True
    if conv:
        if criterion == "closest_to_reference":
            best = min(conv, key=lambda s: robot.distance_squared(s[0], q_ref))
        elif criterion == "nearest_ref":
            best = min(conv, key=lambda s: np.linalg.norm(s[0] - q_ref))
        elif criterion == "max_margin":
            best = max(conv, key=lambda s: robot.limit_margin_pct(s[0]).min())
        elif criterion == "max_sigma_margin":
            ok = [s for s in conv if robot.limit_margin_pct(s[0]).min() > min_margin_pct]
            margin_ok = bool(ok)
            # Margin is preferred, not required; retain converged solutions as fallback.
            pool = ok if ok else conv
            best = max(pool, key=lambda s: _legacy_sigma_score(robot, s[0], tgt, free))
        else:
            raise ValueError(criterion)
    else:
        best = min(sols, key=lambda s: s[1] + s[2])
        margin_ok = False
    res = IKResult(best[0], best[1], best[2], bool(conv), len(conv), n_starts)
    res.sigma_min = task_sigma_min(robot, best[0], tgt, free)
    res.margin_pct = float(robot.limit_margin_pct(best[0]).min())
    res.margin_ok = margin_ok
    res.solutions = [s[0].copy() for s in conv]
    if res.converged and extra_starts:
        # Continue the same seed stream after selecting the nominal posture.
        extra = rng.uniform(lo, hi, size=(extra_starts, robot.n))
        res.solutions.extend(s[0].copy() for s in solve_seeds(extra) if valid(s))
    return res


def validate_position_mode(mode, emb, orientation="none"):
    if mode not in ("xy", "xyz"):
        raise ValueError("task.position_mode must be 'xy' or 'xyz'")
    if mode == "xy" and (emb.E.shape[1] != 2 or orientation != "none"):
        raise ValueError("XY requires a planar DS and free orientation")
    return mode


def linear_velocity(ds, emb, p, rate, k_perp, mode="xyz"):
    x, dp = emb.world_to_model_with_offset(p)
    v = rate * emb.L * emb.rotate_velocity_to_world(ds.f_n(x))
    return v - k_perp * dp * emb.normal if mode == "xyz" else v


def plane_component(v, emb):
    return emb.E @ (emb.E.T @ v)


def servo_task_rows(J6, R, tgt, v, k_rot, emb, mode="xyz"):
    if mode == "xy":
        if tgt.mode != "pos":
            raise ValueError("XY requires free orientation")
        return (emb.E.T @ J6[:3], emb.E.T @ v, 0.0)
    return task_rows(J6, R, tgt, v, k_rot)
