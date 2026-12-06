"""Initial-state construction and the shared MuJoCo interval schedule."""

from __future__ import annotations
from dataclasses import dataclass, field
import mujoco
import numpy as np
from .trajectory import resample_arclength
from .controllers.pic_config import PICSettings
from .ds import (
    SPATIAL_DEFAULT, LasaScaling, LearnedDS, PlanarEmbedding, Scenario, SpatialEmbedding,
    ideal_rollout, load_scenario, model_catalog,
)
from .fr3_variants import MASS_VARIANTS
from .geometry import UnsafeSet
from .starts import NO_IK, OUTSIDE_X0, StartProblem, StartUnavailable, initialization_settings, x0_margin_m
from .kinematics import (
    IKParams,
    IKResult,
    Target,
    ik_pose,
    multistart_ik,
    task_rows,
    task_sigma_min,
    validate_position_mode,
    orientation_target,
)
from .plant import OrientParams, apply_plant, orientation_params
from .robot import Robot
from .robot_models import ROBOTS


@dataclass
class SimParams:
    dt: float = 0.001
    T_max: float = 30.0
    k_perp: float = 5.0
    k_rot: float = 5.0
    success_frac: float = 0.01
    n_starts: int = 32
    seed: int = 0
    start_criterion: str = "nearest_ref"
    start_min_margin_pct: float = 5.0
    start_position_tol_m: float = 1e-6
    start_orientation_tol_rad: float = 1e-6
    sigma_rotation_length_m: float = 1.0
    ik: IKParams = field(default_factory=IKParams)
    termination: str = "time_limit"
    goal_settle_speed_m_s: float = 0.0001
    goal_settle_hold_s: float = 1.0

    @property
    def goal_settle_steps(self):
        return max(1, int(np.ceil(np.nextafter(self.goal_settle_hold_s / self.dt, -np.inf))))


def termination_mode(cfg):
    default = "goal_entry" if cfg.get("failure_analysis", False) else "time_limit"
    settings = cfg["sim"]
    mode = settings.get("termination", default)
    if mode not in ("goal_entry", "goal_settled", "time_limit"):
        raise ValueError("sim.termination must be goal_entry, goal_settled or time_limit")
    speed = settings.get("goal_settle_speed_m_s", SimParams.goal_settle_speed_m_s)
    if type(speed) not in (int, float) or not np.isfinite(speed) or speed < 0:
        raise ValueError("sim.goal_settle_speed_m_s must be finite and nonnegative")
    hold = settings.get("goal_settle_hold_s", SimParams.goal_settle_hold_s)
    if type(hold) not in (int, float) or not np.isfinite(hold) or hold <= 0:
        raise ValueError("sim.goal_settle_hold_s must be finite and positive")
    return mode


def sim_params(cfg):
    values = dict(cfg["sim"])
    values.pop("clear_every", None)  # Retained in resolved YAML for legacy run hashes.
    values["termination"] = termination_mode(cfg)
    return SimParams(ik=IKParams(**values.pop("ik")), **values)


@dataclass
class Case:
    """Shared robot, learned field, embedding, and initial-state inputs."""

    cfg: dict
    robot: Robot
    ds: LearnedDS
    sc: LasaScaling
    sp: SimParams
    emb: PlanarEmbedding | SpatialEmbedding
    tgt: Target
    x0_n: np.ndarray
    scenario: Scenario
    q_start: np.ndarray | None = None
    ik: IKResult | None = None
    robot_nominal: Robot | None = None
    tau_limit: np.ndarray | None = None
    plant_report: dict | None = None
    unsafe: UnsafeSet | None = None
    orient: OrientParams | None = None
    p0_world: np.ndarray | None = None
    position_mode: str = "xyz"
    starts: StartProblem | None = None
    initial_state: dict | None = None
    qd_start: np.ndarray | None = None
    approach: dict | None = None
    controller: str = "pic"
    diagnostics: bool = False
    pulses: tuple[dict, ...] = ()
    disturbance_enabled: bool = False
    pic_settings: PICSettings | None = None
    orientation: str = "none"
    orientation_config: dict = field(default_factory=dict)
    requires_initial_set: bool = False

    def set_start(self, start_id, q, *, qd=None, start_row=None):
        self.q_start = np.asarray(q, float).copy()
        self.qd_start = np.zeros_like(self.q_start) if qd is None else np.asarray(qd, float).copy()
        if self.requires_initial_set:
            problem = self.starts or StartProblem(self, start_id)
            p, _ = self.robot.fk(self.q_start)
            x, _ = self.emb.world_to_model_with_offset(p)
            if not problem.in_initial_set(x):
                row = problem.build_start_row(self.q_start, qd=self.qd_start) if start_row is None else dict(start_row)
                row.update(status=OUTSIDE_X0, x0_margin_m=x0_margin_m(self.scenario, x))
                raise StartUnavailable(row)
        StartProblem.check_static_hold(self, start_id, start_row)
        if self.controller == "pic":
            gain_q = self.q_start
            if start_row is not None and "orientation_gain_q_rad" in start_row:
                gain_q = np.asarray(start_row["orientation_gain_q_rad"], float)
                self.starts.from_angles(gain_q)
            self.orient = orientation_params(self.robot, gain_q, self.orientation_config)

    def observe_start(self, q, qd, tcp):
        """Capture state zero from the controller before it issues the first command."""
        expected_qd = np.zeros_like(q) if self.qd_start is None else self.qd_start
        if not np.array_equal(q, self.q_start) or not np.array_equal(qd, expected_qd):
            raise ValueError("Controller did not initialize at the resolved start")
        state = {"q_rad": q.tolist(), "qd_rad_s": qd.tolist(), "tcp_m": tcp.tolist()}
        if self.requires_initial_set:
            x, _ = self.emb.world_to_model_with_offset(tcp)
            state.update(position_error_m=float(np.linalg.norm(self.p0_world - tcp)),
                         x0_margin_m=x0_margin_m(self.scenario, x))
        if self.starts is not None:
            state["effective_fixed_joints_rad"] = self.robot.effective_locks(q)
        self.initial_state = state


def prepare_case(
    cfg: dict, friction_scale: float | None = None,
) -> Case:
    """Resolve the plant and Cartesian task, before choosing a joint posture."""
    approach = initialization_settings(cfg)
    name = cfg["robot"]
    if name not in ROBOTS:
        raise ValueError(f"unknown robot {name!r}; registered: {sorted(ROBOTS)}")
    if cfg["task"]["mode"] != "pos":
        raise NotImplementedError(
            "task.mode must be 'pos' (orientation is chosen with task.orientation)"
        )
    plant = dict(cfg.get("plant") or {})
    if friction_scale is not None:
        plant["dof_frictionloss_scale"] = float(friction_scale)
    controller = cfg["controller"]
    pic_settings = PICSettings.from_cfg(cfg["pic"]) if controller == "pic" else None
    if plant.get("torque_limit_mode") == "headroom" and pic_settings is not None and not pic_settings.clip:
        raise ValueError("headroom requires pic.torque_limit.clip=true")
    t = cfg["task"]
    fixed = t.get("fixed_joints_rad")
    robot = Robot(ROBOTS[name], fixed_joints_rad=fixed)
    plant_report = apply_plant(robot, plant)
    # Same selected MJCF, but without the plant perturbations.
    robot_nominal = Robot(ROBOTS[name], fixed_joints_rad=fixed)
    scn = load_scenario(cfg)
    ds, sc, emb, x0 = (scn["ds"], scn["sc"], scn["emb"], scn["x0"])
    sp = sim_params(cfg)
    if not np.isfinite(sp.dt) or sp.dt <= 0:
        raise ValueError(f"sim.dt must be finite and positive, got {sp.dt}")
    robot.model.opt.timestep = sp.dt
    robot_nominal.model.opt.timestep = sp.dt
    if not all(
        np.isfinite(value) and value > 0
        for value in (sp.start_position_tol_m, sp.start_orientation_tol_rad, sp.sigma_rotation_length_m)
    ):
        raise ValueError("Start tolerances and sigma_rotation_length_m must be finite and positive")
    orient_mode = t.get("orientation", "none")
    position_mode = validate_position_mode(t.get("position_mode", "xyz"), emb, orient_mode)
    tgt = orientation_target(t, emb)
    p0 = emb.to_world(x0)
    offset = float(t.get("out_of_plane_offset_m", 0.0))
    if offset != 0.0:
        if not np.isfinite(offset):
            raise ValueError("task.out_of_plane_offset_m must be finite")
        if not np.any(emb.normal):
            raise ValueError(
                "task.out_of_plane_offset_m needs a 2D model (planar embedding); 3D models already use all three Cartesian components"
            )
        p0 = p0 + offset * emb.normal
    disturbance = cfg.get("disturbance", {"enabled": False})
    return Case(
        cfg,
        robot,
        ds,
        sc,
        sp,
        emb,
        tgt,
        x0,
        robot_nominal=robot_nominal,
        tau_limit=np.asarray(plant_report["applied"]["torque_limit_Nm"]),
        plant_report=plant_report,
        unsafe=scn["unsafe"],
        scenario=scn,
        p0_world=np.asarray(p0, float).copy(),
        position_mode=position_mode,
        approach=approach,
        controller=controller,
        diagnostics=cfg.get("diagnostics", False),
        pulses=tuple(disturbance["pulses"]) if disturbance["enabled"] else (),
        disturbance_enabled=disturbance["enabled"],
        pic_settings=pic_settings,
        orientation=orient_mode,
        orientation_config={key: t[key] for key in ("orientation", "orientation_gains", "R_des") if key in t},
        requires_initial_set=bool(cfg.get("failure_analysis") or "initialization" in cfg),
    )


def replay_config(cfg, row):
    cfg = {**cfg, "task": {**cfg["task"], "start": {"x0": row["x0_n"]}}}
    if row.get("version") == 2:
        report = row.get("initialization")
        settings = report.get("settings") if isinstance(report, dict) else None
        if not isinstance(settings, dict) or settings.get("mode") != "approach":
            raise ValueError("Start row version 2 requires approach settings")
        cfg["initialization"] = settings
    elif row.get("version") == 1 and ("initialization" in cfg or cfg.get("failure_analysis")):
        cfg["initialization"] = {"mode": "direct_ik"}
    return cfg


def build_case(cfg, friction_scale=None, *, start_id=None, start_row=None):
    if start_row is not None:
        cfg = replay_config(cfg, start_row)
    return build_resolved_case(cfg, friction_scale, start_id=start_id, start_row=start_row)


def build_resolved_case(cfg, friction_scale=None, *, start_id=None, start_row=None):
    """Build from the effective configuration, which already incorporates any saved start."""
    case = prepare_case(cfg, friction_scale)
    if start_id is None:
        start = cfg["task"].get("start")
        index = int(start.get("index", 0)) if isinstance(start, dict) else 0
        start_id = start_row["start_id"] if start_row is not None else f"start_{index:03d}"
    if case.approach is not None or case.sp.start_criterion == "closest_to_reference" or start_row is not None:
        case.starts = StartProblem(case, start_id)
        if case.approach is not None and start_row is None:
            return case
        ik = case.starts.solve() if start_row is None else case.starts.replay(start_row)
    else:
        ik = _legacy_start(case, start_id)
    if case.approach is None:
        case.ik = ik
    qd = None if start_row is None else start_row["qd_start_rad_s"]
    case.set_start(start_id, ik.q, qd=qd, start_row=start_row)
    return case


def _check_placement_path(case, problem, n_waypoints, min_sigma, max_step):
    """Follow the ideal TCP path by seeding each IK solve from its predecessor."""
    sp, robot = case.sp, case.robot
    q = case.q_start
    x = ideal_rollout(case.ds, case.x0_n, sp.dt, round(sp.T_max / sp.dt))
    path = np.vstack((case.p0_world, case.emb.to_world(x)))
    waypoints = resample_arclength(path, n_waypoints)
    tol = min(1e-9, sp.start_position_tol_m, sp.start_orientation_tol_rad)
    sigmas = []
    status = "accepted"
    for index, target in enumerate(waypoints):
        if index:
            next_q, pe, oe = ik_pose(robot, target, case.tgt, q, tol=tol)
            if pe >= sp.start_position_tol_m or oe >= sp.start_orientation_tol_rad or not problem.valid_candidate(next_q):
                status = "invalid_waypoint"
                break
            if np.sqrt(robot.distance_squared(q, next_q)) > max_step:
                status = "joint_step_exceeded"
                break
            q = next_q
        sigma = problem.measure(q)[-1]
        sigmas.append(sigma)
        if sigma < min_sigma:
            status = "below_sigma_threshold"
            break
    result = {
        "status": status, "waypoints_checked": len(sigmas),
        "sigma_min_start": sigmas[0], "sigma_min_checked": min(sigmas),
    }
    if status != "accepted":
        result["failed_waypoint_index"] = index
    return result


def search_placement(cfg):
    """Return (first passing config or None, report of the tested placements)."""
    options = cfg["placement_search"]
    if not isinstance(options, dict) or set(options) - {
        "candidates", "min_sigma_min", "waypoints", "max_joint_step_rad",
    }:
        raise ValueError("Invalid placement_search fields")
    n_waypoints = options.get("waypoints", 101)
    min_sigma = options.get("min_sigma_min")
    max_step = options.get("max_joint_step_rad", 0.25)
    if type(n_waypoints) is not int or n_waypoints < 2:
        raise ValueError("placement_search.waypoints must be an integer >= 2")
    if type(min_sigma) not in (int, float) or not np.isfinite(min_sigma) or min_sigma < 0:
        raise ValueError("placement_search.min_sigma_min must be finite and nonnegative")
    if type(max_step) not in (int, float) or not np.isfinite(max_step) or max_step <= 0:
        raise ValueError("placement_search.max_joint_step_rad must be finite and positive")
    candidates = options.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise ValueError("placement_search.candidates must be a nonempty list")
    base = {key: value for key, value in cfg.items() if key != "placement_search"}
    dim = model_catalog(cfg["model_catalog"])[cfg["model"]]["dimension"]
    block = "task" if dim == 2 else "spatial"
    fields = {"center", "plane", "anchor", "L_m", "out_of_plane_offset_m"} if dim == 2 else SPATIAL_DEFAULT.keys()
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate) - {block}:
            raise ValueError(f"Each placement candidate must use the {block} block")
        updates = candidate.get(block, {})
        if not isinstance(updates, dict) or set(updates) - fields:
            raise ValueError(f"Placement candidates accept {block} keys {sorted(fields)}")

    report = {
        "status": "no_placement_found", "waypoints": n_waypoints, "min_sigma_min": min_sigma,
        "max_joint_step_rad": max_step, "candidates": [],
    }
    for index, candidate in enumerate(candidates):
        placed = {**base, block: {**(base.get(block) or {}), **candidate.get(block, {})}}
        try:
            check_cfg = placed
            if initialization_settings(placed) is not None:
                check_cfg = {**placed, "initialization": {"mode": "direct_ik"}}
            case = build_case(check_cfg)
            problem = case.starts or StartProblem(case, "start_000")
            problem.from_angles(case.q_start)
        except (ValueError, RuntimeError) as exc:
            trial = {"status": "invalid_start", "reason": str(exc)}
        else:
            trial = _check_placement_path(case, problem, n_waypoints, min_sigma, max_step)
        report["candidates"].append({"index": index, "placement": candidate, **trial})
        if trial["status"] == "accepted":
            report.update(status="found", selected_index=index)
            return placed, report
    return None, report


def _legacy_start(case, start_id):
    t, name = case.cfg["task"], case.robot.spec.name
    robot, sp, p0, tgt = case.robot, case.sp, case.p0_world, case.tgt
    q_start = t.get("q_start_rad")
    q_start_robot = t.get("q_start_robot")
    if (
        q_start is not None
        and q_start_robot is not None
        and ROBOTS[q_start_robot].joints != robot.spec.joints
    ):
        q_start = None
    if q_start is not None:
        # Preserve a supplied IK branch; report its TCP error without re-solving it.
        q0 = np.asarray(q_start, float)
        if q0.shape != (robot.n,):
            raise ValueError(f"task.q_start_rad needs {robot.n} values")
        if not robot.valid_angles(q0):
            raise ValueError("task.q_start_rad violates the joint position limits")
        p_fk, R_fk = robot.fk(q0)
        _, _, oe0 = task_rows(robot.jac(), R_fk, tgt, p0 - p_fk, 1.0)
        if tgt.mode == "axis5" and (np.linalg.norm(p0 - p_fk) >= sp.start_position_tol_m
                                   or oe0 >= sp.start_orientation_tol_rad):
            raise ValueError("task.q_start_rad does not satisfy the axis5 start task")
        return IKResult(
            q0,
            float(np.linalg.norm(p0 - p_fk)),
            float(oe0),
            True,
            1,
            0,
            task_sigma_min(robot, q0, tgt, np.ones(robot.n, bool)),
            float(robot.limit_margin_pct(q0).min()),
            True,
        )

    # MuJoCo's COM-based Jacobian computation can change by roundoff after
    # a density change. Use the identical reference model for start IK so
    # paired density experiments retain exactly the same initial angles.
    ik_robot = robot
    if name in MASS_VARIANTS:
        ik_robot = Robot(ROBOTS["FR3"])
        apply_plant(ik_robot, case.plant_report["requested"])
    ikr = multistart_ik(
        ik_robot,
        p0,
        tgt,
        ik_robot.q_home,
        sp.n_starts,
        sp.seed,
        sp.start_criterion,
        free=None,
        min_margin_pct=sp.start_min_margin_pct,
    )
    if not ikr.converged:
        problem = StartProblem(case, start_id)
        row = problem.build_start_row(status=NO_IK)
        row.update(ik_seed=sp.seed, start_criterion=sp.start_criterion,
                   position_error_m=ikr.pos_err, orientation_error_rad=ikr.ori_err)
        raise StartUnavailable(row)
    return ikr


def first_contact_at(model, data, time_s):
    """Record the first active contact, with body names under the saved geoms key."""
    contact = data.contact[0]
    return {
        "t_s": time_s,
        "geoms": [
            model.body(int(model.geom_bodyid[geom])).name
            for geom in (contact.geom1, contact.geom2)
        ],
    }


def goal_stop(sp, positions, goal, radius, *, ideal, velocity):
    if sp.termination == "goal_entry":
        def stop(k, _):
            if np.linalg.norm(positions[k] - goal, axis=-1) < radius:
                return "goal_entry"

        return stop
    if sp.termination != "goal_settled" or sp.goal_settle_hold_s > sp.T_max:
        return None

    ideal_entries = np.flatnonzero(np.linalg.norm(ideal - goal, axis=1) < radius)
    if not len(ideal_entries):
        return None
    first_ideal = ideal_entries[0]
    hold_steps = sp.goal_settle_steps
    settled_since = None

    def stop(k, _):
        nonlocal settled_since
        if not (np.linalg.norm(positions[k] - goal) < radius
                and np.linalg.norm(velocity[k]) <= sp.goal_settle_speed_m_s):
            settled_since = None
            return None
        if settled_since is None:
            settled_since = k
        if k >= first_ideal and k - settled_since >= hold_steps:
            return "goal_settled"

    return stop


def execute_intervals(
    model,
    data,
    n_steps,
    *,
    observe,
    command,
    after_step=None,
    n_substeps=1,
    forward_before_observe=False,
    environment=None,
    stop=None,
):
    """Return the terminal step, observed state, and any reason supplied by stop.

    PIC requires fresh dynamics before observing each state. Servo keeps
    its single initial mj_forward outside this schedule.
    """
    for k in range(n_steps + 1):
        if forward_before_observe:
            mujoco.mj_forward(model, data)
        state = observe(k)
        reason = None if stop is None else stop(k, state)
        if reason is not None or k == n_steps:
            # The final state is logged, but has no following control interval.
            return k, state, reason
        command(k, state).apply(data)
        for substep in range(n_substeps):
            if environment is None:
                mujoco.mj_step(model, data)
            else:
                with environment.physics_step(model, data, k * n_substeps + substep):
                    mujoco.mj_step(model, data)
        if after_step is not None:
            after_step(k)
