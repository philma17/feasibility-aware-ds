"""World-frame environment forces, independent of the control law.

Pulse boundaries must be on the physics grid. At each physics interval the
current TCP force is represented by an equivalent COM wrench. Only our added
wrench is removed afterwards; other environment loads are preserved.
"""

from contextlib import contextmanager
import numpy as np
import mujoco


def perturbation_settings(cfg, start_id=None):
    """Resolve the YAML defaults and optional overrides for one start."""
    block = cfg.get("perturbation")
    if block is None:
        return {}
    fields = {"enabled", "trigger", "direction", "amplitude_N", "duration_s",
              "calibration", "recovery_epsilon_m", "barrier_checkpoint"}
    if not isinstance(block, dict) or block.keys() - fields - {"starts"}:
        raise ValueError("Invalid perturbation configuration fields")
    starts = block.get("starts", {})
    if not isinstance(starts, dict) or any(
        not isinstance(overrides, dict) or overrides.keys() - fields for overrides in starts.values()
    ):
        raise ValueError("perturbation.starts must map start IDs to perturbation overrides")
    settings = {key: value for key, value in block.items() if key != "starts"}
    for key, value in starts.get(start_id, {}).items():
        base = settings.get(key)
        if isinstance(base, dict) and isinstance(value, dict):
            base_mode = base.get("mode")
            same_direction = key == "direction" and value.get("mode", base_mode) == base_mode
            if key == "calibration" or same_direction:
                value = {**base, **value}
        settings[key] = value
    if "enabled" in settings and type(settings["enabled"]) is not bool:
        raise ValueError("perturbation.enabled must be a boolean")
    return settings


def number(value, name, *, minimum=0.0):
    if type(value) not in (float, int) or not np.isfinite(value) or value < minimum:
        raise ValueError(f"perturbation.{name} must be finite and >= {minimum:g}")
    return float(value)


def pulse_interval(pulse, timestep, n_intervals):
    start = pulse["t_start_s"]
    duration = pulse["duration_s"]
    k, steps = round(start / timestep), round(duration / timestep)
    if (steps < 1 or k < 0 or k + steps > n_intervals
            or not np.isclose(start / timestep, k, rtol=0, atol=1e-8)
            or not np.isclose(duration / timestep, steps, rtol=0, atol=1e-8)):
        raise ValueError("Perturbation start and duration must fit the simulation on the physics grid")
    return k, k + steps


def plan_pulse(case, control, settings):
    """Resolve one time-grid trigger and one world direction from the matched control."""
    from evaluation.metrics import arclength

    trigger = settings.get("trigger")
    ideal, t = control["P_ideal"], control["t"]
    dt = case.sp.dt
    duration = number(settings.get("duration_s"), "duration_s", minimum=dt)
    if not isinstance(trigger, dict) or trigger.keys() not in ({"time_s"}, {"arc_fraction"}):
        raise ValueError("perturbation.trigger requires time_s or arc_fraction")
    if "time_s" in trigger:
        start = number(trigger["time_s"], "trigger.time_s")
    else:
        fraction = number(trigger["arc_fraction"], "trigger.arc_fraction")
        goal = case.emb.to_world(np.zeros(case.scenario["dim"]))
        reached = np.flatnonzero(np.linalg.norm(ideal - goal, axis=1) < case.sp.success_frac * case.emb.L)
        stop = int(reached[0]) + 1 if len(reached) else len(t)
        s = arclength(ideal[:stop])
        if fraction > 1 or s[-1] <= 0:
            raise ValueError("arc_fraction must be in [0,1] on a nonstationary ideal path")
        start = float(t[np.searchsorted(s, fraction * s[-1])])
    k, _ = pulse_interval({"t_start_s": start, "duration_s": duration}, dt, len(t) - 1)

    direction = settings.get("direction")
    mode = direction.get("mode") if isinstance(direction, dict) else None
    if mode == "world" and direction.keys() == {"mode", "vector"}:
        force = np.asarray(direction["vector"], float)
    elif mode == "path_normal" and direction.keys() <= {"mode", "sign"}:
        sign = direction.get("sign", 1)
        if type(sign) not in (int, float) or sign not in (-1, 1):
            raise ValueError("perturbation.direction.sign must be +1 or -1")
        normal = np.cross(case.emb.E[:, 0], case.emb.E[:, 1])
        tangent = ideal[k + 1] - ideal[max(k - 1, 0)]
        force = sign * np.cross(normal, tangent)
    elif mode == "nearest_x" and direction.keys() == {"mode"}:
        x = control["Xn"][k]
        box = case.scenario["domain"]
        if np.any((x < box[:, 0]) | (x > box[:, 1])):
            raise ValueError("nearest_x requires the control TCP to be inside X at onset")
        gap = np.column_stack((x - box[:, 0], box[:, 1] - x))
        axis, side = np.unravel_index(np.argmin(gap), gap.shape)
        force = (2 * side - 1) * case.emb.E[:, axis]
    else:
        raise ValueError("perturbation.direction must be world, path_normal or nearest_x")
    length = np.linalg.norm(force)
    if force.shape != (3,) or not np.isfinite(length) or length == 0:
        raise ValueError("Perturbation needs a finite, nonzero world direction")
    return {"t_start_s": start, "duration_s": duration}, force / length


def calibrate_pulse(pulse, direction, cfg, control, trial, region):
    """Bisect a passing/failing amplitude bracket on logged physics samples."""
    fields = {"region", "min_clearance_m", "max_amplitude_N", "amplitude_tolerance_N"}
    if not isinstance(cfg, dict) or cfg.keys() - fields:
        raise ValueError("Invalid perturbation.calibration configuration fields")
    kind = cfg.get("region", "green")
    if kind not in ("green", "box"):
        raise ValueError("perturbation.calibration.region must be green or box")
    target = number(cfg.get("min_clearance_m"), "calibration.min_clearance_m", minimum=1e-12)
    high = number(cfg.get("max_amplitude_N"), "calibration.max_amplitude_N", minimum=1e-12)
    tolerance = number(cfg.get("amplitude_tolerance_N", 0.25), "calibration.amplitude_tolerance_N",
                       minimum=1e-9)

    def measure(tr):
        # The public controllers observe every physics state.
        box_m, B, barrier_m = region.measure(tr["Xn"], with_barrier=kind == "green")
        if kind == "green":
            return float(np.minimum(box_m, barrier_m).min()), not np.any(B > 0)
        return float(box_m.min()), True

    low = 0.0
    clearance, safe = measure(control)
    if not safe or clearance < target:
        raise ValueError(f"Undisturbed control fails the {kind} clearance target: {clearance:g} m")
    for index in range(1, 65):
        amplitude = high if index == 1 else low + (high - low) / 2
        candidate = {**pulse, "force_N": (amplitude * direction).tolist()}
        try:
            distance, safe = measure(trial(candidate))
        except FloatingPointError:
            safe = False
        if safe and distance >= target:
            low, clearance = amplitude, distance
            if index == 1:
                status = "amplitude_limit"
                break
        else:
            high = amplitude
        if high - low <= tolerance:
            if low == 0:
                raise ValueError(f"No positive passing pulse at the requested {tolerance:g} N resolution")
            status = "bisected"
            break
    else:
        raise ValueError(f"No positive passing pulse resolved for the {kind} clearance target")
    return low, {"region": kind, "status": status, "target_clearance_m": target,
                 "achieved_clearance_m": clearance, "evaluated_amplitudes": index,
                 "amplitude_bracket_N": [low, high]}


def apply_tcp_force(m, d, body, p_tcp, force):
    """Add world F and (p_tcp - COM) × F to a body's existing COM wrench."""
    d.xfrc_applied[body, :3] += force
    d.xfrc_applied[body, 3:] += np.cross(p_tcp - d.xipos[body], force)


class TCPForceEnvironment:
    def __init__(self, robot, pulses=()):
        self.robot = robot
        self.pulses = tuple(pulses)
        self.rows = []
        timestep = robot.model.opt.timestep
        for pulse in self.pulses:
            start, duration = pulse["t_start_s"], pulse["duration_s"]
            force = np.asarray(pulse["force_N"], float)
            if (
                not np.isfinite([start, duration]).all()
                or start < 0
                or duration <= 0
                or force.shape != (3,)
                or not np.isfinite(force).all()
            ):
                raise ValueError("Pulse needs finite start>=0, duration>0, and world force_N[3]")
            if any(
                not np.isclose(value / timestep, round(value / timestep), rtol=0, atol=1e-8)
                for value in (start, duration)
            ):
                raise ValueError("Pulse start and duration must lie on the physics timestep grid")
        self.windows = [
            (
                round(pulse["t_start_s"] / timestep),
                round((pulse["t_start_s"] + pulse["duration_s"]) / timestep),
                np.asarray(pulse["force_N"], float),
            )
            for pulse in self.pulses
        ]

    def force_at_step(self, step):
        return sum(
            (force for start, end, force in self.windows if start <= step < end),
            np.zeros(3),
        )

    def _state(self, m, d):
        # mj_step leaves position-derived arrays at the pre-integration pose.
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        point = d.site_xpos[self.robot.site].copy()
        if self.robot.p_off is not None:
            point += d.site_xmat[self.robot.site].reshape(3, 3) @ self.robot.p_off
        return point

    @contextmanager
    def physics_step(self, m, d, step):
        body = self.robot.site_body
        force = self.force_at_step(step)
        point = self._state(m, d)
        previous = d.xfrc_applied[body].copy()
        apply_tcp_force(m, d, body, point, force)
        added_wrench = d.xfrc_applied[body] - previous
        self.rows.append(
            (
                step * m.opt.timestep,
                point,
                force.copy(),
                added_wrench.copy(),
                d.qpos[self.robot.qadr].copy(),
                d.qvel[self.robot.dadr].copy(),
            )
        )
        try:
            yield
        finally:
            # Restore exactly, avoiding roundoff accumulation in unrelated loads.
            d.xfrc_applied[body] = previous

    def trajectory(self, m, d):
        rows = self.rows + [
            (
                len(self.rows) * m.opt.timestep,
                self._state(m, d),
                np.zeros(3),
                np.zeros(6),
                d.qpos[self.robot.qadr].copy(),
                d.qvel[self.robot.dadr].copy(),
            )
        ]
        return {
            "physics_" + key: np.asarray([row[i] for row in rows])
            for i, key in enumerate(("t", "P", "F_ext", "wrench_ext", "Q", "QD"))
        }
