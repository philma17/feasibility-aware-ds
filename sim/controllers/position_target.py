"""Shared persistent joint targets for the home approach and the servo rollout."""

import numpy as np

from sim.kinematics import solve_qdot
from sim.plant import gravity_torque, position_servo_map

from . import Command


class PositionTarget:
    """Persistent joint targets driven by Cartesian rates."""

    def __init__(self, robot, sp, q, *, gravity_ff=False):
        self.robot = robot
        self.sp = sp
        self.servo = servo = position_servo_map(robot)
        self.free = np.ones(robot.n, bool)
        self.mid = 0.5 * (robot.q_min + robot.q_max)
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
