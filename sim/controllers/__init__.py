"""Shared command contract"""

from dataclasses import dataclass
from typing import Literal, NotRequired, TypedDict

import numpy as np


class ControllerResult(TypedDict):
    traj: dict[str, np.ndarray]
    termination_reason: str
    t_reach_s: float | None
    final_dist_m: float
    tracking: NotRequired[dict]


@dataclass(frozen=True)
class Command:
    """One interval's joint torque [Nm] or actuator position target [rad]."""

    kind: Literal["joint_torque", "joint_position"]
    values: np.ndarray
    indices: np.ndarray

    def apply(self, data):
        if self.kind == "joint_torque":
            data.qfrc_applied[self.indices] = self.values
        elif self.kind == "joint_position":
            data.ctrl[self.indices] = self.values
        else:
            raise ValueError(f"Unsupported command type: {self.kind}")


def joint_limit_report(robot, positions: np.ndarray, velocities: np.ndarray) -> dict[str, int | float]:
    """Count measured state samples outside each controller's joint limits."""
    position_excess = np.maximum(robot.q_min - positions, positions - robot.q_max)
    velocity_ratio = np.abs(velocities) / robot.qd_max
    return {
        "n_pos_limit_viol_steps": int(np.count_nonzero(np.any(position_excess > 0, axis=1))),
        "max_pos_limit_exceed_rad": float(max(0.0, position_excess.max())),
        "n_vel_limit_viol_steps": int(np.count_nonzero(np.any(velocity_ratio > 1.0, axis=1))),
        "max_vel_ratio": float(velocity_ratio.max()),
    }
