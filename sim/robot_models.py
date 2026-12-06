"""Robot model catalog and manufacturer joint-limit references."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .fr3_variants import FIXED_ANGLE_OVERRIDES_RAD, FIXED_VARIANTS, MASS_VARIANTS

MENAGERIE_DIR = str(Path(__file__).resolve().parents[1] / "vendor")


@dataclass(frozen=True)
class RobotSpec:
    name: str
    mjcf: str
    joints: tuple
    site: str
    q_min_doc: tuple
    q_max_doc: tuple
    qd_max: tuple
    sources: dict = field(default_factory=dict)
    caveats: tuple = ()
    family: str = ""
    fixed_joints: tuple = ()  # (original joint name, fixed angle [rad]); absent from q.
    acceleration_reference_rad_s2: float | None = None


FR3 = RobotSpec(
    "FR3",
    "franka_fr3/fr3.xml",
    tuple((f"fr3_joint{i}" for i in range(1, 8))),
    "attachment_site",
    (-2.9007, -1.8361, -2.9007, -3.077, -2.8763, 0.4398, -3.0508),
    (2.9007, 1.8361, 2.9007, -0.1169, 2.8763, 4.6216, 3.0508),
    (2.62, 2.62, 2.62, 2.62, 5.26, 4.18, 5.26),
    sources={"limits": "franka_description robots/fr3/joint_limits.yaml"},
    caveats=("Constant velocity limits omit the source position-dependent limits.",),
    family="FR3",
    acceleration_reference_rad_s2=10.0,
)


def _fr3_variant(name, filename, locked):
    """Keep physical references in original joint order after removing fixed joints."""
    # Reduced array indices must still use the limits of the original named axes.
    indices = [i for i, joint in enumerate(FR3.joints) if joint not in locked]
    fixed_angles = FIXED_ANGLE_OVERRIDES_RAD.get(name, {})
    return replace(
        FR3, name=name, mjcf=f"franka_fr3/{filename}",
        joints=tuple(FR3.joints[i] for i in indices),
        q_min_doc=tuple(FR3.q_min_doc[i] for i in indices),
        q_max_doc=tuple(FR3.q_max_doc[i] for i in indices),
        qd_max=tuple(FR3.qd_max[i] for i in indices),
        fixed_joints=tuple(
            (joint, fixed_angles.get(i + 1, (FR3.q_min_doc[i] + FR3.q_max_doc[i]) / 2))
            for i, joint in enumerate(FR3.joints) if joint in locked
        ),
    )


FR3_FIXED_J5 = _fr3_variant("FR3_fixed_J5", "fr3_fixed_j5.xml", ("fr3_joint5",))
FR3_FIXED_J3 = _fr3_variant("FR3_fixed_J3", "fr3_fixed_j3.xml", ("fr3_joint3",))
FR3_FIXED_J3_J5 = _fr3_variant(
    "FR3_fixed_J3_J5", "fr3_fixed_j3_j5.xml", ("fr3_joint3", "fr3_joint5")
)
UR5E = RobotSpec(
    "UR5e", "universal_robots_ur5e/ur5e.xml",
    ("shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
     "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"),
    "attachment_site",
    (-2*np.pi, -2*np.pi, -np.pi, -2*np.pi, -2*np.pi, -2*np.pi),
    (2*np.pi, 2*np.pi, np.pi, 2*np.pi, 2*np.pi, 2*np.pi),
    (np.pi,) * 6,
    sources={
        "limits": "UniversalRobots/Universal_Robots_ROS2_Description/config/ur5e/joint_limits.yaml",
        "effort": "Menagerie ur5e.xml actuator forcerange: 150/150/150/28/28/28 N m",
    },
    caveats=("MJCF position limits are rounded; elbow limited to approximately +/- pi.",
             "No acceleration reference configured; native MJCF has no joint frictionloss."),
    family="UR5e",
)
ROBOTS = {
    **{spec.name: spec for spec in (FR3, FR3_FIXED_J5, FR3_FIXED_J3, FR3_FIXED_J3_J5, UR5E)},
    **{
        name: _fr3_variant(name, filename, tuple(f"fr3_joint{i}" for i in locked))
        for name, (filename, locked) in FIXED_VARIANTS.items()
    },
    **{
        name: _fr3_variant(name, filename, ())
        for name, (filename, _link, _factor) in MASS_VARIANTS.items()
    },
}
_FR3_EFFORT_BY_JOINT = dict(zip(FR3.joints, (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0), strict=True))
TAU_MAX_DOC = {
    name: (
        np.array([_FR3_EFFORT_BY_JOINT[joint] for joint in spec.joints]),
        "franka_description robots/fr3/joint_limits.yaml effort; enforced in memory",
    )
    for name, spec in ROBOTS.items() if spec.family == "FR3"
}
TAU_MAX_DOC["UR5e"] = (np.array([150., 150., 150., 28., 28., 28.]), UR5E.sources["effort"])
