"""i2rt YAM arm access over SocketCAN.

SAFETY: constructing the robot object enables the motors and starts i2rt's
control loop, which actively holds the arm's pose. Only call this with a person
at the bench who can cut the arm's power. Camera and estimator code must never
import this module.

i2rt is only installed on the Jetson, so it is imported inside functions.
Signatures checked against i2rt 1.1.2 (commit 234d895, 2026-11-22).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class JointState:
    """Joint angles (rad) and the Jetson time they were read."""

    q: np.ndarray
    host_ts_ns: int


def open_arm(arm_cfg: dict[str, Any], hold_pose: bool = True) -> Any:
    """Enable the arm and return i2rt's robot object. THE MOTORS ARE LIVE AFTERWARDS.

    hold_pose=True  -> i2rt ``zero_gravity_mode=False``: PD hold of the pose at start.
    hold_pose=False -> gravity compensation only: the arm floats and can be pushed.
    i2rt's 400 ms motor timeout stays enabled; nothing here touches motor registers.
    """
    from i2rt.robots.get_robot import get_yam_robot
    from i2rt.robots.utils import ArmType, GripperType

    return get_yam_robot(
        channel=str(arm_cfg.get("can_channel", "can1")),
        arm_type=ArmType[str(arm_cfg.get("arm_type", "YAM"))],
        gripper_type=GripperType[str(arm_cfg.get("gripper_type", "LINEAR_4310"))],
        zero_gravity_mode=not hold_pose,
    )


def read_joint_state(robot: Any) -> JointState:
    import time

    q = np.asarray(robot.get_joint_pos(), dtype=float)
    return JointState(q=q, host_ts_ns=time.time_ns())


def close_arm(robot: Any) -> None:
    """Stop the control loop and disable the motors."""
    robot.close()
