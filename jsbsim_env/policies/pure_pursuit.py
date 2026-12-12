"""Pure Pursuit baselines: classical "fly the nose at the target" guidance, no learning.

* ``make_pure_pursuit``: the current baseline (all 4 controls, holds airspeed).
* ``make_pure_pursuit_v1``: ARCHIVE, pre-midterm version.

Both take the raw 13D environment observation and return a 4D action.
"""

from __future__ import annotations

import math

import numpy as np

from jsbsim_env.envs.intercept import (
    ACT_AILERON,
    ACT_DIM,
    ACT_ELEVATOR,
    OBS_AIRSPEED,
    OBS_P,
    OBS_PITCH,
    OBS_Q,
    OBS_R,
    OBS_ROLL,
    OBS_TARGET_DOWN,
    OBS_TARGET_FORWARD,
    OBS_TARGET_RIGHT,
)


def make_pure_pursuit():
    """Line-of-sight pursuit with roll/pitch PD loops, rudder and airspeed hold.

    The baseline used in the wind benchmark and the final demo.
    """

    def policy(obs: np.ndarray) -> np.ndarray:
        roll = float(obs[OBS_ROLL])
        pitch = float(obs[OBS_PITCH])
        p = float(obs[OBS_P])
        q = float(obs[OBS_Q])
        r = float(obs[OBS_R])
        airspeed = float(obs[OBS_AIRSPEED])
        fwd = float(obs[OBS_TARGET_FORWARD])
        right = float(obs[OBS_TARGET_RIGHT])
        down = float(obs[OBS_TARGET_DOWN])

        # Lateral: bank towards the target bearing (max 35 deg)
        yaw_err = math.atan2(right, fwd)
        desired_roll = float(np.clip(2.0 * yaw_err, -math.radians(35.0), math.radians(35.0)))
        aileron = float(np.clip(1.8 * (desired_roll - roll) - 0.35 * p, -1.0, 1.0))

        # Longitudinal: pitch towards the target elevation (max 25 deg)
        horiz_dist = max(math.hypot(fwd, right), 1.0)
        elev_err = math.atan2(-down, horiz_dist)
        desired_pitch = float(np.clip(1.5 * elev_err, -math.radians(25.0), math.radians(25.0)))
        elevator = float(np.clip(-2.2 * (desired_pitch - pitch) + 0.4 * q, -1.0, 1.0))

        rudder = float(np.clip(-0.8 * yaw_err + 0.3 * r, -1.0, 1.0))
        throttle = float(np.clip(0.5 + 0.05 * (55.0 - airspeed), -1.0, 1.0))  # hold ~55 m/s

        return np.array([aileron, elevator, rudder, throttle], dtype=np.float32)

    return policy


# ---------------------------------------------------------------------------
# ARCHIVE: pre-midterm version. Kept for reference only; not used in the final
# results. Controls aileron and elevator only; rudder and throttle stay at trim.
# ---------------------------------------------------------------------------


def make_pure_pursuit_v1(
    k_roll: float = 1.0,
    max_bank_deg: float = 35.0,
    kp_roll: float = 2.0,
    kd_roll: float = 0.5,
    kp_pitch: float = 3.0,
    kd_pitch: float = 0.5,
):
    """ARCHIVE (pre-midterm): PD Pure Pursuit on aileron and elevator only."""
    max_bank = math.radians(max_bank_deg)

    def policy(obs: np.ndarray) -> np.ndarray:
        fwd = obs[OBS_TARGET_FORWARD]
        right = obs[OBS_TARGET_RIGHT]
        down = obs[OBS_TARGET_DOWN]

        bearing = math.atan2(right, fwd)
        desired_roll = float(np.clip(k_roll * bearing, -max_bank, max_bank))
        aileron = kp_roll * (desired_roll - obs[OBS_ROLL]) - kd_roll * obs[OBS_P]

        # JSBSim elevator: negative = nose up
        horizontal = math.hypot(fwd, right)
        desired_pitch = math.atan2(-down, horizontal) if horizontal > 1e-3 else 0.0
        elevator = -(kp_pitch * (desired_pitch - obs[OBS_PITCH]) - kd_pitch * obs[OBS_Q])

        action = np.zeros(ACT_DIM, dtype=np.float32)  # rudder, throttle = 0 -> trim
        action[ACT_AILERON] = aileron
        action[ACT_ELEVATOR] = elevator
        return np.clip(action, -1.0, 1.0)

    return policy
