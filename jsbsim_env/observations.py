"""Observation features shared by the training wrappers and the policies.

The environment returns a 13D observation (see ``jsbsim_env.envs.intercept``).
PPO models never see it raw:

* the 13D static-target model sees ``obs * OBS_SCALES``;
* the 19D moving-target models see ``obs * OBS_SCALES`` plus 6 extra features
  built by a lead tracker: the estimated target velocity (3) and the predicted
  intercept (lead) point (3), both in the aircraft body frame.

Keep these constants in one place: the trained models depend on them exactly.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

# Scales for the 13D environment observation (same order as OBS_* in intercept.py).
OBS_SCALES = np.array(
    [
        1.0,  # roll, rad
        1.0,  # pitch, rad
        1.0,  # sin(heading)
        1.0,  # cos(heading)
        1.0,  # p, rad/s
        1.0,  # q, rad/s
        1.0,  # r, rad/s
        0.02,  # airspeed, m/s
        0.001,  # height AGL, m
        0.05,  # vertical speed, m/s
        0.001,  # target forward, m
        0.001,  # target right, m
        0.001,  # target down, m
    ],
    dtype=np.float32,
)

# Scales for the lead point (forward, right, down).
# The vertical scale is 0.01 since the vertical polish stage (it used to be 0.001).
LEAD_SCALES = np.array([0.001, 0.001, 0.01], dtype=np.float32)

TARGET_VEL_SCALE = 25.0  # target velocity features are divided by this
LEAD_OBS_DIM = 19  # 13 scaled state + 3 target velocity + 3 lead point

MAX_TARGET_SPEED_M_S = 45.0  # clamp for numerical spikes in the velocity estimate
MIN_CLOSING_SPEED_M_S = 20.0
MAX_TIME_TO_GO_S = 40.0
EPISODE_JUMP_M = 200.0  # a jump this large in relative position means a new episode


def extract_ned_rel_and_ac_vel(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert body-frame target offset and aircraft state into world NED vectors."""
    pitch = float(obs[1])
    sin_psi, cos_psi = float(obs[2]), float(obs[3])
    airspeed = float(obs[7])
    vspeed = float(obs[9])
    fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])

    rel_ned = np.array(
        [
            cos_psi * fwd - sin_psi * right,
            sin_psi * fwd + cos_psi * right,
            down,
        ],
        dtype=np.float64,
    )

    v_horiz = airspeed * math.cos(pitch)
    ac_vel_ned = np.array([v_horiz * cos_psi, v_horiz * sin_psi, -vspeed], dtype=np.float64)
    return rel_ned, ac_vel_ned


def estimate_target_velocity(
    buf: deque[tuple[np.ndarray, np.ndarray]], rel_ned: np.ndarray, dt_s: float
) -> np.ndarray:
    """Target NED velocity over the history window (cancels the aircraft's own motion)."""
    n_steps = len(buf) - 1
    if n_steps < 1:
        return np.zeros(3, dtype=np.float64)
    old_rel, _ = buf[0]
    ac_disp = sum(0.5 * (buf[i][1] + buf[i + 1][1]) * dt_s for i in range(n_steps))
    tgt_vel_ned = ((rel_ned - old_rel) + ac_disp) / (n_steps * dt_s)
    speed = float(np.linalg.norm(tgt_vel_ned))
    if speed > MAX_TARGET_SPEED_M_S:
        tgt_vel_ned *= MAX_TARGET_SPEED_M_S / speed
    return tgt_vel_ned


def build_lead_features(obs: np.ndarray, tgt_vel_ned: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build the 19D observation and the lead point from a target velocity estimate.

    Returns ``(aug_obs, lead_body)``, where ``lead_body`` is the predicted
    intercept point in the body frame, in metres.
    """
    sin_psi, cos_psi = float(obs[2]), float(obs[3])
    v_tgt_fwd = cos_psi * tgt_vel_ned[0] + sin_psi * tgt_vel_ned[1]
    v_tgt_right = -sin_psi * tgt_vel_ned[0] + cos_psi * tgt_vel_ned[1]
    v_tgt_down = tgt_vel_ned[2]
    v_tgt_body = np.array([v_tgt_fwd, v_tgt_right, v_tgt_down], dtype=np.float32)

    fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])
    dist = math.sqrt(fwd**2 + right**2 + down**2)
    pitch = float(obs[1])
    airspeed = float(obs[7])
    vspeed = float(obs[9])

    if dist > 1e-3:
        los_unit = np.array([fwd, right, down], dtype=np.float64) / dist
        v_rel_body = np.array(
            [v_tgt_fwd - airspeed * math.cos(pitch), v_tgt_right, v_tgt_down + vspeed],
            dtype=np.float64,
        )
        closing_speed = max(MIN_CLOSING_SPEED_M_S, -float(np.dot(v_rel_body, los_unit)))
    else:
        closing_speed = max(MIN_CLOSING_SPEED_M_S, airspeed)

    t_go = min(dist / closing_speed, MAX_TIME_TO_GO_S)
    lead_body = np.array(
        [fwd + v_tgt_fwd * t_go, right + v_tgt_right * t_go, down + v_tgt_down * t_go],
        dtype=np.float32,
    )

    scaled = np.asarray(obs, dtype=np.float32) * OBS_SCALES
    aug_obs = np.concatenate(
        [scaled, v_tgt_body / TARGET_VEL_SCALE, lead_body * LEAD_SCALES], axis=0
    )
    return aug_obs.astype(np.float32), lead_body


class LeadHistoryBuffer:
    """Basic lead tracker: target velocity from the last 0.3 s, no filtering.

    Used by the moving-target PPO. For the gust-filtered variant used with
    wind, see ``jsbsim_env.adaptation.OnlineAdaptiveLeadTracker``.
    """

    def __init__(self, dt_s: float = 0.1):
        self.dt_s = dt_s
        self.buf: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=4)

    def reset(self, obs: np.ndarray) -> None:
        rel_ned, ac_vel_ned = extract_ned_rel_and_ac_vel(obs)
        self.buf.clear()
        for _ in range(4):
            self.buf.append((rel_ned, ac_vel_ned))

    def step_and_build(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(aug_obs, lead_body)`` for the current observation."""
        rel_ned, ac_vel_ned = extract_ned_rel_and_ac_vel(obs)
        if not self.buf or np.linalg.norm(rel_ned - self.buf[-1][0]) > EPISODE_JUMP_M:
            self.reset(obs)
        else:
            self.buf.append((rel_ned, ac_vel_ned))

        tgt_vel_ned = estimate_target_velocity(self.buf, rel_ned, self.dt_s)
        return build_lead_features(obs, tgt_vel_ned)
