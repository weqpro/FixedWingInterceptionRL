"""Online adaptation for target interception under unknown wind and gusts.

Two hand-designed parts that run on top of a trained PPO policy. Both use only
the onboard 13D observation (no access to the true wind):

* ``OnlineAdaptiveLeadTracker`` builds the 19D observation like
  ``LeadHistoryBuffer``, but filters the target-velocity estimate during gusts
  and estimates the ground closing speed. In calm or steady air its output is
  identical to ``LeadHistoryBuffer``.
* ``OnlineAeroAdapter`` adds bounded corrections to the PPO action: throttle
  back in a strong tailwind to turn tighter, damp gust-induced roll/pitch kicks,
  and help centre the lead point in the last 180 m.

Note: the policy weights are not updated online; the adaptation is rule-based.
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from jsbsim_env.observations import (
    EPISODE_JUMP_M,
    build_lead_features,
    estimate_target_velocity,
    extract_ned_rel_and_ac_vel,
)


class OnlineAdaptiveLeadTracker:
    """Lead tracker with innovation-gated gust smoothing and ground closing speed."""

    def __init__(self, dt_s: float = 0.1):
        self.dt_s = dt_s
        self.buf: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=4)
        self.prev_vel_rel = np.zeros(3, dtype=np.float64)
        self.vel_rel_ema = np.zeros(3, dtype=np.float64)
        self.filtered_tgt_vel = np.zeros(3, dtype=np.float64)
        self.gust_ema = 0.0
        self.steps_in_ep = 0
        self.initialized = False

    def reset(self, obs: np.ndarray) -> None:
        rel_ned, ac_vel_ned = extract_ned_rel_and_ac_vel(obs)
        self.buf.clear()
        for _ in range(4):
            self.buf.append((rel_ned, ac_vel_ned))
        self.prev_vel_rel = np.zeros(3, dtype=np.float64)
        self.vel_rel_ema = np.zeros(3, dtype=np.float64)
        self.filtered_tgt_vel = np.zeros(3, dtype=np.float64)
        self.gust_ema = 0.0
        self.steps_in_ep = 0
        self.initialized = True

    def step_and_build(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Return ``(aug_obs, lead_body, gust_intensity, ground_closing_speed)``."""
        rel_ned, ac_vel_ned = extract_ned_rel_and_ac_vel(obs)

        new_episode = (
            (not self.initialized)
            or (not self.buf)
            or np.linalg.norm(rel_ned - self.buf[-1][0]) > EPISODE_JUMP_M
        )
        if new_episode:
            self.reset(obs)
            just_reset = True
        else:
            prev_rel, _ = self.buf[-1]
            inst_vel_rel = (rel_ned - prev_rel) / self.dt_s
            pred_rel = prev_rel + self.prev_vel_rel * self.dt_s
            innov = float(np.linalg.norm(rel_ned - pred_rel))

            # Calm/steady-wind prediction error is < 0.35 m; gusts spike above 0.45 m
            excess_jitter = max(0.0, innov - 0.45)
            self.gust_ema = 0.85 * self.gust_ema + 0.15 * excess_jitter

            if self.steps_in_ep == 0:
                self.vel_rel_ema = inst_vel_rel.copy()
            else:
                self.vel_rel_ema = 0.65 * self.vel_rel_ema + 0.35 * inst_vel_rel

            self.buf.append((rel_ned, ac_vel_ned))
            self.steps_in_ep += 1
            just_reset = False

        raw_tgt_vel = estimate_target_velocity(self.buf, rel_ned, self.dt_s)
        if len(self.buf) > 1:
            self.prev_vel_rel = raw_tgt_vel - ac_vel_ned

        # Smoothness gate: 0 in calm/steady wind -> exact raw estimate; up to 1 in heavy gusts
        gust_intensity = min(1.0, self.gust_ema / 0.85)
        if just_reset or gust_intensity < 0.05:
            self.filtered_tgt_vel = raw_tgt_vel.copy()
        else:
            ema_alpha = 1.0 - 0.65 * gust_intensity
            self.filtered_tgt_vel = (
                ema_alpha * raw_tgt_vel + (1.0 - ema_alpha) * self.filtered_tgt_vel
            )

        # Onboard ground closing speed along the current line of sight (tailwind boost)
        dist = float(np.linalg.norm(np.asarray(obs[10:13], dtype=np.float64)))
        if self.steps_in_ep >= 2 and dist > 1e-3:
            los_ned_unit = rel_ned / max(float(np.linalg.norm(rel_ned)), 1e-3)
            ground_closing_speed = max(0.0, -float(np.dot(self.vel_rel_ema, los_ned_unit)))
        else:
            ground_closing_speed = float(obs[7]) * math.cos(float(obs[1]))

        aug_obs, lead_body = build_lead_features(obs, self.filtered_tgt_vel)
        return aug_obs, lead_body, gust_intensity, ground_closing_speed


class OnlineAeroAdapter:
    """Tailwind turn-radius controller + turbulence-gated rate damper and lead assist."""

    def adapt_action(
        self,
        obs: np.ndarray,
        base_action: np.ndarray,
        lead_body: np.ndarray,
        gust_intensity: float,
        ground_closing_speed: float,
    ) -> np.ndarray:
        p_rate = float(obs[4])  # + = rolling right
        q_rate = float(obs[5])  # + = pitching nose up
        airspeed = float(obs[7])
        dist = float(np.linalg.norm(obs[10:13]))

        l_fwd, l_right, l_down = float(lead_body[0]), float(lead_body[1]), float(lead_body[2])
        l_dist = max(math.sqrt(l_fwd**2 + l_right**2 + l_down**2), 1.0)
        lead_angle_deg = math.degrees(math.acos(float(np.clip(l_fwd / l_dist, -1.0, 1.0))))

        du_aileron = 0.0
        du_elevator = 0.0
        du_rudder = 0.0
        du_throttle = 0.0

        # 1. Tailwind turn-radius control: a high ground speed widens R = v^2 / (g tan(phi)).
        # When the lead point is > 15 deg off-axis, throttle back to carve a tighter turn.
        if (
            ground_closing_speed > 56.0
            and lead_angle_deg > 15.0
            and airspeed > 43.0
            and dist < 650.0
        ):
            speed_excess = min(1.0, (ground_closing_speed - 56.0) / 12.0)
            angle_excess = min(1.0, (lead_angle_deg - 15.0) / 20.0)
            severity = 0.5 * (speed_excess + angle_excess)
            du_throttle -= 0.25 + 0.15 * severity

        # 2. Turbulence-gated gust rejection and terminal lead-centering assist
        if gust_intensity >= 0.05:
            # Reject sharp gust-induced roll/pitch kicks (+elevator pitches nose DOWN)
            du_aileron += float(np.clip(-0.18 * gust_intensity * p_rate, -0.15, 0.15))
            du_elevator += float(np.clip(0.18 * gust_intensity * q_rate, -0.15, 0.15))

            # Bounded lead-centering assist inside 180 m during gusts
            if dist < 180.0:
                lat_err = l_right / l_dist
                vert_err = l_down / l_dist
                assist_gain = 0.25 * gust_intensity
                du_aileron = float(np.clip(du_aileron + assist_gain * lat_err, -0.18, 0.18))
                du_elevator = float(np.clip(du_elevator + assist_gain * vert_err, -0.18, 0.18))

            # Energy guard if headwind/gust slows airspeed below 40 m/s
            if airspeed < 40.0:
                du_throttle += float(np.clip(0.05 * gust_intensity * (40.0 - airspeed), 0.0, 0.25))

        adapted = np.asarray(base_action, dtype=np.float32).copy()
        adapted[0] = float(np.clip(adapted[0] + du_aileron, -1.0, 1.0))
        adapted[1] = float(np.clip(adapted[1] + du_elevator, -1.0, 1.0))
        adapted[2] = float(np.clip(adapted[2] + du_rudder, -1.0, 1.0))
        adapted[3] = float(np.clip(adapted[3] + du_throttle, -1.0, 1.0))
        return adapted
