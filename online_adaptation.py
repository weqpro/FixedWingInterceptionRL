"""
LOTF-style online adaptation for fixed-wing target interception under unknown wind and gusts.
Uses strictly onboard 13D sensor observations (no access to ground-truth wind in info):
  1. Preserves exact LeadHistoryBuffer kinematics in calm/laminar air (zero regression),
     while applying innovation-gated EMA filtering on target velocity during gusts.
  2. Estimates onboard ground closing speed from relative LOS displacement rate and applies
     tailwind turn-radius throttle control when closing speed > 56 m/s and lead angle > 15 deg.
  3. Applies turbulence-gated angular-rate damping (p, q) and bounded terminal lead-point
     assist inside 180m without open-loop trim windup.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from train_moving_ppo import LEAD_SCALES, OBS_SCALES, _extract_ned_rel_and_ac_vel


class OnlineAdaptiveLeadTracker:
    """Turn-invariant lead tracker with innovation-gated gust smoothing and closing speed."""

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
        rel_ned, ac_vel_ned = _extract_ned_rel_and_ac_vel(obs)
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
        rel_ned, ac_vel_ned = _extract_ned_rel_and_ac_vel(obs)

        # Auto-reset across episode boundaries
        if (not self.initialized) or (not self.buf) or np.linalg.norm(rel_ned - self.buf[-1][0]) > 200.0:
            self.reset(obs)
            just_reset = True
        else:
            prev_rel, _ = self.buf[-1]
            inst_vel_rel = (rel_ned - prev_rel) / self.dt_s
            pred_rel = prev_rel + self.prev_vel_rel * self.dt_s
            innov = float(np.linalg.norm(rel_ned - pred_rel))

            # Calm/steady-wind prediction error is < 0.35m; gusts spike above 0.45m
            excess_jitter = max(0.0, innov - 0.45)
            self.gust_ema = 0.85 * self.gust_ema + 0.15 * excess_jitter

            if self.steps_in_ep == 0:
                self.vel_rel_ema = inst_vel_rel.copy()
            else:
                self.vel_rel_ema = 0.65 * self.vel_rel_ema + 0.35 * inst_vel_rel

            self.buf.append((rel_ned, ac_vel_ned))
            self.steps_in_ep += 1
            just_reset = False

        n_steps = len(self.buf) - 1
        if n_steps >= 1:
            old_rel, _ = self.buf[0]
            ac_disp = sum(
                0.5 * (self.buf[i][1] + self.buf[i + 1][1]) * self.dt_s
                for i in range(n_steps)
            )
            raw_tgt_vel = ((rel_ned - old_rel) + ac_disp) / (n_steps * self.dt_s)
            speed = float(np.linalg.norm(raw_tgt_vel))
            if speed > 45.0:
                raw_tgt_vel *= 45.0 / speed
            self.prev_vel_rel = raw_tgt_vel - ac_vel_ned
        else:
            raw_tgt_vel = np.zeros(3, dtype=np.float64)

        # Smoothness gate: 0.0 in calm/steady wind -> exact raw_tgt_vel; up to 1.0 in heavy gusts
        gust_intensity = min(1.0, self.gust_ema / 0.85)
        if just_reset or gust_intensity < 0.05:
            self.filtered_tgt_vel = raw_tgt_vel.copy()
        else:
            ema_alpha = 1.0 - 0.65 * gust_intensity
            self.filtered_tgt_vel = (
                ema_alpha * raw_tgt_vel + (1.0 - ema_alpha) * self.filtered_tgt_vel
            )

        tgt_vel_ned = self.filtered_tgt_vel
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

        # Onboard ground closing speed along current LOS (captures tailwind ground-speed boost)
        if self.steps_in_ep >= 2 and dist > 1e-3:
            los_ned_unit = rel_ned / max(float(np.linalg.norm(rel_ned)), 1e-3)
            ground_closing_speed = max(0.0, -float(np.dot(self.vel_rel_ema, los_ned_unit)))
        else:
            ground_closing_speed = airspeed * math.cos(pitch)

        if dist > 1e-3:
            los_unit = np.array([fwd, right, down], dtype=np.float64) / dist
            v_rel_body = np.array(
                [
                    v_tgt_fwd - airspeed * math.cos(pitch),
                    v_tgt_right,
                    v_tgt_down + vspeed,
                ],
                dtype=np.float64,
            )
            closing_speed = max(20.0, -float(np.dot(v_rel_body, los_unit)))
        else:
            closing_speed = max(20.0, airspeed)

        t_go = min(dist / closing_speed, 40.0)
        lead_body = np.array(
            [
                fwd + v_tgt_fwd * t_go,
                right + v_tgt_right * t_go,
                down + v_tgt_down * t_go,
            ],
            dtype=np.float32,
        )

        scaled = np.asarray(obs, dtype=np.float32) * OBS_SCALES
        aug_obs = np.concatenate([scaled, v_tgt_body / 25.0, lead_body * LEAD_SCALES], axis=0)
        return aug_obs.astype(np.float32), lead_body, gust_intensity, ground_closing_speed


class OnlineAeroAdapter:
    """Tailwind turn-radius controller + turbulence-gated rate damper & lead assist."""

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

        # 1. Tailwind Turn-Radius Control:
        # High ground closing speed (> 56 m/s) widens R = v^2 / (g * tan(phi)).
        # When lead point is > 15 deg off-axis, throttle back (-0.25 to -0.40) to carve tighter turns.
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

        # 2. Turbulence-gated gust rejection & terminal lead-centering assist
        if gust_intensity >= 0.05:
            # Reject sharp gust-induced roll/pitch kicks (+elevator pitches nose DOWN)
            du_aileron += float(np.clip(-0.18 * gust_intensity * p_rate, -0.15, 0.15))
            du_elevator += float(np.clip(0.18 * gust_intensity * q_rate, -0.15, 0.15))

            # Bounded terminal lead-centering assist inside 180m during gusts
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


def make_adaptive_ppo_policy(model_path: str | Path = "models/ppo_intercept_moving.zip"):
    """Zero-shot LOTF online adaptive policy wrapping the 19D Moving/Wind PPO weights."""
    model = PPO.load(model_path, device="cpu")
    tracker = OnlineAdaptiveLeadTracker(dt_s=0.1)
    adapter = OnlineAeroAdapter()

    def policy(obs: np.ndarray) -> np.ndarray:
        obs_f32 = np.asarray(obs, dtype=np.float32)
        aug_obs, lead_body, gust_intensity, ground_closing_speed = tracker.step_and_build(obs_f32)
        base_action, _ = model.predict(aug_obs, deterministic=True)
        return adapter.adapt_action(
            obs_f32, base_action, lead_body, gust_intensity, ground_closing_speed
        )

    return policy