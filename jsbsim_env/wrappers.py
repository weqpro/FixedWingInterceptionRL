"""Gymnasium wrappers used to train the PPO policies.

* ``StaticTargetWrapper``: stage 1, static target, 13D observation.
* ``LeadEstimatorWrapper``: moving target, 19D observation. One wrapper with
  parameters for the three training stages that used to have separate copies:
  moving target, vertical polish and wind (see the ``*_SHAPING`` presets).
* ``WindDomainRandomizationWrapper``: samples a wind regime per episode.

The reward shaping here is used for training only; evaluation always uses the
plain reward of ``InterceptEnv``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import gymnasium as gym
import numpy as np

from jsbsim_env.adaptation import OnlineAdaptiveLeadTracker
from jsbsim_env.envs.intercept import InterceptEnv
from jsbsim_env.observations import LEAD_OBS_DIM, OBS_SCALES, LeadHistoryBuffer


class _CpaBonus:
    """One-off precision bonus at the closest point of approach (CPA).

    Fires once per episode, on a hit or right after the aircraft starts moving
    away while within 60 m. The bonus grows as the closest distance shrinks.
    """

    def __init__(self, scale: float, zero_at_m: float):
        self.scale = scale
        self.zero_at_m = zero_at_m
        self.min_dist = float("inf")
        self.prev_dist = float("inf")
        self.rewarded = False

    def reset(self, dist: float) -> None:
        self.min_dist = dist
        self.prev_dist = dist
        self.rewarded = False

    def step(self, exact_dist: float, is_success: bool) -> float:
        self.min_dist = min(self.min_dist, exact_dist)
        bonus = 0.0
        just_passed = (not self.rewarded) and self.prev_dist < 60.0 and exact_dist > self.prev_dist
        just_hit = (not self.rewarded) and is_success
        if just_passed or just_hit:
            bonus = self.scale * max(0.0, 1.0 - self.min_dist / self.zero_at_m)
            self.rewarded = True
        self.prev_dist = exact_dist
        return bonus


class StaticTargetWrapper(gym.Wrapper):
    """Stage 1 (static target): scaled 13D observation + shaping for a 10 m hit radius."""

    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.cpa = _CpaBonus(scale=15.0, zero_at_m=35.0)

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.cpa.reset(float(np.linalg.norm(obs[10:13])))
        return obs * OBS_SCALES, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        shaped_reward = float(reward)

        fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])
        dist = math.sqrt(fwd**2 + right**2 + down**2)
        exact_dist = float(info.get("distance_m", dist))

        if dist > 1e-3:
            shaped_reward += 0.08 * (fwd / dist)  # nose pointed at the target
            # Stronger centering pull inside the final 150 m
            offset_weight = 0.10 if dist < 150.0 else 0.02
            shaped_reward -= offset_weight * (math.hypot(right, down) / dist)

        shaped_reward -= 0.005 * float(np.sum(np.abs(action)))
        shaped_reward += self.cpa.step(exact_dist, bool(info.get("is_success", False)))
        return obs * OBS_SCALES, shaped_reward, terminated, truncated, info


@dataclass(frozen=True)
class LeadShaping:
    """Reward-shaping parameters of ``LeadEstimatorWrapper``."""

    vertical_weight: float = 1.0  # weight of the vertical lead error
    center_radius_m: float = 250.0  # inside this distance the near weight applies
    center_weight_near: float = 0.14
    center_weight_far: float = 0.03


MOVING_SHAPING = LeadShaping()
# Vertical polish: 3x weight on vertical error and a stronger, wider centering pull.
VERTICAL_POLISH_SHAPING = LeadShaping(
    vertical_weight=3.0, center_radius_m=300.0, center_weight_near=0.18, center_weight_far=0.04
)
WIND_SHAPING = LeadShaping()


class LeadEstimatorWrapper(gym.Wrapper):
    """Moving target: 19D observation (state + target velocity + lead point) + shaping.

    Args:
        adaptive_tracker: use ``OnlineAdaptiveLeadTracker`` (wind stage) instead of the
            basic ``LeadHistoryBuffer`` (moving and vertical polish stages).
        shaping: shaping parameters, or ``None`` to return the plain env reward.

    Presets used for the trained models:
        moving target:   ``LeadEstimatorWrapper(env)``
        vertical polish: ``LeadEstimatorWrapper(env, shaping=VERTICAL_POLISH_SHAPING)``
        wind:            ``LeadEstimatorWrapper(env, adaptive_tracker=True)``
    """

    def __init__(
        self,
        env: gym.Env,
        adaptive_tracker: bool = False,
        shaping: LeadShaping | None = MOVING_SHAPING,
    ):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(LEAD_OBS_DIM,), dtype=np.float32
        )
        self.adaptive_tracker = adaptive_tracker
        self.tracker = (
            OnlineAdaptiveLeadTracker(dt_s=0.1) if adaptive_tracker else LeadHistoryBuffer(dt_s=0.1)
        )
        self.shaping = shaping
        self.cpa = _CpaBonus(scale=25.0, zero_at_m=25.0)

    def _build(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        aug_obs, lead_body, *_ = self.tracker.step_and_build(obs)
        return aug_obs, lead_body

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.tracker.reset(obs)
        aug_obs, _ = self._build(obs)
        self.cpa.reset(float(np.linalg.norm(obs[10:13])))
        return aug_obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        aug_obs, lead_body = self._build(obs)

        if self.shaping is None:
            return aug_obs, float(reward), terminated, truncated, info

        s = self.shaping
        shaped_reward = float(reward)
        fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])
        airspeed = float(obs[7])
        dist = math.sqrt(fwd**2 + right**2 + down**2)
        exact_dist = float(info.get("distance_m", dist))

        # Point the nose at the predicted lead point and keep it centred
        l_fwd, l_right = float(lead_body[0]), float(lead_body[1])
        l_down = s.vertical_weight * float(lead_body[2])
        l_dist = math.sqrt(l_fwd**2 + l_right**2 + l_down**2)
        if l_dist > 1e-3:
            shaped_reward += 0.06 * (l_fwd / l_dist)
            center_weight = (
                s.center_weight_near if dist < s.center_radius_m else s.center_weight_far
            )
            shaped_reward -= center_weight * (math.hypot(l_right, l_down) / l_dist)

        # Keep airspeed above 38 m/s for terminal turn/pitch authority
        if airspeed < 38.0:
            shaped_reward -= 0.05 * ((38.0 - airspeed) / 10.0)

        shaped_reward -= 0.004 * float(np.sum(np.abs(action)))
        shaped_reward += self.cpa.step(exact_dist, bool(info.get("is_success", False)))
        return aug_obs, shaped_reward, terminated, truncated, info


class WindDomainRandomizationWrapper(gym.Wrapper):
    """Samples a wind and turbulence regime per episode before ``InterceptEnv.reset()``.

    Regimes: 20% calm, 25% moderate crosswind, 30% strong wind with vertical
    drafts, 25% strong wind with heavy gusts.
    """

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        base_env: InterceptEnv = self.env.unwrapped
        if seed is not None:
            # Seed the RNG before sampling so the episode weather is reproducible
            super().reset(seed=seed, options=options)
        rng = base_env.np_random

        u = float(rng.uniform(0.0, 1.0))
        if u < 0.20:
            wind_xy, wind_z, gust = 0.0, 0.0, 0.0
        elif u < 0.45:
            wind_xy, wind_z, gust = 8.0, 1.0, float(rng.uniform(0.0, 1.0))
        elif u < 0.75:
            wind_xy, wind_z, gust = 14.0, 2.5, float(rng.uniform(0.0, 1.5))
        else:
            wind_xy, wind_z, gust = 12.0, 1.5, float(rng.uniform(2.0, 3.5))

        base_env.config = replace(
            base_env.config,
            wind_north_range_m_s=(-wind_xy, wind_xy),
            wind_east_range_m_s=(-wind_xy, wind_xy),
            wind_down_range_m_s=(-wind_z, wind_z),
            wind_gust_std_m_s=gust,
        )
        return self.env.reset(seed=seed, options=options)
