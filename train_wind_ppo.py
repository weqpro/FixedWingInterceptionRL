"""
Milestone 3: Wind & Turbulence Domain-Randomized PPO Fine-Tuning (~4 mins on Apple M1).
Warm-starts from models/ppo_intercept_moving.zip (19D) and fine-tunes for 300k steps
across a weather curriculum (calm, moderate crosswind, strong wind + vertical drafts,
and Ornstein-Uhlenbeck gusts up to 3.5 m/s), saving models/ppo_intercept_wind.zip.
"""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from jsbsim_env.envs.intercept import InterceptConfig, InterceptEnv
from jsbsim_env.adaptation import OnlineAdaptiveLeadTracker
from train_moving_ppo import MOVING_TARGET_CONFIG, linear_schedule


class WindDomainRandomizationWrapper(gym.Wrapper):
    """Samples a wind & turbulence regime per episode before InterceptEnv.reset()."""

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        base_env: InterceptEnv = self.env.unwrapped
        if seed is not None:
            # Seed RNG before sampling regime so episode weather is reproducible
            super().reset(seed=seed, options=options)
            rng = base_env.np_random
        else:
            rng = base_env.np_random

        u = float(rng.uniform(0.0, 1.0))
        if u < 0.20:
            # 20% Calm anchor to preserve pinpoint 10m accuracy
            wind_xy, wind_z, gust = 0.0, 0.0, 0.0
        elif u < 0.45:
            # 25% Moderate crosswind + light gusts
            wind_xy, wind_z, gust = 8.0, 1.0, float(rng.uniform(0.0, 1.0))
        elif u < 0.75:
            # 30% Strong wind + vertical drafts
            wind_xy, wind_z, gust = 14.0, 2.5, float(rng.uniform(0.0, 1.5))
        else:
            # 25% Strong wind + heavy Ornstein-Uhlenbeck turbulence
            wind_xy, wind_z, gust = 12.0, 1.5, float(rng.uniform(2.0, 3.5))

        base_env.config = replace(
            base_env.config,
            wind_north_range_m_s=(-wind_xy, wind_xy),
            wind_east_range_m_s=(-wind_xy, wind_xy),
            wind_down_range_m_s=(-wind_z, wind_z),
            wind_gust_std_m_s=gust,
        )
        return self.env.reset(seed=seed, options=options)


class WindLeadEstimatorWrapper(gym.Wrapper):
    """19D observation wrapper aligned with OnlineAdaptiveLeadTracker + CPA shaping."""

    def __init__(self, env: gym.Env, shaping: bool = True):
        super().__init__(env)
        self.shaping = shaping
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32
        )
        self.tracker = OnlineAdaptiveLeadTracker(dt_s=0.1)
        self.min_dist = float("inf")
        self.prev_dist = float("inf")
        self.cpa_rewarded = False

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.tracker.reset(obs)
        aug_obs, _, _, _ = self.tracker.step_and_build(obs)
        d = float(np.linalg.norm(obs[10:13]))
        self.min_dist = d
        self.prev_dist = d
        self.cpa_rewarded = False
        return aug_obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        aug_obs, lead_body, _, _ = self.tracker.step_and_build(obs)

        if not self.shaping:
            return aug_obs, float(reward), terminated, truncated, info

        shaped_reward = float(reward)
        fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])
        airspeed = float(obs[7])
        dist = math.sqrt(fwd**2 + right**2 + down**2)
        exact_dist = float(info.get("distance_m", dist))
        self.min_dist = min(self.min_dist, exact_dist)

        l_fwd, l_right, l_down = float(lead_body[0]), float(lead_body[1]), float(lead_body[2])
        l_dist = math.sqrt(l_fwd**2 + l_right**2 + l_down**2)
        if l_dist > 1e-3:
            shaped_reward += 0.06 * (l_fwd / l_dist)
            center_weight = 0.14 if dist < 250.0 else 0.03
            shaped_reward -= center_weight * (math.hypot(l_right, l_down) / l_dist)

        if airspeed < 38.0:
            shaped_reward -= 0.05 * ((38.0 - airspeed) / 10.0)

        shaped_reward -= 0.004 * float(np.sum(np.abs(action)))

        just_passed = (
            (not self.cpa_rewarded) and (self.prev_dist < 60.0) and (exact_dist > self.prev_dist)
        )
        just_hit = (not self.cpa_rewarded) and bool(info.get("is_success", False))
        if just_passed or just_hit:
            shaped_reward += 25.0 * max(0.0, 1.0 - self.min_dist / 25.0)
            self.cpa_rewarded = True

        self.prev_dist = exact_dist
        return aug_obs, shaped_reward, terminated, truncated, info


def make_wind_env(rank: int, base_seed: int = 900) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        cfg = InterceptConfig(
            success_radius_m=10.0,
            target_speed_range=MOVING_TARGET_CONFIG.target_speed_range,
            target_turn_rate_range_deg_s=MOVING_TARGET_CONFIG.target_turn_rate_range_deg_s,
        )
        env = InterceptEnv(cfg)
        env = WindDomainRandomizationWrapper(env)
        env = Monitor(WindLeadEstimatorWrapper(env, shaping=True))
        env.reset(seed=base_seed + rank)
        return env

    return _init


def train():
    models_dir = Path("models")
    logs_dir = Path("tensorboard_logs")
    n_envs = 4

    base_path = models_dir / "ppo_intercept_moving.zip"
    if not base_path.exists():
        raise FileNotFoundError(f"Expected Milestone 2 weights at {base_path}")

    print(f"--- Fine-tuning 19D Wind-PPO (300k steps) from {base_path} ---")
    vec_env = SubprocVecEnv([make_wind_env(rank=i, base_seed=900) for i in range(n_envs)])

    model = PPO.load(
        base_path,
        env=vec_env,
        device="cpu",
        learning_rate=linear_schedule(5e-5, 5e-6),
        ent_coef=0.002,
        tensorboard_log=str(logs_dir),
    )

    with torch.no_grad():
        if hasattr(model.policy, "log_std"):
            model.policy.log_std.fill_(-1.8)

    ckpt = CheckpointCallback(
        save_freq=150_000 // n_envs,
        save_path=str(models_dir),
        name_prefix="ppo_wind_10m",
    )

    model.learn(
        total_timesteps=300_000,
        callback=ckpt,
        tb_log_name="PPO_wind_moving",
        reset_num_timesteps=True,
        progress_bar=True,
    )

    out_path = models_dir / "ppo_intercept_wind.zip"
    model.save(out_path)
    vec_env.close()
    print(f"\n--- Wind-PPO Fine-Tuning Complete! Saved to {out_path} ---")


if __name__ == "__main__":
    train()