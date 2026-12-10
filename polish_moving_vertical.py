"""
Final 2-minute vertical resolution experiment (lead_down scale 0.001 -> 0.01).
Backs up the 70% model, rescales input column 18 by 0.1 for zero-shock continuation,
runs 350k steps, and freezes models/ppo_intercept_moving.zip.
"""

import math
import shutil
from pathlib import Path
from typing import Callable

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from jsbsim_env.envs.intercept import InterceptConfig, InterceptEnv
from train_moving_ppo import (
    LeadHistoryBuffer,
    MOVING_TARGET_CONFIG,
    linear_schedule,
)


class VerticalPolishWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(19,), dtype=np.float32
        )
        self.tracker = LeadHistoryBuffer(dt_s=0.1)
        self.min_dist = float("inf")
        self.prev_dist = float("inf")
        self.cpa_rewarded = False

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        self.tracker.reset(obs)
        aug_obs, _ = self.tracker.step_and_build(obs)
        d = float(np.linalg.norm(obs[10:13]))
        self.min_dist = d
        self.prev_dist = d
        self.cpa_rewarded = False
        return aug_obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        aug_obs, lead_body = self.tracker.step_and_build(obs)

        shaped_reward = float(reward)
        fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])
        airspeed = float(obs[7])
        dist = math.sqrt(fwd**2 + right**2 + down**2)
        exact_dist = float(info.get("distance_m", dist))
        self.min_dist = min(self.min_dist, exact_dist)

        l_fwd, l_right, l_down = float(lead_body[0]), float(lead_body[1]), float(lead_body[2])
        weighted_l_dist = math.sqrt(l_fwd**2 + l_right**2 + (3.0 * l_down) ** 2)
        if weighted_l_dist > 1e-3:
            shaped_reward += 0.06 * (l_fwd / weighted_l_dist)
            center_weight = 0.18 if dist < 300.0 else 0.04
            shaped_reward -= center_weight * (math.hypot(l_right, 3.0 * l_down) / weighted_l_dist)

        if airspeed < 38.0:
            shaped_reward -= 0.05 * ((38.0 - airspeed) / 10.0)

        shaped_reward -= 0.004 * float(np.sum(np.abs(action)))

        just_passed = (not self.cpa_rewarded) and (self.prev_dist < 60.0) and (exact_dist > self.prev_dist)
        just_hit = (not self.cpa_rewarded) and bool(info.get("is_success", False))
        if just_passed or just_hit:
            shaped_reward += 25.0 * max(0.0, 1.0 - self.min_dist / 25.0)
            self.cpa_rewarded = True

        self.prev_dist = exact_dist
        return aug_obs, shaped_reward, terminated, truncated, info


def make_env(rank: int, base_seed: int = 900) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        env = Monitor(VerticalPolishWrapper(InterceptEnv(MOVING_TARGET_CONFIG)))
        env.reset(seed=base_seed + rank)
        return env
    return _init


def train():
    models_dir = Path("models")
    logs_dir = Path("tensorboard_logs")
    n_envs = 4

    model_path = models_dir / "ppo_intercept_moving.zip"
    backup_path = models_dir / "ppo_intercept_moving_70pct.zip"
    if model_path.exists() and not backup_path.exists():
        shutil.copy2(model_path, backup_path)
        print(f"--- Backed up 70% model to {backup_path} ---")

    env = SubprocVecEnv([make_env(rank=i) for i in range(n_envs)])
    model = PPO.load(model_path, env=env, tensorboard_log=str(logs_dir))
    model.learning_rate = linear_schedule(5e-5, 5e-6)
    model._setup_lr_schedule()

    # Compensate for 10x scale increase on lead_down (index 18) so step-0 behavior is preserved
    with torch.no_grad():
        for name, param in model.policy.named_parameters():
            if param.ndim == 2 and param.shape[1] == 19:
                param[:, 18] *= 0.1
        if hasattr(model.policy, "log_std"):
            model.policy.log_std.fill_(-2.0)

    print("--- Running final 2-minute 10x vertical resolution polish (350k steps) ---")
    model.learn(
        total_timesteps=350_000,
        tb_log_name="PPO_moving_10x_vertical",
        progress_bar=True,
    )

    model.save(model_path)
    shutil.copy2(model_path, models_dir / "ppo_intercept_moving_FROZEN.zip")
    env.close()
    print(f"\n--- Experiment Complete & Frozen! Saved to {model_path} ---")


if __name__ == "__main__":
    train()