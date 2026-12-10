"""
Stage 2 precision polish at 10.0 m radius:
  - Immediate closest-point-of-approach (CPA) precision bonus (no timeout discounting)
  - Stronger close-range centering inside 150 m
  - Reset policy log_std so PPO explores sharper final-second corrections
"""

import math
import shutil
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


def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


class PPOTrainingWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)
        self.scales = np.array([
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            0.02, 0.001, 0.05, 0.001, 0.001, 0.001,
        ], dtype=np.float32)
        self.min_dist = float("inf")
        self.prev_dist = float("inf")
        self.cpa_rewarded = False

    def _scale_obs(self, obs: np.ndarray) -> np.ndarray:
        return obs * self.scales

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        d = float(np.linalg.norm(obs[10:13]))
        self.min_dist = d
        self.prev_dist = d
        self.cpa_rewarded = False
        return self._scale_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        scaled_obs = self._scale_obs(obs)

        shaped_reward = float(reward)

        fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])
        dist = math.sqrt(fwd**2 + right**2 + down**2)
        exact_dist = float(info.get("distance_m", dist))
        self.min_dist = min(self.min_dist, exact_dist)

        if dist > 1e-3:
            alignment = fwd / dist
            shaped_reward += 0.08 * alignment

            # Stronger centering pull inside final 150 m approach
            offset_weight = 0.10 if dist < 150.0 else 0.02
            offset_penalty = math.hypot(right, down) / dist
            shaped_reward -= offset_weight * offset_penalty

        shaped_reward -= 0.005 * float(np.sum(np.abs(action)))

        # Fire precision bonus immediately when hitting OR passing closest point within 60 m
        just_passed = (not self.cpa_rewarded) and (self.prev_dist < 60.0) and (exact_dist > self.prev_dist)
        just_hit = (not self.cpa_rewarded) and bool(info.get("is_success", False))
        if just_passed or just_hit:
            shaped_reward += 15.0 * max(0.0, 1.0 - self.min_dist / 35.0)
            self.cpa_rewarded = True

        self.prev_dist = exact_dist
        return scaled_obs, shaped_reward, terminated, truncated, info


def make_env(radius: float, rank: int, base_seed: int = 100) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        env = Monitor(PPOTrainingWrapper(InterceptEnv(InterceptConfig(success_radius_m=radius))))
        env.reset(seed=base_seed + rank)
        return env
    return _init


def train():
    models_dir = Path("models")
    logs_dir = Path("tensorboard_logs")
    n_envs = 4

    current_model = models_dir / "ppo_intercept.zip"
    backup_65 = models_dir / "ppo_intercept_65pct.zip"
    if current_model.exists() and not backup_65.exists():
        shutil.copy2(current_model, backup_65)
        print(f"--- Backed up 65% model to {backup_65} ---")

    env = SubprocVecEnv([make_env(radius=10.0, rank=i) for i in range(n_envs)])

    model = PPO.load(current_model, env=env, tensorboard_log=str(logs_dir))
    model.learning_rate = linear_schedule(1e-4, 1e-5)
    model._setup_lr_schedule()

    # Re-open exploration std (~0.20) so PPO can refine final-second aim
    if hasattr(model.policy, "log_std"):
        with torch.no_grad():
            model.policy.log_std.fill_(-1.6)

    ckpt = CheckpointCallback(
        save_freq=100_000 // n_envs,
        save_path=str(models_dir),
        name_prefix="ppo_polish_10m",
    )

    print("--- Polishing PPO at 10.0 m radius (500k steps) ---")
    model.learn(
        total_timesteps=500_000,
        callback=ckpt,
        tb_log_name="PPO_polish_10m",
        progress_bar=True,
    )

    model.save(current_model)
    env.close()
    print(f"\n--- Polish Complete! Saved to {current_model} ---")


if __name__ == "__main__":
    train()