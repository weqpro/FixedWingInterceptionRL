"""
Train PPO with a 19D physics-guided LeadEstimatorWrapper:
  - 13D scaled current state (warm-started from models/ppo_intercept_10m_static.zip)
  - 3D estimated target velocity in aircraft body frame
  - 3D predicted intercept (lead) point offset in aircraft body frame
"""

from collections import deque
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

OBS_SCALES = np.array([
    1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    0.02, 0.001, 0.05, 0.001, 0.001, 0.001,
], dtype=np.float32)
LEAD_SCALES = np.array([0.001, 0.001, 0.01], dtype=np.float32)

MOVING_TARGET_CONFIG = InterceptConfig(
    success_radius_m=10.0,
    target_speed_range=(10.0, 25.0),
    target_turn_rate_range_deg_s=(-3.0, 3.0),
)


def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return func


def _extract_ned_rel_and_ac_vel(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert body-frame target offset and aircraft state into world NED vectors."""
    pitch = float(obs[1])
    sin_psi, cos_psi = float(obs[2]), float(obs[3])
    airspeed = float(obs[7])
    vspeed = float(obs[9])
    fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])

    rel_ned = np.array([
        cos_psi * fwd - sin_psi * right,
        sin_psi * fwd + cos_psi * right,
        down,
    ], dtype=np.float64)

    v_horiz = airspeed * math.cos(pitch)
    ac_vel_ned = np.array([
        v_horiz * cos_psi,
        v_horiz * sin_psi,
        -vspeed,
    ], dtype=np.float64)
    return rel_ned, ac_vel_ned


class LeadHistoryBuffer:
    """Maintains a 0.3s inertial history to compute turn-invariant target velocity & lead point."""

    def __init__(self, dt_s: float = 0.1):
        self.dt_s = dt_s
        self.buf: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=4)

    def reset(self, obs: np.ndarray) -> None:
        rel_ned, ac_vel_ned = _extract_ned_rel_and_ac_vel(obs)
        self.buf.clear()
        for _ in range(4):
            self.buf.append((rel_ned, ac_vel_ned))

    def step_and_build(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel_ned, ac_vel_ned = _extract_ned_rel_and_ac_vel(obs)
        # Auto-reset if a new episode started (large jump in relative position)
        if not self.buf or np.linalg.norm(rel_ned - self.buf[-1][0]) > 200.0:
            self.reset(obs)
        else:
            self.buf.append((rel_ned, ac_vel_ned))

        # Estimate target NED velocity over available window (cancels aircraft turn motion)
        n_steps = len(self.buf) - 1
        if n_steps >= 1:
            old_rel, _ = self.buf[0]
            ac_disp = sum(
                0.5 * (self.buf[i][1] + self.buf[i + 1][1]) * self.dt_s
                for i in range(n_steps)
            )
            tgt_vel_ned = ((rel_ned - old_rel) + ac_disp) / (n_steps * self.dt_s)
            # Clamp to plausible target speed envelope to filter numerical spikes
            speed = float(np.linalg.norm(tgt_vel_ned))
            if speed > 45.0:
                tgt_vel_ned *= 45.0 / speed
        else:
            tgt_vel_ned = np.zeros(3, dtype=np.float64)

        sin_psi, cos_psi = float(obs[2]), float(obs[3])
        v_tgt_fwd = cos_psi * tgt_vel_ned[0] + sin_psi * tgt_vel_ned[1]
        v_tgt_right = -sin_psi * tgt_vel_ned[0] + cos_psi * tgt_vel_ned[1]
        v_tgt_down = tgt_vel_ned[2]
        v_tgt_body = np.array([v_tgt_fwd, v_tgt_right, v_tgt_down], dtype=np.float32)

        # Predicted intercept (lead) point in body frame
        fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])
        dist = math.sqrt(fwd**2 + right**2 + down**2)
        pitch = float(obs[1])
        airspeed = float(obs[7])
        vspeed = float(obs[9])

        if dist > 1e-3:
            los_unit = np.array([fwd, right, down], dtype=np.float64) / dist
            v_rel_body = np.array([
                v_tgt_fwd - airspeed * math.cos(pitch),
                v_tgt_right,
                v_tgt_down + vspeed,
            ], dtype=np.float64)
            closing_speed = max(20.0, -float(np.dot(v_rel_body, los_unit)))
        else:
            closing_speed = max(20.0, airspeed)

        t_go = min(dist / closing_speed, 40.0)
        lead_body = np.array([
            fwd + v_tgt_fwd * t_go,
            right + v_tgt_right * t_go,
            down + v_tgt_down * t_go,
        ], dtype=np.float32)

        scaled = np.asarray(obs, dtype=np.float32) * OBS_SCALES
        aug_obs = np.concatenate([scaled, v_tgt_body / 25.0, lead_body * LEAD_SCALES], axis=0)
        return aug_obs.astype(np.float32), lead_body


class LeadEstimatorWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, shaping: bool = True):
        super().__init__(env)
        self.shaping = shaping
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

        if not self.shaping:
            return aug_obs, float(reward), terminated, truncated, info

        shaped_reward = float(reward)
        fwd, right, down = float(obs[10]), float(obs[11]), float(obs[12])
        airspeed = float(obs[7])
        dist = math.sqrt(fwd**2 + right**2 + down**2)
        exact_dist = float(info.get("distance_m", dist))
        self.min_dist = min(self.min_dist, exact_dist)

        # Center the aircraft nose on the PREDICTED LEAD POINT (drives horizontal & vertical CPA error < 5m)
        l_fwd, l_right, l_down = float(lead_body[0]), float(lead_body[1]), float(lead_body[2])
        l_dist = math.sqrt(l_fwd**2 + l_right**2 + l_down**2)
        if l_dist > 1e-3:
            shaped_reward += 0.06 * (l_fwd / l_dist)
            center_weight = 0.14 if dist < 250.0 else 0.03
            shaped_reward -= center_weight * (math.hypot(l_right, l_down) / l_dist)

        # Keep airspeed above 38 m/s for crisp terminal turn/pitch authority
        if airspeed < 38.0:
            shaped_reward -= 0.05 * ((38.0 - airspeed) / 10.0)

        shaped_reward -= 0.004 * float(np.sum(np.abs(action)))

        # Immediate CPA precision bonus
        just_passed = (not self.cpa_rewarded) and (self.prev_dist < 60.0) and (exact_dist > self.prev_dist)
        just_hit = (not self.cpa_rewarded) and bool(info.get("is_success", False))
        if just_passed or just_hit:
            shaped_reward += 25.0 * max(0.0, 1.0 - self.min_dist / 25.0)
            self.cpa_rewarded = True

        self.prev_dist = exact_dist
        return aug_obs, shaped_reward, terminated, truncated, info


def warm_start_lead_ppo(static_path: Path, vec_env: SubprocVecEnv, logs_dir: Path) -> PPO:
    """Initialize 19D LeadEstimator PPO from the trained 13D static 10m model."""
    static_model = PPO.load(static_path, device="cpu")
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=linear_schedule(1.5e-4, 1e-5),
        n_steps=2048,
        batch_size=128,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.004,
        tensorboard_log=str(logs_dir),
        verbose=1,
    )

    src_state = static_model.policy.state_dict()
    dst_state = model.policy.state_dict()
    obs_dim = len(OBS_SCALES)

    with torch.no_grad():
        for key, dst_tensor in dst_state.items():
            if key not in src_state:
                continue
            src_tensor = src_state[key]
            if dst_tensor.shape == src_tensor.shape:
                dst_tensor.copy_(src_tensor)
            elif (
                dst_tensor.ndim == 2
                and src_tensor.ndim == 2
                and dst_tensor.shape[0] == src_tensor.shape[0]
                and dst_tensor.shape[1] == 19
                and src_tensor.shape[1] == obs_dim
            ):
                dst_tensor.zero_()
                dst_tensor[:, :obs_dim].copy_(src_tensor)

        if hasattr(model.policy, "log_std"):
            model.policy.log_std.fill_(-1.6)

    return model


def make_moving_ppo_policy(model_path: str | Path = "models/ppo_intercept_moving.zip"):
    """Single-env inference policy compatible with evaluate_policy and moving_evaluation.py."""
    model = PPO.load(model_path, device="cpu")
    tracker = LeadHistoryBuffer(dt_s=0.1)

    def policy(obs: np.ndarray) -> np.ndarray:
        aug_obs, _ = tracker.step_and_build(np.asarray(obs, dtype=np.float32))
        action, _ = model.predict(aug_obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return policy


def make_env(radius: float, rank: int, base_seed: int = 500) -> Callable[[], gym.Env]:
    def _init() -> gym.Env:
        cfg = InterceptConfig(
            success_radius_m=radius,
            target_speed_range=MOVING_TARGET_CONFIG.target_speed_range,
            target_turn_rate_range_deg_s=MOVING_TARGET_CONFIG.target_turn_rate_range_deg_s,
        )
        env = Monitor(LeadEstimatorWrapper(InterceptEnv(cfg), shaping=True))
        env.reset(seed=base_seed + rank)
        return env
    return _init


def train():
    models_dir = Path("models")
    logs_dir = Path("tensorboard_logs")
    n_envs = 4

    static_path = models_dir / "ppo_intercept_10m_static.zip"
    if not static_path.exists():
        static_path = models_dir / "ppo_intercept.zip"

    # Stage 1: 18.0 m radius (500k steps)
    print(f"--- Stage 1: 19D Lead-PPO at 18.0m radius (500k steps), warm-started from {static_path} ---")
    env_s1 = SubprocVecEnv([make_env(radius=18.0, rank=i, base_seed=500) for i in range(n_envs)])
    model = warm_start_lead_ppo(static_path, env_s1, logs_dir)

    ckpt_s1 = CheckpointCallback(
        save_freq=250_000 // n_envs,
        save_path=str(models_dir),
        name_prefix="ppo_lead_s1_18m",
    )
    model.learn(
        total_timesteps=500_000,
        callback=ckpt_s1,
        tb_log_name="PPO_lead_moving",
        progress_bar=True,
    )
    env_s1.close()

    # Stage 2: 10.0 m radius (700k steps)
    print("\n--- Stage 2: 19D Lead-PPO at 10.0m radius (700k steps) ---")
    env_s2 = SubprocVecEnv([make_env(radius=10.0, rank=i, base_seed=600) for i in range(n_envs)])
    model.set_env(env_s2)

    ckpt_s2 = CheckpointCallback(
        save_freq=250_000 // n_envs,
        save_path=str(models_dir),
        name_prefix="ppo_lead_s2_10m",
    )
    model.learn(
        total_timesteps=700_000,
        callback=ckpt_s2,
        tb_log_name="PPO_lead_moving",
        reset_num_timesteps=False,
        progress_bar=True,
    )

    out_path = models_dir / "ppo_intercept_moving.zip"
    model.save(out_path)
    env_s2.close()
    print(f"\n--- 19D Lead-PPO Training Complete! Saved to {out_path} ---")


if __name__ == "__main__":
    train()