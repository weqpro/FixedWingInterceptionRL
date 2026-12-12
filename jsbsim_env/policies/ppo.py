"""PPO policies: load a trained Stable-Baselines3 model and return ``obs -> action``.

* ``make_moving_ppo_policy``: moving-target PPO (19D input, basic lead tracker).
* ``make_adaptive_ppo_policy``: PPO + online adaptation (adaptive lead tracker
  and action corrections). Used with both the moving and the wind models.
* ``make_static_ppo_policy``: ARCHIVE, pre-midterm static-target PPO (13D input).

Every policy takes the raw 13D environment observation; the features each model
was trained on are built inside. Policies with a tracker keep state between
steps and reset it automatically when a new episode starts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from jsbsim_env.adaptation import OnlineAdaptiveLeadTracker, OnlineAeroAdapter
from jsbsim_env.observations import OBS_SCALES, LeadHistoryBuffer

MOVING_MODEL = Path("models/ppo_intercept_moving.zip")
WIND_MODEL = Path("models/ppo_intercept_wind.zip")

# Training-only callables saved inside the .zip (e.g. the learning-rate schedule) are
# pickled Python bytecode and can crash on another Python version. Inference does not
# need them, so they are replaced on load.
_INFERENCE_OBJECTS = {
    "learning_rate": 0.0,
    "lr_schedule": lambda _: 0.0,
    "clip_range": lambda _: 0.0,
}


def load_ppo(model_path: str | Path) -> PPO:
    """Load a PPO model for inference on CPU."""
    return PPO.load(model_path, device="cpu", custom_objects=_INFERENCE_OBJECTS)


def make_moving_ppo_policy(model_path: str | Path = MOVING_MODEL):
    """Moving-target PPO without adaptation ("frozen" policy)."""
    model = load_ppo(model_path)
    tracker = LeadHistoryBuffer(dt_s=0.1)

    def policy(obs: np.ndarray) -> np.ndarray:
        aug_obs, _ = tracker.step_and_build(np.asarray(obs, dtype=np.float32))
        action, _ = model.predict(aug_obs, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    return policy


def make_adaptive_ppo_policy(model_path: str | Path = MOVING_MODEL):
    """PPO + online adaptation. Pass ``WIND_MODEL`` for the wind-trained model."""
    model = load_ppo(model_path)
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


# ---------------------------------------------------------------------------
# ARCHIVE: pre-midterm static-target PPO (13D input). Kept for reference only;
# not used in the final results. Its model file is not in the repository.
# ---------------------------------------------------------------------------


def make_static_ppo_policy(model_path: str | Path):
    """ARCHIVE (pre-midterm): PPO for a static target on the scaled 13D observation."""
    model = load_ppo(model_path)

    def policy(obs: np.ndarray) -> np.ndarray:
        action, _ = model.predict(obs * OBS_SCALES, deterministic=True)
        return action.astype(np.float32)

    return policy
