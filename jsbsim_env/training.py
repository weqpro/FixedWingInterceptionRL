"""PPO training pipeline: stage definitions and shared helpers.

The pipeline has three main stages, each warm-started from the previous one:

* ``static``:   static target, 13D observation, trained from scratch with a
                shrinking hit radius (50 -> 18 -> 10 m).
* ``moving``:   moving and turning target, 19D observation (state + target
                velocity + lead point), weights copied from ``static``.
* ``wind``:     moving target in randomized wind and turbulence, fine-tuned
                from ``moving``.

``vertical`` is an optional polish of the moving model with a stronger weight on
the vertical lead error. It is not part of ``all``.

The reward shaping lives in ``jsbsim_env.wrappers``; this module only decides
which wrapper, environment config and hyperparameters each stage uses.
Entry point: ``train.py`` in the repository root.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv

from jsbsim_env.envs.intercept import InterceptConfig, InterceptEnv
from jsbsim_env.observations import LEAD_OBS_DIM, OBS_SCALES
from jsbsim_env.scenarios import MOVING_TARGET_CONFIG
from jsbsim_env.wrappers import (
    VERTICAL_POLISH_SHAPING,
    LeadEstimatorWrapper,
    StaticTargetWrapper,
    WindDomainRandomizationWrapper,
)

MODELS_DIR = Path("models")
LOGS_DIR = Path("tensorboard_logs")

# PPO hyperparameters shared by all stages (taken from the moving-target warm start).
PPO_KWARGS = dict(
    n_steps=2048,
    batch_size=128,
    n_epochs=10,
    gamma=0.99,
    gae_lambda=0.95,
    clip_range=0.2,
)


# ---------------------------------------------------------------------------
# Stage definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Phase:
    """Part of a stage with its own hit radius."""

    radius_m: float
    steps: int


@dataclass(frozen=True)
class Stage:
    name: str
    output: Path  # best model (by success rate) is saved here
    phases: tuple[Phase, ...]
    base_config: InterceptConfig
    make_wrapped: Callable[[InterceptEnv], gym.Env]
    lr_start: float
    lr_end: float
    ent_coef: float
    log_std: float | None  # reset exploration std after init; None keeps it
    init: str  # "scratch", "warm_13_to_19" (from a 13D model) or "load" (same obs size)
    init_from: Path | None  # model to start from (ignored for "scratch")
    seed: int
    # Optional "hard" target configs. Half of the training envs (ranks below n_envs // 2)
    # use them, cycling through the tuple; the other half and evaluation use base_config.
    hard_configs: tuple[InterceptConfig, ...] = ()


def _static(env: InterceptEnv) -> gym.Env:
    return StaticTargetWrapper(env)


def _moving(env: InterceptEnv) -> gym.Env:
    return LeadEstimatorWrapper(env)


def _vertical(env: InterceptEnv) -> gym.Env:
    return LeadEstimatorWrapper(env, shaping=VERTICAL_POLISH_SHAPING)


def _wind(env: InterceptEnv) -> gym.Env:
    return LeadEstimatorWrapper(
        WindDomainRandomizationWrapper(env),
        adaptive_tracker=True,
        shaping=VERTICAL_POLISH_SHAPING,
    )


# Fast (18-25 m/s), sharply turning (1.5-3 deg/s, both directions) targets.
_HARD_FAST = replace(MOVING_TARGET_CONFIG, target_speed_range=(18.0, 25.0))
HARD_CONFIGS = (
    replace(_HARD_FAST, target_turn_rate_range_deg_s=(1.5, 3.0)),
    replace(_HARD_FAST, target_turn_rate_range_deg_s=(-3.0, -1.5)),
)

STATIC_MODEL = MODELS_DIR / "ppo_intercept_static.zip"
MOVING_MODEL = MODELS_DIR / "ppo_intercept_moving.zip"
WIND_MODEL = MODELS_DIR / "ppo_intercept_wind.zip"

STAGES: dict[str, Stage] = {
    "static": Stage(
        name="static",
        output=STATIC_MODEL,
        phases=(Phase(50.0, 600_000), Phase(18.0, 600_000), Phase(10.0, 800_000)),
        base_config=InterceptConfig(success_radius_m=10.0),
        make_wrapped=_static,
        lr_start=1.5e-4,
        lr_end=1e-5,
        ent_coef=0.004,
        log_std=None,
        init="scratch",
        init_from=None,
        seed=100,
    ),
    "moving": Stage(
        name="moving",
        output=MOVING_MODEL,
        phases=(Phase(18.0, 500_000), Phase(10.0, 2_000_000)),
        base_config=MOVING_TARGET_CONFIG,
        make_wrapped=_moving,
        lr_start=1.5e-4,
        lr_end=1e-5,
        ent_coef=0.004,
        log_std=-1.6,
        init="warm_13_to_19",
        init_from=STATIC_MODEL,
        seed=500,
    ),
    "vertical": Stage(
        name="vertical",
        output=MOVING_MODEL,
        phases=(Phase(10.0, 500_000),),
        base_config=MOVING_TARGET_CONFIG,
        make_wrapped=_vertical,
        lr_start=5e-5,
        lr_end=5e-6,
        ent_coef=0.002,
        log_std=-1.8,
        init="load",
        init_from=MOVING_MODEL,
        seed=700,
    ),
    "wind": Stage(
        name="wind",
        output=WIND_MODEL,
        phases=(Phase(10.0, 1_000_000),),
        base_config=MOVING_TARGET_CONFIG,
        make_wrapped=_wind,
        lr_start=5e-5,
        lr_end=5e-6,
        ent_coef=0.002,
        log_std=-1.8,
        init="load",
        init_from=MOVING_MODEL,
        seed=900,
        hard_configs=HARD_CONFIGS,
    ),
}

# Fine-tune of the existing moving model on its weak spots: fast targets and sharp
# turns (|turn| > 1.5 deg/s), plus stronger vertical shaping.
STAGES["finetune"] = Stage(
    name="finetune",
    output=MOVING_MODEL,
    phases=(Phase(10.0, 1_500_000),),
    base_config=MOVING_TARGET_CONFIG,
    make_wrapped=_vertical,
    lr_start=5e-5,
    lr_end=5e-6,
    ent_coef=0.002,
    log_std=-1.8,
    init="load",
    init_from=MOVING_MODEL,
    seed=800,
    hard_configs=HARD_CONFIGS,
)

ALL_STAGES = ("static", "moving", "wind")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
    """Learning rate that falls linearly from ``initial_value`` to ``final_value``."""

    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


def make_env_fn(
    stage: Stage, radius_m: float, rank: int, seed: int, n_hard: int = 0
) -> Callable[[], gym.Env]:
    base = (
        stage.hard_configs[rank % len(stage.hard_configs)] if rank < n_hard else stage.base_config
    )

    def _init() -> gym.Env:
        cfg = replace(base, success_radius_m=radius_m)
        env = Monitor(stage.make_wrapped(InterceptEnv(cfg)))
        env.reset(seed=seed + rank)
        return env

    return _init


def make_vec_env(stage: Stage, radius_m: float, n_envs: int, seed: int) -> SubprocVecEnv:
    n_hard = n_envs // 2 if stage.hard_configs else 0
    return SubprocVecEnv([make_env_fn(stage, radius_m, i, seed, n_hard) for i in range(n_envs)])


def backup_existing(path: Path) -> None:
    """Copy an existing model to models/backup/ before it gets overwritten."""
    if path.exists():
        backup_dir = MODELS_DIR / "backup"
        backup_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        dst = backup_dir / f"{path.stem}_{stamp}{path.suffix}"
        shutil.copy2(path, dst)
        print(f"Backed up {path} -> {dst}")


def warm_start_13_to_19(src_path: Path, model: PPO) -> None:
    """Copy weights of a 13D model into a 19D one; new input columns start at zero."""
    src = PPO.load(src_path, device="cpu", custom_objects={"lr_schedule": lambda _: 0.0})
    src_state = src.policy.state_dict()
    obs_dim = len(OBS_SCALES)
    with torch.no_grad():
        for key, dst in model.policy.state_dict().items():
            if key not in src_state:
                continue
            s = src_state[key]
            if dst.shape == s.shape:
                dst.copy_(s)
            elif (
                dst.ndim == 2
                and s.ndim == 2
                and dst.shape[0] == s.shape[0]
                and dst.shape[1] == LEAD_OBS_DIM
                and s.shape[1] == obs_dim
            ):
                dst.zero_()
                dst[:, :obs_dim].copy_(s)


def set_learning_rate(model: PPO, start: float, end: float) -> None:
    model.learning_rate = linear_schedule(start, end)
    model._setup_lr_schedule()


# ---------------------------------------------------------------------------
# Evaluation callback: keeps the model with the best success rate
# ---------------------------------------------------------------------------


class BestSuccessCallback(BaseCallback):
    """Every ``eval_every`` steps runs fixed episodes at the stage's final radius
    (deterministic actions) and saves the model if the success rate improved.
    Ties are broken by the mean closest distance."""

    def __init__(self, stage: Stage, eval_every: int, n_episodes: int, verbose: int = 1):
        super().__init__(verbose)
        self.stage = stage
        self.eval_every = eval_every
        self.seeds = list(range(10_000, 10_000 + n_episodes))
        self.env = make_env_fn(stage, stage.phases[-1].radius_m, 0, 0)()
        self.best: tuple[float, float] = (-1.0, float("inf"))
        self._last_eval = 0

    def evaluate(self) -> tuple[float, float]:
        hits, min_dists = 0, []
        for s in self.seeds:
            obs, _ = self.env.reset(seed=s)
            done, min_d = False, float("inf")
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, _, terminated, truncated, info = self.env.step(action)
                min_d = min(min_d, float(info.get("distance_m", min_d)))
                done = terminated or truncated
            hits += bool(info.get("is_success", False))
            min_dists.append(min_d)
        return hits / len(self.seeds), float(np.mean(min_dists))

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval >= self.eval_every:
            self._last_eval = self.num_timesteps
            self.force_eval()
        return True

    def force_eval(self) -> None:
        sr, miss = self.evaluate()
        logger = getattr(self, "logger", None)  # absent before the first learn() call
        if logger is not None:
            logger.record("eval/success_rate", sr)
            logger.record("eval/mean_closest_m", miss)
        improved = (sr, -miss) > (self.best[0], -self.best[1])
        if improved:
            self.best = (sr, miss)
            self.model.save(self.stage.output)
        if self.verbose:
            mark = "  <- best, saved" if improved else ""
            print(f"[eval {self.stage.name}] SR={sr:.0%}  closest={miss:.1f} m{mark}")


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def _build_model(stage: Stage, env: SubprocVecEnv, init_from: Path | None) -> PPO:
    if stage.init == "load":
        assert init_from is not None
        model = PPO.load(
            init_from,
            env=env,
            device="cpu",
            verbose=0,
            ent_coef=stage.ent_coef,
            tensorboard_log=str(LOGS_DIR),
            # Old schedules are pickled bytecode; replace them instead of unpickling.
            custom_objects={
                "learning_rate": stage.lr_start,
                "lr_schedule": lambda _: stage.lr_start,
                "clip_range": PPO_KWARGS["clip_range"],
            },
        )
    else:
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=stage.lr_start,
            ent_coef=stage.ent_coef,
            tensorboard_log=str(LOGS_DIR),
            device="cpu",
            seed=stage.seed,
            verbose=0,
            **PPO_KWARGS,
        )
        if stage.init == "warm_13_to_19":
            assert init_from is not None
            warm_start_13_to_19(init_from, model)

    if stage.log_std is not None and hasattr(model.policy, "log_std"):
        with torch.no_grad():
            model.policy.log_std.fill_(stage.log_std)
    return model


def train_stage(
    name: str,
    n_envs: int,
    steps_scale: float = 1.0,
    init_from: Path | None = None,
    eval_every: int = 100_000,
    eval_episodes: int = 50,
) -> Path:
    """Train one stage and return the path of its best model."""
    stage = STAGES[name]
    init_from = init_from or stage.init_from
    if stage.init != "scratch" and (init_from is None or not init_from.exists()):
        raise FileNotFoundError(
            f"Stage '{name}' starts from {init_from}, which does not exist. "
            f"Train the previous stage first or pass --init PATH."
        )

    phases = [
        replace(p, steps=max(int(p.steps * steps_scale), 2048 * n_envs)) for p in stage.phases
    ]
    total = sum(p.steps for p in phases)
    print(
        f"\n=== Stage '{name}': {total:,} steps, {n_envs} envs, init={stage.init}"
        f"{f' from {init_from}' if stage.init != 'scratch' else ''} ==="
    )

    # Load the init model before backing up/overwriting, since it may be the same file.
    if init_from is not None and init_from.resolve() == stage.output.resolve():
        tmp = MODELS_DIR / f"_init_{name}.zip"
        shutil.copy2(init_from, tmp)
        init_from = tmp
    backup_existing(stage.output)
    MODELS_DIR.mkdir(exist_ok=True)

    best_cb = BestSuccessCallback(
        stage, eval_every=int(eval_every * min(1.0, steps_scale * 10)), n_episodes=eval_episodes
    )
    model: PPO | None = None
    done_steps = 0
    for i, phase in enumerate(phases):
        env = make_vec_env(stage, phase.radius_m, n_envs, seed=stage.seed + 100 * i)
        if model is None:
            model = _build_model(stage, env, init_from)
            if stage.init == "load":
                # Score the starting weights: fine-tuning only replaces them if it beats them.
                best_cb.model = model
                print(f"[eval {name}] starting weights:")
                best_cb.force_eval()
        else:
            model.set_env(env)

        # One linear lr schedule over the whole stage, split across phases.
        frac0, frac1 = done_steps / total, (done_steps + phase.steps) / total
        lr = lambda f: stage.lr_start + f * (stage.lr_end - stage.lr_start)  # noqa: E731
        set_learning_rate(model, lr(frac0), lr(frac1))

        print(
            f"--- {name} phase {i + 1}/{len(phases)}: radius {phase.radius_m:g} m, "
            f"{phase.steps:,} steps ---"
        )
        ckpt = CheckpointCallback(
            save_freq=max(250_000 // n_envs, 1),
            save_path=str(MODELS_DIR / "checkpoints"),
            name_prefix=f"{name}_r{phase.radius_m:g}",
        )
        model.learn(
            total_timesteps=phase.steps,
            callback=CallbackList([ckpt, best_cb]),
            tb_log_name=f"{name}_r{phase.radius_m:g}",
            reset_num_timesteps=True,
            progress_bar=True,
        )
        best_cb.force_eval()  # always evaluate the end of a phase
        best_cb._last_eval = 0  # SB3 restarts num_timesteps in the next phase
        done_steps += phase.steps
        env.close()

    assert model is not None
    last_path = stage.output.with_name(stage.output.stem + "_last.zip")
    model.save(last_path)
    if init_from is not None and init_from.name.startswith("_init_"):
        init_from.unlink(missing_ok=True)

    sr, miss = best_cb.best
    print(
        f"=== Stage '{name}' done. Best: SR={sr:.0%}, closest={miss:.1f} m -> {stage.output}"
        f" (last weights: {last_path}) ==="
    )
    return stage.output
