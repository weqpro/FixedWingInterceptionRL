"""Policy evaluation: run episodes, record trajectories and compute metrics.

One definition of every metric, used by all reports:

* success rate (SR) with a 95% Wilson confidence interval;
* time to intercept (TTI): mean over hits only;
* miss distance: closest distance to the target in an episode (exact, including
  passes between simulation steps). Reported over all episodes (mean, p50, p90)
  and over failed episodes only (mean, p50, p90, best);
* control smoothness: mean |change of action| between consecutive steps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from jsbsim_env.envs.intercept import (
    ACT_DIM,
    OBS_AIRSPEED,
    OBS_COS_PSI,
    OBS_SIN_PSI,
    OBS_TARGET_DOWN,
    OBS_TARGET_FORWARD,
    InterceptConfig,
    InterceptEnv,
)

Policy = Callable[[np.ndarray], np.ndarray]

LEAD_ANGLE_MIN_DIST_M = 50.0  # lead angle is averaged only while farther than this


@dataclass
class EpisodeResult:
    """Outcome, diagnostics and full trajectory of one episode."""

    seed: int
    success: bool
    end_reason: str  # "success", "crash", "timeout", ...
    tti_s: float  # NaN unless success
    min_distance_m: float
    smoothness: float
    min_airspeed_m_s: float
    # Target scenario
    target_speed_m_s: float
    target_turn_deg_s: float
    is_tail_chase: bool
    # Diagnostics
    cpa_body_m: np.ndarray  # target offset (forward, right, down) at the closest step
    mean_lead_deg: float
    # Trajectory: T+1 samples (initial state + one per step), NED in metres
    times_s: np.ndarray
    aircraft_ned: np.ndarray
    target_ned: np.ndarray
    distances_m: np.ndarray
    actions: np.ndarray  # (T, 4)


def signed_lead_angle_deg(
    ac_ned: np.ndarray, tgt_ned: np.ndarray, tgt_vel: np.ndarray, psi: float
) -> float:
    """Signed horizontal lead angle.

    + aircraft nose aimed ahead of the target (lead pursuit),
    0 aimed at the target's current position (pure pursuit),
    - aimed behind it (lag).
    """
    los = tgt_ned[:2] - ac_ned[:2]
    los_norm = float(np.linalg.norm(los))
    if los_norm < 1e-3 or float(np.linalg.norm(tgt_vel[:2])) < 1e-3:
        return 0.0
    los_unit = los / los_norm
    heading = np.array([math.cos(psi), math.sin(psi)])
    angle_deg = math.degrees(math.acos(float(np.clip(np.dot(heading, los_unit), -1.0, 1.0))))
    cross_ac = los_unit[0] * heading[1] - los_unit[1] * heading[0]
    cross_tgt = los_unit[0] * tgt_vel[1] - los_unit[1] * tgt_vel[0]
    return angle_deg if cross_ac * cross_tgt >= 0.0 else -angle_deg


def run_episode(env: InterceptEnv, policy: Policy, seed: int) -> EpisodeResult:
    """Run one episode and record its trajectory."""
    obs, info = env.reset(seed=seed)

    tgt_vel0 = info["target_vel_ned_m_s"].copy()
    tgt_speed = float(np.linalg.norm(tgt_vel0[:2]))
    los0 = info["target_ned_m"][:2] - info["aircraft_ned_m"][:2]
    is_tail_chase = float(np.dot(los0, tgt_vel0[:2])) > 0.0  # target moving away

    times = [0.0]
    ac_hist = [info["aircraft_ned_m"].copy()]
    tgt_hist = [info["target_ned_m"].copy()]
    dist_hist = [float(info["distance_m"])]
    airspeeds = [float(obs[OBS_AIRSPEED])]
    actions: list[np.ndarray] = []
    lead_angles: list[float] = []
    turn_rates: list[float] = []

    best_dist = float(info["distance_m"])
    cpa_body = obs[OBS_TARGET_FORWARD : OBS_TARGET_DOWN + 1].copy()
    prev_v_dir = tgt_vel0[:2] / max(tgt_speed, 1e-6)
    dt = env.config.agent_dt_s

    done = False
    while not done:
        action = np.asarray(policy(obs), dtype=np.float32)
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        d = float(info["distance_m"])
        ac_pos = info["aircraft_ned_m"].copy()
        tgt_pos = info["target_ned_m"].copy()
        tgt_vel = info["target_vel_ned_m_s"]

        times.append(float(info["sim_time_s"]))
        ac_hist.append(ac_pos)
        tgt_hist.append(tgt_pos)
        dist_hist.append(d)
        airspeeds.append(float(obs[OBS_AIRSPEED]))

        if d < best_dist:
            best_dist = d
            cpa_body = obs[OBS_TARGET_FORWARD : OBS_TARGET_DOWN + 1].copy()

        if d > LEAD_ANGLE_MIN_DIST_M:
            psi = math.atan2(float(obs[OBS_SIN_PSI]), float(obs[OBS_COS_PSI]))
            lead_angles.append(signed_lead_angle_deg(ac_pos, tgt_pos, tgt_vel, psi))

        if tgt_speed > 1e-3:
            v_dir = tgt_vel[:2] / tgt_speed
            cross = float(np.clip(prev_v_dir[0] * v_dir[1] - prev_v_dir[1] * v_dir[0], -1, 1))
            turn_rates.append(math.degrees(math.asin(cross)) / dt)
            prev_v_dir = v_dir

    act_arr = np.asarray(actions, dtype=np.float32).reshape(-1, ACT_DIM)
    smoothness = float(np.mean(np.abs(np.diff(act_arr, axis=0)))) if len(act_arr) > 1 else 0.0
    reason = info["end_reason"]
    success = bool(info["is_success"])

    return EpisodeResult(
        seed=seed,
        success=success,
        end_reason=str(reason) if reason is not None else "timeout",
        tti_s=float(info["sim_time_s"]) if success else math.nan,
        min_distance_m=float(info["min_distance_m"]),
        smoothness=smoothness,
        min_airspeed_m_s=float(np.min(airspeeds)),
        target_speed_m_s=tgt_speed,
        target_turn_deg_s=float(np.mean(turn_rates)) if turn_rates else 0.0,
        is_tail_chase=is_tail_chase,
        cpa_body_m=np.asarray(cpa_body, dtype=np.float64),
        mean_lead_deg=float(np.mean(lead_angles)) if lead_angles else 0.0,
        times_s=np.asarray(times),
        aircraft_ned=np.asarray(ac_hist),
        target_ned=np.asarray(tgt_hist),
        distances_m=np.asarray(dist_hist),
        actions=act_arr,
    )


def evaluate_policy(
    policy: Policy, seeds: Sequence[int], config: InterceptConfig | None = None
) -> list[EpisodeResult]:
    """Run ``policy`` once per seed in a fresh environment."""
    env = InterceptEnv(config)
    try:
        return [run_episode(env, policy, s) for s in seeds]
    finally:
        env.close()


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a success rate."""
    if n == 0:
        return math.nan, math.nan
    p = successes / n
    denom = 1.0 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"mean": math.nan, "p50": math.nan, "p90": math.nan, "best": math.nan}
    return {
        "mean": float(np.mean(values)),
        "p50": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "best": float(np.min(values)),
    }


def summarize(episodes: Sequence[EpisodeResult]) -> dict:
    """Aggregate metrics of a list of episodes."""
    n = len(episodes)
    hits = sum(e.success for e in episodes)
    crashes = sum(e.end_reason == "crash" for e in episodes)
    sr_low, sr_high = wilson_interval(hits, n)
    ttis = [e.tti_s for e in episodes if e.success]
    return {
        "n": n,
        "hits": hits,
        "crashes": crashes,
        "timeouts": n - hits - crashes,
        "sr": hits / n if n else math.nan,
        "sr_ci": (sr_low, sr_high),
        "tti_mean_s": float(np.mean(ttis)) if ttis else math.nan,
        "miss_all": _stats([e.min_distance_m for e in episodes]),
        "miss_fail": _stats([e.min_distance_m for e in episodes if not e.success]),
        "smoothness": float(np.mean([e.smoothness for e in episodes])) if n else math.nan,
        "min_airspeed_mean_m_s": (
            float(np.mean([e.min_airspeed_m_s for e in episodes])) if n else math.nan
        ),
    }


def zero_policy(obs: np.ndarray) -> np.ndarray:
    """Baseline: hold the trim (all controls at zero)."""
    return np.zeros(ACT_DIM, dtype=np.float32)


def make_random_policy(seed: int = 0) -> Policy:
    """Baseline: uniformly random controls."""
    rng = np.random.default_rng(seed)
    return lambda obs: rng.uniform(-1.0, 1.0, size=ACT_DIM).astype(np.float32)
