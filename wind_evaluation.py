"""
Milestone 3 Benchmark: Wind Disturbances & LOTF Online Adaptation.
Compares Pure Pursuit, Frozen Moving PPO, Moving PPO + Online Adaptation,
and (once trained) LOTF Wind PPO + Online Adaptation across 4 wind regimes,
saving the comparison figure to eval_plots/wind_adaptation_benchmark.png.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from jsbsim_env.envs.intercept import (
    OBS_AIRSPEED,
    OBS_P,
    OBS_PITCH,
    OBS_Q,
    OBS_R,
    OBS_ROLL,
    OBS_TARGET_DOWN,
    OBS_TARGET_FORWARD,
    OBS_TARGET_RIGHT,
    InterceptConfig,
    InterceptEnv,
)
from online_adaptation import make_adaptive_ppo_policy
from train_moving_ppo import make_moving_ppo_policy

WIND_SCENARIOS: dict[str, InterceptConfig] = {
    "1. Calm (0 m/s)": InterceptConfig(
        success_radius_m=10.0,
        target_speed_range=(10.0, 25.0),
        target_turn_rate_range_deg_s=(-3.0, 3.0),
    ),
    "2. Moderate Crosswind (8 m/s)": InterceptConfig(
        success_radius_m=10.0,
        target_speed_range=(10.0, 25.0),
        target_turn_rate_range_deg_s=(-3.0, 3.0),
        wind_north_range_m_s=(-8.0, 8.0),
        wind_east_range_m_s=(-8.0, 8.0),
    ),
    "3. Strong Wind + Draft (14 m/s)": InterceptConfig(
        success_radius_m=10.0,
        target_speed_range=(10.0, 25.0),
        target_turn_rate_range_deg_s=(-3.0, 3.0),
        wind_north_range_m_s=(-14.0, 14.0),
        wind_east_range_m_s=(-14.0, 14.0),
        wind_down_range_m_s=(-2.5, 2.5),
    ),
    "4. Gusty Turbulence (12±3.5 m/s)": InterceptConfig(
        success_radius_m=10.0,
        target_speed_range=(10.0, 25.0),
        target_turn_rate_range_deg_s=(-3.0, 3.0),
        wind_north_range_m_s=(-12.0, 12.0),
        wind_east_range_m_s=(-12.0, 12.0),
        wind_down_range_m_s=(-1.5, 1.5),
        wind_gust_std_m_s=3.5,
    ),
}


def make_pure_pursuit_policy():
    """Classical line-of-sight proportional pursuit baseline on 13D observations."""

    def policy(obs: np.ndarray) -> np.ndarray:
        roll = float(obs[OBS_ROLL])
        pitch = float(obs[OBS_PITCH])
        p = float(obs[OBS_P])
        q = float(obs[OBS_Q])
        r = float(obs[OBS_R])
        airspeed = float(obs[OBS_AIRSPEED])
        fwd = float(obs[OBS_TARGET_FORWARD])
        right = float(obs[OBS_TARGET_RIGHT])
        down = float(obs[OBS_TARGET_DOWN])

        yaw_err = math.atan2(right, fwd)
        desired_roll = float(np.clip(2.0 * yaw_err, -math.radians(35.0), math.radians(35.0)))
        aileron = float(np.clip(1.8 * (desired_roll - roll) - 0.35 * p, -1.0, 1.0))

        horiz_dist = max(math.hypot(fwd, right), 1.0)
        elev_err = math.atan2(-down, horiz_dist)
        desired_pitch = float(np.clip(1.5 * elev_err, -math.radians(25.0), math.radians(25.0)))
        elevator = float(np.clip(-2.2 * (desired_pitch - pitch) + 0.4 * q, -1.0, 1.0))

        rudder = float(np.clip(-0.8 * yaw_err + 0.3 * r, -1.0, 1.0))
        throttle = float(np.clip(0.5 + 0.05 * (55.0 - airspeed), -1.0, 1.0))

        return np.array([aileron, elevator, rudder, throttle], dtype=np.float32)

    return policy


def run_benchmark(n_episodes: int = 20, base_seed: int = 200) -> dict:
    policies: dict[str, callable] = {
        "Pure Pursuit": make_pure_pursuit_policy,
        "Frozen Moving PPO": lambda: make_moving_ppo_policy("models/ppo_intercept_moving.zip"),
        "Moving PPO + Adapt": lambda: make_adaptive_ppo_policy("models/ppo_intercept_moving.zip"),
    }

    wind_model_path = Path("models/ppo_intercept_wind.zip")
    if wind_model_path.exists():
        policies["LOTF Wind PPO+Adapt"] = lambda: make_adaptive_ppo_policy(wind_model_path)

    results: dict[str, dict[str, dict]] = {}

    for scen_name, cfg in WIND_SCENARIOS.items():
        results[scen_name] = {}
        for pol_name, pol_factory in policies.items():
            env = InterceptEnv(cfg)
            policy = pol_factory()

            hits = 0
            crashes = 0
            min_dists: list[float] = []
            ttis: list[float] = []
            smoothness: list[float] = []

            for ep in range(n_episodes):
                obs, info = env.reset(seed=base_seed + ep)
                done = False
                prev_act = np.zeros(4, dtype=np.float32)
                act_deltas: list[float] = []

                while not done:
                    act = policy(obs)
                    act_deltas.append(float(np.mean(np.abs(act - prev_act))))
                    prev_act = act
                    obs, _, terminated, truncated, info = env.step(act)
                    done = terminated or truncated

                min_dists.append(float(info["min_distance_m"]))
                smoothness.append(float(np.mean(act_deltas)) if act_deltas else 0.0)
                if info["is_success"]:
                    hits += 1
                    ttis.append(float(info["sim_time_s"]))
                elif str(info["end_reason"]) == "crash":
                    crashes += 1

            env.close()
            results[scen_name][pol_name] = {
                "sr": hits / n_episodes,
                "hits": hits,
                "crashes": crashes,
                "miss_mean": float(np.mean(min_dists)),
                "miss_p50": float(np.median(min_dists)),
                "miss_p90": float(np.percentile(min_dists, 90)),
                "tti": float(np.mean(ttis)) if ttis else float("nan"),
                "smooth": float(np.mean(smoothness)),
            }

    return results


def print_and_plot(results: dict) -> None:
    print("\n" + "=" * 98)
    print("MILESTONE 3: WIND DISTURBANCES & ONLINE ADAPTATION BENCHMARK (10.0m radius, 20 seeds/regime)")
    print("=" * 98)
    header = (
        f"{'Wind Regime':<31} | {'Policy':<20} | {'SR':>5} | {'Hit/Crash':>9} | "
        f"{'Miss Mean':>9} | {'p50':>6} | {'p90':>6} | {'TTI':>6}"
    )
    print(header)
    print("-" * 98)

    for scen_name, pol_map in results.items():
        for i, (pol_name, m) in enumerate(pol_map.items()):
            label = scen_name if i == 0 else ""
            tti_str = f"{m['tti']:5.1f}s" if not math.isnan(m["tti"]) else "   nan"
            print(
                f"{label:<31} | {pol_name:<20} | {m['sr']:5.2f} | "
                f"{m['hits']:>4d}/{m['crashes']:<4d} | {m['miss_mean']:8.1f}m | "
                f"{m['miss_p50']:5.1f}m | {m['miss_p90']:5.1f}m | {tti_str}"
            )
        print("-" * 98)

    out_dir = Path("eval_plots")
    out_dir.mkdir(exist_ok=True)

    scenarios = list(results.keys())
    short_labels = ["Calm\n(0 m/s)", "Mod. Wind\n(8 m/s)", "Strong + Draft\n(14 m/s)", "Gusts\n(12±3.5 m/s)"]
    pol_names = list(results[scenarios[0]].keys())
    palette = ["#8c8c8c", "#2b7bba", "#ff7f0e", "#2ca02c"]

    n_pol = len(pol_names)
    x = np.arange(len(scenarios))
    width = 0.80 / n_pol

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))

    for idx, pol in enumerate(pol_names):
        offset = (idx - (n_pol - 1) / 2.0) * width
        srs = [results[s][pol]["sr"] * 100.0 for s in scenarios]
        misses = [results[s][pol]["miss_p50"] for s in scenarios]

        bars1 = ax1.bar(x + offset, srs, width, label=pol, color=palette[idx % len(palette)])
        bars2 = ax2.bar(x + offset, misses, width, label=pol, color=palette[idx % len(palette)])

        for bar, val in zip(bars1, srs):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 1.5,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        for bar, val in zip(bars2, misses):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.5,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax1.set_title("Success Rate (%) Across Wind Regimes")
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels)
    ax1.set_ylim(0, 105)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="upper right")

    ax2.set_title("Median Closest Approach Miss (Lower is Better)")
    ax2.set_ylabel("Median Miss Distance (m)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels)
    max_miss = max(results[s][p]["miss_p50"] for s in scenarios for p in pol_names)
    ax2.set_ylim(0, max(32.0, max_miss * 1.18))
    ax2.axhline(10.0, color="green", linestyle="--", linewidth=1.2, label="10.0m Hit Radius")
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plot_path = out_dir / "wind_adaptation_benchmark.png"
    plt.savefig(plot_path, dpi=160)
    print(f"\nSaved wind benchmark plot to: {plot_path}")


if __name__ == "__main__":
    data = run_benchmark(n_episodes=20, base_seed=200)
    print_and_plot(data)