"""
Detailed diagnostic evaluation and trajectory visualization for moving-target interception.
Generates:
  1. Console tables: outcome breakdown, miss percentiles, speed/geometry regimes, and CPA error anatomy.
  2. eval_plots/moving_scenarios_2x2.png: top-down flight paths for 4 key scenarios.
  3. eval_plots/moving_diagnostics.png: miss vs. speed, CPA bullseye, and distance-over-time curves.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np

from jsbsim_env.envs.intercept import EndReason, InterceptConfig, InterceptEnv
from jsbsim_env.ppo_policy import make_ppo_policy
from jsbsim_env.pure_pursuit import make_pure_pursuit
from train_moving_ppo import MOVING_TARGET_CONFIG, make_moving_ppo_policy


@dataclass
class EpisodeTrace:
    seed: int
    success: bool
    end_reason: str
    tti_s: float
    min_dist_m: float
    smoothness: float
    target_speed_m_s: float
    target_turn_deg_s: float
    is_tail_chase: bool
    cpa_fwd_m: float
    cpa_right_m: float
    cpa_down_m: float
    mean_lead_deg: float
    min_airspeed_m_s: float
    ac_ned: np.ndarray        # (T, 3) [N, E, D]
    tgt_ned: np.ndarray       # (T, 3) [N, E, D]
    distances_m: np.ndarray   # (T,)
    times_s: np.ndarray       # (T,)


def _compute_signed_lead_deg(ac_ned: np.ndarray, tgt_ned: np.ndarray, tgt_vel: np.ndarray, psi: float) -> float:
    """
    Signed lead angle (degrees) in the horizontal plane:
      + = aircraft heading is aimed AHEAD of the target's velocity vector (lead pursuit)
      0 = aimed directly at current target position (pure pursuit)
      - = aimed BEHIND the target's current position (lagging)
    """
    los = tgt_ned[:2] - ac_ned[:2]
    los_norm = float(np.linalg.norm(los))
    v_tgt_norm = float(np.linalg.norm(tgt_vel[:2]))
    if los_norm < 1e-3 or v_tgt_norm < 1e-3:
        return 0.0

    los_unit = los / los_norm
    ac_heading = np.array([math.cos(psi), math.sin(psi)])
    # Unsigned angle between aircraft nose and line-of-sight
    cos_ang = float(np.clip(np.dot(ac_heading, los_unit), -1.0, 1.0))
    angle_deg = math.degrees(math.acos(cos_ang))

    # Sign using 2D cross products: positive if aircraft heading is on the same side of LOS as target velocity
    cross_ac = los_unit[0] * ac_heading[1] - los_unit[1] * ac_heading[0]
    cross_tgt = los_unit[0] * tgt_vel[1] - los_unit[1] * tgt_vel[0]
    sign = 1.0 if (cross_ac * cross_tgt) >= 0.0 else -1.0
    return sign * angle_deg


def rollout_episode(policy: Callable[[np.ndarray], np.ndarray], seed: int, config: InterceptConfig) -> EpisodeTrace:
    env = InterceptEnv(config)
    obs, info = env.reset(seed=seed)

    init_ac = info["aircraft_ned_m"].copy()
    init_tgt = info["target_ned_m"].copy()
    init_v = info["target_vel_ned_m_s"].copy()
    tgt_speed = float(np.linalg.norm(init_v[:2]))

    # Tail-chase if target is moving generally away from initial aircraft-to-target vector
    los0 = init_tgt[:2] - init_ac[:2]
    is_tail_chase = float(np.dot(los0, init_v[:2])) > 0.0

    ac_hist = [init_ac]
    tgt_hist = [init_tgt]
    dist_hist = [float(info["distance_m"])]
    time_hist = [0.0]
    actions = []
    lead_angles = []
    airspeeds = [float(obs[7])]

    best_step_dist = float(info["distance_m"])
    cpa_offset = obs[10:13].copy()
    prev_v_dir = init_v[:2] / max(tgt_speed, 1e-6)
    turn_rates = []

    done = False
    while not done:
        action = np.asarray(policy(obs), dtype=np.float32)
        actions.append(action)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        d = float(info["distance_m"])
        ac_pos = info["aircraft_ned_m"].copy()
        tgt_pos = info["target_ned_m"].copy()
        tgt_vel = info["target_vel_ned_m_s"].copy()

        ac_hist.append(ac_pos)
        tgt_hist.append(tgt_pos)
        dist_hist.append(d)
        time_hist.append(float(info["sim_time_s"]))
        airspeeds.append(float(obs[7]))

        if d < best_step_dist:
            best_step_dist = d
            cpa_offset = obs[10:13].copy()

        if d > 50.0:
            psi = math.atan2(float(obs[2]), float(obs[3]))
            lead_angles.append(_compute_signed_lead_deg(ac_pos, tgt_pos, tgt_vel, psi))

        if tgt_speed > 1e-3:
            v_dir = tgt_vel[:2] / tgt_speed
            cross = float(np.clip(prev_v_dir[0] * v_dir[1] - prev_v_dir[1] * v_dir[0], -1.0, 1.0))
            turn_rates.append(math.degrees(math.asin(cross)) / config.agent_dt_s)
            prev_v_dir = v_dir

    env.close()

    act_arr = np.asarray(actions)
    smoothness = float(np.mean(np.abs(np.diff(act_arr, axis=0)))) if len(act_arr) > 1 else 0.0
    end_reason = str(info["end_reason"].value) if info["end_reason"] is not None else "timeout"
    success = bool(info["is_success"])

    return EpisodeTrace(
        seed=seed,
        success=success,
        end_reason=end_reason,
        tti_s=float(info["sim_time_s"]) if success else float("nan"),
        min_dist_m=float(info["min_distance_m"]),
        smoothness=smoothness,
        target_speed_m_s=tgt_speed,
        target_turn_deg_s=float(np.mean(turn_rates)) if turn_rates else 0.0,
        is_tail_chase=is_tail_chase,
        cpa_fwd_m=float(cpa_offset[0]),
        cpa_right_m=float(cpa_offset[1]),
        cpa_down_m=float(cpa_offset[2]),
        mean_lead_deg=float(np.mean(lead_angles)) if lead_angles else 0.0,
        min_airspeed_m_s=float(np.min(airspeeds)),
        ac_ned=np.asarray(ac_hist),
        tgt_ned=np.asarray(tgt_hist),
        distances_m=np.asarray(dist_hist),
        times_s=np.asarray(time_hist),
    )


def print_detailed_report(results: dict[str, list[EpisodeTrace]]) -> None:
    print("\n" + "=" * 96)
    print("1. OVERALL PERFORMANCE & MISS DISTRIBUTION (10.0m radius, moving & turning targets)")
    print("=" * 96)
    header = (
        f"{'Policy':<13} | {'SR':>5} | {'Hit/TO/Crash':^12} | {'TTI':>6} | "
        f"{'Miss Mean':>9} | {'Med (p50)':>9} | {'p90':>6} | {'Best':>6} | {'MinSpd':>6} | {'Smooth':>6}"
    )
    print(header)
    print("-" * 96)

    for name, traces in results.items():
        n = len(traces)
        hits = sum(t.success for t in traces)
        crashes = sum(t.end_reason == EndReason.CRASH.value for t in traces)
        timeouts = n - hits - crashes
        sr = hits / n

        ttis = [t.tti_s for t in traces if t.success]
        misses = [t.min_dist_m for t in traces if not t.success]
        tti_str = f"{np.mean(ttis):5.1f}s" if ttis else "  nan "

        if misses:
            m_mean = f"{np.mean(misses):8.1f}m"
            m_med = f"{np.median(misses):8.1f}m"
            m_p90 = f"{np.percentile(misses, 90):5.1f}m"
            m_best = f"{np.min(misses):5.1f}m"
        else:
            m_mean = m_med = m_p90 = m_best = "   0.0m"

        min_spd = float(np.mean([t.min_airspeed_m_s for t in traces]))
        smooth = float(np.mean([t.smoothness for t in traces]))
        counts = f"{hits}/{timeouts}/{crashes}"
        print(
            f"{name:<13} | {sr:5.2f} | {counts:^12} | {tti_str:>6} | "
            f"{m_mean:>9} | {m_med:>9} | {m_p90:>6} | {m_best:>6} | {min_spd:5.1f} | {smooth:6.3f}"
        )

    print("\n" + "=" * 96)
    print("2. REGIME BREAKDOWN (Where does Moving PPO win or struggle?)")
    print("=" * 96)
    regimes = [
        ("Slow target (10-15 m/s)", lambda t: t.target_speed_m_s < 15.0),
        ("Medium target (15-20 m/s)", lambda t: 15.0 <= t.target_speed_m_s < 20.0),
        ("Fast target (20-25 m/s)", lambda t: t.target_speed_m_s >= 20.0),
        ("Crossing / Head-on", lambda t: not t.is_tail_chase),
        ("Tail-chase (target fleeing)", lambda t: t.is_tail_chase),
        ("Sharp turn (|turn| > 1.5°/s)", lambda t: abs(t.target_turn_deg_s) > 1.5),
    ]
    print(f"{'Regime':<30} | {'N':>3} | {'PP SR (miss)':>14} | {'Moving PPO SR (miss)':>21} | {'PPO Lead°':>9}")
    print("-" * 96)
    pp_traces = results["pure_pursuit"]
    mp_traces = results["moving_ppo"]

    for label, pred in regimes:
        idx = [i for i, t in enumerate(mp_traces) if pred(t)]
        if not idx:
            continue
        pp_sub = [pp_traces[i] for i in idx]
        mp_sub = [mp_traces[i] for i in idx]
        pp_sr = np.mean([t.success for t in pp_sub])
        mp_sr = np.mean([t.success for t in mp_sub])
        pp_miss = np.mean([t.min_dist_m for t in pp_sub if not t.success]) if any(not t.success for t in pp_sub) else 0.0
        mp_miss = np.mean([t.min_dist_m for t in mp_sub if not t.success]) if any(not t.success for t in mp_sub) else 0.0
        lead = np.mean([t.mean_lead_deg for t in mp_sub])
        print(
            f"{label:<30} | {len(idx):>3} | {pp_sr:4.2f} ({pp_miss:5.1f}m) | "
            f"{mp_sr:6.2f} ({mp_miss:5.1f}m)      | {lead:+8.1f}°"
        )

    print("\n" + "=" * 96)
    print("3. CLOSEST-PASS (CPA) MISS ANATOMY FOR MOVING PPO")
    print("=" * 96)
    mp_fails = [t for t in mp_traces if not t.success]
    if mp_fails:
        lat_err = np.mean([abs(t.cpa_right_m) for t in mp_fails])
        vert_err = np.mean([abs(t.cpa_down_m) for t in mp_fails])
        fwd_err = np.mean([abs(t.cpa_fwd_m) for t in mp_fails])
        lead_hit = np.mean([t.mean_lead_deg for t in mp_traces if t.success]) if any(t.success for t in mp_traces) else 0.0
        lead_fail = np.mean([t.mean_lead_deg for t in mp_fails])
        print(f"Failed episodes ({len(mp_fails)}/{len(mp_traces)}):")
        print(f"  Mean |Lateral (Right)| error at CPA : {lat_err:5.1f} m")
        print(f"  Mean |Vertical (Down)| error at CPA : {vert_err:5.1f} m")
        print(f"  Mean |Longitudinal|    error at CPA : {fwd_err:5.1f} m")
        print(f"  Mean Lead Angle (Hits vs Fails)     : {lead_hit:+.1f}° (hits) vs {lead_fail:+.1f}° (fails)")
    else:
        print("Zero failures! All episodes intercepted inside 10.0 m.")


def save_plots(results: dict[str, list[EpisodeTrace]], out_dir: Path) -> None:
    out_dir.mkdir(exist_ok=True)
    mp_traces = results["moving_ppo"]
    pp_traces = results["pure_pursuit"]

    # Pick 4 informative scenarios automatically:
    # (1) Cleanest Hit, (2) Fastest Target, (3) Sharpest Turning Target, (4) Worst Miss
    hit_indices = [i for i, t in enumerate(mp_traces) if t.success]
    best_hit_idx = min(hit_indices, key=lambda i: mp_traces[i].min_dist_m) if hit_indices else 0
    fastest_idx = max(range(len(mp_traces)), key=lambda i: mp_traces[i].target_speed_m_s)
    sharpest_turn_idx = max(range(len(mp_traces)), key=lambda i: abs(mp_traces[i].target_turn_deg_s))
    worst_miss_idx = max(range(len(mp_traces)), key=lambda i: mp_traces[i].min_dist_m)

    chosen = [
        ("Cleanest Hit", best_hit_idx),
        ("Fastest Target", fastest_idx),
        ("Sharpest Turning Target", sharpest_turn_idx),
        ("Worst Miss (Failure Case)", worst_miss_idx),
    ]

    # --- Figure 1: 2x2 Top-Down Scenarios ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (label, idx) in zip(axes.flat, chosen):
        mp = mp_traces[idx]
        pp = pp_traces[idx]

        # Plot East (X) vs North (Y)
        ax.plot(mp.tgt_ned[:, 1], mp.tgt_ned[:, 0], "k--", lw=1.8, label="Target Path")
        ax.scatter(mp.tgt_ned[0, 1], mp.tgt_ned[0, 0], c="black", marker="s", s=45, zorder=5)
        ax.scatter(mp.tgt_ned[-1, 1], mp.tgt_ned[-1, 0], c="black", marker=">", s=55, zorder=5)

        ax.plot(pp.ac_ned[:, 1], pp.ac_ned[:, 0], color="#888888", lw=1.5, alpha=0.85,
                label=f"Pure Pursuit (min={pp.min_dist_m:.1f}m)")
        ax.plot(mp.ac_ned[:, 1], mp.ac_ned[:, 0], color="#1f77b4", lw=2.2,
                label=f"Moving PPO (min={mp.min_dist_m:.1f}m)")
        ax.scatter(mp.ac_ned[0, 1], mp.ac_ned[0, 0], c="#1f77b4", marker="^", s=60, zorder=5)

        # Mark Moving PPO's closest approach point
        cpa_step = int(np.argmin(mp.distances_m))
        ax.scatter(mp.ac_ned[cpa_step, 1], mp.ac_ned[cpa_step, 0], c="red", marker="x", s=70, linewidths=2, zorder=6, label="PPO CPA")

        status = "HIT" if mp.success else "MISS"
        chase_str = "tail-chase" if mp.is_tail_chase else "crossing"
        ax.set_title(
            f"{label} — Seed {mp.seed} [{status}]\n"
            f"v_tgt={mp.target_speed_m_s:.1f} m/s, turn={mp.target_turn_deg_s:+.1f}°/s ({chase_str}), lead={mp.mean_lead_deg:+.1f}°",
            fontsize=10,
        )
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("Moving-Target Interception Trajectories (Top-Down View)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "moving_scenarios_2x2.png", dpi=160)
    plt.close(fig)

    # --- Figure 2: 1x3 Diagnostic Dashboard ---
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))

    # Panel 1: Miss Distance vs Target Speed
    ax = axes[0]
    pp_speeds = [t.target_speed_m_s for t in pp_traces]
    pp_dists = [t.min_dist_m for t in pp_traces]
    mp_speeds = [t.target_speed_m_s for t in mp_traces]
    mp_dists = [t.min_dist_m for t in mp_traces]
    ax.scatter(pp_speeds, pp_dists, color="#888888", alpha=0.75, label="Pure Pursuit")
    ax.scatter(mp_speeds, mp_dists, color="#1f77b4", alpha=0.9, label="Moving PPO")
    ax.axhline(10.0, color="green", linestyle="--", lw=1.4, label="10.0m Hit Radius")
    ax.set_title("Closest Distance vs. Target Speed")
    ax.set_xlabel("Target Speed (m/s)")
    ax.set_ylabel("Min Distance (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    # Panel 2: CPA Bullseye (Horizontal Right vs Vertical Up error)
    ax = axes[1]
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(10.0 * np.cos(theta), 10.0 * np.sin(theta), "g--", lw=1.5, label="10m Hit Sphere")
    for t in mp_traces:
        c = "#2ca02c" if t.success else "#d62728"
        ax.scatter(t.cpa_right_m, -t.cpa_down_m, color=c, alpha=0.85, s=45)
    ax.axhline(0, color="k", lw=0.7, alpha=0.4)
    ax.axvline(0, color="k", lw=0.7, alpha=0.4)
    ax.set_title("Moving PPO CPA Bullseye (Green=Hit, Red=Miss)")
    ax.set_xlabel("Horizontal Offset at CPA: Right (m)")
    ax.set_ylabel("Vertical Offset at CPA: Up (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)

    # Panel 3: Distance-to-Target over Time for the 4 selected scenarios
    ax = axes[2]
    for label, idx in chosen:
        t = mp_traces[idx]
        ax.plot(t.times_s, t.distances_m, lw=1.8, label=f"Seed {t.seed} ({label.split()[0]}: {t.min_dist_m:.1f}m)")
    ax.axhline(10.0, color="green", linestyle="--", lw=1.2)
    ax.set_title("Closing Distance vs. Time (Moving PPO)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance to Target (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_dir / "moving_diagnostics.png", dpi=160)
    plt.close(fig)
    print(f"\nSaved plots to:\n  - {out_dir / 'moving_scenarios_2x2.png'}\n  - {out_dir / 'moving_diagnostics.png'}")


def main() -> None:
    seeds = range(20)
    policies = {
        "pure_pursuit": make_pure_pursuit(),
        "static_ppo": make_ppo_policy("models/ppo_intercept_10m_static.zip"),
        "moving_ppo": make_moving_ppo_policy("models/ppo_intercept_moving.zip"),
    }

    results: dict[str, list[EpisodeTrace]] = {}
    for name, pol in policies.items():
        print(f"Evaluating {name} across {len(seeds)} moving-target seeds...")
        results[name] = [rollout_episode(pol, s, MOVING_TARGET_CONFIG) for s in seeds]

    print_detailed_report(results)
    save_plots(results, Path("eval_plots"))


if __name__ == "__main__":
    main()