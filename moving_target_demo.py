"""
Presentation & visual demo script for moving-target interception.
Compares Pure Pursuit vs. Moving PPO across 3 distinct scenarios and exports:
  1. eval_plots/demo_3d_scenarios.png      (3D flight paths + closing distance curves)
  2. eval_plots/demo_intercept_animation.gif (animated top-down pursuit comparison)

Safe to run while `train.py --stage moving` is still running (auto-falls back to latest checkpoint).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from jsbsim_env.envs.intercept import InterceptConfig, InterceptEnv
from jsbsim_env.policies import make_moving_ppo_policy, make_pure_pursuit
from jsbsim_env.scenarios import MOVING_TARGET_CONFIG


@dataclass
class DemoRollout:
    seed: int
    policy_name: str
    success: bool
    tti_s: float
    min_dist_m: float
    tgt_speed_m_s: float
    tgt_turn_deg_s: float
    is_tail_chase: bool
    ac_enu: np.ndarray        # (T, 3) -> [East, North, Altitude_m]
    tgt_enu: np.ndarray       # (T, 3) -> [East, North, Altitude_m]
    distances_m: np.ndarray   # (T,)
    times_s: np.ndarray       # (T,)


def _ned_to_enu_alt(ned: np.ndarray) -> np.ndarray:
    """Convert [North, East, Down] to [East, North, Altitude_up] in meters."""
    return np.array([ned[1], ned[0], -ned[2]], dtype=np.float64)


def resolve_model_path(explicit_path: str | None) -> Path:
    """Use models/ppo_intercept_moving.zip if ready, otherwise pick newest training checkpoint."""
    if explicit_path:
        return Path(explicit_path)

    final_path = Path("models/ppo_intercept_moving.zip")
    if final_path.exists():
        return final_path

    checkpoints = sorted(
        Path("models").glob("ppo_lead_*.zip"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if checkpoints:
        print(f"[Info] Final model still training; previewing latest checkpoint: {checkpoints[0]}")
        return checkpoints[0]

    raise FileNotFoundError("No moving PPO model or checkpoint found in models/ yet.")


def run_demo_episode(
    policy: Callable[[np.ndarray], np.ndarray],
    policy_name: str,
    seed: int,
    config: InterceptConfig,
) -> DemoRollout:
    env = InterceptEnv(config)
    obs, info = env.reset(seed=seed)

    init_ac = info["aircraft_ned_m"].copy()
    init_tgt = info["target_ned_m"].copy()
    init_v = info["target_vel_ned_m_s"].copy()
    tgt_speed = float(np.linalg.norm(init_v[:2]))
    is_tail_chase = float(np.dot(init_tgt[:2] - init_ac[:2], init_v[:2])) > 0.0

    ac_hist = [_ned_to_enu_alt(init_ac)]
    tgt_hist = [_ned_to_enu_alt(init_tgt)]
    dist_hist = [float(info["distance_m"])]
    time_hist = [0.0]

    prev_dir = init_v[:2] / max(tgt_speed, 1e-6)
    turn_rates = []
    done = False

    while not done:
        action = np.asarray(policy(obs), dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        ac_hist.append(_ned_to_enu_alt(info["aircraft_ned_m"]))
        tgt_hist.append(_ned_to_enu_alt(info["target_ned_m"]))
        dist_hist.append(float(info["distance_m"]))
        time_hist.append(float(info["sim_time_s"]))

        v_now = info["target_vel_ned_m_s"][:2]
        if tgt_speed > 1e-3:
            cur_dir = v_now / tgt_speed
            cross = float(np.clip(prev_dir[0] * cur_dir[1] - prev_dir[1] * cur_dir[0], -1.0, 1.0))
            turn_rates.append(np.degrees(np.arcsin(cross)) / config.agent_dt_s)
            prev_dir = cur_dir

    env.close()
    success = bool(info["is_success"])
    return DemoRollout(
        seed=seed,
        policy_name=policy_name,
        success=success,
        tti_s=float(info["sim_time_s"]) if success else float("nan"),
        min_dist_m=float(info["min_distance_m"]),
        tgt_speed_m_s=tgt_speed,
        tgt_turn_deg_s=float(np.mean(turn_rates)) if turn_rates else 0.0,
        is_tail_chase=is_tail_chase,
        ac_enu=np.asarray(ac_hist),
        tgt_enu=np.asarray(tgt_hist),
        distances_m=np.asarray(dist_hist),
        times_s=np.asarray(time_hist),
    )


def select_three_scenarios(
    ppo_runs: list[DemoRollout],
    pp_runs: list[DemoRollout],
    manual_seeds: list[int] | None,
) -> list[tuple[str, DemoRollout, DemoRollout]]:
    """Pick 3 distinct, visually compelling scenarios for the showcase."""
    by_seed_ppo = {r.seed: r for r in ppo_runs}
    by_seed_pp = {r.seed: r for r in pp_runs}

    if manual_seeds:
        chosen = []
        for idx, s in enumerate(manual_seeds[:3], start=1):
            chosen.append((f"Scenario {idx} (Seed {s})", by_seed_ppo[s], by_seed_pp[s]))
        return chosen

    used: set[int] = set()
    selected: list[tuple[str, DemoRollout, DemoRollout]] = []

    # 1. Crossing target where PPO beats Pure Pursuit
    crossing = sorted(
        ppo_runs,
        key=lambda r: (r.success, by_seed_pp[r.seed].min_dist_m - r.min_dist_m),
        reverse=True,
    )
    crossing_hits = [r for r in crossing if not r.is_tail_chase] or crossing
    s1 = crossing_hits[0]
    used.add(s1.seed)
    selected.append(("1. Crossing Lead Intercept", s1, by_seed_pp[s1.seed]))

    # 2. Sharpest evasive turn
    turning = sorted(
        [r for r in ppo_runs if r.seed not in used],
        key=lambda r: (r.success, abs(r.tgt_turn_deg_s)),
        reverse=True,
    )
    s2 = turning[0]
    used.add(s2.seed)
    selected.append(("2. Sharp Turning Target", s2, by_seed_pp[s2.seed]))

    # 3. Fastest target pursuit
    fastest = sorted(
        [r for r in ppo_runs if r.seed not in used],
        key=lambda r: (r.success, r.tgt_speed_m_s),
        reverse=True,
    )
    s3 = fastest[0]
    used.add(s3.seed)
    selected.append(("3. High-Speed Target", s3, by_seed_pp[s3.seed]))

    return selected


def plot_3d_showcase(
    scenarios: list[tuple[str, DemoRollout, DemoRollout]],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(16, 9))

    for col, (title, ppo_r, pp_r) in enumerate(scenarios):
        # --- Top Row: 3D Trajectory (East, North, Altitude) ---
        ax3d = fig.add_subplot(2, 3, col + 1, projection="3d")

        # Target path
        ax3d.plot(
            ppo_r.tgt_enu[:, 0], ppo_r.tgt_enu[:, 1], ppo_r.tgt_enu[:, 2],
            "k--", lw=1.8, label="Target Path"
        )
        ax3d.scatter(
            ppo_r.tgt_enu[0, 0], ppo_r.tgt_enu[0, 1], ppo_r.tgt_enu[0, 2],
            c="black", marker="s", s=35
        )
        ax3d.scatter(
            ppo_r.tgt_enu[-1, 0], ppo_r.tgt_enu[-1, 1], ppo_r.tgt_enu[-1, 2],
            c="crimson", marker="*", s=110, label="Target End / Hit"
        )

        # Pure Pursuit path
        ax3d.plot(
            pp_r.ac_enu[:, 0], pp_r.ac_enu[:, 1], pp_r.ac_enu[:, 2],
            color="#888888", lw=1.4, alpha=0.8,
            label=f"Pure Pursuit ({pp_r.min_dist_m:.1f}m)"
        )

        # Moving PPO path
        ax3d.plot(
            ppo_r.ac_enu[:, 0], ppo_r.ac_enu[:, 1], ppo_r.ac_enu[:, 2],
            color="#1f77b4", lw=2.4,
            label=f"Moving PPO ({ppo_r.min_dist_m:.1f}m)"
        )
        ax3d.scatter(
            ppo_r.ac_enu[0, 0], ppo_r.ac_enu[0, 1], ppo_r.ac_enu[0, 2],
            c="#1f77b4", marker="^", s=50
        )

        status = f"HIT in {ppo_r.tti_s:.1f}s" if ppo_r.success else f"MISS ({ppo_r.min_dist_m:.1f}m)"
        ax3d.set_title(
            f"{title}\nSeed {ppo_r.seed} | v={ppo_r.tgt_speed_m_s:.1f} m/s, turn={ppo_r.tgt_turn_deg_s:+.1f}°/s\nPPO: {status}",
            fontsize=9.5,
            fontweight="bold",
        )
        ax3d.set_xlabel("East (m)", fontsize=8)
        ax3d.set_ylabel("North (m)", fontsize=8)
        ax3d.set_zlabel("Alt (m)", fontsize=8)
        ax3d.tick_params(labelsize=7)
        ax3d.view_init(elev=24, azim=-55)
        ax3d.legend(fontsize=7.5, loc="upper left")

        # --- Bottom Row: Closing Distance vs Time ---
        ax2d = fig.add_subplot(2, 3, col + 4)
        ax2d.plot(pp_r.times_s, pp_r.distances_m, color="#888888", lw=1.6, label="Pure Pursuit")
        ax2d.plot(ppo_r.times_s, ppo_r.distances_m, color="#1f77b4", lw=2.3, label="Moving PPO")
        ax2d.axhline(10.0, color="#2ca02c", linestyle="--", lw=1.4, label="10.0m Hit Radius")
        ax2d.set_xlabel("Flight Time (s)", fontsize=9)
        ax2d.set_ylabel("Distance to Target (m)", fontsize=9)
        ax2d.set_ylim(bottom=0)
        ax2d.grid(True, alpha=0.3)
        ax2d.legend(fontsize=8, loc="upper right")

    fig.suptitle(
        "Fixed-Wing Moving-Target Interception: Pure Pursuit vs. Moving PPO (10.0m Radius)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    print(f"Saved 3D multi-scenario figure -> {out_path}")


def save_pursuit_animation(
    ppo_r: DemoRollout,
    pp_r: DemoRollout,
    out_path: Path,
    stride: int = 3,
) -> None:
    """Create a top-down animated GIF comparing Moving PPO and Pure Pursuit side-by-side."""
    max_len = max(len(ppo_r.ac_enu), len(pp_r.ac_enu))
    frame_indices = list(range(0, max_len, stride))
    if frame_indices[-1] != max_len - 1:
        frame_indices.append(max_len - 1)

    all_e = np.concatenate([ppo_r.ac_enu[:, 0], pp_r.ac_enu[:, 0], ppo_r.tgt_enu[:, 0]])
    all_n = np.concatenate([ppo_r.ac_enu[:, 1], pp_r.ac_enu[:, 1], ppo_r.tgt_enu[:, 1]])
    pad = 120.0

    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ax.set_xlim(float(all_e.min()) - pad, float(all_e.max()) + pad)
    ax.set_ylim(float(all_n.min()) - pad, float(all_n.max()) + pad)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")

    (tgt_line,) = ax.plot([], [], "k--", lw=1.6, label="Target")
    (pp_line,) = ax.plot([], [], color="#888888", lw=1.6, alpha=0.85, label="Pure Pursuit")
    (ppo_line,) = ax.plot([], [], color="#1f77b4", lw=2.3, label="Moving PPO")

    (tgt_dot,) = ax.plot([], [], "ks", markersize=7)
    (pp_dot,) = ax.plot([], [], marker="o", color="#888888", markersize=6)
    (ppo_dot,) = ax.plot([], [], marker="^", color="#1f77b4", markersize=8)

    hud = ax.text(
        0.02, 0.97, "", transform=ax.transAxes, va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", alpha=0.88, edgecolor="#cccccc"),
    )
    ax.legend(loc="lower right", fontsize=8.5)
    ax.set_title(
        f"Live Pursuit Replay — Seed {ppo_r.seed} (v_tgt={ppo_r.tgt_speed_m_s:.1f} m/s, turn={ppo_r.tgt_turn_deg_s:+.1f}°/s)",
        fontsize=10.5,
        fontweight="bold",
    )

    def update(step_idx: int):
        i_ppo = min(step_idx, len(ppo_r.ac_enu) - 1)
        i_pp = min(step_idx, len(pp_r.ac_enu) - 1)
        i_tgt = min(step_idx, len(ppo_r.tgt_enu) - 1)

        tgt_line.set_data(ppo_r.tgt_enu[: i_tgt + 1, 0], ppo_r.tgt_enu[: i_tgt + 1, 1])
        pp_line.set_data(pp_r.ac_enu[: i_pp + 1, 0], pp_r.ac_enu[: i_pp + 1, 1])
        ppo_line.set_data(ppo_r.ac_enu[: i_ppo + 1, 0], ppo_r.ac_enu[: i_ppo + 1, 1])

        tgt_dot.set_data([ppo_r.tgt_enu[i_tgt, 0]], [ppo_r.tgt_enu[i_tgt, 1]])
        pp_dot.set_data([pp_r.ac_enu[i_pp, 0]], [pp_r.ac_enu[i_pp, 1]])
        ppo_dot.set_data([ppo_r.ac_enu[i_ppo, 0]], [ppo_r.ac_enu[i_ppo, 1]])

        t_now = ppo_r.times_s[i_ppo]
        d_ppo = ppo_r.distances_m[i_ppo]
        d_pp = pp_r.distances_m[i_pp]
        hit_banner = "  [INTERCEPTED < 10m!]" if (ppo_r.success and i_ppo == len(ppo_r.ac_enu) - 1) else ""
        hud.set_text(
            f"t = {t_now:4.1f} s{hit_banner}\n"
            f"Moving PPO dist : {d_ppo:6.1f} m\n"
            f"Pure Pursuit dist: {d_pp:6.1f} m"
        )
        return tgt_line, pp_line, ppo_line, tgt_dot, pp_dot, ppo_dot, hud

    anim = animation.FuncAnimation(fig, update, frames=frame_indices, interval=55, blit=True)
    anim.save(out_path, writer=animation.PillowWriter(fps=18))
    plt.close(fig)
    print(f"Saved animated GIF replay      -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize moving-target interception scenarios.")
    parser.add_argument("--model", type=str, default=None, help="Path to moving PPO .zip model")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Optional 3 seed IDs to plot")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    ppo_policy = make_moving_ppo_policy(model_path)
    pp_policy = make_pure_pursuit()

    scan_seeds = args.seeds if args.seeds else list(range(20))
    print(f"Running demo rollouts across {len(scan_seeds)} seeds using {model_path}...")

    ppo_runs = [run_demo_episode(ppo_policy, "Moving PPO", s, MOVING_TARGET_CONFIG) for s in scan_seeds]
    pp_runs = [run_demo_episode(pp_policy, "Pure Pursuit", s, MOVING_TARGET_CONFIG) for s in scan_seeds]

    scenarios = select_three_scenarios(ppo_runs, pp_runs, args.seeds)
    for label, ppo_r, pp_r in scenarios:
        print(
            f"  {label:<28} | Seed {ppo_r.seed:2d} | "
            f"PPO min={ppo_r.min_dist_m:5.1f}m ({'HIT' if ppo_r.success else 'MISS'}) vs "
            f"PP min={pp_r.min_dist_m:5.1f}m ({'HIT' if pp_r.success else 'MISS'})"
        )

    out_dir = Path("eval_plots")
    out_dir.mkdir(exist_ok=True)
    plot_3d_showcase(scenarios, out_dir / "demo_3d_scenarios.png")

    # Animate the best scenario (first selected)
    _, best_ppo, best_pp = scenarios[0]
    save_pursuit_animation(best_ppo, best_pp, out_dir / "demo_intercept_animation.gif")


if __name__ == "__main__":
    main()