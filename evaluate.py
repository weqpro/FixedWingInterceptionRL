"""Evaluate the trained policies and save the report plots.

Modes:
  wind    Main benchmark: 4 policies x 4 wind regimes.
          -> eval_plots/wind_adaptation_benchmark.png
  moving  Moving-target diagnostics (no wind): Pure Pursuit vs. moving-target PPO.
          -> eval_plots/moving_scenarios_2x2.png, eval_plots/moving_diagnostics.png

Usage:
  python evaluate.py --mode wind --seeds 200
  python evaluate.py --mode moving --seeds 200
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from jsbsim_env.evaluate import EpisodeResult, evaluate_policy, summarize
from jsbsim_env.policies import (
    MOVING_MODEL,
    WIND_MODEL,
    make_adaptive_ppo_policy,
    make_moving_ppo_policy,
    make_pure_pursuit,
)
from jsbsim_env.scenarios import MOVING_TARGET_CONFIG, WIND_SCENARIOS, WIND_SHORT_LABELS

OUT_DIR = Path("eval_plots")
HIT_RADIUS_M = MOVING_TARGET_CONFIG.success_radius_m


def _fmt(value: float, unit: str = "m", width: int = 6, digits: int = 1) -> str:
    return (
        f"{'nan':>{width}}" if math.isnan(value) else f"{value:{width - len(unit)}.{digits}f}{unit}"
    )


# ---------------------------------------------------------------------------
# Wind benchmark
# ---------------------------------------------------------------------------

WIND_POLICIES = {
    "Pure Pursuit": make_pure_pursuit,
    "Frozen Moving PPO": lambda: make_moving_ppo_policy(MOVING_MODEL),
    "Moving PPO + Adapt": lambda: make_adaptive_ppo_policy(MOVING_MODEL),
    "LOTF Wind PPO+Adapt": lambda: make_adaptive_ppo_policy(WIND_MODEL),
}


def run_wind(seeds: list[int]) -> dict[str, dict[str, dict]]:
    """Return ``{scenario: {policy: summary}}``."""
    results: dict[str, dict[str, dict]] = {}
    for scen_name, cfg in WIND_SCENARIOS.items():
        results[scen_name] = {}
        for pol_name, factory in WIND_POLICIES.items():
            print(f"  {scen_name:<33} {pol_name}")
            results[scen_name][pol_name] = summarize(evaluate_policy(factory(), seeds, cfg))
    return results


def report_wind(results: dict[str, dict[str, dict]], n_seeds: int) -> None:
    width = 112
    print("\n" + "=" * width)
    print(
        f"WIND DISTURBANCES & ONLINE ADAPTATION BENCHMARK "
        f"({HIT_RADIUS_M:.1f} m radius, {n_seeds} seeds/regime)"
    )
    print("=" * width)
    print(
        f"{'Wind Regime':<33} | {'Policy':<20} | {'SR':>5} | {'95% CI':^11} | {'Hit/Crash':>9} | "
        f"{'Miss Mean':>9} | {'p50':>6} | {'p90':>6} | {'TTI':>6}"
    )
    print("-" * width)
    for scen_name, pol_map in results.items():
        for i, (pol_name, m) in enumerate(pol_map.items()):
            lo, hi = m["sr_ci"]
            print(
                f"{scen_name if i == 0 else '':<33} | {pol_name:<20} | {m['sr']:5.2f} | "
                f"{lo:4.2f}-{hi:4.2f}  | {m['hits']:>4d}/{m['crashes']:<4d} | "
                f"{_fmt(m['miss_all']['mean'], width=9)} | {_fmt(m['miss_all']['p50'])} | "
                f"{_fmt(m['miss_all']['p90'])} | {_fmt(m['tti_mean_s'], 's')}"
            )
        print("-" * width)


def plot_wind(results: dict[str, dict[str, dict]], n_seeds: int) -> Path:
    scenarios = list(results)
    pol_names = list(results[scenarios[0]])
    palette = ["#8c8c8c", "#2b7bba", "#ff7f0e", "#2ca02c"]
    x = np.arange(len(scenarios))
    width = 0.80 / len(pol_names)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2))
    for idx, pol in enumerate(pol_names):
        offset = (idx - (len(pol_names) - 1) / 2.0) * width
        color = palette[idx % len(palette)]
        srs = np.array([results[s][pol]["sr"] * 100.0 for s in scenarios])
        ci = np.array([results[s][pol]["sr_ci"] for s in scenarios]) * 100.0
        yerr = np.vstack([srs - ci[:, 0], ci[:, 1] - srs])
        misses = [results[s][pol]["miss_all"]["p50"] for s in scenarios]

        bars1 = ax1.bar(x + offset, srs, width, label=pol, color=color)
        ax1.errorbar(
            x + offset, srs, yerr=yerr, fmt="none", ecolor="black", elinewidth=0.8, capsize=2
        )
        bars2 = ax2.bar(x + offset, misses, width, label=pol, color=color)

        for bar, val, top in zip(bars1, srs, ci[:, 1], strict=True):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                top + 1.5,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="bold",
            )
        for bar, val in zip(bars2, misses, strict=True):
            ax2.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + 0.5,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    ax1.set_title(f"Success Rate (%) Across Wind Regimes ({n_seeds} seeds, 95% CI)")
    ax1.set_ylabel("Success Rate (%)")
    ax1.set_ylim(0, 110)

    max_miss = max(results[s][p]["miss_all"]["p50"] for s in scenarios for p in pol_names)
    ax2.set_title("Median Closest Approach Miss (Lower is Better)")
    ax2.set_ylabel("Median Miss Distance (m)")
    ax2.set_ylim(0, max(32.0, max_miss * 1.18))
    ax2.axhline(
        HIT_RADIUS_M,
        color="green",
        linestyle="--",
        linewidth=1.2,
        label=f"{HIT_RADIUS_M:.1f}m Hit Radius",
    )

    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(WIND_SHORT_LABELS)
        ax.grid(axis="y", alpha=0.3)

    # One shared legend below the plots, so it never covers the bar labels
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), frameon=False)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = OUT_DIR / "wind_adaptation_benchmark.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Moving-target diagnostics
# ---------------------------------------------------------------------------

PP_NAME, PPO_NAME = "Pure Pursuit", "Moving PPO"
MOVING_POLICIES = {
    PP_NAME: make_pure_pursuit,
    PPO_NAME: lambda: make_moving_ppo_policy(MOVING_MODEL),
}


def run_moving(seeds: list[int]) -> dict[str, list[EpisodeResult]]:
    results = {}
    for name, factory in MOVING_POLICIES.items():
        print(f"  {name}")
        results[name] = evaluate_policy(factory(), seeds, MOVING_TARGET_CONFIG)
    return results


def _mean_miss_of_fails(episodes: list[EpisodeResult]) -> float:
    fails = [e.min_distance_m for e in episodes if not e.success]
    return float(np.mean(fails)) if fails else 0.0


def report_moving(results: dict[str, list[EpisodeResult]]) -> None:
    width = 110
    print("\n" + "=" * width)
    print(
        f"1. OVERALL PERFORMANCE & MISS DISTRIBUTION "
        f"({HIT_RADIUS_M:.1f} m radius, moving & turning targets)"
    )
    print("   (miss statistics over failed episodes only)")
    print("=" * width)
    print(
        f"{'Policy':<13} | {'SR':>5} | {'95% CI':^11} | {'Hit/TO/Crash':^12} | {'TTI':>6} | "
        f"{'Miss Mean':>9} | {'p50':>6} | {'p90':>6} | {'Best':>6} | {'MinSpd':>6} | {'Smooth':>6}"
    )
    print("-" * width)
    for name, episodes in results.items():
        m = summarize(episodes)
        lo, hi = m["sr_ci"]
        f = m["miss_fail"]
        counts = f"{m['hits']}/{m['timeouts']}/{m['crashes']}"
        print(
            f"{name:<13} | {m['sr']:5.2f} | {lo:4.2f}-{hi:4.2f}  | {counts:^12} | "
            f"{_fmt(m['tti_mean_s'], 's')} | {_fmt(f['mean'], width=9)} | {_fmt(f['p50'])} | "
            f"{_fmt(f['p90'])} | {_fmt(f['best'])} | {m['min_airspeed_mean_m_s']:6.1f} | "
            f"{m['smoothness']:6.3f}"
        )

    print("\n" + "=" * width)
    print(f"2. REGIME BREAKDOWN (Where does {PPO_NAME} win or struggle?)")
    print("=" * width)
    regimes = [
        ("Slow target (10-15 m/s)", lambda e: e.target_speed_m_s < 15.0),
        ("Medium target (15-20 m/s)", lambda e: 15.0 <= e.target_speed_m_s < 20.0),
        ("Fast target (20-25 m/s)", lambda e: e.target_speed_m_s >= 20.0),
        ("Crossing / Head-on", lambda e: not e.is_tail_chase),
        ("Tail-chase (target fleeing)", lambda e: e.is_tail_chase),
        ("Sharp turn (|turn| > 1.5°/s)", lambda e: abs(e.target_turn_deg_s) > 1.5),
    ]
    print(
        f"{'Regime':<30} | {'N':>4} | {'PP SR (miss)':>14} | "
        f"{'PPO SR (miss)':>14} | {'PPO Lead°':>9}"
    )
    print("-" * width)
    pp, ppo = results[PP_NAME], results[PPO_NAME]
    for label, pred in regimes:
        idx = [i for i, e in enumerate(ppo) if pred(e)]  # same seeds -> same scenarios
        if not idx:
            continue
        pp_sub, ppo_sub = [pp[i] for i in idx], [ppo[i] for i in idx]
        pp_sr, ppo_sr = np.mean([e.success for e in pp_sub]), np.mean([e.success for e in ppo_sub])
        print(
            f"{label:<30} | {len(idx):>4} | "
            f"{pp_sr:4.2f} ({_mean_miss_of_fails(pp_sub):5.1f}m) | "
            f"{ppo_sr:4.2f} ({_mean_miss_of_fails(ppo_sub):5.1f}m) | "
            f"{np.mean([e.mean_lead_deg for e in ppo_sub]):+8.1f}°"
        )

    print("\n" + "=" * width)
    print(f"3. CLOSEST-PASS (CPA) MISS ANATOMY FOR {PPO_NAME.upper()}")
    print("=" * width)
    fails = [e for e in ppo if not e.success]
    if not fails:
        print(f"Zero failures! All episodes intercepted inside {HIT_RADIUS_M:.1f} m.")
        return
    hits = [e for e in ppo if e.success]
    cpa = np.abs(np.array([e.cpa_body_m for e in fails]))
    lead_hit = np.mean([e.mean_lead_deg for e in hits]) if hits else 0.0
    lead_fail = np.mean([e.mean_lead_deg for e in fails])
    print(f"Failed episodes ({len(fails)}/{len(ppo)}):")
    print(f"  Mean |Lateral (Right)| error at CPA : {cpa[:, 1].mean():5.1f} m")
    print(f"  Mean |Vertical (Down)| error at CPA : {cpa[:, 2].mean():5.1f} m")
    print(f"  Mean |Longitudinal|    error at CPA : {cpa[:, 0].mean():5.1f} m")
    print(
        f"  Mean Lead Angle (Hits vs Fails)     : "
        f"{lead_hit:+.1f}° (hits) vs {lead_fail:+.1f}° (fails)"
    )


def plot_moving(results: dict[str, list[EpisodeResult]]) -> list[Path]:
    pp, ppo = results[PP_NAME], results[PPO_NAME]
    n = len(ppo)

    # Four informative scenarios: cleanest hit, fastest target, sharpest turn, worst miss
    hit_idx = [i for i, e in enumerate(ppo) if e.success]
    chosen = [
        ("Cleanest Hit", min(hit_idx, key=lambda i: ppo[i].min_distance_m) if hit_idx else 0),
        ("Fastest Target", max(range(n), key=lambda i: ppo[i].target_speed_m_s)),
        ("Sharpest Turning Target", max(range(n), key=lambda i: abs(ppo[i].target_turn_deg_s))),
        ("Worst Miss (Failure Case)", max(range(n), key=lambda i: ppo[i].min_distance_m)),
    ]

    # Figure 1: 2x2 top-down trajectories (East on x, North on y)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    for ax, (label, i) in zip(axes.flat, chosen, strict=True):
        mp, p = ppo[i], pp[i]
        ax.plot(mp.target_ned[:, 1], mp.target_ned[:, 0], "k--", lw=1.8, label="Target Path")
        ax.scatter(mp.target_ned[0, 1], mp.target_ned[0, 0], c="black", marker="s", s=45, zorder=5)
        ax.scatter(
            mp.target_ned[-1, 1], mp.target_ned[-1, 0], c="black", marker=">", s=55, zorder=5
        )
        ax.plot(
            p.aircraft_ned[:, 1],
            p.aircraft_ned[:, 0],
            color="#888888",
            lw=1.5,
            alpha=0.85,
            label=f"{PP_NAME} (min={p.min_distance_m:.1f}m)",
        )
        ax.plot(
            mp.aircraft_ned[:, 1],
            mp.aircraft_ned[:, 0],
            color="#1f77b4",
            lw=2.2,
            label=f"{PPO_NAME} (min={mp.min_distance_m:.1f}m)",
        )
        ax.scatter(
            mp.aircraft_ned[0, 1], mp.aircraft_ned[0, 0], c="#1f77b4", marker="^", s=60, zorder=5
        )
        k = int(np.argmin(mp.distances_m))
        ax.scatter(
            mp.aircraft_ned[k, 1],
            mp.aircraft_ned[k, 0],
            c="red",
            marker="x",
            s=70,
            linewidths=2,
            zorder=6,
            label="PPO CPA",
        )
        status = "HIT" if mp.success else "MISS"
        chase = "tail-chase" if mp.is_tail_chase else "crossing"
        ax.set_title(
            f"{label} — Seed {mp.seed} [{status}]\n"
            f"v_tgt={mp.target_speed_m_s:.1f} m/s, turn={mp.target_turn_deg_s:+.1f}°/s ({chase}), "
            f"lead={mp.mean_lead_deg:+.1f}°",
            fontsize=10,
        )
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    fig.suptitle(
        "Moving-Target Interception Trajectories (Top-Down View)", fontsize=13, fontweight="bold"
    )
    fig.tight_layout()
    path1 = OUT_DIR / "moving_scenarios_2x2.png"
    fig.savefig(path1, dpi=160)
    plt.close(fig)

    # Figure 2: miss vs. target speed, CPA bullseye, distance over time
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    ax = axes[0]
    ax.scatter(
        [e.target_speed_m_s for e in pp],
        [e.min_distance_m for e in pp],
        color="#888888",
        alpha=0.75,
        label=PP_NAME,
    )
    ax.scatter(
        [e.target_speed_m_s for e in ppo],
        [e.min_distance_m for e in ppo],
        color="#1f77b4",
        alpha=0.9,
        label=PPO_NAME,
    )
    ax.axhline(
        HIT_RADIUS_M, color="green", linestyle="--", lw=1.4, label=f"{HIT_RADIUS_M:.1f}m Hit Radius"
    )
    ax.set_title("Closest Distance vs. Target Speed")
    ax.set_xlabel("Target Speed (m/s)")
    ax.set_ylabel("Min Distance (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    theta = np.linspace(0, 2 * np.pi, 200)
    ax.plot(HIT_RADIUS_M * np.cos(theta), HIT_RADIUS_M * np.sin(theta), "g--", lw=1.5)
    for e in ppo:
        ax.scatter(
            e.cpa_body_m[1],
            -e.cpa_body_m[2],
            color="#2ca02c" if e.success else "#d62728",
            alpha=0.85,
            s=45,
        )
    ax.axhline(0, color="k", lw=0.7, alpha=0.4)
    ax.axvline(0, color="k", lw=0.7, alpha=0.4)
    ax.set_title(f"{PPO_NAME} CPA Bullseye (Green=Hit, Red=Miss)")
    ax.set_xlabel("Horizontal Offset at CPA: Right (m)")
    ax.set_ylabel("Vertical Offset at CPA: Up (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, alpha=0.3)

    ax = axes[2]
    for label, i in chosen:
        e = ppo[i]
        ax.plot(
            e.times_s,
            e.distances_m,
            lw=1.8,
            label=f"Seed {e.seed} ({label.split()[0]}: {e.min_distance_m:.1f}m)",
        )
    ax.axhline(HIT_RADIUS_M, color="green", linestyle="--", lw=1.2)
    ax.set_title(f"Closing Distance vs. Time ({PPO_NAME})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance to Target (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    path2 = OUT_DIR / "moving_diagnostics.png"
    fig.savefig(path2, dpi=160)
    plt.close(fig)
    return [path1, path2]


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--mode", choices=["wind", "moving"], required=True)
    parser.add_argument(
        "--seeds", type=int, default=20, help="episodes per policy (and per regime)"
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=None,
        help="first seed (default: 200 for wind, 0 for moving)",
    )
    args = parser.parse_args()

    base = args.base_seed if args.base_seed is not None else (200 if args.mode == "wind" else 0)
    seeds = list(range(base, base + args.seeds))
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Evaluating ({args.mode}, seeds {seeds[0]}..{seeds[-1]}):")

    if args.mode == "wind":
        results = run_wind(seeds)
        report_wind(results, len(seeds))
        paths = [plot_wind(results, len(seeds))]
    else:
        results = run_moving(seeds)
        report_moving(results)
        paths = plot_moving(results)

    print("\nSaved plots:\n" + "\n".join(f"  - {p}" for p in paths))


if __name__ == "__main__":
    main()
