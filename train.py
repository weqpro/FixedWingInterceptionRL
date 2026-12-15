"""Train the PPO interception policies.

Stages (each one starts from the model of the previous stage):
  static    static target, 13D obs, from scratch, radius 50 -> 18 -> 10 m
            -> models/ppo_intercept_static.zip
  moving    moving target, 19D obs, warm start from static, radius 18 -> 10 m
            -> models/ppo_intercept_moving.zip
  wind      moving target in random wind/turbulence, fine-tuned from moving;
            half of the envs use fast, sharply turning targets; vertical shaping
            -> models/ppo_intercept_wind.zip
  vertical  optional polish of the moving model (stronger vertical shaping);
            overwrites models/ppo_intercept_moving.zip; not part of "all"
  finetune  fine-tune of the existing moving model: half of the envs fly only fast
            (18-25 m/s), sharply turning (1.5-3 deg/s) targets, vertical shaping;
            evaluated on the normal moving config; overwrites ppo_intercept_moving.zip
            only if it beats the starting weights
  all       static -> moving -> wind

Each stage keeps the weights with the best success rate on 50 fixed episodes
(evaluated every 100k steps) and also saves the last weights as *_last.zip.
Models that would be overwritten are first copied to models/backup/.

Usage:
  python train.py --stage finetune --n-envs 6
  python train.py --stage all --n-envs 6
  python train.py --stage wind --init models/backup/ppo_intercept_moving_XXXX.zip
  python train.py --stage all --steps-scale 0.01      # quick smoke test
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

from jsbsim_env.training import ALL_STAGES, STAGES, train_stage


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--stage", choices=[*STAGES, "all"], required=True)
    parser.add_argument(
        "--n-envs",
        type=int,
        default=min(6, os.cpu_count() or 4),
        help="parallel environments (default: physical cores, max 6)",
    )
    parser.add_argument(
        "--steps-scale",
        type=float,
        default=1.0,
        help="multiply every stage's step count (e.g. 0.01 for a smoke test)",
    )
    parser.add_argument(
        "--init",
        type=Path,
        default=None,
        help="model to start a single stage from (default: previous stage's output)",
    )
    args = parser.parse_args()

    if args.stage == "all" and args.init is not None:
        parser.error("--init works only with a single stage")

    stages = ALL_STAGES if args.stage == "all" else (args.stage,)
    t0 = time.time()
    for name in stages:
        train_stage(name, n_envs=args.n_envs, steps_scale=args.steps_scale, init_from=args.init)
    print(f"\nTotal time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
