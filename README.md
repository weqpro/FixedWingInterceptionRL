# Fixed-Wing Interception RL

**Teaching a fixed-wing aircraft to catch a moving target with reinforcement learning**

A reinforcement learning pipeline built on the [JSBSim](https://github.com/JSBSim-Team/jsbsim) flight dynamics engine. A Cessna 172 has to fly into a 10 m sphere around a target that keeps moving and turning, in calm air and in wind of growing strength. The pilot is a PPO policy that controls all four main controls of the aircraft. On top of it runs a rule-based online adaptation layer.

> Semester project for the *Artificial Intelligence* course, Faculty of Applied Sciences, Ukrainian Catholic University (2026).

![Interception demo](eval_plots/demo_intercept_animation.gif)

---

## Contents

- [Motivation](#motivation)
- [Results](#results)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Environment](#environment)
- [Policies](#policies)
- [Training](#training)
- [Evaluation](#evaluation)
- [Limitations](#limitations)
- [Project structure](#project-structure)
- [Team](#team)
- [References](#references)

---

## Motivation

Intercepting a target with a fixed-wing aircraft is a hard continuous-control problem. The plane cannot hover or stop. It turns by banking, loses speed in tight turns, and wind keeps pushing it off its path. Its control axes are coupled, and it can stall.

The idea comes from *Learning on the Fly* \[1\], where a quadrotor controller keeps adapting during flight. We moved this setup to:

- **a different platform:** a fixed-wing aircraft instead of a quadrotor;
- **a different task:** intercepting a moving target instead of tracking a trajectory;
- **a different simulator:** JSBSim.

JSBSim is not differentiable, so the gradient-based adaptation from \[1\] could not be used here. Our adaptation is rule-based and sits on top of a frozen policy (see [Online adaptation](#online-adaptation)).

## Results

Four policies, four wind regimes, the same 200 episodes per regime. The target always moves at 10 to 25 m/s and turns at up to 3°/s. A hit is a pass within 10 m.

![Wind benchmark](eval_plots/wind_adaptation_benchmark.png)

| Wind regime | Policy | Success rate (95% CI) | Hits / crashes | Closest pass, m (mean / median / p90) | Time to intercept |
| --- | --- | --- | --- | --- | --- |
| Calm | Pure Pursuit | 0.15 (0.11–0.21) | 30 / 0 | 36.9 / 30.0 / 73.7 | 30.9 s |
| | Moving PPO (frozen) | 0.93 (0.88–0.95) | 185 / 0 | 9.9 / 9.9 / 10.0 | 29.1 s |
| | Moving PPO + adapt | 0.94 (0.89–0.96) | 187 / 0 | 9.9 / 9.9 / 10.0 | 29.0 s |
| | **Wind PPO + adapt** | **0.96** (0.93–0.98) | 193 / 0 | 10.0 / 9.9 / 10.0 | 28.8 s |
| Moderate crosswind, 8 m/s | Pure Pursuit | 0.21 (0.16–0.28) | 43 / 0 | 35.6 / 26.8 / 78.7 | 32.6 s |
| | Moving PPO (frozen) | 0.89 (0.83–0.92) | 177 / 0 | 11.5 / 9.9 / 10.2 | 28.6 s |
| | Moving PPO + adapt | 0.89 (0.83–0.92) | 177 / 0 | 11.5 / 9.9 / 10.2 | 28.6 s |
| | **Wind PPO + adapt** | **0.93** (0.89–0.96) | 186 / 0 | 11.0 / 9.9 / 10.0 | 29.3 s |
| Strong wind + draft, 14 m/s | Pure Pursuit | 0.30 (0.25–0.37) | 61 / 0 | 35.0 / 21.6 / 75.0 | 36.3 s |
| | Moving PPO (frozen) | 0.71 (0.65–0.77) | 143 / 0 | 28.8 / 9.9 / 31.9 | 27.5 s |
| | Moving PPO + adapt | 0.72 (0.65–0.78) | 144 / 0 | 28.6 / 9.9 / 31.3 | 27.4 s |
| | **Wind PPO + adapt** | **0.79** (0.73–0.84) | 158 / 0 | 26.5 / 9.9 / 24.1 | 27.9 s |
| Gusty turbulence, 12 ± 3.5 m/s | Pure Pursuit | 0.28 (0.23–0.35) | 57 / 0 | 33.3 / 21.9 / 69.5 | 34.3 s |
| | Moving PPO (frozen) | 0.72 (0.66–0.78) | 145 / 0 | 21.8 / 9.9 / 20.8 | 27.9 s |
| | Moving PPO + adapt | 0.72 (0.66–0.78) | 145 / 0 | 21.7 / 9.9 / 21.0 | 27.9 s |
| | **Wind PPO + adapt** | **0.80** (0.73–0.85) | 159 / 0 | 20.3 / 9.9 / 16.3 | 29.2 s |

*Wind PPO + adapt* is the final model (labelled "LOTF Wind PPO+Adapt" in the plots and the demo). *Moving PPO* was trained without wind. Closest pass is taken over all episodes, so its median sits at the hit radius for every PPO policy.

What the numbers say:

- **PPO beats Pure Pursuit by a wide margin** in every regime: 0.79 to 0.96 against 0.15 to 0.30.
- **No policy ever crashes.** Every failure is a timeout after a pass that missed the sphere.
- **Training in wind is what helps in wind.** In strong wind and gusts the wind-trained model is 7 to 8 points ahead of the model trained without wind.
- **The rule-based adaptation adds almost nothing.** On the same model it changes the success rate by at most one point.

### Where the moving-target PPO struggles

No wind, 200 episodes, Moving PPO against Pure Pursuit. Miss distances are over failed episodes only.

| Target | Episodes | Pure Pursuit SR (miss) | Moving PPO SR (miss) | PPO lead angle |
| --- | --- | --- | --- | --- |
| Slow, 10–15 m/s | 59 | 0.10 (38.5 m) | 1.00 (–) | +3.3° |
| Medium, 15–20 m/s | 62 | 0.24 (45.6 m) | 0.97 (10.9 m) | +4.5° |
| Fast, 20–25 m/s | 79 | 0.20 (47.1 m) | 0.87 (20.2 m) | +7.3° |
| Crossing / head-on | 105 | 0.16 (48.2 m) | 0.97 (12.1 m) | +4.9° |
| Tail chase (target fleeing) | 95 | 0.21 (38.8 m) | 0.91 (20.8 m) | +5.6° |
| Sharp turn, > 1.5°/s | 93 | 0.14 (43.6 m) | 0.90 (11.1 m) | +5.7° |

Overall: Moving PPO 0.94 (188 hits, 12 timeouts), Pure Pursuit 0.18. Fast and fleeing targets are the hardest. On those the plane aims too far ahead, because the intercept-point estimate assumes the target flies straight.

![Moving-target scenarios](eval_plots/moving_scenarios_2x2.png)

---

## Installation

Requires **Python 3.11+**.

```bash
git clone https://github.com/weqpro/FixedWingInterceptionRL.git
cd FixedWingInterceptionRL

pip install -e .            # core dependencies
pip install -e ".[dev]"     # + pytest, ruff, pre-commit
```

Core dependencies: `gymnasium`, `jsbsim`, `stable-baselines3`, `numpy`, `matplotlib`, `plotly`, `tensorboard`. The JSBSim Python package ships with its aircraft models, so nothing else has to be downloaded.

The two final models are in the repository:

| File | Model |
| --- | --- |
| `models/ppo_intercept_moving.zip` | PPO for a moving target, trained without wind |
| `models/ppo_intercept_wind.zip` | The same model fine-tuned in random wind (final model) |

## Quick start

### Interactive 3D demo

```bash
python final_demo.py
```

Starts a small local web app at `http://127.0.0.1:8765` and opens it in the browser. You pick a wind regime and a seed, and it flies live JSBSim episodes with all four policies and shows the 3D paths and telemetry side by side.

### Static demo images

```bash
python moving_target_demo.py
```

Compares Pure Pursuit and Moving PPO on three scenarios and saves `eval_plots/demo_3d_scenarios.png` and `eval_plots/demo_intercept_animation.gif`. Use `--model PATH` to pick another model and `--seeds A B C` to pick the scenarios.

### Reproduce the benchmark

```bash
python evaluate.py --mode wind --seeds 200      # 4 policies x 4 wind regimes
python evaluate.py --mode moving --seeds 200    # target-type breakdown, no wind
```

Without `--seeds` each run uses 20 episodes, which is enough for a quick check. One episode takes about 1.5 s on a laptop CPU, so the full wind benchmark (3 200 episodes) runs for over an hour. Wind seeds start at 200 and moving seeds at 0; change this with `--base-seed`.

### Use the environment directly

Importing `jsbsim_env` registers the environment with Gymnasium:

```python
import gymnasium as gym
import jsbsim_env  # registers "jsbsim_env/Intercept-v0"

env = gym.make("jsbsim_env/Intercept-v0")
obs, info = env.reset(seed=42)

done = False
while not done:
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print(info["end_reason"] or "timeout", f"closest pass {info['min_distance_m']:.0f} m")
env.close()
```

To fly a trained policy, use the policy factories. Every policy takes the raw 13-value observation and returns a 4-value action:

```python
from jsbsim_env.envs import InterceptEnv
from jsbsim_env.policies import WIND_MODEL, make_adaptive_ppo_policy
from jsbsim_env.scenarios import WIND_SCENARIOS

env = InterceptEnv(WIND_SCENARIOS["4. Gusty Turbulence (12±3.5 m/s)"])
policy = make_adaptive_ppo_policy(WIND_MODEL)

obs, info = env.reset(seed=0)
done = False
while not done:
    obs, reward, terminated, truncated, info = env.step(policy(obs))
    done = terminated or truncated
print(info["is_success"])
```

---

## Environment

`jsbsim_env/envs/intercept.py`, class `InterceptEnv`.

### Scenario

| Parameter | Value |
| --- | --- |
| Aircraft | Cessna 172 (JSBSim model `c172x`) |
| Start | trimmed level flight, 3000 ft, 100 kt, heading east |
| World | flat, non-rotating earth (`flat_earth.xml`), NED coordinates in metres |
| Target spawn | 0.8–2 km ahead, ±500 m to the side, ±100 m in height |
| Target motion | random heading, 10–25 m/s, constant turn rate up to ±3°/s, level flight |
| Hit | within 10 m of the target |
| Physics / policy rate | 120 Hz / 10 Hz (one action per 12 physics steps) |
| Episode length | up to 600 policy steps (60 s) |

A fresh JSBSim instance is created and trimmed for every episode, so resets are deterministic for a given seed. The hit check runs on the segment flown in each physics step, so a fast fly-through between two steps still counts.

### Action space

`Box(-1, 1, shape=(4,))`. The zero action is exactly the trimmed level flight.

| Index | Control | Meaning |
| --- | --- | --- |
| 0 | Aileron | added to the trimmed aileron |
| 1 | Elevator | added on top of the pitch trim; positive pitches the nose down |
| 2 | Rudder | added to the trimmed rudder; positive yaws left |
| 3 | Throttle | −1 idle, 0 trim setting, +1 full power |

### Observation space

`Box(-inf, inf, shape=(13,))`, float32, SI units.

| Index | Quantity | Unit |
| --- | --- | --- |
| 0–1 | Roll, pitch | rad |
| 2–3 | sin / cos of heading | – |
| 4–6 | Roll, pitch, yaw rates (p, q, r) | rad/s |
| 7 | True airspeed | m/s |
| 8 | Height above ground | m |
| 9 | Vertical speed (+ = climbing) | m/s |
| 10–12 | Target offset: forward, right, down, in the heading frame | m |

The policy sees only these onboard values. It does not see the target velocity or the wind; those are estimated (see [PPO](#ppo)).

### Wind

Wind is a constant vector drawn at the start of each episode plus optional gusts. Gusts follow a first-order random process with a 2 s time constant and are updated every policy step. The four benchmark regimes live in `jsbsim_env/scenarios.py`:

| Regime | Wind |
| --- | --- |
| Calm | none |
| Moderate crosswind | horizontal, up to 8 m/s per axis |
| Strong wind + draft | horizontal up to 14 m/s, vertical up to 2.5 m/s |
| Gusty turbulence | horizontal up to 12 m/s, vertical up to 1.5 m/s, gusts std 3.5 m/s |

### Reward

The environment reward is the same for all training stages and is the only reward used in evaluation:

```
reward = 0.01 × (metres closed toward the target this step)
       + 10   on a hit
       − 10   on crash, numerical error or simulator failure
```

Extra reward shaping is added by the training wrappers (see [Training](#training)).

### Episode end

| `end_reason` | Condition | Type |
| --- | --- | --- |
| `success` | within 10 m of the target | terminated |
| `crash` | below 15 m above ground | terminated |
| `numerical_error` | non-finite state | terminated |
| `sim_failure` | JSBSim stopped running | terminated |
| `None` | 600 policy steps reached | truncated |

`info` also holds `distance_m`, `min_distance_m`, `is_success`, `sim_time_s`, `aircraft_ned_m`, `target_ned_m` and `wind_ned_m_s`.

### Configuration

All parameters live in the frozen dataclass `InterceptConfig`, which checks them on creation:

```python
from dataclasses import replace
from jsbsim_env.scenarios import MOVING_TARGET_CONFIG

config = replace(MOVING_TARGET_CONFIG, success_radius_m=20.0, wind_gust_std_m_s=2.0)
env = InterceptEnv(config)
```

A fixed target offset can be set for one episode:

```python
obs, info = env.reset(options={"target_offset_m": (600.0, 50.0, 0.0)})  # forward, right, down
```

---

## Policies

All policies are in `jsbsim_env/policies/` and map the raw 13-value observation to a 4-value action.

### Pure Pursuit (baseline)

`make_pure_pursuit()`. Classic guidance with no learning: it always points the nose at the target's current position.

- **Roll:** bank toward the bearing to the target (2 × bearing, limited to ±35°), PD loop on the aileron.
- **Pitch:** pitch toward the elevation angle to the target (limited to ±25°), PD loop on the elevator.
- **Rudder:** small correction toward the target plus yaw damping.
- **Throttle:** holds about 55 m/s airspeed.

Because it chases where the target *is* rather than where it *will be*, it usually ends up behind a moving target.

### PPO

`make_moving_ppo_policy(path)`. A Stable-Baselines3 PPO policy with separate actor and critic networks, each 2 × 64 units with `tanh`.

The network gets 19 inputs:

- the 13 observation values, scaled to roughly [−1, 1];
- the estimated target velocity (3), in the body frame;
- the predicted intercept point (3), in the body frame.

The last six come from a **lead tracker** (`LeadHistoryBuffer` in `jsbsim_env/observations.py`). It keeps the last 0.3 s of observations, recovers the target velocity from the change of the relative position plus the aircraft's own motion, and predicts the intercept point as *target position + target velocity × time to go*. Time to go is distance divided by closing speed, capped at 40 s. All scales live in `observations.py`, and the trained models depend on them exactly.

### Online adaptation

`make_adaptive_ppo_policy(path)`, code in `jsbsim_env/adaptation.py`. Two rule-based parts wrap a frozen PPO policy. The weights are not updated during flight, and nothing is learned online. Both parts use only the onboard observation.

```
observation (13) → adaptive tracker → observation (19) → PPO → action → adapter → corrected action
```

**`OnlineAdaptiveLeadTracker`** replaces the basic lead tracker:

- it predicts the next relative position and compares it with the real one; a prediction error above 0.45 m is treated as a gust and turned into a gust intensity from 0 to 1;
- in gusts it smooths the target-velocity estimate, the more the stronger the gusts; in calm or steady wind its output is identical to the basic tracker;
- it also estimates the closing speed relative to the ground, which grows in a tailwind.

**`OnlineAeroAdapter`** adds small, bounded corrections to the PPO action:

1. **Tailwind turn.** Turn radius grows with speed (R = v² / (g·tan φ)), so in a strong tailwind the plane turns too wide. When ground closing speed is above 56 m/s, the intercept point is more than 15° off the nose and the target is closer than 650 m, the throttle is reduced by 0.25 to 0.40.
2. **Gust damping.** In gusts, corrections against the roll and pitch rates are added to the aileron and elevator (limited to ±0.15).
3. **Final approach assist.** In gusts and within 180 m of the target, a small correction pulls the nose toward the intercept point (limited to ±0.18), and throttle is added if airspeed drops below 40 m/s.

All thresholds and gains were tuned by hand. As the [results](#results) show, the adapter itself changes the success rate by at most one point; the gain in wind comes from training in wind.

---

## Training

```bash
python train.py --stage all --n-envs 6               # static -> moving -> wind
python train.py --stage wind --init models/my_moving.zip
python train.py --stage all --steps-scale 0.01       # quick smoke test
```

Training is a curriculum. Each stage starts from the model of the previous one:

| Stage | Task | Observation | Hit radius and steps | Output |
| --- | --- | --- | --- | --- |
| `static` | static target, from scratch | 13 | 50 m (0.6 M) → 18 m (0.6 M) → 10 m (0.8 M) | `ppo_intercept_static.zip` |
| `moving` | moving, turning target | 19 | 18 m (0.5 M) → 10 m (2 M) | `ppo_intercept_moving.zip` |
| `finetune` | moving target, half the envs fly only fast (18–25 m/s), sharply turning (1.5–3°/s) targets | 19 | 10 m (1.5 M) | `ppo_intercept_moving.zip` |
| `wind` | moving target in random wind; half the envs fly hard targets | 19 | 10 m (1 M) | `ppo_intercept_wind.zip` |
| `vertical` | optional polish with a stronger vertical shaping | 19 | 10 m (0.5 M) | `ppo_intercept_moving.zip` |

`all` runs `static → moving → wind`. `finetune` and `vertical` run only on their own.

Notes:

- **Static → moving.** The 13-input weights are copied into a 19-input network; the six new input columns start at zero (`warm_start_13_to_19`).
- **Wind stage.** `WindDomainRandomizationWrapper` draws a weather regime for every episode: 20% calm, 25% moderate wind, 30% strong wind with drafts, 25% strong wind with heavy gusts. This stage already uses the adaptive tracker, but not the action adapter.
- **Model selection.** Every 100 000 steps the model is tested on 50 fixed episodes at the final hit radius. The best one by success rate is saved; the last weights are saved as `*_last.zip`. A model that would be overwritten is first copied to `models/backup/`.
- **Logging.** TensorBoard logs go to `tensorboard_logs/` (`tensorboard --logdir tensorboard_logs`).

### Reward shaping (training only)

Added to the environment reward by the wrappers in `jsbsim_env/wrappers.py`:

| Term | Static target | Moving target |
| --- | --- | --- |
| Nose on the target / intercept point | +0.08 × cos(angle) | +0.06 × cos(angle) |
| Off-centre penalty | −0.02 far, −0.10 inside 150 m | −0.03 far, −0.14 inside 250 m |
| Control effort | −0.005 × Σ\|action\| | −0.004 × Σ\|action\| |
| Low airspeed | – | −0.005 per m/s below 38 m/s |
| Closest-pass bonus, once per episode | up to +15 | up to +25 |

The `vertical` and `wind` stages weight the vertical error 3 times more and pull harder toward the centre (−0.18 inside 300 m).

### PPO hyperparameters

| Parameter | Value |
| --- | --- |
| n_steps | 2 048 per env |
| Batch size | 128 |
| Epochs | 10 |
| γ / GAE λ | 0.99 / 0.95 |
| Clip range | 0.2 |
| Learning rate | linear decay: 1.5e-4 → 1e-5 (`static`, `moving`), 5e-5 → 5e-6 (fine-tuning stages) |
| Entropy coefficient | 0.004 (`static`, `moving`), 0.002 (fine-tuning stages) |
| Exploration std | log std reset to −1.6 (`moving`) and −1.8 (fine-tuning stages) |

---

## Evaluation

`jsbsim_env/evaluate.py` runs one episode per seed, so every policy flies exactly the same scenarios. A policy is any function `obs -> action`:

```python
from jsbsim_env.evaluate import evaluate_policy, summarize
from jsbsim_env.policies import make_pure_pursuit
from jsbsim_env.scenarios import MOVING_TARGET_CONFIG

episodes = evaluate_policy(make_pure_pursuit(), seeds=range(20), config=MOVING_TARGET_CONFIG)
print(summarize(episodes)["sr"])
```

| Metric | Definition | Better |
| --- | --- | --- |
| **Success rate (SR)** | share of episodes with a hit, with a 95% Wilson interval | ↑ |
| **Time to intercept (TTI)** | mean time to the hit, over hits only | ↓ |
| **Miss distance** | closest distance to the target in an episode; reported over all episodes and over failed episodes only | ↓ |
| **Control smoothness** | mean \|aₜ − aₜ₋₁\| over all controls | ↓ |

---

## Limitations

- **The adaptation is rule-based.** JSBSim is not differentiable, so the gradient-based adaptation of *Learning on the Fly* could not be built. The policy weights stay frozen in flight, and the hand-made rules add at most one point of success rate.
- **The intercept point assumes the target flies straight.** The plane overshoots turning targets; a turn-aware estimate is the next fix.
- **Target paths are simple:** constant speed and constant turn rate, in level flight.
- **Strong wind and gusts** remain the weakest regimes (about 0.8 success rate).
- **Perfect sensors, one simulator.** All tests run in JSBSim with noise-free observations.

## Project structure

```
FixedWingInterceptionRL/
├── jsbsim_env/
│   ├── __init__.py            # registers jsbsim_env/Intercept-v0
│   ├── envs/
│   │   ├── intercept.py       # InterceptEnv, InterceptConfig, EndReason
│   │   ├── render.py          # 2D renderer (top view + altitude)
│   │   └── flat_earth.xml     # flat-earth planet file for JSBSim
│   ├── policies/
│   │   ├── pure_pursuit.py    # Pure Pursuit baseline
│   │   └── ppo.py             # PPO policies (frozen and adaptive)
│   ├── observations.py        # observation scaling and lead tracker
│   ├── adaptation.py          # online adaptation (tracker + action adapter)
│   ├── wrappers.py            # training wrappers and reward shaping
│   ├── training.py            # training stages
│   ├── scenarios.py           # target and wind configurations
│   └── evaluate.py            # episodes and metrics
├── models/                    # final moving and wind models
├── eval_plots/                # benchmark plots and demo images
├── tests/test_intercept_env.py
├── train.py                   # training entry point
├── evaluate.py                # benchmark entry point
├── final_demo.py              # interactive 3D web demo
├── moving_target_demo.py      # static demo images and GIF
└── pyproject.toml
```

## Development

```bash
pip install -e ".[dev]"
pre-commit install   # run the checks on every commit

pytest               # tests
ruff check .         # lint
ruff format .        # format
```

---

## Team

| Member | Role | Responsibilities |
| --- | --- | --- |
| **Stanislav Konovalenko** | Simulation and environment | JSBSim setup and aircraft model stability, moving target generator, early termination rules |
| **Roman Pempus** | RL logic, PPO and baseline | Action and observation spaces, reward shaping, Gymnasium wrapper, PPO training, Pure Pursuit baseline |
| **Bohdan Pavlunyshyn** | Infrastructure, metrics and visualization | Repository structure and configuration, evaluation metrics and tracking, flight trajectory visualization |

**Mentor:** Vladyslav Humennyi

## References

1. J. Pan, J. Xing, R. Reiter, Y. Zhai, E. Aljalbout, D. Scaramuzza. *Learning on the Fly: Rapid Policy Adaptation via Differentiable Simulation.* 2025. [arXiv:2508.21065](https://arxiv.org/abs/2508.21065)
2. J. Xing, Z. Zhu, Y. Ren, I. Geles, Y. Zhai, R. Reiter, D. Scaramuzza. *Continual Robot Policy Learning via Variational Neural Dynamics.* 2026. [arXiv:2606.27353](https://arxiv.org/abs/2606.27353)
3. E. Bøhn, E. M. Coates, S. Moe, T. A. Johansen. *Deep Reinforcement Learning Attitude Control of Fixed-Wing UAVs Using Proximal Policy Optimization.* ICUAS 2019. [arXiv:1911.05478](https://arxiv.org/abs/1911.05478)
4. A. P. Pope et al. *Hierarchical Reinforcement Learning for Air-to-Air Combat.* 2021. [arXiv:2105.00990](https://arxiv.org/abs/2105.00990)

## License

`TBD`

This project uses [JSBSim](https://github.com/JSBSim-Team/jsbsim), which is licensed under GNU LGPL v2.1.
