"""Fixed-wing interception of a target, simulated with JSBSim.

The agent controls aileron, elevator, rudder and throttle around the
level-flight trim and must fly the aircraft into a sphere around the target
before running out of time or hitting the ground.

The world is a flat, non-rotating earth with constant gravity (see
``flat_earth.xml``), and positions are plain Cartesian NED in metres with the
origin on the ground below the start point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import gymnasium as gym
import jsbsim
import numpy as np
from gymnasium import spaces

FT_TO_M = 0.3048
M_TO_FT = 1.0 / FT_TO_M

_PLANET_FILE = Path(__file__).with_name("flat_earth.xml")


def _segment_point_distance(p0: np.ndarray, p1: np.ndarray, q: np.ndarray) -> float:
    """Distance from point ``q`` to the segment ``p0 -> p1``."""
    seg = p1 - p0
    seg_sq = float(seg @ seg)
    t = 0.0 if seg_sq == 0.0 else min(1.0, max(0.0, float((q - p0) @ seg) / seg_sq))
    return float(np.linalg.norm(q - (p0 + t * seg)))


@dataclass(frozen=True)
class InterceptConfig:
    """All tunables of :class:`InterceptEnv`."""

    aircraft: str = "c172x"
    init_altitude_ft: float = 3000.0
    init_airspeed_kts: float = 100.0  # calibrated
    init_heading_deg: float = 90.0

    sim_hz: float = 120.0
    sim_steps_per_action: int = 12
    max_episode_steps: int = 600

    success_radius_m: float = 10.0
    min_agl_m: float = 15.0

    target_forward_m: tuple[float, float] = (800.0, 2000.0)
    target_right_m: tuple[float, float] = (-500.0, 500.0)
    target_down_m: tuple[float, float] = (-100.0, 100.0)
    target_speed_range: tuple[float, float] = (0.0, 0.0)
    target_turn_rate_range_deg_s: tuple[float, float] = (0.0, 0.0)

    wind_north_range_m_s: tuple[float, float] = (0.0, 0.0)
    wind_east_range_m_s: tuple[float, float] = (0.0, 0.0)
    wind_down_range_m_s: tuple[float, float] = (0.0, 0.0)
    wind_gust_std_m_s: float = 0.0

    progress_scale: float = 0.01
    success_bonus: float = 10.0
    failure_penalty: float = 10.0

    def __post_init__(self) -> None:
        for name in (
            "init_airspeed_kts",
            "sim_hz",
            "success_radius_m",
            "min_agl_m",
            "progress_scale",
        ):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")
        for name in (
            "target_forward_m",
            "target_right_m",
            "target_down_m",
            "target_speed_range",
            "target_turn_rate_range_deg_s",
            "wind_north_range_m_s",
            "wind_east_range_m_s",
            "wind_down_range_m_s",
        ):
            low, high = getattr(self, name)
            if not low <= high:
                raise ValueError(f"{name} must be (low, high) with low <= high, got {(low, high)}")
        if self.target_speed_range[0] < 0:
            raise ValueError(f"target_speed_range cannot be negative, got {self.target_speed_range}")
        if self.wind_gust_std_m_s < 0:
            raise ValueError(f"wind_gust_std_m_s cannot be negative, got {self.wind_gust_std_m_s}")

        for name in ("success_bonus", "failure_penalty"):
            if not getattr(self, name) >= 0:
                raise ValueError(f"{name} must be non-negative, got {getattr(self, name)}")
        for name in ("sim_steps_per_action", "max_episode_steps"):
            value = getattr(self, name)
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive int, got {value!r}")
        for name in ("target_forward_m", "target_right_m", "target_down_m"):
            low, high = getattr(self, name)
            if not low <= high:
                raise ValueError(f"{name} must be (low, high) with low <= high, got {(low, high)}")
        if self.init_altitude_ft * FT_TO_M <= self.min_agl_m:
            raise ValueError("init_altitude_ft must be above min_agl_m")
        if self.init_altitude_ft * FT_TO_M - self.target_down_m[1] <= self.min_agl_m:
            raise ValueError("target_down_m allows targets below min_agl_m")

    @property
    def agent_dt_s(self) -> float:
        return self.sim_steps_per_action / self.sim_hz


class EndReason(StrEnum):
    SUCCESS = "success"
    CRASH = "crash"
    NUMERICAL_ERROR = "numerical_error"
    SIM_FAILURE = "sim_failure"


# ---------------------------------------------------------------------------
# Observation layout (float32, SI units)
#
#   0  roll             rad
#   1  pitch            rad
#   2  sin(heading)
#   3  cos(heading)     heading as sin/cos so there is no 2pi -> 0 jump
#   4  p                rad/s  roll rate
#   5  q                rad/s  pitch rate
#   6  r                rad/s  yaw rate
#   7  true airspeed    m/s
#   8  height AGL       m
#   9  vertical speed   m/s, + = climbing
#  10  target forward   m  \
#  11  target right     m   } target offset in the heading frame (yaw-only
#  12  target down      m  /  rotation of NED), independent of world heading
# ---------------------------------------------------------------------------
OBS_ROLL = 0
OBS_PITCH = 1
OBS_SIN_PSI = 2
OBS_COS_PSI = 3
OBS_P = 4
OBS_Q = 5
OBS_R = 6
OBS_AIRSPEED = 7
OBS_AGL = 8
OBS_VSPEED = 9
OBS_TARGET_FORWARD = 10
OBS_TARGET_RIGHT = 11
OBS_TARGET_DOWN = 12
OBS_DIM = 13

ACT_AILERON = 0
ACT_ELEVATOR = 1
ACT_RUDDER = 2
ACT_THROTTLE = 3
ACT_DIM = 4


class InterceptEnv(gym.Env[np.ndarray, np.ndarray]):
    """Fly a fixed-wing aircraft into a sphere around a target.

    Action: ``[aileron, elevator, rudder, throttle]`` in [-1, 1]. The zero
    action is exactly the level-flight trim. Aileron, elevator and rudder are
    added to their trimmed values; throttle maps piecewise linearly so that
    -1 is idle, 0 is the trimmed setting and +1 is full power. Signs follow
    JSBSim: positive elevator pitches the nose down, positive rudder yaws
    it left. Out-of-range actions are clipped.

    Reward: ``progress_scale * (distance closed this step)``, plus
    ``success_bonus`` on reaching the target or minus ``failure_penalty`` on
    crash, numerical error or simulator failure.

    Success is tested on the segment flown in each sim step, not just its end
    points, so a pass through the sphere between two sim steps still counts.

    Info: ``distance_m``, ``min_distance_m`` (closest approach so far, exact
    to the sim-step segments), ``end_reason`` (:class:`EndReason`, or None while
    running or on truncation), ``is_success``, ``sim_time_s``, and
    ``aircraft_ned_m`` / ``target_ned_m`` (NED positions in metres, origin on
    the ground below the start point).
    """

    metadata = {"render_modes": []}

    def __init__(
        self, config: InterceptConfig | None = None, render_mode: str | None = None
    ) -> None:
        super().__init__()
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.config = config if config is not None else InterceptConfig()

        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(OBS_DIM,), dtype=np.float32
        )
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(ACT_DIM,), dtype=np.float32)

        self._fdm: jsbsim.FGFDMExec | None = None
        self._trim_aileron = 0.0
        self._trim_rudder = 0.0
        self._trim_throttle = 0.0
        self._target_ned = np.zeros(3)

        self._target_speed = 0.0
        self._target_heading_rad = 0.0
        self._target_turn_rate_rad_s = 0.0
        self._target_vel_ned = np.zeros(3)

        self._wind_base_ned = np.zeros(3)
        self._wind_gust_ned = np.zeros(3)

        self._prev_distance = 0.0
        self._min_distance = 0.0
        self._steps = 0
        self._episode_over = False

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Start a new episode.

        ``options["target_offset_m"]``: optional ``(forward, right, down)`` of
        the target relative to the initial position and heading, in metres.
        When omitted, the offset is sampled from the config ranges.
        """
        super().reset(seed=seed)
        cfg = self.config

        self._fdm = self._new_fdm()
        self._wind_base_ned = np.array(
            [
                float(self.np_random.uniform(*cfg.wind_north_range_m_s)),
                float(self.np_random.uniform(*cfg.wind_east_range_m_s)),
                float(self.np_random.uniform(*cfg.wind_down_range_m_s)),
            ],
            dtype=np.float64,
        )
        self._wind_gust_ned = np.zeros(3, dtype=np.float64)
        self._apply_wind()

        start = self._aircraft_ned()

        if options is not None and "target_offset_m" in options:
            offset = np.asarray(options["target_offset_m"], dtype=np.float64)
            if offset.shape != (3,) or not np.all(np.isfinite(offset)):
                raise ValueError(
                    f"target_offset_m must be 3 finite numbers, got {options['target_offset_m']!r}"
                )
        else:
            offset = np.array(
                [
                    self.np_random.uniform(*cfg.target_forward_m),
                    self.np_random.uniform(*cfg.target_right_m),
                    self.np_random.uniform(*cfg.target_down_m),
                ]
            )
        psi0 = math.radians(cfg.init_heading_deg)
        forward, right, down = offset
        self._target_ned = start + np.array(
            [
                forward * math.cos(psi0) - right * math.sin(psi0),
                forward * math.sin(psi0) + right * math.cos(psi0),
                down,
            ]
        )

        self._target_speed = float(self.np_random.uniform(*cfg.target_speed_range))
        self._target_heading_rad = float(self.np_random.uniform(-math.pi, math.pi))
        self._target_turn_rate_rad_s = math.radians(
            float(self.np_random.uniform(*cfg.target_turn_rate_range_deg_s))
        )
        self._target_vel_ned = np.array(
            [
                self._target_speed * math.cos(self._target_heading_rad),
                self._target_speed * math.sin(self._target_heading_rad),
                0.0,
            ]
        )

        self._steps = 0
        self._episode_over = False
        self._prev_distance = self._distance()
        self._min_distance = self._prev_distance
        obs, info = self._get_obs(), self._info(self._prev_distance, None)
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._fdm is None:
            raise RuntimeError("Call reset() before step()")
        if self._episode_over:
            raise RuntimeError("Episode is over; call reset() before step()")

        action = np.asarray(action, dtype=np.float64)
        if action.shape != (ACT_DIM,):
            raise ValueError(f"Action must have shape ({ACT_DIM},), got {action.shape}")
        if not np.all(np.isfinite(action)):
            raise ValueError(f"Action must be finite, got {action}")
        action = np.clip(action, -1.0, 1.0)

        cfg = self.config
        fdm = self._fdm
        fdm["fcs/aileron-cmd-norm"] = float(
            np.clip(self._trim_aileron + action[ACT_AILERON], -1.0, 1.0)
        )
        # Elevator trim lives in fcs/pitch-trim-cmd-norm, which the FCS adds on
        # top of this command, so the zero action is exactly the trimmed state.
        fdm["fcs/elevator-cmd-norm"] = float(action[ACT_ELEVATOR])
        fdm["fcs/rudder-cmd-norm"] = float(
            np.clip(self._trim_rudder + action[ACT_RUDDER], -1.0, 1.0)
        )
        # Engine 0 only; multi-engine aircraft need fcs/throttle-cmd-norm[i] for each.
        fdm["fcs/throttle-cmd-norm"] = self._throttle_cmd(action[ACT_THROTTLE])

        if cfg.wind_gust_std_m_s > 0.0:
            tau_s = 2.0
            dt_step = cfg.agent_dt_s
            alpha = math.exp(-dt_step / tau_s)
            sigma = cfg.wind_gust_std_m_s * math.sqrt(max(0.0, 1.0 - alpha * alpha))
            self._wind_gust_ned = alpha * self._wind_gust_ned + self.np_random.normal(
                0.0, sigma, size=3
            )
            self._apply_wind()

        reason: EndReason | None = None
        distance = self._prev_distance
        prev_pos = self._aircraft_ned()

        dt = 1.0 / cfg.sim_hz
        for _ in range(cfg.sim_steps_per_action):
            if not fdm.run():
                reason = EndReason.SIM_FAILURE
                break
            prev_target = self._target_ned.copy()
            if self._target_speed > 0.0:
                self._target_heading_rad += self._target_turn_rate_rad_s * dt
                self._target_vel_ned[0] = self._target_speed * math.cos(self._target_heading_rad)
                self._target_vel_ned[1] = self._target_speed * math.sin(self._target_heading_rad)
                self._target_ned = self._target_ned + self._target_vel_ned * dt

            pos = self._aircraft_ned()
            distance = float(np.linalg.norm(self._target_ned - pos))
            if not math.isfinite(distance):
                reason = EndReason.NUMERICAL_ERROR
                break
            # Relative segment distance handles simultaneous aircraft + target motion
            closest = _segment_point_distance(
                prev_pos - prev_target, pos - self._target_ned, np.zeros(3)
            )
            self._min_distance = min(self._min_distance, closest)
            prev_pos = pos
            if closest < cfg.success_radius_m:
                reason = EndReason.SUCCESS
                break
            if fdm["position/h-agl-ft"] * FT_TO_M < cfg.min_agl_m:
                reason = EndReason.CRASH
                break

        obs = self._get_obs()
        if reason is None and not np.all(np.isfinite(obs)):
            reason = EndReason.NUMERICAL_ERROR

        if reason in (EndReason.NUMERICAL_ERROR, EndReason.SIM_FAILURE):
            obs = np.zeros(OBS_DIM, dtype=np.float32)
            distance = self._prev_distance
            reward = -cfg.failure_penalty
        else:
            reward = cfg.progress_scale * (self._prev_distance - distance)
            if reason is EndReason.SUCCESS:
                reward += cfg.success_bonus
            elif reason is EndReason.CRASH:
                reward -= cfg.failure_penalty
        self._prev_distance = distance

        self._steps += 1
        terminated = reason is not None
        truncated = not terminated and self._steps >= cfg.max_episode_steps
        self._episode_over = terminated or truncated

        return obs, float(reward), terminated, truncated, self._info(distance, reason)

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            gym.logger.warn(
                "Call env.render() without render_mode; set render_mode in the constructor."
            )
            return None
        if self._renderer is None:
            return None
        return self._renderer.draw()

    def close(self) -> None:
        self._fdm = None
        super().close()

    def _new_fdm(self) -> jsbsim.FGFDMExec:
        """Create, initialise and trim a fresh JSBSim instance.

        A fresh instance per episode avoids state leaking between episodes
        (engine, actuators, trim), so resets are deterministic.
        """
        cfg = self.config
        jsbsim.FGJSBBase().debug_lvl = 0  # silence the per-instance banner
        fdm = jsbsim.FGFDMExec(None)
        fdm.set_debug_level(0)
        if not fdm.load_planet(str(_PLANET_FILE), False):
            raise RuntimeError(f"Could not load planet {_PLANET_FILE}")
        if not fdm.load_model(cfg.aircraft):
            raise RuntimeError(f"Could not load JSBSim model {cfg.aircraft!r}")
        fdm.disable_output()  # after load_model: the model file re-enables output
        fdm.set_dt(1.0 / cfg.sim_hz)
        fdm["simulation/gravity-model"] = 0  # plain GM/r^2, not WGS84 J2

        fdm["ic/lat-gc-deg"] = 0.0
        fdm["ic/long-gc-deg"] = 0.0
        fdm["ic/h-sl-ft"] = cfg.init_altitude_ft
        fdm["ic/vc-kts"] = cfg.init_airspeed_kts
        fdm["ic/psi-true-deg"] = cfg.init_heading_deg
        if not fdm.run_ic():
            raise RuntimeError("JSBSim failed to apply initial conditions")
        fdm["propulsion/set-running"] = -1  # start all engines
        try:
            fdm["simulation/do_simple_trim"] = 1  # full trim for level flight
        except jsbsim.TrimFailureError as e:
            raise RuntimeError(
                f"JSBSim could not trim {cfg.aircraft!r} at "
                f"{cfg.init_airspeed_kts} kts, {cfg.init_altitude_ft} ft"
            ) from e

        self._trim_aileron = fdm["fcs/aileron-cmd-norm"]
        self._trim_rudder = fdm["fcs/rudder-cmd-norm"]
        self._trim_throttle = fdm["fcs/throttle-cmd-norm"]
        return fdm

    def _apply_wind(self) -> None:
        assert self._fdm is not None
        wind = self._wind_base_ned + self._wind_gust_ned
        self._fdm["atmosphere/wind-north-fps"] = float(wind[0] * M_TO_FT)
        self._fdm["atmosphere/wind-east-fps"] = float(wind[1] * M_TO_FT)
        self._fdm["atmosphere/wind-down-fps"] = float(wind[2] * M_TO_FT)

    def _throttle_cmd(self, a: float) -> float:
        """Map a throttle action in [-1, 1] to a command in [0, 1].

        Piecewise linear through the trim: a plain ``trim + a`` would saturate
        at full power for most of the positive range, since trim is near 1.
        """
        trim = self._trim_throttle
        if a <= 0.0:
            return float(trim * (1.0 + a))
        return float(trim + a * (1.0 - trim))

    def _aircraft_ned(self) -> np.ndarray:
        """Aircraft position in metres, NED, origin on the ground below the start.

        North and east are ECEF z and y (the start is at lat = lon = 0). Down
        is minus the altitude rather than ECEF x, so it agrees exactly with the
        ground used for h-agl; the two differ by the planet's curvature, which
        is under a millimetre over an episode.
        """
        assert self._fdm is not None
        fdm = self._fdm
        return np.array(
            [
                fdm["position/ecef-z-ft"] * FT_TO_M,
                fdm["position/ecef-y-ft"] * FT_TO_M,
                -fdm["position/h-sl-meters"],
            ]
        )

    def _distance(self) -> float:
        return float(np.linalg.norm(self._target_ned - self._aircraft_ned()))

    def _get_obs(self) -> np.ndarray:
        assert self._fdm is not None
        fdm = self._fdm
        psi = fdm["attitude/psi-rad"]
        sin_psi, cos_psi = math.sin(psi), math.cos(psi)
        north, east, down = self._target_ned - self._aircraft_ned()

        obs = np.empty(OBS_DIM, dtype=np.float32)
        obs[OBS_ROLL] = fdm["attitude/phi-rad"]
        obs[OBS_PITCH] = fdm["attitude/theta-rad"]
        obs[OBS_SIN_PSI] = sin_psi
        obs[OBS_COS_PSI] = cos_psi
        obs[OBS_P] = fdm["velocities/p-rad_sec"]
        obs[OBS_Q] = fdm["velocities/q-rad_sec"]
        obs[OBS_R] = fdm["velocities/r-rad_sec"]
        obs[OBS_AIRSPEED] = fdm["velocities/vt-fps"] * FT_TO_M
        obs[OBS_AGL] = fdm["position/h-agl-ft"] * FT_TO_M
        obs[OBS_VSPEED] = fdm["velocities/h-dot-fps"] * FT_TO_M
        obs[OBS_TARGET_FORWARD] = cos_psi * north + sin_psi * east
        obs[OBS_TARGET_RIGHT] = -sin_psi * north + cos_psi * east
        obs[OBS_TARGET_DOWN] = down
        return obs

    def _info(self, distance: float, reason: EndReason | None) -> dict[str, Any]:
        assert self._fdm is not None
        return {
            "distance_m": distance,
            "min_distance_m": self._min_distance,
            "end_reason": reason,
            "is_success": reason is EndReason.SUCCESS,
            "sim_time_s": self._fdm["simulation/sim-time-sec"],
            "aircraft_ned_m": self._aircraft_ned(),
            "target_ned_m": self._target_ned.copy(),
            "target_vel_ned_m_s": self._target_vel_ned.copy(),
            "wind_ned_m_s": (self._wind_base_ned + self._wind_gust_ned).copy(),
        }
