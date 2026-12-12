"""Environment configurations shared by training, evaluation and the demos."""

from __future__ import annotations

from dataclasses import replace

from jsbsim_env.envs.intercept import InterceptConfig

# Moving and turning target, 10 m hit radius, no wind.
MOVING_TARGET_CONFIG = InterceptConfig(
    success_radius_m=10.0,
    target_speed_range=(10.0, 25.0),
    target_turn_rate_range_deg_s=(-3.0, 3.0),
)

# Wind regimes of the benchmark. The names are shown in the demo and the reports.
WIND_SCENARIOS: dict[str, InterceptConfig] = {
    "1. Calm (0 m/s)": MOVING_TARGET_CONFIG,
    "2. Moderate Crosswind (8 m/s)": replace(
        MOVING_TARGET_CONFIG,
        wind_north_range_m_s=(-8.0, 8.0),
        wind_east_range_m_s=(-8.0, 8.0),
    ),
    "3. Strong Wind + Draft (14 m/s)": replace(
        MOVING_TARGET_CONFIG,
        wind_north_range_m_s=(-14.0, 14.0),
        wind_east_range_m_s=(-14.0, 14.0),
        wind_down_range_m_s=(-2.5, 2.5),
    ),
    "4. Gusty Turbulence (12±3.5 m/s)": replace(
        MOVING_TARGET_CONFIG,
        wind_north_range_m_s=(-12.0, 12.0),
        wind_east_range_m_s=(-12.0, 12.0),
        wind_down_range_m_s=(-1.5, 1.5),
        wind_gust_std_m_s=3.5,
    ),
}

# Short labels for plot axes, in the same order as WIND_SCENARIOS.
WIND_SHORT_LABELS = [
    "Calm\n(0 m/s)",
    "Mod. Wind\n(8 m/s)",
    "Strong + Draft\n(14 m/s)",
    "Gusts\n(12±3.5 m/s)",
]
