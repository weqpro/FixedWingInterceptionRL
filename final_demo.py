"""
Interactive Web 3D Trajectory & Telemetry Demo for Fixed-Wing RL Interception (Milestone 3).
Launches a local web app in your browser that runs live JSBSim rollouts comparing:
  - Pure Pursuit
  - Frozen Moving PPO
  - Moving PPO + Online Adaptation
  - LOTF Wind PPO + Online Adaptation
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from urllib.parse import parse_qs, urlparse
import webbrowser

import numpy as np

from jsbsim_env.envs.intercept import InterceptEnv
from jsbsim_env.observations import extract_ned_rel_and_ac_vel
from jsbsim_env.policies import (WIND_MODEL, WIND_MODEL, make_adaptive_ppo_policy,
                                 make_moving_ppo_policy, make_pure_pursuit)
from jsbsim_env.scenarios import WIND_SCENARIOS

HOST = "127.0.0.1"
PORT = 8765


def load_policies() -> dict[str, dict]:
    """Load all available policies once into memory for fast interactive rollouts."""
    registry: dict[str, dict] = {
        "Pure Pursuit": {
            "color": "#94a3b8",
            "factory": make_pure_pursuit,
        },
        "Frozen Moving PPO": {
            "color": "#38bdf8",
            "factory": lambda: make_moving_ppo_policy("models/ppo_intercept_moving.zip"),
        },
        "Moving PPO + Adapt": {
            "color": "#fb923c",
            "factory": lambda: make_adaptive_ppo_policy("models/ppo_intercept_moving.zip"),
        },
    }
    wind_weights = Path("models/ppo_intercept_wind.zip")
    if wind_weights.exists():
        registry["LOTF Wind PPO+Adapt"] = {
            "color": "#4ade80",
            "factory": lambda: make_adaptive_ppo_policy(wind_weights),
        }
    return registry


POLICY_REGISTRY = load_policies()


def simulate_episode(regime_name: str, seed: int) -> dict:
    """Run all policies on the exact same wind regime & seed and return 3D trajectories."""
    if regime_name not in WIND_SCENARIOS:
        regime_name = next(iter(WIND_SCENARIOS.keys()))
    cfg = WIND_SCENARIOS[regime_name]

    runs: dict[str, dict] = {}
    target_path: list[list[float]] = []

    for pol_name, meta in POLICY_REGISTRY.items():
        env = InterceptEnv(cfg)
        policy = meta["factory"]()
        obs, info = env.reset(seed=seed)

        # Integrate aircraft ENU position [East, North, Alt] from onboard NED velocity
        ac_enu = np.array([0.0, 0.0, 500.0], dtype=np.float64)
        rel_ned, _ = extract_ned_rel_and_ac_vel(obs)
        tgt_enu = ac_enu + np.array([rel_ned[1], rel_ned[0], -rel_ned[2]], dtype=np.float64)

        ac_pts: list[list[float]] = [[round(float(v), 2) for v in ac_enu]]
        tgt_pts: list[list[float]] = [[round(float(v), 2) for v in tgt_enu]]
        times: list[float] = [0.0]
        dists: list[float] = [round(float(info.get("distance_m", np.linalg.norm(rel_ned))), 2)]
        airspeeds: list[float] = [round(float(obs[7]), 1)]

        done = False
        prev_act = np.zeros(4, dtype=np.float32)
        act_deltas: list[float] = []
        step_idx = 0

        while not done:
            act = policy(obs)
            act_deltas.append(float(np.mean(np.abs(act - prev_act))))
            prev_act = act

            obs, _, terminated, truncated, info = env.step(act)
            done = terminated or truncated
            step_idx += 1

            rel_ned, ac_vel_ned = extract_ned_rel_and_ac_vel(obs)
            ac_enu = ac_enu + np.array(
                [ac_vel_ned[1], ac_vel_ned[0], -ac_vel_ned[2]], dtype=np.float64
            ) * 0.1
            tgt_enu = ac_enu + np.array([rel_ned[1], rel_ned[0], -rel_ned[2]], dtype=np.float64)

            # Record every 2nd step (0.2s) plus final step for smooth 60fps playback
            if step_idx % 2 == 0 or done:
                ac_pts.append([round(float(v), 2) for v in ac_enu])
                tgt_pts.append([round(float(v), 2) for v in tgt_enu])
                times.append(round(float(info.get("sim_time_s", step_idx * 0.1)), 2))
                dists.append(round(float(info.get("distance_m", np.linalg.norm(rel_ned))), 2))
                airspeeds.append(round(float(obs[7]), 1))

        env.close()

        if len(tgt_pts) > len(target_path):
            target_path = tgt_pts

        runs[pol_name] = {
            "color": meta["color"],
            "ac_path": ac_pts,
            "tgt_path": tgt_pts,
            "times": times,
            "dists": dists,
            "airspeeds": airspeeds,
            "is_success": bool(info.get("is_success", False)),
            "end_reason": str(info.get("end_reason", "unknown")),
            "min_dist_m": round(float(info.get("min_distance_m", min(dists))), 2),
            "tti_s": round(float(info.get("sim_time_s", times[-1])), 2),
            "jerk": round(float(np.mean(act_deltas)) if act_deltas else 0.0, 4),
        }

    return {
        "regime": regime_name,
        "seed": seed,
        "success_radius_m": float(cfg.success_radius_m),
        "target_path": target_path,
        "runs": runs,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>JSBSim Fixed-Wing RL Interception — Interactive 3D Demo</title>
  <style>
    :root {
      --bg: #0b1120;
      --panel: #111827;
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --accent: #38bdf8;
      --green: #4ade80;
      --red: #f87171;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100vh;
      display: flex;
      flex-direction: column;
      overflow: hidden;
    }
    header {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 10px 18px;
      background: var(--panel);
      border-bottom: 1px solid var(--border);
      gap: 12px;
      flex-wrap: wrap;
    }
    .title-group h1 { font-size: 16px; font-weight: 700; letter-spacing: 0.2px; }
    .title-group p { font-size: 12px; color: var(--muted); }
    .controls {
      display: flex;
      align-items: center;
      gap: 10px;
      flex-wrap: wrap;
    }
    select, input[type="number"], button {
      background: #1e293b;
      color: var(--text);
      border: 1px solid #334155;
      border-radius: 6px;
      padding: 6px 10px;
      font-size: 13px;
      cursor: pointer;
    }
    input[type="number"] { width: 76px; cursor: text; }
    button:hover { background: #334155; }
    button.primary { background: #0284c7; border-color: #0369a1; font-weight: 600; }
    button.primary:hover { background: #0369a1; }
    .main {
      flex: 1;
      display: grid;
      grid-template-columns: 1fr 390px;
      min-height: 0;
    }
    .viewport-wrap {
      position: relative;
      display: flex;
      flex-direction: column;
      border-right: 1px solid var(--border);
      min-height: 0;
    }
    #canvas3d {
      flex: 1;
      width: 100%;
      height: 100%;
      display: block;
      cursor: grab;
    }
    #canvas3d:active { cursor: grabbing; }
    .hud-overlay {
      position: absolute;
      top: 12px;
      left: 12px;
      background: rgba(15, 23, 42, 0.84);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px 12px;
      font-size: 12px;
      pointer-events: none;
      backdrop-filter: blur(6px);
    }
    .hud-overlay .hint { color: var(--muted); margin-top: 4px; font-size: 11px; }
    .cam-buttons {
      position: absolute;
      top: 12px;
      right: 12px;
      display: flex;
      gap: 6px;
    }
    .cam-buttons button { font-size: 11px; padding: 5px 8px; background: rgba(15, 23, 42, 0.85); }
    .playback-bar {
      display: flex;
      align-items: center;
      gap: 10px;
      padding: 10px 16px;
      background: var(--panel);
      border-top: 1px solid var(--border);
    }
    .playback-bar input[type="range"] { flex: 1; accent-color: var(--accent); cursor: pointer; }
    .time-label { font-variant-numeric: tabular-nums; font-size: 12px; color: var(--muted); min-width: 92px; text-align: right; }
    .sidebar {
      display: flex;
      flex-direction: column;
      padding: 14px;
      gap: 14px;
      overflow-y: auto;
      background: #0f172a;
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
    }
    .card h2 {
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.6px;
      color: var(--muted);
      margin-bottom: 10px;
    }
    .policy-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 7px 0;
      border-bottom: 1px solid #1e293b;
      font-size: 12.5px;
    }
    .policy-row:last-child { border-bottom: none; }
    .pol-left { display: flex; align-items: center; gap: 8px; }
    .swatch { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
    .badge {
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 700;
    }
    .badge.hit { background: rgba(74, 222, 128, 0.16); color: var(--green); }
    .badge.miss { background: rgba(248, 113, 113, 0.16); color: var(--red); }
    .metrics-grid {
      display: grid;
      grid-template-columns: 1.4fr 0.8fr 0.8fr 0.7fr;
      gap: 6px;
      font-size: 12px;
      font-variant-numeric: tabular-nums;
    }
    .metrics-grid .hdr { color: var(--muted); font-size: 11px; font-weight: 600; padding-bottom: 4px; border-bottom: 1px solid var(--border); }
    #distChart { width: 100%; height: 170px; display: block; }
    .loader {
      position: fixed;
      inset: 0;
      background: rgba(11, 17, 32, 0.72);
      display: none;
      align-items: center;
      justify-content: center;
      font-size: 15px;
      font-weight: 600;
      z-index: 50;
    }
  </style>
</head>
<body>
  <div class="loader" id="loader">Simulating JSBSim Rollouts...</div>
  <header>
    <div class="title-group">
      <h1>Fixed-Wing RL Target Interception — Milestone 3 Live 3D Demo</h1>
      <p>JSBSim C172P • 10.0m Capture Radius • Online LOTF Wind &amp; Gust Adaptation</p>
    </div>
    <div class="controls">
      <select id="regimeSelect"></select>
      <label style="font-size:12px;color:var(--muted);">Seed:
        <input type="number" id="seedInput" value="203" min="0" max="99999" />
      </label>
      <button class="primary" id="runBtn">Simulate</button>
      <button id="randBtn">Random Seed</button>
    </div>
  </header>

  <div class="main">
    <div class="viewport-wrap">
      <canvas id="canvas3d"></canvas>
      <div class="hud-overlay">
        <div id="hudTitle" style="font-weight:600;">Loading episode...</div>
        <div class="hint">Drag to orbit 3D view • Scroll to zoom • Scrub timeline below</div>
      </div>
      <div class="cam-buttons">
        <button onclick="setCamera(0.72, 0.42, 1.0)">3D Orbit</button>
        <button onclick="setCamera(0.0, 1.52, 1.05)">Top-Down</button>
        <button onclick="setCamera(1.57, 0.08, 1.05)">Side Profile</button>
      </div>
      <div class="playback-bar">
        <button id="playBtn" class="primary">Pause</button>
        <button id="speedBtn">1x</button>
        <input type="range" id="timeSlider" min="0" max="100" value="100" />
        <span class="time-label" id="timeLabel">t = 0.0s</span>
      </div>
    </div>

    <div class="sidebar">
      <div class="card">
        <h2>Trajectories (Toggle Visibility)</h2>
        <div id="policyToggles"></div>
      </div>

      <div class="card">
        <h2>Episode Telemetry &amp; Metrics</h2>
        <div class="metrics-grid" id="metricsTable"></div>
      </div>

      <div class="card">
        <h2>Slant Distance to Target vs. Time (m)</h2>
        <canvas id="distChart"></canvas>
      </div>
    </div>
  </div>

  <script>
    const SCENARIOS = __SCENARIOS_JSON__;
    let simData = null;
    let visible = { "Target": true };
    let maxFrames = 1;
    let currentFrame = 0;
    let playing = true;
    let playSpeed = 1;

    // 3D Orbit Camera State
    let camYaw = 0.72;
    let camPitch = 0.42;
    let camZoom = 1.0;
    let dragging = false;
    let lastX = 0, lastY = 0;

    const regimeSelect = document.getElementById("regimeSelect");
    SCENARIOS.forEach((s, idx) => {
      const opt = document.createElement("option");
      opt.value = s;
      opt.textContent = s;
      if (idx === 3) opt.selected = true; // Default to Gusty Turbulence
      regimeSelect.appendChild(opt);
    });

    function setCamera(yaw, pitch, zoom) {
      camYaw = yaw;
      camPitch = pitch;
      camZoom = zoom;
      renderAll();
    }

    const canvas3d = document.getElementById("canvas3d");
    const ctx3d = canvas3d.getContext("2d");

    canvas3d.addEventListener("mousedown", (e) => {
      dragging = true;
      lastX = e.clientX;
      lastY = e.clientY;
    });
    window.addEventListener("mouseup", () => { dragging = false; });
    window.addEventListener("mousemove", (e) => {
      if (!dragging) return;
      camYaw += (e.clientX - lastX) * 0.007;
      camPitch = Math.max(-1.45, Math.min(1.54, camPitch + (e.clientY - lastY) * 0.007));
      lastX = e.clientX;
      lastY = e.clientY;
      renderAll();
    });
    canvas3d.addEventListener("wheel", (e) => {
      e.preventDefault();
      camZoom = Math.max(0.35, Math.min(4.0, camZoom * (e.deltaY > 0 ? 0.92 : 1.08)));
      renderAll();
    }, { passive: false });

    const timeSlider = document.getElementById("timeSlider");
    timeSlider.addEventListener("input", () => {
      playing = false;
      document.getElementById("playBtn").textContent = "Play";
      currentFrame = parseInt(timeSlider.value, 10);
      renderAll();
    });

    document.getElementById("playBtn").addEventListener("click", () => {
      playing = !playing;
      if (playing && currentFrame >= maxFrames - 1) currentFrame = 0;
      document.getElementById("playBtn").textContent = playing ? "Pause" : "Play";
    });

    document.getElementById("speedBtn").addEventListener("click", (e) => {
      playSpeed = playSpeed === 1 ? 2 : (playSpeed === 2 ? 4 : 1);
      e.target.textContent = playSpeed + "x";
    });

    document.getElementById("runBtn").addEventListener("click", () => {
      fetchSimulation(regimeSelect.value, parseInt(document.getElementById("seedInput").value, 10) || 200);
    });
    document.getElementById("randBtn").addEventListener("click", () => {
      const s = 200 + Math.floor(Math.random() * 100);
      document.getElementById("seedInput").value = s;
      fetchSimulation(regimeSelect.value, s);
    });

    async function fetchSimulation(regime, seed) {
      document.getElementById("loader").style.display = "flex";
      try {
        const res = await fetch(`/api/simulate?regime=${encodeURIComponent(regime)}&seed=${seed}`);
        simData = await res.json();
        maxFrames = simData.target_path.length;
        Object.keys(simData.runs).forEach((k) => {
          if (visible[k] === undefined) visible[k] = true;
          maxFrames = Math.max(maxFrames, simData.runs[k].ac_path.length);
        });
        timeSlider.max = Math.max(1, maxFrames - 1);
        currentFrame = 0;
        playing = true;
        document.getElementById("playBtn").textContent = "Pause";
        document.getElementById("hudTitle").textContent = `${simData.regime}  •  Seed #${simData.seed}`;
        buildSidebar();
        renderAll();
      } finally {
        document.getElementById("loader").style.display = "none";
      }
    }

    function buildSidebar() {
      const toggleBox = document.getElementById("policyToggles");
      toggleBox.innerHTML = "";

      const entries = [["Target", "#facc15", "Moving Target"], ...Object.entries(simData.runs).map(([k, v]) => [k, v.color, k])];
      entries.forEach(([key, color, label]) => {
        const row = document.createElement("div");
        row.className = "policy-row";
        const run = simData.runs[key];
        const badgeHtml = run
          ? `<span class="badge ${run.is_success ? "hit" : "miss"}">${run.is_success ? "HIT" : run.end_reason.toUpperCase()}</span>`
          : `<span style="color:var(--muted);font-size:11px;">10m Sphere</span>`;
        row.innerHTML = `
          <label class="pol-left" style="cursor:pointer;">
            <input type="checkbox" ${visible[key] ? "checked" : ""} />
            <span class="swatch" style="background:${color};"></span>
            <span>${label}</span>
          </label>
          ${badgeHtml}
        `;
        row.querySelector("input").addEventListener("change", (e) => {
          visible[key] = e.target.checked;
          renderAll();
        });
        toggleBox.appendChild(row);
      });

      const table = document.getElementById("metricsTable");
      table.innerHTML = `
        <div class="hdr">Policy</div>
        <div class="hdr">Min Miss</div>
        <div class="hdr">TTI</div>
        <div class="hdr">Jerk</div>
      `;
      Object.entries(simData.runs).forEach(([name, r]) => {
        table.innerHTML += `
          <div style="color:${r.color};font-weight:600;">${name}</div>
          <div>${r.min_dist_m.toFixed(1)} m</div>
          <div>${r.tti_s.toFixed(1)} s</div>
          <div>${r.jerk.toFixed(3)}</div>
        `;
      });
    }

    function getBounds() {
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
      const addPts = (pts) => {
        pts.forEach(([x, y, z]) => {
          if (x < minX) minX = x; if (x > maxX) maxX = x;
          if (y < minY) minY = y; if (y > maxY) maxY = y;
          if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
        });
      };
      addPts(simData.target_path);
      Object.values(simData.runs).forEach((r) => addPts(r.ac_path));
      const cx = 0.5 * (minX + maxX);
      const cy = 0.5 * (minY + maxY);
      const cz = 0.5 * (minZ + maxZ);
      const span = Math.max(maxX - minX, maxY - minY, maxZ - minZ, 200);
      return { cx, cy, cz, span, minZ };
    }

    function project3D(pt, bounds, w, h) {
      const x = pt[0] - bounds.cx;
      const y = pt[1] - bounds.cy;
      const z = pt[2] - bounds.cz;

      const cosY = Math.cos(camYaw), sinY = Math.sin(camYaw);
      const rx = x * cosY - y * sinY;
      const ry = x * sinY + y * cosY;

      const cosP = Math.cos(camPitch), sinP = Math.sin(camPitch);
      const rz = z * cosP - ry * sinP;
      const depth = ry * cosP + z * sinP;

      const scale = (Math.min(w, h) * 0.72 * camZoom) / bounds.span;
      return {
        sx: w * 0.5 + rx * scale,
        sy: h * 0.52 - rz * scale,
        scale,
        depth
      };
    }

    function draw3D() {
      if (!simData) return;
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas3d.getBoundingClientRect();
      canvas3d.width = rect.width * dpr;
      canvas3d.height = rect.height * dpr;
      ctx3d.setTransform(dpr, 0, 0, dpr, 0, 0);

      const w = rect.width, h = rect.height;
      ctx3d.clearRect(0, 0, w, h);

      const bounds = getBounds();
      const floorZ = Math.min(bounds.minZ - 30, 0);

      // Reference ground grid
      ctx3d.strokeStyle = "rgba(148, 163, 184, 0.12)";
      ctx3d.lineWidth = 1;
      const gridHalf = bounds.span * 0.65;
      const step = Math.pow(10, Math.floor(Math.log10(gridHalf))) / 2;
      for (let g = -gridHalf; g <= gridHalf; g += step) {
        const p1 = project3D([bounds.cx + g, bounds.cy - gridHalf, floorZ], bounds, w, h);
        const p2 = project3D([bounds.cx + g, bounds.cy + gridHalf, floorZ], bounds, w, h);
        ctx3d.beginPath(); ctx3d.moveTo(p1.sx, p1.sy); ctx3d.lineTo(p2.sx, p2.sy); ctx3d.stroke();

        const p3 = project3D([bounds.cx - gridHalf, bounds.cy + g, floorZ], bounds, w, h);
        const p4 = project3D([bounds.cx + gridHalf, bounds.cy + g, floorZ], bounds, w, h);
        ctx3d.beginPath(); ctx3d.moveTo(p3.sx, p3.sy); ctx3d.lineTo(p4.sx, p4.sy); ctx3d.stroke();
      }

      // Draw Target Trajectory & 10m Capture Sphere
      if (visible["Target"] && simData.target_path.length > 0) {
        const tIdx = Math.min(currentFrame, simData.target_path.length - 1);
        ctx3d.strokeStyle = "rgba(250, 204, 21, 0.25)";
        ctx3d.setLineDash([4, 4]);
        ctx3d.beginPath();
        simData.target_path.forEach((pt, i) => {
          const p = project3D(pt, bounds, w, h);
          i === 0 ? ctx3d.moveTo(p.sx, p.sy) : ctx3d.lineTo(p.sx, p.sy);
        });
        ctx3d.stroke();
        ctx3d.setLineDash([]);

        ctx3d.strokeStyle = "#facc15";
        ctx3d.lineWidth = 2.2;
        ctx3d.beginPath();
        for (let i = 0; i <= tIdx; i++) {
          const p = project3D(simData.target_path[i], bounds, w, h);
          i === 0 ? ctx3d.moveTo(p.sx, p.sy) : ctx3d.lineTo(p.sx, p.sy);
        }
        ctx3d.stroke();

        const curTgt = simData.target_path[tIdx];
        const tp = project3D(curTgt, bounds, w, h);
        const sphereR = Math.max(6, simData.success_radius_m * tp.scale);
        ctx3d.fillStyle = "rgba(250, 204, 21, 0.16)";
        ctx3d.strokeStyle = "rgba(250, 204, 21, 0.75)";
        ctx3d.lineWidth = 1.2;
        ctx3d.beginPath();
        ctx3d.arc(tp.sx, tp.sy, sphereR, 0, Math.PI * 2);
        ctx3d.fill();
        ctx3d.stroke();

        ctx3d.fillStyle = "#facc15";
        ctx3d.beginPath();
        ctx3d.arc(tp.sx, tp.sy, 4, 0, Math.PI * 2);
        ctx3d.fill();
      }

      // Draw Each Policy Trajectory
      Object.entries(simData.runs).forEach(([name, run]) => {
        if (!visible[name]) return;
        const idx = Math.min(currentFrame, run.ac_path.length - 1);

        // Full ghost path
        ctx3d.strokeStyle = run.color + "33";
        ctx3d.lineWidth = 1.2;
        ctx3d.beginPath();
        run.ac_path.forEach((pt, i) => {
          const p = project3D(pt, bounds, w, h);
          i === 0 ? ctx3d.moveTo(p.sx, p.sy) : ctx3d.lineTo(p.sx, p.sy);
        });
        ctx3d.stroke();

        // Active path up to currentFrame
        ctx3d.strokeStyle = run.color;
        ctx3d.lineWidth = name.includes("LOTF") ? 3.0 : 2.0;
        ctx3d.beginPath();
        for (let i = 0; i <= idx; i++) {
          const p = project3D(run.ac_path[i], bounds, w, h);
          i === 0 ? ctx3d.moveTo(p.sx, p.sy) : ctx3d.lineTo(p.sx, p.sy);
        }
        ctx3d.stroke();

        // Current aircraft marker + altitude drop line
        const curPt = run.ac_path[idx];
        const ap = project3D(curPt, bounds, w, h);
        const gp = project3D([curPt[0], curPt[1], floorZ], bounds, w, h);
        ctx3d.strokeStyle = run.color + "44";
        ctx3d.lineWidth = 1;
        ctx3d.beginPath();
        ctx3d.moveTo(ap.sx, ap.sy);
        ctx3d.lineTo(gp.sx, gp.sy);
        ctx3d.stroke();

        ctx3d.fillStyle = run.color;
        ctx3d.beginPath();
        ctx3d.arc(ap.sx, ap.sy, name.includes("LOTF") ? 5.5 : 4.2, 0, Math.PI * 2);
        ctx3d.fill();
      });

      // Start point marker
      const sp = project3D([0, 0, 500], bounds, w, h);
      ctx3d.fillStyle = "#ffffff";
      ctx3d.beginPath();
      ctx3d.arc(sp.sx, sp.sy, 3.5, 0, Math.PI * 2);
      ctx3d.fill();
    }

    function drawDistChart() {
      if (!simData) return;
      const canvas = document.getElementById("distChart");
      const dpr = window.devicePixelRatio || 1;
      const rect = canvas.getBoundingClientRect();
      canvas.width = rect.width * dpr;
      canvas.height = rect.height * dpr;
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

      const w = rect.width, h = rect.height;
      ctx.clearRect(0, 0, w, h);

      let maxT = 1, maxD = 50;
      Object.values(simData.runs).forEach((r) => {
        maxT = Math.max(maxT, r.times[r.times.length - 1]);
        maxD = Math.max(maxD, ...r.dists);
      });

      const padL = 34, padR = 10, padT = 10, padB = 22;
      const pw = w - padL - padR, ph = h - padT - padB;
      const toX = (t) => padL + (t / maxT) * pw;
      const toY = (d) => padT + ph - (Math.min(d, maxD) / maxD) * ph;

      // 10m Hit radius dashed line
      const y10 = toY(10.0);
      ctx.strokeStyle = "rgba(74, 222, 128, 0.55)";
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(padL, y10);
      ctx.lineTo(w - padR, y10);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#94a3b8";
      ctx.font = "10px sans-serif";
      ctx.fillText("10m", 4, y10 + 3);
      ctx.fillText(Math.round(maxD) + "m", 4, padT + 8);
      ctx.fillText(maxT.toFixed(0) + "s", w - 26, h - 5);

      Object.entries(simData.runs).forEach(([name, run]) => {
        if (!visible[name]) return;
        ctx.strokeStyle = run.color;
        ctx.lineWidth = name.includes("LOTF") ? 2.4 : 1.5;
        ctx.beginPath();
        run.times.forEach((t, i) => {
          const x = toX(t), y = toY(run.dists[i]);
          i === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y);
        });
        ctx.stroke();
      });

      // Current time cursor
      const sampleRun = Object.values(simData.runs)[0];
      const curT = sampleRun.times[Math.min(currentFrame, sampleRun.times.length - 1)] || 0;
      document.getElementById("timeLabel").textContent = `t = ${curT.toFixed(1)}s`;
      const cx = toX(curT);
      ctx.strokeStyle = "rgba(255,255,255,0.4)";
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + ph);
      ctx.stroke();
    }

    function renderAll() {
      timeSlider.value = currentFrame;
      draw3D();
      drawDistChart();
    }

    let lastTick = 0;
    function animLoop(ts) {
      if (playing && simData && ts - lastTick > 35) {
        lastTick = ts;
        currentFrame += playSpeed;
        if (currentFrame >= maxFrames) {
          currentFrame = maxFrames - 1;
          playing = false;
          document.getElementById("playBtn").textContent = "Play";
        }
        renderAll();
      }
      requestAnimationFrame(animLoop);
    }

    window.addEventListener("resize", renderAll);
    fetchSimulation(regimeSelect.value, 203);
    requestAnimationFrame(animLoop);
  </script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            page = HTML_PAGE.replace("__SCENARIOS_JSON__", json.dumps(list(WIND_SCENARIOS.keys())))
            body = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif parsed.path == "/api/simulate":
            qs = parse_qs(parsed.query)
            regime = qs.get("regime", [next(iter(WIND_SCENARIOS.keys()))])[0]
            seed = int(qs.get("seed", ["203"])[0])
            payload = json.dumps(simulate_episode(regime, seed)).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        return  # Keep terminal output clean


def main():
    url = f"http://{HOST}:{PORT}"
    server = HTTPServer((HOST, PORT), DemoHandler)
    print(f"Interactive 3D Interception Demo running at: {url}")
    print("Press Ctrl+C in terminal to stop the server.")
    webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down demo server.")
        server.server_close()


if __name__ == "__main__":
    main()