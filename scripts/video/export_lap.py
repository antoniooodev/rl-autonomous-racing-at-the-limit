"""Drive a policy for the video of the README and export everything the dashboard draws, as one JSON file.

    PYTHONPATH=src python scripts/video/export_lap.py
    PYTHONPATH=src python scripts/video/export_lap.py --tag oracle_limit_w1 --seed 12 --b 0.0

The policy drives two laps from s = 0 at 3 m/s with the mean action, as a protocol lap; the second lap is the flying
lap. Every plant step (100 Hz) of that lap is stored with the axle forces of the step, and every decision (20 Hz) with
the observation, the mean action, its standard deviation and the value of the critic. The file also holds the track
edges, the flying minimum-time lap of the same b (``outputs/trajectories/reference_b<b>.npz``, from
``scripts/figures/record_laps.py --only reference``) and the Pacejka coefficients of the two axles.

Output: outputs/video/<tag>_s<seed>_b<b>.json, read by scripts/video/dashboard.html.

The default policy (nominal_limit, seed 12) comes from training; the results release (scripts/fetch_results.py) holds
nominal_limit_cont, randomised_limit_w1 and oracle_limit_w1 of seed 12, which run with --tag.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from stable_baselines3 import PPO

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from thesis_plots import CATALUNYA, frenet_to_world

from contextual_bicycle_pacejka.env import environment
from contextual_bicycle_pacejka.env.environment import RacingEnv
from contextual_bicycle_pacejka.env.setup_sampling import sample_setup
from contextual_bicycle_pacejka.env.stages import make_stage
from contextual_bicycle_pacejka.model.tires import (
    compute_lateral_scales,
    compute_saturation_threshold,
    pacejka_coefficients,
)
from contextual_bicycle_pacejka.model.track import RealTrack
from contextual_bicycle_pacejka.spec.constants import (
    AIR_DENSITY,
    DECISION_DT,
    DELTA_MAX,
    DRAG_AREA_M2,
    DT,
    LF,
    LR,
    OBS_DIM,
    WHEEL_POWER_W,
)

STAGE = 7
START_SPEED_MPS = 3.0
LAPS = 2
STEP_CHANNELS = ("t", "s", "ey", "epsi", "vx", "vy", "r", "delta", "x", "y", "psi", "ax", "ay", "alpha_f", "alpha_r",
                 "fx_f", "fx_r", "fy_f", "fy_r", "fz_f", "fz_r", "cap_f", "cap_r", "drag", "power", "tau")
DECISION_CHANNELS = ("t", "s", "delta_ref", "tau", "tau_rate", "mean_steer", "mean_tau_rate", "std_steer",
                     "std_tau_rate", "value")


def rounded(values: np.ndarray, digits: int) -> list[float]:
    return [round(float(v), digits) for v in values]


def drive(model_path: Path, b: float) -> tuple[dict[str, np.ndarray], dict[str, Any], RealTrack]:
    """Drive the policy for LAPS laps; return the plant steps, the decisions and the track."""
    torch.set_num_threads(1)
    track = RealTrack(CATALUNYA)
    model = PPO.load(model_path, device="cpu")
    oracle = model.observation_space.shape[0] == OBS_DIM + 1
    env = RacingEnv(track, make_stage(STAGE, track), b_range=(b, b), oracle=oracle)

    steps: list[dict[str, float]] = []
    plant_step = environment.step_plant

    def recording_step(state, action, setup, memory, track_, dt):
        next_state, next_memory, diag = plant_step(state, action, setup, memory, track_, dt)
        lam_f, lam_r = compute_lateral_scales(setup.b)
        cap = []
        for fx, fz, lam in ((diag["Fx_f"], diag["Fz_f"], lam_f), (diag["Fx_r"], diag["Fz_r"], lam_r)):
            mu_fz = setup.mu * fz
            cap.append(lam * mu_fz * math.sqrt(max(1.0 - (fx / mu_fz) ** 2, 0.0)))
        steps.append({
            "t": len(steps) * DT + DT, "s": next_state.s, "ey": next_state.ey, "epsi": next_state.epsi,
            "vx": next_state.vx, "vy": next_state.vy, "r": next_state.yaw_rate, "delta": next_state.delta,
            "ax": diag["F_body_x"] / setup.m, "ay": diag["F_body_y"] / setup.m,
            "alpha_f": diag["alpha_f"], "alpha_r": diag["alpha_r"], "fx_f": diag["Fx_f"], "fx_r": diag["Fx_r"],
            "fy_f": diag["Fy_f"], "fy_r": diag["Fy_r"], "fz_f": diag["Fz_f"], "fz_r": diag["Fz_r"],
            "cap_f": cap[0], "cap_r": cap[1], "drag": 0.5 * AIR_DENSITY * DRAG_AREA_M2 * state.vx ** 2,
            "power": max(diag["Fx_r"], 0.0) * state.vx, "tau": float(action[1]),
        })
        return next_state, next_memory, diag

    environment.step_plant = recording_step
    try:
        obs, _ = env.reset(options={"initial_s": 0.0, "initial_vx": START_SPEED_MPS})
        decisions: dict[str, list[Any]] = {key: [] for key in DECISION_CHANNELS}
        decisions["obs"] = []
        while env.state.s < LAPS * track.track_length:
            with torch.no_grad():
                tensor = model.policy.obs_to_tensor(obs)[0]
                dist = model.policy.get_distribution(tensor)
                mean = dist.distribution.mean.numpy()[0]
                std = dist.distribution.stddev.numpy()[0]
                value = float(model.policy.predict_values(tensor).numpy()[0, 0])
            t = len(steps) * DT
            for key, val in (("t", t), ("s", env.state.s), ("mean_steer", mean[0]), ("mean_tau_rate", mean[1]),
                             ("std_steer", std[0]), ("std_tau_rate", std[1]), ("value", value)):
                decisions[key].append(float(val))
            decisions["obs"].append(obs[:OBS_DIM].astype(float))
            action = model.predict(obs, deterministic=True)[0]
            obs, _, terminated, _, info = env.step(action)
            decisions["delta_ref"].append(env.delta_ref)
            decisions["tau"].append(env.tau)
            decisions["tau_rate"].append(env.tau_rate)
            if terminated:
                raise RuntimeError(f"the policy left the track: {info['failure']} at s = {env.state.s:.1f} m")
    finally:
        environment.step_plant = plant_step
    data = {key: np.array([row[key] for row in steps]) for key in steps[0]}
    data["x"], data["y"], data["psi"] = frenet_to_world(data["s"], data["ey"], data["epsi"], real=track)
    return data, decisions, track


def flying_window(t: np.ndarray, s: np.ndarray, length: float, pad: float) -> tuple[np.ndarray, float]:
    """Indices of the flying lap (with ``pad`` seconds before it) and the time of the crossing of s = L."""
    t0 = float(np.interp(length, s, t))
    keep = np.flatnonzero((t >= t0 - pad) & (s <= 2.0 * length + 5.0))
    return keep, t0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", default="nominal_limit")
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--b", type=float, default=0.0)
    parser.add_argument("--model", default="stage7", help="model file name without .zip")
    parser.add_argument("--models", type=Path, default=Path("outputs/models"))
    parser.add_argument("--output", type=Path, default=Path("outputs/video"))
    args = parser.parse_args()

    data, decisions, track = drive(args.models / args.tag / f"s{args.seed}" / f"{args.model}.zip", args.b)
    length = track.track_length
    keep, t0 = flying_window(data["t"], data["s"], length, pad=2.0)
    lap_time = float(np.interp(2.0 * length, data["s"], data["t"]) - t0)

    steps = {key: data[key][keep] for key in STEP_CHANNELS}
    steps["t"] = steps["t"] - t0
    steps["s"] = steps["s"] - length
    digits = {"t": 3, "s": 2, "x": 2, "y": 2, "psi": 5, "epsi": 5, "delta": 5, "alpha_f": 5, "alpha_r": 5, "r": 4}

    dec_t = np.array(decisions["t"])
    dec_s = np.array(decisions["s"])
    dkeep = np.flatnonzero((dec_t >= t0 - 2.5) & (dec_s <= 2.0 * length + 5.0))
    dec = {key: np.array(decisions[key])[dkeep] for key in DECISION_CHANNELS}
    dec["t"] = dec["t"] - t0
    dec["s"] = dec["s"] - length
    obs = np.array(decisions["obs"])[dkeep]

    ref_file = Path(f"outputs/trajectories/reference_b{args.b:+.2f}.npz")
    with np.load(ref_file) as ref:
        ref_x, ref_y, ref_psi = frenet_to_world(ref["s"], ref["ey"], ref["epsi"], real=track)
        reference = {"t": rounded(ref["t"], 3), "s": rounded(ref["s"], 2), "x": rounded(ref_x, 2),
                     "y": rounded(ref_y, 2), "psi": rounded(ref_psi, 5), "vx": rounded(ref["vx"], 3),
                     "lap_time": float(ref["lap_time"]), "s_grid": rounded(ref["s_grid"], 2),
                     "t_grid": rounded(ref["t_grid"], 3)}

    s_track = np.arange(0.0, length, 2.0)
    w_left, w_right = track.boundaries_many(s_track)
    cx, cy, cpsi = frenet_to_world(s_track, np.zeros_like(s_track), real=track)
    stage = make_stage(STAGE, track)
    setup = sample_setup(np.random.default_rng(0), (args.b, args.b))
    setup_peak = [compute_saturation_threshold(setup, axle) for axle in ("front", "rear")]

    out = {
        "meta": {"tag": args.tag, "seed": args.seed, "b": args.b, "lap_time": lap_time,
                 "reference_lap_time": reference["lap_time"], "dt": DT, "decision_dt": DECISION_DT,
                 "delta_max": DELTA_MAX, "wheel_power": WHEEL_POWER_W, "lf": LF, "lr": LR, "mass": 1400.0,
                 "length": length},
        "tyres": {axle: dict(zip("BCE", pacejka_coefficients(axle)), alpha_sat=peak)
                  for axle, peak in zip(("front", "rear"), setup_peak)},
        "track": {"s": rounded(s_track, 1), "x": rounded(cx, 2), "y": rounded(cy, 2), "psi": rounded(cpsi, 5),
                  "w_left": rounded(w_left, 2), "w_right": rounded(w_right, 2),
                  "kappa": rounded(track.kappa_many(s_track), 5)},
        "preview": rounded(stage.preview, 2),
        "obs_scales": {"speed": stage.scales.speed, "yaw_rate": stage.scales.yaw_rate,
                       "lateral": stage.scales.lateral, "curvature": stage.scales.curvature},
        "steps": {key: rounded(values, digits.get(key, 1)) for key, values in steps.items()},
        "decisions": {**{key: rounded(values, 4) for key, values in dec.items()},
                      "obs": [rounded(row, 3) for row in obs]},
        "reference": reference,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.tag}_s{args.seed}_b{args.b:+.2f}.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(f"{path}: flying lap {lap_time:.2f} s, minimum-time lap {reference['lap_time']:.2f} s, "
          f"{len(keep)} plant steps, {len(dkeep)} decisions, {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
