# RL Autonomous Racing at the Limit

**Model-free reinforcement learning that drives a race car at the limit of grip.** PPO policies learn to lap the
Circuit de Barcelona-Catalunya in a simulated GT4-class car only from interaction with the simulator: no demonstrations,
no reference line, no safety shield. They lap on average 4.5 % from the minimum-time lap of the same car.

<!-- VIDEO: replace this image with the URL of the uploaded MP4 (outputs/video/lap.mp4) -->
<p align="center"><img src="docs/figures/dashboard.jpg" alt="Dashboard of a PPO policy braking into turn 1 of Catalunya at the limit" width="100%"></p>

<sub>A flying lap of the Nominal policy (seed 12), turns 1–3 in real time. Chase and overhead cameras, with the car's
own path and the ghost of the minimum-time lap; each axle's Pacejka curve scaled by its current lateral capacity, with
the operating point and its friction circle; loads, forces and grip used; the policy's 100-entry observation, its
actions with their standard deviation, and the critic's value; the live gap to the minimum-time lap.</sub>

| **+3.8 %** | **49 / 50** | **50 / 50** | **+0.24 s** |
| :---: | :---: | :---: | :---: |
| best flying lap from the minimum-time lap (132.64 s vs 127.83 s) | protocol laps completed by five seeds trained from random weights | laps of every car of the training range, held-out cars included | at most, the lap time that knowing the car's balance gains |

## What it does

- **The car.** A single-track (bicycle) model in the Frenet frame of the centreline, with Pacejka tyres and combined
  slip, inertial load transfer, aerodynamic drag and the power limit of a Porsche 718 Cayman GT4. NumPy, 100 Hz.
- **The policy.** PPO (Stable-Baselines3) at 20 Hz. It observes the car's state and a preview of the track widths and
  curvature (100 numbers); it commands the steering and the rate of the throttle-brake. It is rewarded for progress
  along the centreline, and nothing tells it where the tyres peak.
- **The yardstick.** A minimum-time lap of the same plant, solved as an optimal-control problem with CasADi, measures
  how far each policy is from the limit. No policy ever sees it.
- **The question.** How does such a policy cope with cars that handle differently? One scalar, the balance index `b`,
  moves lateral grip between the axles: understeer for `b < 0`, oversteer for `b > 0`. A **Nominal** policy trained
  on `b = 0` is compared with a **Randomised** one trained on a range of `b` and an **Oracle** that also observes `b`.

## Results

- **PPO from random weights drives at the limit.** Five seeds, 600 M decisions each, complete 49 of 50 laps from
  standing starts at a mean +4.51 % [3.84, 5.21] from the minimum-time lap; longer training brings them to +3.0–3.6 %.
- **Most of the remaining gap is the line, not the grip.** The policies brake at the same points and carry nearly the
  same corner speeds, but leave the outside of the corners unused: a minimum-time lap confined to the width a policy
  actually uses explains a median 88 % of its gap.
- **At the limit, the balance of the car matters on every corner.** The Nominal policy drives only cars within ±0.03
  of its own `b`. Randomised and Oracle policies drive every car of their range, held-out values included, at
  3.5–5 % from each car's own minimum-time lap; randomising costs 0.3–1.3 % of lap time, not reliability.
- **Knowing `b` changes how the car is driven, not how fast.** The Oracle adapts its corner entry and apex speed like
  the minimum-time lap does, but gains at most 0.24 s inside the range, below the 0.5 s fixed in advance: a policy with
  memory is not needed here. Its advantage is outside the range, on more oversteering cars.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/lap_profiles.png">
  <img src="docs/figures/light/lap_profiles.png" alt="speed and time gap of the flying laps against the minimum-time lap">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/balance_heatmaps.png">
  <img src="docs/figures/light/balance_heatmaps.png" alt="laps completed and distance from the limit over the balance index">
</picture>

<sub>Top: speed and time gap of the flying laps against the minimum-time lap. Bottom: laps completed out of 50 and mean
distance from each car's minimum-time lap, over 13 values of `b`; boxes mark each training range, diamonds the held-out
values.</sub>

All numbers, figures and confidence intervals are in **[docs/findings.md](docs/findings.md)**; the plant, the
environment, the learning problem, the training and the evaluation, file by file, in **[docs/method.md](docs/method.md)**.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add the "reference" extra (CasADi) for the minimum-time lap
pytest                             # plant, environment, tracks, learning and evaluation (seconds)
```

```python
from contextual_bicycle_pacejka.env import make_env
import numpy as np

env = make_env("data/tracks/catalunya/reference.npz", stage=7, b_range=(-0.21, 0.03), oracle=True)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.5], dtype=np.float32))
```

## Reproduce

| Step | Command |
| --- | --- |
| Train a policy at the limit (600 M decisions, about 8 h on 10 cores) | `python scripts/train_curriculum.py --seed 10 --stages 7 --budget 600000000 --gamma 0.995 --tag nominal_limit` |
| Minimum-time lap of a car | `python scripts/min_time_lap.py --b 0 --standing-starts` |
| Protocol laps against the minimum-time lap | `python scripts/evaluate_balance.py --tag nominal_limit --stage 7 --grid 0 --seeds 10 11 12 13 14` |
| Or download the recorded results (90 MB) instead of training | `python scripts/fetch_results.py` |
| Figures | `python scripts/figures/record_laps.py && python scripts/figures/make_readme_figures.py` |
| Video | `python scripts/video/export_lap.py && (cd scripts/video && npm install && node render_video.mjs)` |

Everything is written to `outputs/`, which is not tracked. The scripts need `PYTHONPATH=src` unless the package is
installed. The video needs Node and ffmpeg: the dashboard (`scripts/video/dashboard.html`, three.js) draws each frame
from a lap exported at plant resolution, and a headless Chromium captures it.

## Repository layout

```
src/contextual_bicycle_pacejka/
    model/       vehicle plant, tyres, load transfer, powertrain, track, observation, failures, reward
    env/         Gymnasium environment at 20 Hz, vectorised form, speed stages, setup sampling
    learning/    PPO configuration, training monitor, speed curriculum
    reference/   minimum-time lap (evaluation only)
    evaluation/  protocol laps, corners, distance from the limit, evaluation over b, statistics
    spec/        constants and vector layouts;  tracks/  centreline reference from the TUM database
data/tracks/     the Catalunya circuit
scripts/         training, evaluation, minimum-time lap, analysis; figures/ and video/
docs/            method, findings and figures
tests/           plant and environment against golden rollouts, balance index, minimum-time lap, learning, evaluation
```

An earlier line of this project, which trained policies by imitation of a model-based teacher, is kept at the tag
`legacy-imitation`.

## License

The code is released under the [MIT License](LICENSE). The Catalunya centreline in
`data/tracks/catalunya/tum_centerline.csv` comes from the [TUM racetrack database](https://github.com/TUMFTM/racetrack-database)
and keeps its own licence, the [LGPL-3.0](data/tracks/LICENSE-TUM-racetrack-database).
