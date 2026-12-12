<h1 align="center">RL Autonomous Racing at the Limit</h1>

<p align="center">
  <b>Model-free reinforcement learning that drives a race car at the limit of grip.</b><br>
  PPO, a single-track Pacejka car on the Circuit de Barcelona-Catalunya, and a minimum-time lap that measures how close it gets.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="Stable-Baselines3" src="https://img.shields.io/badge/Stable--Baselines3-PPO-1f8a7a">
  <img alt="Gymnasium" src="https://img.shields.io/badge/Gymnasium-environment-1c3236">
  <a href="LICENSE"><img alt="MIT licence" src="https://img.shields.io/badge/licence-MIT-lightgrey"></a>
</p>

<p align="center">
  <a href="#the-problem">Problem</a> ·
  <a href="#the-approach">Approach</a> ·
  <a href="#what-we-found">Findings</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#usage">Usage</a> ·
  <a href="docs/method.md">Method in detail</a>
</p>

https://github.com/user-attachments/assets/2aa27175-e365-4c73-82dd-88943ebe4d63

<p align="center"><sub>The Nominal policy (seed 12) on a flying lap, turns 1–3 in real time: chase and overhead cameras with
the ghost of the minimum-time lap, the Pacejka curve and friction circle of each axle, loads and grip used, the
policy's observation, actions and value, and the live gap to the minimum-time lap.</sub></p>

## The problem

A racing driver is fast because they drive **at the limit of grip**: through every corner the tyres work at the slip
angle where their force peaks, and the car is one small mistake away from sliding off. Below that limit the car is
slow; beyond it, the tyres lose force and the car spins or runs wide. The fastest lap lies exactly on that edge.

That makes the limit a hard place for reinforcement learning. A policy learns by trying, and at the limit almost
every exploratory mistake ends the lap; the reward for going a little faster sits right next to the penalty for going
too fast. Most work on learned racing sidesteps this with help from a model: a reference racing line to follow,
demonstrations from an expert or a controller, or a safety layer that overrides the policy near the limit.

This project asks whether a policy can get there **without any of that**, learning only from trial and error in a
simulator, and how close to the true limit it gets. It then asks a second, practical question: a policy learned on one
car meets a car that handles differently, with a little more grip at the front or at the rear. **Does it still drive
it?**

## The approach

**A car where the limit is real.** The simulator is a single-track (bicycle) model with Pacejka tyres: lateral force
rises with slip angle, peaks, and falls beyond the peak, and braking or accelerating takes grip away from cornering
(combined slip). Weight shifts between the axles under braking and acceleration, drag and a 249 kW power limit shape
the straights. The car is a Porsche 718 Cayman GT4 on the Circuit de Barcelona-Catalunya.

**A policy that is told nothing about how to drive.** The policy sees the car's speeds and heading, its own last
commands, and a preview of the track ahead: its curvature and width at 30 points up to 320 m away. It is not given a
racing line, a target speed or a braking point. It commands the steering and the throttle-brake, and it is rewarded
for the distance it covers along the track, with a penalty for leaving it. It trains with PPO on 320 cars in parallel,
each starting from a random point of the lap at a random speed it can still survive.

**A ruler the policy never sees.** To know how far from the limit the policy is, the same car is driven by optimal
control: a minimum-time lap solved with CasADi, the fastest lap the car can physically do. It is used only to measure.

**A family of cars.** One number, the balance index `b`, moves lateral grip between the front and the rear axle at a
constant total: negative values give an understeering car, positive values an oversteering one. Three policies are
compared: a **Nominal** one trained on the original car, a **Randomised** one trained on a range of cars without being
told which one it drives, and an **Oracle** that is told.

```mermaid
flowchart LR
    P["PPO policy"] -- "steering, throttle-brake · 20 Hz" --> E
    subgraph E [Simulator]
        V["single-track car · 100 Hz<br/>Pacejka tyres, load transfer,<br/>drag, power limit"]
    end
    E -- "car state + track preview" --> P
    E -- "reward: progress − failure" --> P
    E -. "laps" .-> M["distance from the limit"]
    O["minimum-time lap<br/>(optimal control)"] -. "evaluation only" .-> M
```

## What we found

**1. Trial and error alone reaches the limit.** Trained from random weights, the policy laps Catalunya about 4–5 %
slower than the fastest lap the car can do: about five seconds on a lap of 128. It completes practically every lap from
standing starts, and five independent training runs end up within two percentage points of each other. It brakes within a few
metres of where optimal control brakes and follows the same speed profile on the straights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/lap_vs_optimum.png">
  <img src="docs/figures/light/lap_vs_optimum.png" alt="speed along the lap and time behind the minimum-time lap, for the policy and for optimal control">
</picture>

<sub>Speed along the lap (top) and time behind the minimum-time lap (bottom) for the five training seeds, seed 12
highlighted. The speed profiles lie on top of each other; the gap grows by small steps in every corner, not in one
place.</sub>

**2. What is missing is the line, not the grip.** The policy takes nearly the optimal line through every corner, but
a narrower one: it does not use the outside of the track at corner entry and exit, staying 2.5–4 m from the edge where
the optimal lap touches it. Solving the optimal lap again on a track narrowed to the width the policy actually uses
explains most of the gap; on that narrower track the policy's corner speeds are already as high as the optimum's. In
other words, the policy has learned to use the tyres; it has not learned to open the corner. Two causes are plausible:
the reward measures progress along the centreline, which favours the inside of a corner, and the policy keeps a
margin from the edges for the random noise it drives with during training. A reward that pays for a corner only once
it is completed did not widen the line consistently.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/racing_lines.png">
  <img src="docs/figures/light/racing_lines.png" alt="lateral position of the policy and of the minimum-time lap through three corners, on the track unrolled">
</picture>

<sub>The track unrolled through three corners: distance along the lap across, position between the two edges up. The
minimum-time lap runs from edge to edge; the policy cuts the same shape a few metres narrower. The lines of all six
grip-limited corners, for every policy, are in [docs/findings.md](docs/findings.md).</sub>

**3. It drives with a safety margin on the rear.** Optimal control holds both axles at their peak slip through every
fast corner. The policy pushes the front axle to and beyond its peak but keeps the rear below it: it drives with
understeer, a stable car bought with a slower corner.

**4. A car that handles differently breaks a specialised policy.** The Nominal policy, trained on one car, drives only cars very close to it:
moving 2 % of the lateral grip to the front axle is enough for it to lose every lap. At the limit there is no slack:
every corner depends on how much grip each axle has.

**5. Training on many cars fixes it at a small cost.** The Randomised policy, which never knows which car it drives,
completes every lap on all but the most oversteering cars of its training range, including the cars held out of
training, within about 5 % of each car's own optimum.
On the original car it gives up a fraction of a second to about 1.7 s, more the wider the range of cars it learned.

**6. Being told the car changes how it drives, not how fast.** The Oracle adapts like optimal control does: on an
oversteering car it enters the slowest corner slower and carries more speed through the apex. Yet inside the training
range this gains less than a quarter of a second per lap, under the half second set in advance as worth a policy with
memory. Knowing the car only pays off beyond the training range, on more oversteering cars, where the Oracle still
completes most laps and the Randomised policy none.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/dark/robustness.png">
  <img src="docs/figures/light/robustness.png" alt="laps completed and distance from each car's own limit over the balance index, for the three policies">
</picture>

<sub>Fifty laps per car (5 seeds × 10 starts) on cars from understeering (left) to oversteering (right); bands are 95 %
intervals. The Nominal policy holds only near the car it trained on; the Randomised and Oracle policies finish every
lap over most of their training range (shaded). Every policy and range is in the heatmaps of
[docs/findings.md](docs/findings.md).</sub>

**What this means for learned racing drivers.** A progress reward and enough parallel experience are enough to reach
the limit of a car without demonstrations or a reference line. The remaining time is in the racing line, so that is
where the reward design matters. And randomising the car during training is a cheap, effective way to make a policy
robust to the car it meets; an explicit estimate of the car is only worth adding outside the range it trained on.

Every number, with its confidence interval and the protocol behind it, is in [docs/findings.md](docs/findings.md);
the simulator, the environment, the training and the evaluation are described file by file in
[docs/method.md](docs/method.md).

## Installation

```bash
git clone https://github.com/antoniooodev/rl-autonomous-racing-at-the-limit.git
cd rl-autonomous-racing-at-the-limit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",reference" for the minimum-time lap (CasADi)
pytest                             # plant, environment, tracks, learning and evaluation, in seconds
```

## Usage

**Use the environment.**

```python
import numpy as np
from contextual_bicycle_pacejka.env import make_env

env = make_env("data/tracks/catalunya/reference.npz", stage=7, b_range=(-0.21, 0.03), oracle=True)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.5], dtype=np.float32))
```

**Train a policy at the limit** (about 8 hours on 10 cores):

```bash
python scripts/train_curriculum.py --seed 10 --stages 7 --budget 600000000 --gamma 0.995 --tag nominal_limit
```

**Measure it against the minimum-time lap:**

```bash
python scripts/min_time_lap.py --b 0 --standing-starts
python scripts/evaluate_balance.py --tag nominal_limit --stage 7 --grid 0 --seeds 10 11 12 13 14 --name nominal_limit
python scripts/compare_with_reference.py --evaluation outputs/evaluation/balance/nominal_limit.json
```

**Rebuild the figures and the video without training**, from the recorded results (90 MB, release
[`results-v1`](https://github.com/antoniooodev/rl-autonomous-racing-at-the-limit/releases/tag/results-v1)):

```bash
python scripts/fetch_results.py
python scripts/figures/make_readme_figures.py
python scripts/video/export_lap.py --tag nominal_limit_cont
cd scripts/video && npm install && node render_video.mjs --data /outputs/video/nominal_limit_cont_s12_b+0.00.json
```

The scripts write to `outputs/`, which is not tracked. The video needs Node and ffmpeg. The figures are drawn in Inter:
if it is not installed, `FIGURES_FONT_DIR` points at a folder of its font files.

## Repository structure

```
src/contextual_bicycle_pacejka/
    model/        plant, tyres, load transfer, powertrain, track, observation, failures, reward
    env/          Gymnasium environment, vectorised form, speed stages, setup sampling
    learning/     PPO configuration, training monitor, speed curriculum
    reference/    minimum-time lap (evaluation only)
    evaluation/   protocol laps, corners, distance from the limit, evaluation over b, statistics
    spec/         constants and vector layouts
    tracks/       centreline reference from the TUM racetrack database
scripts/          training, evaluation, minimum-time lap, analysis
    figures/      recorded laps and figures
    video/        the dashboard video of the README
data/tracks/      the Catalunya circuit
docs/             method, findings and figures
tests/            plant and environment against golden rollouts, balance index, minimum-time lap, learning, evaluation
```

An earlier version of this project, which trained policies by imitation of a model-based teacher, is kept at the tag
`legacy-imitation`.

## Citation

```bibtex
@software{tangaro2026rlracing,
  author = {Tangaro, Antonio},
  title  = {{RL Autonomous Racing at the Limit}: model-free reinforcement learning at the limit of grip},
  year   = {2026},
  url    = {https://github.com/antoniooodev/rl-autonomous-racing-at-the-limit}
}
```

## Acknowledgements

The progress reward and the PPO configuration follow Czechmanowski et al. (IROS 2025); the tyre shape factors are the
identified AV-24 values of Jardali et al.; PPO is the implementation of
[Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3); the circuit comes from the
[TUM racetrack database](https://github.com/TUMFTM/racetrack-database).

## License

The code is released under the [MIT License](LICENSE). The Catalunya centreline in
`data/tracks/catalunya/tum_centerline.csv` keeps its own licence, the
[LGPL-3.0](data/tracks/LICENSE-TUM-racetrack-database).
