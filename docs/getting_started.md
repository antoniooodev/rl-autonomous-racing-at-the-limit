---
title: Getting started
nav_order: 2
---

# Getting started
{: .no_toc }

Install the package, use the environment, train a policy and measure it against the minimum-time lap.
{: .fs-6 .fw-300 }

1. TOC
{:toc}

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/antoniooodev/rl-autonomous-racing-at-the-limit.git
cd rl-autonomous-racing-at-the-limit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # add ",reference" for the minimum-time lap (CasADi)
pytest                             # plant, environment, tracks, learning and evaluation, in seconds
```

## Use the environment

The environment follows the Gymnasium interface. The observation holds the car's speeds and heading, its last
commands, the friction and a 30-point preview of the track; the action is a steering reference and a rate of the
throttle-brake command, both in [−1, 1]. With `oracle=True` the balance index `b` is appended to the observation.

```python
import numpy as np
from contextual_bicycle_pacejka.env import make_env

env = make_env("data/tracks/catalunya/reference.npz", stage=7, b_range=(-0.21, 0.03), oracle=True)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.5], dtype=np.float32))
```

## Train a policy at the limit

About 8 hours on 10 cores for 600 million decisions:

```bash
python scripts/train_curriculum.py --seed 10 --stages 7 --budget 600000000 --gamma 0.995 --tag nominal_limit
```

## Measure it against the minimum-time lap

Solve the minimum-time lap of the car, drive the policy from standing starts, and compare the two:

```bash
python scripts/min_time_lap.py --b 0 --standing-starts
python scripts/evaluate_balance.py --tag nominal_limit --stage 7 --grid 0 --seeds 10 11 12 13 14 --name nominal_limit
python scripts/compare_with_reference.py --evaluation outputs/evaluation/balance/nominal_limit.json
```

## Rebuild the figures and the video without training

The recorded results (90 MB) are attached to the release
[`results-v1`](https://github.com/antoniooodev/rl-autonomous-racing-at-the-limit/releases/tag/results-v1):

```bash
python scripts/fetch_results.py
python scripts/figures/make_readme_figures.py
python scripts/video/export_lap.py --tag nominal_limit_cont
cd scripts/video && npm install && node render_video.mjs --data /outputs/video/nominal_limit_cont_s12_b+0.00.json
```

The scripts write to `outputs/`, which is not tracked. The video needs Node and ffmpeg.
