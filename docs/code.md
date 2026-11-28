---
title: Code and tests
nav_order: 6
---

# Code and tests
{: .no_toc }

How the repository is organised and what the tests check.
{: .fs-6 .fw-300 }

1. TOC
{:toc}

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
    video/        the dashboard video
data/tracks/      the Catalunya circuit
docs/             this site: method, findings, related work and figures
tests/            plant and environment against golden rollouts, balance index, minimum-time lap, learning, evaluation
```

The plant is pure NumPy and SciPy and does not depend on Gymnasium; the environment wraps it, and the learning code
wraps the environment. The minimum-time lap writes the same plant in CasADi and is only used to measure the policies.
Every number of the model, with its unit, is in `spec/constants.py`. The file-by-file description is in
[Method](method.md).

## Scripts

| Script | What it does |
|---|---|
| `train_curriculum.py` | trains a PPO policy through the speed stages, each starting from the weights of the previous one |
| `evaluate_stage.py`, `evaluate_balance.py` | drive the protocol laps of a policy, at one car or over a grid of `b` |
| `min_time_lap.py` | solves the minimum-time lap of a car, optionally on a narrowed track |
| `compare_with_reference.py` | compares the protocol laps with the minimum-time lap and applies the criterion of the limit |
| `edge_usage.py` | measures how much of the track width the policies use, and how much of their lap time a narrower line explains |
| `diagnose_mean_action.py` | compares the mean action with the stochastic policy |
| `summarise_balance.py` | summarises the study over the balance index |
| `check_balance_index.py` | measures the balance index on the plant and applies its criterion |
| `measure_throughput.py` | measures the decisions per second of the environment |
| `fetch_results.py` | downloads the recorded results of the release |
| `figures/` | records laps and draws the figures of these pages |
| `video/` | exports a lap at plant resolution and renders the dashboard video |

## Tests

```bash
pytest
```

| Test file | What it checks |
|---|---|
| `test_plant.py` | exact agreement of the plant with reference rollouts on the Catalunya centreline |
| `test_environment.py` | layouts, stages, action integration, top speed, reward, failures, starts and the Oracle input |
| `test_vec_env.py` | the vectorised environment gives the same results as a single one |
| `test_tracks.py` | the stored centreline reference is reproduced from the TUM centreline |
| `test_balance.py` | the balance index: neutral at `b = 0`, constant static lateral capacity, ordered handling |
| `test_balance_study.py` | the grid of `b`, paired differences, regret and the rule of a clear gap |
| `test_min_time.py` | the equations of the minimum-time lap are the plant's |
| `test_learning.py` | the PPO configuration, starting from another model's weights, the training curves |
| `test_laps.py` | protocol laps, the point-mass yardstick and the stage criterion |
| `test_action_noise.py` | a policy with a fraction of its action noise, and the mean of a clipped Gaussian |

## Earlier version

An earlier version of this project, which trained policies by imitation of a model-based teacher, is kept at the tag
[`legacy-imitation`](https://github.com/antoniooodev/rl-autonomous-racing-at-the-limit/tree/legacy-imitation).
