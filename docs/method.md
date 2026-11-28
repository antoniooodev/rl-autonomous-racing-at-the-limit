# Method

How the simulator, the environment, the learning problem, the training and the evaluation are built, file by file. The results are in [findings.md](findings.md); the summary is in the [README](https://github.com/antoniooodev/rl-autonomous-racing-at-the-limit#readme).

## 1. Vehicle plant — `model/`

The car is a **single-track (bicycle) model** written in the **Frenet frame** of the circuit's centreline: the car is described by how far along the centreline it is (`s`), how far to its side (`e_y`) and how its heading differs from the centreline's (`e_psi`). The plant is pure NumPy/SciPy with no Gymnasium dependency, and every quantity is float64.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/vehicle_model.png">
  <img src="figures/light/vehicle_model.png" alt="single-track model in the Frenet frame of the centreline">
</picture>

| File                     | Content                                                                                                                                       |
| ------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------- |
| `model/state.py`         | `VehicleState` (7 states), `VehicleMemory` (previous-step forces for load transfer), `SetupVector` (5 setup parameters), `AdmissibilityError` |
| `model/actuator.py`      | first-order steering lag                                                                                                                      |
| `model/tires.py`         | slip angles, lateral capacity scales of the balance index, combined-slip capacity, Pacejka lateral force, peak slip angle `alpha_sat`         |
| `model/load_transfer.py` | longitudinal load transfer from the previous step                                                                                             |
| `model/powertrain.py`    | rear-wheel drive, power limit, brake bias, friction limit on the longitudinal forces, top-speed bound of a stage                              |
| `model/dynamics.py`      | `step_plant`: one 10 ms step in causal order                                                                                                  |
| `model/point_mass.py`    | point-mass speed profile and lap time of a circuit: a yardstick and the bound of the start speeds                                            |
| `model/handling.py`      | steady state: constant-radius trim, understeer gradient, lateral limit, yaw stability and critical speed                                      |
| `model/track.py`         | `RealTrack`: periodic-spline centreline with the track widths (see section 2)                                                                 |
| `model/observation.py`   | the observation of the racing policies (see section 4)                                                                                        |
| `model/termination.py`   | failures: off track, spin, stall                                                                                                              |
| `model/reward.py`        | reward of one decision: normalised progress, action rate, failure                                                                             |
| `spec/constants.py`      | every number of the model, with its unit                                                                                                      |

**Fixed vehicle data** (`spec/constants.py`): `l_f = 1.2 m`, `l_r = 1.4 m`, `I_z = 1800 kg m²`, `A_MAX = 8 m/s²`, `D_MAX = 12 m/s²`, front brake share `BETA_BRAKE = 0.65`, steering limit `DELTA_MAX = 0.5 rad`, integration step `DT = 0.01 s` (100 Hz, explicit Euler).

**Drag and power** of a GT4-class car, the Porsche 718 Cayman GT4 (EU technical data: 309 kW, `cd x A = 0.69 m²`, 304 km/h, 1420 kg): drag area `0.69 m²`, air density `1.2 kg/m³`, and a power at the wheels of 249 kW, the power that holds the published top speed against the drag (the plant has no rolling resistance or driveline losses). `PlantOptions` switches the inertial load transfer, the drag and the power limit; `ORIGINAL_PLANT` switches all three off and reproduces the original plant bit for bit (the original load transfer used `(Fx_r + Fx_f cos delta) / m + vy r`, which unloaded an axle in a slide).

### One plant step

`step_plant(state, action, setup, memory, track, dt)` advances the car by one step. The order is causal: the load transfer uses the forces of the **previous** step, so there is no algebraic loop.

```mermaid
flowchart TD
    A["action [delta_cmd, tau]<br/>clipped to the action box"] --> B
    B["1 · steering actuator<br/>delta += (delta_cmd − delta) / tau_d · dt"] --> C
    C["2 · slip angles<br/>alpha_f = delta − atan2(vy + l_f r, vx)<br/>alpha_r = −atan2(vy − l_r r, vx)"] --> E
    M[("memory of step t−1<br/>Fx_f, Fx_r, delta, vy, r, F_x")] --> D
    D["3 · load transfer<br/>ax_LT from step t−1 → Fz_f, Fz_r"] --> E
    E["4 · powertrain<br/>tau → Fx_f, Fx_r, power limit, clipped to mu Fz"] --> F
    F["5 · tyres<br/>capacity D = sqrt((mu Fz)² − Fx²)<br/>Fy = D sin(C atan(B a − E(B a − atan B a)))"] --> G
    G["6 · body-frame resultants F_x (with drag), F_y"] --> H
    H["7 · Newton–Euler<br/>dvx/dt, dvy/dt, dr/dt"] --> I
    I["8 · Frenet kinematics<br/>ds/dt, dey/dt, depsi/dt"] --> J
    J["9 · explicit Euler update<br/>+ new memory + diagnostics"]
    J -.-> M
```

The equations, as implemented:

```
actuator      delta'   = clip(delta + (delta_cmd - delta) / tau_d * dt, ±0.5)
load transfer ax_LT    = F_x,prev / m        (= dvx/dt - vy r: the longitudinal acceleration of the centre of mass)
              Fz_f     = m / L (g l_r - ax_LT hcg),     Fz_r = m / L (g l_f + ax_LT hcg),     L = l_f + l_r
powertrain    tau >= 0: Fx_f = 0,                       Fx_r = tau min(m A_MAX, P / max(vx, 1 m/s))
              tau <  0: Fx_f = tau m D_MAX 0.65,        Fx_r = tau m D_MAX 0.35
              |Fx_i| <= mu Fz_i
drag          D      = 1/2 rho cdA vx^2, against vx, part of F_x
dynamics      dvx/dt = F_x / m + vy r,    dvy/dt = F_y / m - vx r,    dr/dt = (l_f (F_y - Fy_r) - l_r Fy_r) / I_z
Frenet        ds/dt  = (vx cos e_psi - vy sin e_psi) / (1 - kappa(s) e_y)
              de_y/dt = vx sin e_psi + vy cos e_psi,      de_psi/dt = r - kappa(s) ds/dt
```

The plant raises `AdmissibilityError` if an axle load becomes non-positive or if `1 − kappa e_y ≤ 0` (the Frenet frame becomes singular). The environment turns this into a clean termination.

### Tyres and the balance index

Each axle has a Pacejka "magic formula" lateral force. `C` and `E` are the identified AV-24 shape and curvature factors (Jardali et al.); `B` is calibrated so that the force peaks at about 0.12 rad (front) and 0.13 rad (rear). The peak `D` is the **combined-slip capacity**: the longitudinal force has priority, and the lateral force gets what is left of the friction circle `mu Fz`.

The **balance index** `b` moves lateral capacity between the axles at a constant static total: the lateral capacity of each axle is multiplied by `lambda_f = 1 + b` and `lambda_r = 1 − b LR / LF` (`compute_lateral_scales`), so that `lambda_f Fz_f0 + lambda_r Fz_r0 = Fz_f0 + Fz_r0`. A positive `b` moves grip to the front (oversteer), a negative one to the rear (understeer); `b = 0` is the original plant, bit for bit. The longitudinal limit stays `mu Fz` and `B, C, E` stay fixed, so the cornering stiffness scales with `lambda_i` and `alpha_sat` does not depend on `b`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/tyre_model.png">
  <img src="figures/light/tyre_model.png" alt="Pacejka lateral force, combined slip and friction circle">
</picture>

The peak slip angle `alpha_sat` (`compute_saturation_threshold`) depends only on `B, C, E`. The steady-state handling of the family (`model/handling.py`, checked by `scripts/check_balance_index.py`) shows what one scalar does to the car:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/balance_handling.png">
  <img src="figures/light/balance_handling.png" alt="the family of cars over b">
</picture>

*From left to right: the capacity scales of the two axles; the understeer gradient, which crosses zero just above `b = 0`; the steady lateral limit, highest where the two axles saturate together; and the lap time of the minimum-time lap and of the point-mass lap for each `b`. The shaded band is the range drivable at the limit, [−0.21, +0.03]: above about +0.03 the car becomes unstable on the straights below its top speed, so the range is asymmetric. The fastest car is at `b ≈ −0.02`; at `b = −0.24` the minimum-time lap is 4.8 % slower.*

### Failures — `model/termination.py`

After every plant step the environment ends the episode on the first of:

| Failure        | Condition                                                                         |
| -------------- | --------------------------------------------------------------------------------- |
| `off_track`    | `e_y` beyond the edge distance on its side at `s` (left edge for `e_y > 0`)       |
| `spin`         | `\|e_psi\| > pi / 2`                                                              |
| `stall`        | `vx < 1.5 m/s`                                                                    |
| `inadmissible` | the plant raised `AdmissibilityError` (set by the environment)                    |

In training the edge is moved 0.3 m inwards (`TRAINING_EDGE_MARGIN_M`, `--edge-margin`), so that the policy keeps a small margin; evaluation uses the true edges. A completed lap does **not** end the episode.

## 2. Tracks — `model/track.py`, `tracks/`

`RealTrack(npz_path)` loads the centreline reference of a circuit and builds periodic cubic splines of every quantity, so every query wraps around the lap:

| NPZ key                       | Meaning                                                | Accessor                                                         |
| ----------------------------- | ------------------------------------------------------ | ---------------------------------------------------------------- |
| `s_m`, `track_length`         | arc length, lap length                                 | `track_length`                                                   |
| `x_m`, `y_m`                  | world coordinates of the centreline                    | `centerline_point(s)`                                            |
| `psi_rad`                     | heading (splined after removing the ±2π-per-lap trend) | `psi_ref(s)`                                                     |
| `kappa_radpm`                 | signed curvature                                       | `kappa(s)`                                                       |
| `w_tr_right_m`, `w_tr_left_m` | distances from the centreline to the track edges       | `boundary_right/left(s)`, `ey_max(s)`, `is_out_of_bounds(ey, s)` |

The edge distances are the circuit's own: the car leaves the track when its lateral offset exceeds them.

`tracks/reference.py` builds the reference from the TUM racetrack database CSV (`x, y, w_right, w_left`): it closes the centreline, centres it at the origin, and computes the arc length, the heading and a smoothed curvature (`data/tracks/<circuit>/tum_centerline.csv` → `reference.npz`).

| Circuit   | Centreline length (km) | Track width (m) | Tightest corner radius (m) |
| --------- | ---------------------- | --------------- | -------------------------- |
| Catalunya | 4.65                   | 8.6 – 17.8      | 22.8                       |

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/track_layout.png">
  <img src="figures/light/track_layout.png" alt="Catalunya: corner windows and protocol starts" width="560">
</picture>
</p>

*The circuit with the nine grip-limited corners C1–C9 on which the corner measurements are taken, and the 10 equally spaced starts of the evaluation protocol.*

## 3. Environment — `env/`

`RacingEnv` (`env/environment.py`) is a Gymnasium environment on one circuit and one **speed stage**; decisions are taken at **20 Hz** (every 5 plant steps). `make_env(reference, stage, b_range, oracle, edge_margin)` (`env/factory.py`) builds it and adds a `TimeLimit` of 1024 decisions (51.2 s); `make_vec_env(reference, n_envs, seed, ..., workers)` builds `n_envs` copies for PPO: with `workers > 0` they run in that many subprocesses, several per process (`BatchedSubprocVecEnv`, `env/vec_env.py`), with one message per process and decision; with `workers = 0` in this process. On a 10-core machine, 10 processes × 32 environments give about 43,000 decisions/s.

```python
from contextual_bicycle_pacejka.env import make_env
import numpy as np

env = make_env("data/tracks/catalunya/reference.npz", stage=7, b_range=(-0.21, 0.03), oracle=True)
obs, info = env.reset(seed=42, options={
    "initial_s": 400.8,      # optional: uniform on the lap
    "initial_vx": 20.0,      # optional: uniform between 3 m/s and 0.8 times the point-mass speed at initial_s
})
obs, reward, terminated, truncated, info = env.step(np.array([0.0, 0.5], dtype=np.float32))
```

**Reset.** Draws (or receives) the setup with its balance index, places the car on the centreline (`e_y = e_psi = vy = r = delta = 0`) at a random point of the lap and at a **feasible** random speed — uniform between 3 m/s and 0.8 times the point-mass speed profile at that point, so that the car can still take the corners ahead — zeroes the memory and the commands, and returns the first observation.

**Step.** The action `[a_1, a_2] ∈ [−1, 1]²` gives the steering reference `delta_ref = 0.5 a_1` rad and the rate `5 a_2` 1/s of the longitudinal command `tau`, integrated once per decision. The top-speed bound of the stage caps the integrated command, so that it does not wind up to full throttle while the speed is bounded. Then, for 5 plant steps: the traction fades out within 5 % of the top speed of the stage (`limit_top_speed`), `step_plant` advances the car, and the failures are checked; the decision stops at the first failure. A failure ends the episode with its penalty; the vectorised environment starts the next one at once, at a random point of the centreline, as in Czechmanowski et al. (IROS 2025). `info` holds the `failure` (or None), the `reward_terms`, the `progress` [m], the raw `state` and `setup`, the `laps` completed and the `slip_ratio`, the `|alpha| / alpha_sat` of each axle at the end of the decision.

### Speed stages — `env/stages.py`

The policy can learn at increasing top speeds: 5, 10, 20, 30, 40, 60 m/s (stages 1–6), then with no bound (stage 7, the **free stage**). The free stage is sized at 70 m/s: with the drag and the power of the car, a point-mass profile of Catalunya peaks at 68.8 m/s and laps in 138.7 s (`model/point_mass.py`). `make_stage(number, track)` sets every speed-dependent parameter from an explicit rule:

| Parameter        | Rule                                                                                              |
| ---------------- | ------------------------------------------------------------------------------------------------- |
| preview horizon  | braking distance `v² / (2 mu g)` plus one second, `v` the top speed                               |
| preview points   | 30, spaced quadratically (dense near the car), the first one decision ahead (`0.05 v`)            |
| scales           | speed `v`; yaw rate `min(v, sqrt(mu g R_min)) / R_min`; widths `w_max`; curvature `1 / R_min`     |
| start speeds     | at a point `s`: uniform between 3 m/s and `0.8 v_pm(s)`, the point-mass profile with the top speed |

`R_min` (22.8 m on Catalunya) is the radius of the tightest corner and `w_max` (9.3 m) the widest half-width. The progress reward is normalised by the top speed (by the sizing speed when there is none). `RacingEnv.set_top_speed(v)` changes the top speed during training (`env_method` on the vectorised environment): the start speeds and the reward normalisation follow, the observation does not, so a curriculum can raise the top speed of the free stage step by step (section 5).

### Setup sampling — `env/setup_sampling.py`

Every episode has its own setup `xi = [m, mu, hcg, tau_d, b]`. Only the balance index varies; the other entries stay at their nominal values:

| Entry   | Meaning                  | Value                                   |
| ------- | ------------------------ | --------------------------------------- |
| `m`     | mass                     | 1400 kg                                 |
| `mu`    | peak tyre-road friction  | 1.0                                     |
| `hcg`   | centre-of-gravity height | 0.50 m                                  |
| `tau_d` | steering lag             | 0.03 s                                  |
| `b`     | balance index            | uniform in `b_range` (default: `b = 0`) |

`sample_setup(rng, b_range, b_exclude)` draws a setup, drawing `b` again while it falls in one of the open bands `b_exclude` (`held_out_bands(centres)` gives bands of half-width 0.01 around held-out values of `b`).

## 4. The learning problem: state, observation, action, reward

Seen as a reinforcement-learning problem, the task is a **contextual MDP**: the context is the balance index `b` of the setup `xi`, sampled at reset and constant within the episode.

| Element     | Definition                                                           | Where                                     |
| ----------- | -------------------------------------------------------------------- | ----------------------------------------- |
| Plant state | `z = [s, e_y, e_psi, vx, vy, r, delta]` + one-step memory            | `model/state.py`                          |
| Context     | `xi = [m, mu, hcg, tau_d, b]`, `b` uniform per episode               | `env/setup_sampling.py`                   |
| Observation | 100 float32 entries (101 for the Oracle, with `b`), scaled per stage | `model/observation.py`, `spec/layout.py`  |
| Action      | `[delta_ref, tau rate] ∈ [−1, 1]²`, at 20 Hz                          | `spec/layout.py`                          |
| Transition  | 5 deterministic `step_plant` steps of 10 ms explicit Euler           | `model/dynamics.py`, `env/environment.py` |
| Reward      | normalised progress − action rate − failure penalty                  | `model/reward.py`                         |
| Termination | off track, spin, stall, inadmissibility                              | `model/termination.py`                    |
| Truncation  | `TimeLimit` (1024 decisions, 51.2 s)                                 | `env/factory.py`                          |

The dynamics are deterministic: all the randomness is in the setup and the start.

### State

The **plant state** `z` (float64) lives in the Frenet frame of the centreline:

| Index | Symbol  | Unit  | Meaning                                                             |
| ----- | ------- | ----- | ------------------------------------------------------------------- |
| 0     | `s`     | m     | arc length along the centreline (not wrapped: it grows across laps) |
| 1     | `e_y`   | m     | lateral distance from the line, positive to the left                |
| 2     | `e_psi` | rad   | heading of the car minus heading of the line                        |
| 3     | `vx`    | m/s   | longitudinal velocity in the body frame                             |
| 4     | `vy`    | m/s   | lateral velocity in the body frame                                  |
| 5     | `r`     | rad/s | yaw rate                                                            |
| 6     | `delta` | rad   | actual (post-actuator) steering angle                               |

The plant also keeps a **memory** of the previous step (`Fx_r, Fx_f, delta, vy, r`, and the longitudinal resultant `F_x`) for the load transfer. The controllers never see `s` directly or the memory: they see the observation.

### Observation (100 entries, 101 for the Oracle)

The observation is assembled by `build_observation` after every decision. Its layout is fixed in `spec/layout.py` (`OBS.*` indices); every entry is divided by a scale of the speed stage:

| Index | Content                                                                  | Scale                       |
| ----- | ------------------------------------------------------------------------ | --------------------------- |
| 0–1   | `vx, vy`                                                                 | top speed                   |
| 2     | yaw rate `r`                                                             | yaw-rate scale of the stage |
| 3–4   | `e_psi, e_y` (to the centreline)                                         | pi / 2, `w_max`             |
| 5–6   | steering angle `delta`, previous reference `delta_ref`                   | 0.5 rad                     |
| 7–8   | longitudinal command `tau`, its previous rate                            | 1, 5 1/s                    |
| 9     | friction `mu`                                                            | 1                           |
| 10–39 | mean curvature over the 30 preview intervals (integral of the curvature) | `1 / R_min`                 |
| 40–69 | left half-width at the 30 preview points                                 | `w_max`                     |
| 70–99 | right half-width at the 30 preview points                                | `w_max`                     |
| 100   | balance index `b` (**Oracle only**)                                      | 0.2                         |

Nominal and Randomised policies read no hidden parameter of the car; the Oracle reads `b`. No entry carries a racing line or a target speed: where to drive and how fast is left entirely to the policy.

### Action

| Index | Symbol      | Range   | Meaning                                                                                                                |
| ----- | ----------- | ------- | ---------------------------------------------------------------------------------------------------------------------- |
| 0     | `delta_ref` | [−1, 1] | steering reference `0.5 a_1` rad; the actual angle follows with lag `tau_d`                                            |
| 1     | `tau rate`  | [−1, 1] | rate `5 a_2` 1/s of `tau`; `tau ≥ 0`: throttle, rear force `tau m A_MAX`; `tau < 0`: brake, `tau m D_MAX` split 65/35 |

### Reward — `model/reward.py`

```
r_k = ds_k / (v · 0.05 s)                                        progress along the centreline, at most about 1
    − 0.01 · [(Δdelta_ref / 1 rad)² + (tau rate / 5 1/s)²]       change of the actions
    − 1 · 1[failure]
```

`v` is the top speed of the stage, so the failure penalty keeps the same weight at every stage. The learner receives `0.1 r_k`: discounted returns of about 10, close to those of progress in metres in Czechmanowski et al., which keeps the value loss small without changing the optimum. The progress reward follows Czechmanowski et al. (IROS 2025, equation 3). Progress is measured along the centreline, so the reward itself pays for a shorter line through the corners: nothing tells the policy where the tyres peak.

## 5. Training — `learning/`

PPO of Stable-Baselines3 is configured as in Czechmanowski et al. (IROS 2025) (`learning/ppo.py`):

| Setting               | Value                                                                                  |
| --------------------- | -------------------------------------------------------------------------------------- |
| actor, critic         | separate MLPs, 256 × 2 and 512 × 2, LeakyReLU (slope 0.2)                              |
| environments, rollout | 320 (10 processes × 32), 1024 decisions each                                           |
| discount              | 0.99 per decision (about 5 s); 0.995 at the limit (`--gamma`, about 10 s)              |
| learning rate         | linear over each stage, 1e-3 to 1e-4 from random weights; 3e-4 to 3e-5 from trained weights |
| minibatch, epochs     | 1024, 5, with a target KL divergence of 0.02                                           |
| other settings        | Stable-Baselines3 defaults                                                             |

Training runs at about 22,000 decisions/s on a 10-core machine, update included. A stage can start from the weights of another model (`--init`): actor, critic and log-std are copied, the optimiser starts afresh.

**Through the speed stages.** The first study trains through the stages in order, each stage starting from the weights of the previous one, for 20 M decisions per stage at 5 and 10 m/s and 60 M decisions per stage from 20 m/s. From 20 m/s the learning rate runs from 3e-4 to 3e-5 (`--lr-start`, `--lr-end`), so that a policy that already drives does not drift away.

```bash
python scripts/train_curriculum.py --seed 0 --stages 1 --budget 20000000
python scripts/train_curriculum.py --seed 0 --stages 2 --budget 20000000 --init outputs/models/nominal/s0/stage1.zip
python scripts/train_curriculum.py --seed 0 --stages 3 --budget 60000000 --init outputs/models/nominal/s0/stage2.zip \
    --lr-start 3e-4 --lr-end 3e-5
python scripts/evaluate_stage.py --stage 1 --seeds 0 1 2 3 4
```

**At the limit.** The policy at the limit trains directly on the free stage (stage 7), from random weights, with `gamma = 0.995` and 600 M decisions per seed. The feasible random starts and the failures already act as a curriculum: a pilot of two seeds per approach found that this beats an automatic speed curriculum (`learning/curriculum.py`, `--curriculum`: the top speed starts at 10 m/s and rises by 2.5 m/s whenever the training failures fall below 0.2 per equivalent lap), which never reached the free stage in the same budget. `--checkpoint N` saves a copy of the model at N decisions.

```bash
python scripts/train_curriculum.py --seed 10 --stages 7 --budget 600000000 --gamma 0.995 --checkpoint 300000000 --tag nominal_limit
```

**Randomised and Oracle.** The same recipe trains on a range of `b` (`--b-range lo hi`), drawn at every reset outside the bands around held-out values (`--b-held-out`); the Oracle also reads `b` (`--oracle`). Both start from the weights of a Nominal policy: the Oracle's first layers get a zero column for `b`, so it starts exactly as the Nominal policy (`learning/ppo.py`, `widen_inputs`). At the limit, every configuration continues from the Nominal at the limit for 150 M decisions with the learning rate from 3e-4 to 3e-5; so does a **continued Nominal** at `b = 0`, which gives the paired baseline at the same total training.

```bash
python scripts/train_curriculum.py --seed 10 --stages 7 --budget 150000000 --gamma 0.995 \
    --init outputs/models/nominal_limit/s10/stage7.zip --lr-start 3e-4 --lr-end 3e-5 \
    --b-range -0.21 0.03 --b-held-out -0.11 --oracle --tag oracle_limit_w1
```

`learning/monitor.py` writes one line per rollout to `outputs/logs/<tag>/s<seed>_stage<k>.jsonl`: progress per decision, failures per type every 1000 decisions, laps, the share of decisions with each axle beyond its peak slip, decisions/s and the PPO losses.

## 6. Evaluation — `evaluation/`, `reference/`

**Protocol laps** (`evaluation/laps.py`, `evaluation/stage_gate.py`): from 10 starts equally spaced along the lap, at 3 m/s, the deterministic policy (the mean action) drives one lap or fails; a lap slower than four times the lap at top speed fails as a timeout. A seed passes when it completes at least 9 of its 10 laps, and a stage passes when at least 4 of 5 seeds pass. The completion rate over seeds × starts is reported with a 95 % interval from a two-level bootstrap that resamples seeds and starts independently. On the bounded stages, lap times are compared with a point-mass lap at the top speed of the stage, a yardstick that no policy uses. `evaluate_stage.py --b` drives the protocol laps with a car of balance index `b`, and recognises an Oracle model from the size of its observation.

**Minimum-time reference** (`reference/min_time.py`, `scripts/min_time_lap.py`; needs `casadi`, the `reference` extra). The fastest lap of the plant car on Catalunya, with a free line inside the edges, solved as an optimal-control problem along the centreline with CasADi and IPOPT: the plant's equations (checked against the plant to 1e-9 in `tests/test_min_time.py`), the slip of each axle bounded by its peak, and the steering lag left out (so the reference is at most slightly optimistic). With the GT4 drag and power it laps in **127.83 s** at `b = 0`, 8 % faster than the point-mass lap on the centreline, with both axles at their peak slip in every grip-limited corner. It only measures policies, as `(T - T_opt) / T_opt` and corner by corner; no policy sees it.

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/optimal_line.png">
  <img src="figures/light/optimal_line.png" alt="minimum-time lap coloured by speed" width="560">
</picture>
</p>

```bash
python scripts/min_time_lap.py --b 0 --ds 2 --standing-starts
```

**Distance from the limit** (`evaluation/limit.py`, `evaluation/corners.py`, `scripts/compare_with_reference.py`). A protocol lap starts from rest, so it is compared with the minimum-time lap from the same standing start, `T_opt(s_i)` (129.0–134.0 s on Catalunya): its distance from the limit is `(T - T_opt(s_i)) / T_opt(s_i)`. A seed is **at the limit** when it completes at least 9 of 10 laps with a median distance of at most 5 %, a policy when 4 of 5 seeds are. The comparison also sets the policy's corner measurements (speeds, braking point, lateral offset at the apex, slip peaks and time near and beyond the peak) against the reference corner by corner. `evaluate_balance.py --model` evaluates a saved checkpoint.

```bash
python scripts/evaluate_balance.py --tag nominal_limit --stage 7 --grid 0 --seeds 10 11 12 13 14 --name nominal_limit
python scripts/compare_with_reference.py --evaluation outputs/evaluation/balance/nominal_limit.json
```

**Evaluation over b** (`evaluation/balance_study.py`, `evaluation/corners.py`). `scripts/evaluate_balance.py --tag <tag>` drives the protocol laps of every seed at each of 13 values of `b`, with the mean action and with three seeded repeats of the stochastic policy, and records for each of the 9 grip-limited corners the entry, minimum and exit speed, the braking point, the peak steering and the peak front and rear slip over the peak slip. For each width of the training range a value of `b` is nominal, interpolation, held-out or extrapolation. `scripts/summarise_balance.py` compares the policies paired by seed and start (the models of one seed start from the same weights): the cost of randomisation (Randomised − Nominal), the completion and lap time per class of `b`, and the regret R(b) = T_Randomised(b) − T_Oracle(b); lap times are also divided by the point-mass lap with the cornering limit of that `b` (`point_mass_lap_time(..., lateral_ratio)`).

Two studies are defined (`BalanceDesign` in `evaluation/balance_study.py`): `stage3`, at 20 m/s, and `limit`, on the free stage, with the grid b ∈ {−0.24 … +0.05} and the widths W1/3 [−0.07, +0.01], W2/3 [−0.14, +0.02], W1 [−0.21, +0.03] of the drivable interval at 70 m/s. `summarise_balance.py --design limit` also reports the distance from the limit of every policy and `b` against the minimum-time laps of that `b`, the slope against `b` of the entry and minimum speed in the slowest corner (does the policy adapt like the minimum-time lap?), and the gap between Oracle and Randomised **net** of the gap they already show at `b = 0` (`net_difference`). A width calls for a policy with memory when, over its interpolation and held-out values, the net completion difference is at least 0.10 or the net regret at least 0.5 s, with the 95 % interval above 0. This rule was fixed before the evaluation.

```bash
python scripts/min_time_lap.py --b -0.24 -0.21 -0.17 -0.14 -0.11 -0.07 -0.04 -0.02 0 0.01 0.02 0.03 0.05 --standing-starts
python scripts/evaluate_balance.py --tag randomised_limit_w1 --stage 7 --seeds 10 11 12 13 14 \
    --grid -0.24 -0.21 -0.17 -0.14 -0.11 -0.07 -0.04 -0.02 0 0.01 0.02 0.03 0.05
python scripts/summarise_balance.py --design limit
```

**Mean action and action noise** (`evaluation/action_noise.py`, `scripts/diagnose_mean_action.py`). The protocol laps drive the mean action of the Gaussian policy, training drives samples. The diagnosis drives the protocol laps with clip(mu + k sigma eps) for noise scales k from 0 (the mean action) through 1 (the noise of training) to 2, and records at every decision the mean action, its standard deviation and the bias E[clip(mu + sigma eps)] − clip(mu) that clipping puts between the commands of training and the mean action (closed form, `clipped_gaussian_mean`). Each lap is compared with the minimum-time lap from the same start; the wall and CPU time of every run are saved with the laps.

```bash
python scripts/diagnose_mean_action.py
```

**Use of the track width** (`scripts/edge_usage.py`). `min_time_lap.py --edge-margin d ...` solves the flying minimum-time lap with both edges moved d inside the track's own (`corridor`), which gives the cost of a narrower line. `edge_usage.py` reads the recorded flying laps and measures how far each policy stays from the edge where the minimum-time lap touches it, at the apex (inside edge) and at corner entry and exit (outside edge). It then gives the share of the policy's gap that a lap as narrow as the policy's explains, (T(d) − T(0)) / (T_policy − T(0)).

```bash
python scripts/min_time_lap.py --edge-margin 0.3 0.6 1 1.5 2 2.5 3 3.5
python scripts/figures/record_laps.py --only flying --workers 8
python scripts/edge_usage.py
```
