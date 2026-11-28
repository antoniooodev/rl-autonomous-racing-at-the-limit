---
title: Related work
nav_order: 5
---

# Related work

This page places the project in the literature on reinforcement learning for racing at the limit of handling, with an
emphasis on work from December 2025 to November 2026. Older work is cited where it is the reference point. The review
was compiled in November 2026, mainly from arXiv; papers marked † were read only at abstract level, so their details
should be checked before quoting.

## 1. Model-free RL racing

**Full-scale dynamics in simulation.** Most recent work on full-size cars gives the policy a model of the answer.
TraD-RL ([Leng et al., 2026](https://arxiv.org/abs/2603.05842)) feeds a minimum-curvature line and its speed profile
into the observation, reward and curriculum of a constrained SAC agent, on a single-track car with a linear tyre. It
laps Berlin Tempelhof in 53.94 s against 64.24 s for MPC and 77.52 s for plain PPO. Track-guided hierarchical RL
([Zhao et al., 2026](https://arxiv.org/abs/2608.00113)) has SAC in CARLA track a minimum-lap-time drifting plan and ends
about 12–17 % slower than that plan. Behaviour-constrained RL ([Ju et al., 2026](https://arxiv.org/abs/2604.03023))
conditions on professional-driver laps. Sony AI's Gran Turismo work
([Lee et al.](https://arxiv.org/abs/2504.09021); [Ma et al.](https://arxiv.org/abs/2511.02094)) benchmarks against
humans and GT Sophy, not against an optimal lap.

**Scale cars and real hardware.** The closest work to this project in spirit is at 1:10 scale. LiDAR-only PPO with no
reference line ([Sivashangaran et al., 2026](https://arxiv.org/abs/2604.09499)) laps unseen tracks about 12 % faster
than a human, at about 2 m/s. Continual SAC on a real RoboRacer car ([Siegert et al., 2026](https://arxiv.org/abs/2607.24320))
beats MAP and MPC controllers after 15 minutes of on-car learning; its faster policies differ mainly in line choice.
α-RPO ([Trumpp et al., 2026](https://arxiv.org/abs/2603.12960)) uses the same centreline-progress reward family as this
project, with a fading Stanley prior. Race to Recovery† ([Ilie et al., 2026](https://arxiv.org/abs/2610.20873)) shows
drifting emerging as time-optimal behaviour. The IROS 2025 study by
[Czechmanowski et al.](https://arxiv.org/abs/2504.02420) remains the reference for zero-shot RL racing on F1TENTH.

**Full-scale real cars.** Real-car results in the window are model-based. PIA
([Remonda et al., 2026](https://arxiv.org/abs/2610.26757)) beats an MPC reference on an oval after 44 minutes of on-car
data, while model-free SAC trained from scratch fails on its harder simulated tracks under a limited budget.

## 2. Reward design and comparisons with optimal control

Progress rewards with action-rate and failure penalties remain the default for cars
([α-RPO](https://arxiv.org/abs/2603.12960), [superbike SPDL](https://arxiv.org/abs/2606.09236)) and for drones
([MonoRace](https://arxiv.org/abs/2601.15222)). Where papers explain why RL is slow, they point to margins.
[Sivashangaran et al.](https://arxiv.org/abs/2604.09499) find that a collision penalty raises deviation from the
minimum-curvature line from 0.08 % to 8.78 %, and that SAC's entropy leaves an 18 % "buffer from track edges".
[Zhao et al.](https://arxiv.org/abs/2608.00113) report a conservative sideslip envelope.
[Leng et al.](https://arxiv.org/abs/2603.05842) find that removing stability constraints makes the lap 15 % faster.
"RL beats MPC" claims in the window are made against tracking controllers. Only one paper reports a gap to its own
minimum-time solution (12–17 %, drifting, with model mismatch). In drone racing, the RL-versus-optimal-control
reference remains [Song et al. (2023)](https://arxiv.org/abs/2310.10943).

## 3. Generalisation to vehicle dynamics

[SPARC](https://arxiv.org/abs/2511.09737) (Grooten et al., AAAI 2026) is the closest study. Over about 500 Gran Turismo
cars it compares a context-free policy, history-based adaptation, RMA and an oracle. With power and mass varied, every
method is within about 1 % inside the training range, and the oracle and SPARC beat the context-free policy outside it.
On held-out car *models* described by a high-dimensional vector, the oracle is often the worst method. PIA's
randomisation ablation leaves lap time unchanged and improves reliability. Per-setup policies in
[Ju et al.](https://arxiv.org/abs/2604.03023) reproduce setup-dependent driving, much as the Oracle here drives an
oversteering car differently. Toyota Research Institute's GT3 driver
([Subosits et al., 2024](https://arxiv.org/abs/2412.03803)) beats the best human on baseline, understeer and
oversteer setups in a high-fidelity simulator, and its TurboMPC ([Zhang et al., 2026](https://arxiv.org/abs/2611.09937))
randomises front and rear grip separately, as `b` does here, to keep an RL-tuned MPC on the road on a real car. Data-driven predictive control under mismatched friction
([Beerwerth et al., 2026](https://arxiv.org/abs/2611.21378)) raises prediction error 2.2–3.4×, and pooling data recovers most of the loss.

## 4. Hybrid RL + MPC and model-based approaches

RL increasingly schedules a classical controller: pure-pursuit gains
([Elgouhary and El-Wakeel, 2026](https://arxiv.org/abs/2602.18386)†), CBF decay rates
([Jardali et al., 2026](https://arxiv.org/abs/2607.13348)†), defensive references for an NMPC
([Xi et al., IROS 2026](https://arxiv.org/abs/2607.20973)) or MPCC weights
([AD-MPCC](https://arxiv.org/abs/2607.00141)†). Learned residual dynamics give small lap gains on good models: at least
1.5 % for [MAP2](https://arxiv.org/abs/2610.12196), and none in closed loop in TUM's
[feedforward-steering benchmark](https://arxiv.org/abs/2605.21111). These methods buy safety and data efficiency with a
reference line, a model prior or a solver budget, and none reports a gap to a minimum-time lap.

## 5. Drone racing

League self-play ([Geles et al., 2026](https://arxiv.org/abs/2605.22748)) cuts crashes from 78 % to 23 % for 0.6 % of
lap time. [MonoRace](https://arxiv.org/abs/2601.15222) won A2RL 2025 with monocular PPO and chose its 40–50 %
randomisation as a robustness-performance trade-off. A battery-aware policy
([KTH, 2026](https://arxiv.org/abs/2609.37316)) shows a 4.5 % gain from observing one physical context variable.

## 6. Simulators, benchmarks and surveys

[f1tenth_gym_jax](https://github.com/f1tenth/f1tenth_gym_jax) is the maintained vectorised racing environment. It is
1:10 scale with a linear-tyre single-track model and no minimum-time reference.
[RoboRacer Arena](https://arxiv.org/abs/2608.23040) generates tracks for Isaac Sim, and Unimore's
[multi-body simulator](https://arxiv.org/abs/2609.12795) is a digital twin without an RL interface. We found no 2026
survey. The latest are [Charles et al. (2025)](https://arxiv.org/abs/2506.15899),
[Evans et al. (2024)](https://arxiv.org/abs/2402.18558) and [Betz et al. (2022)](https://arxiv.org/abs/2202.07008).

## Comparison

| Work | Vehicle / model | Learning | Reference line, demos or shield | Benchmark | Headline |
|---|---|---|---|---|---|
| **This project** | Full-scale GT4, single-track Pacejka, load transfer | PPO, 600M decisions | None | Minimum-time OCP lap of the same model | 4–5 % from optimum; gap mostly racing line |
| [TraD-RL](https://arxiv.org/abs/2603.05842) | Full-scale, linear tyre | Constrained SAC | Min-curvature line in observation and reward | MPC, RL baselines | −16 % vs MPC |
| [TgRL](https://arxiv.org/abs/2608.00113) | CARLA car; OCP on Magic Formula | SAC + curriculum | OCP drifting plan tracked | Its own OCP plan | +12–17 % vs plan |
| [Ju et al.](https://arxiv.org/abs/2604.03023) | High-fidelity race-car simulator | Behaviour-constrained RL | Pro-driver demonstrations | RL baselines | Track A 66.23 s vs 66.78–67.21 s |
| [PIA](https://arxiv.org/abs/2610.26757) | Assetto Corsa + real full-size car | Model-based (world model) | Simulator priors | Tracking MPC | 49.55 s vs 52.47 s (oval) |
| [Sivashangaran et al.](https://arxiv.org/abs/2604.09499) | 1:10, fitted tyre | PPO | None | Human, PID | ~12 % faster than human at ~2 m/s |
| [Siegert et al.](https://arxiv.org/abs/2607.24320) | 1:10, identified Pacejka | SAC, continual, on car | Race line in observation and reward | MAP, MPC | 10.44 s vs MAP 10.97 s |
| [SPARC](https://arxiv.org/abs/2511.09737) | Gran Turismo 7, ~500 cars | QR-SAC + adaptation | None | Built-in AI ratio | In-range spread ~1 %; context helps OOD on scalars |
| [Geles et al.](https://arxiv.org/abs/2605.22748) | Quadrotor, Flightmare | PPO, league self-play | None | Single-agent RL, human | −70 % crashes for +0.6 % lap time |

## Where this project sits

The project combines four things we did not find together in recent work: model-free PPO with no demonstrations,
reference line or safety layer; a full-scale car whose Pacejka tyres saturate; a minimum-time lap of the same model,
used only as a ruler; and a breakdown of the remaining gap into racing line and grip use. Its generalisation study
uses front/rear grip balance, a parameter we found in no RL generalisation paper, and measures each car against its own
optimum. Its findings agree with SPARC that a randomised, context-free policy is close to an oracle inside the training
range. They add that a specialised policy fails after a 2 % grip shift, and that the oracle's advantage appears beyond
the range, where the context is still a meaningful physical scalar. Our search covered mainly arXiv and several groups
were not checked exhaustively, so these are statements about what we found, not claims of priority.
