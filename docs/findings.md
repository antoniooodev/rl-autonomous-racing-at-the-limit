# Findings

The full results of the study, with the figures of the README and the ones behind them. The method is in [method.md](method.md); the summary is in the [README](https://github.com/antoniooodev/rl-autonomous-racing-at-the-limit#readme).

All numbers below use the protocol of the evaluation ([method](method.md#6-evaluation--evaluation-reference)): 5 seeds × 10 standing starts, the mean action, intervals at 95 %. The criteria were fixed before each run and not changed after it.

## Through the speed stages, nominal car

PPO from interaction only drives the nominal car (`b = 0`, original plant) on Catalunya up to 20 m/s:

| Stage      | Seeds passing       | Laps  | Mean lap time (s) | Point-mass lap (s) |
| ---------- | ------------------- | ----- | ----------------- | ------------------ |
| 1 (5 m/s)  | 5 of 5              | 50/50 | 922.3             | 930.0              |
| 2 (10 m/s) | 4 of 5              | 40/50 | 460.0             | 465.0              |
| 3 (20 m/s) | 3 of 5 (not passed) | 30/50 | 230.5             | 233.8              |

Stage 3 is the first with grip-limited corners; it stopped at 3 of 5 seeds with two learning rates, each after two budgets of 60 M decisions. The seeds that drive beat the point-mass lap by cutting the corners, since progress is measured along the centreline. At 20 m/s, Randomised and Oracle policies widen the range of `b` that is driven at a small cost, but only about 4 % of the lap is grip-limited, so `b` changes little. This is why the study moved to the limit, with a plant that has drag and a power limit, and to training directly on the free stage.

## The Nominal policy at the limit

Five seeds trained from random weights for 600 M decisions on the free stage:

| Seed  | Laps  | Median distance from the minimum-time lap |
| ----- | ----- | ----------------------------------------- |
| 10    | 10/10 | +5.18 %                                   |
| 11    | 10/10 | +3.83 %                                   |
| 12    | 10/10 | +3.62 %                                   |
| 13    | 9/10  | +4.11 %                                   |
| 14    | 10/10 | +5.56 %                                   |
| Total | 49/50 | mean +4.51 % [3.84, 5.21]                 |

Three of five seeds are within 5 %, so the criterion (four) is narrowly missed: the threshold falls inside the seed-to-seed spread of about 2 points. The policies learn the limit gradually: the mean training speed keeps rising for the whole budget, failures fall by two orders of magnitude, and the share of decisions with the front axle beyond its peak slip falls from 75 % to about 10 %, while the rear is used more and more.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/training_nominal.png">
  <img src="figures/light/training_nominal.png" alt="training curves of the Nominal at the limit">
</picture>

Against the minimum-time lap, the policy brakes at nearly the same points (within 7 m) and follows the same speed profile, but loses time steadily in the corners: it uses 67–80 % of the optimal apex offset from the centreline and passes the corners 1.1–1.8 m/s slower. The time gap grows by small steps at every corner rather than in one place.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/lap_profiles.png">
  <img src="figures/light/lap_profiles.png" alt="flying lap profiles against the minimum-time lap">
</picture>

<table>
<tr>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/corner_zooms.png">
  <img src="figures/light/corner_zooms.png" alt="racing lines in six corners">
</picture>
</td>
<td width="50%">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/gg_diagram.png">
  <img src="figures/light/gg_diagram.png" alt="g-g diagram">
</picture>
</td>
</tr>
<tr>
<td><em>Racing lines in six grip-limited corners: the policies take nearly the optimal line, slightly narrower; minimum speeds in the titles.</em></td>
<td><em>g-g diagram: the minimum-time lap rides the edge of the friction circle; the policy reaches it too, but less consistently, with more of the lap inside it.</em></td>
</tr>
</table>

The tyres show how the policy drives. The minimum-time lap holds **both** axles at their peak slip through every grip-limited corner. The policy spreads its slip below and beyond the peak. In the windows of the nine corners of the protocol laps, it keeps the front axle beyond its peak in 19–43 % of the samples, and the rear near its peak (at least 0.9 of it) in only 6–23 %. It drives with understeer, a margin bought with a slower corner.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/tyre_usage.png">
  <img src="figures/light/tyre_usage.png" alt="tyre usage in corners">
</picture>

*Slip of each axle over its peak slip on the flying laps of the five seeds, in every sample with a lateral acceleration above 0.5 g. This set is wider than the corner windows above, so the shares beyond the peak in the titles are not the same numbers. The rear sits mostly at 0.7–0.9 of its peak.*

**Most of the gap is the line, not the grip.** The policy never comes closer than 0.55 m to an edge, so the 0.3 m margin of training is never active. Where the minimum-time lap touches an edge, the policy stays 1.1–1.6 m from it at the apex, and 2.5–4.1 m from it at corner entry and exit: it does not open the corner on the outside. Solving the minimum-time lap again with both edges moved inwards by d (`min_time_lap.py --edge-margin`) gives the cost of a narrower line:

| d (m)    | 0      | 0.3    | 0.6    | 1.0    | 1.5    | 2.0    | 2.5    | 3.0    | 3.5    |
| -------- | ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ | ------ |
| T(d) (s) | 127.83 | 128.29 | 128.76 | 129.41 | 130.25 | 131.11 | 132.00 | 132.92 | 133.93 |

- **The cost of the line.** Each metre taken away on each side costs about 1.7 s. A minimum-time lap confined to the width the policy actually uses accounts for a median **88 %** of the policy's gap, over the nine flying laps of the Nominal and the continued Nominal (`edge_usage.py`).
- **The corner speeds already fit that line.** On that narrower track (d = 2.5 m) the policy is as fast as the minimum-time lap in every corner, or up to 1.4 m/s faster: given its line, it already uses the grip there is.
- **Two plausible causes.** With discounting, progress along the centreline favours the inside of a corner. Running wide at entry lowers `ds/dt` at once through `1 − kappa e_y`, while the time it gains arrives later, at the exit. The policy also keeps from the edges the margin it needs to drive with the noise of training ([Mean action and stochastic policy](#mean-action-and-stochastic-policy)).
- **A reward on time did not help.** A reward that pays the progress made in a corner only when the car leaves it was tried on two seeds, as a 150 M continuation and from random weights for 600 M decisions. Both runs learned to drive (20 of 20 laps from random weights), but they were 0.4–1.5 points slower than their paired controls and did not widen their line consistently. The gap is reported as it is, and that reward is not kept in the code.

Continuing the training for 150 M decisions at a lower learning rate brings the seeds to about +3.0–3.6 %. All configurations at `b = 0`, lap by lap:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/protocol_gaps.png">
  <img src="figures/light/protocol_gaps.png" alt="distance from the limit of every protocol lap at b = 0">
</picture>

## Handling balance at the limit: Nominal, Randomised and Oracle

Seven configurations of five seeds continue from the Nominal at the limit for 150 M decisions: the continued Nominal at `b = 0`, and Randomised (R) and Oracle (O) over three widths of the drivable range, W1/3 [−0.07, +0.01], W2/3 [−0.14, +0.02] and W1 [−0.21, +0.03], with the held-out values −0.04, −0.07 and −0.11. Every car of a 13-value grid is compared with **its own** minimum-time lap.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/balance_heatmaps.png">
  <img src="figures/light/balance_heatmaps.png" alt="laps completed and distance from the limit over the grid of b">
</picture>

*Left: laps completed out of 50; right: mean distance from the minimum-time lap of that `b`. Boxes mark the training range of each width, diamonds the held-out value.*

- **At the limit `b` matters on every corner.** The Nominal drives only cars within about ±0.03 of its own (all 50 laps only at `b = −0.02`, none at `b = +0.02`).
- **Randomised and Oracle drive every car of their range, held-out values included (50/50), at 3.5–5 %** from each car's minimum-time lap. They reach 5–6 % only at the ends of the range. Held-out values are no worse than interpolated ones.
- **Randomisation costs lap time, not reliability.** At `b = 0` the Randomised policies are slower than the continued Nominal by +0.36 s [−0.28, 0.98], +0.81 s [0.40, 1.21] and +1.72 s [1.15, 2.42] (about 0.3, 0.6 and 1.3 %) for W1/3, W2/3 and W1: the wider the range, the more a single behaviour has to be a compromise.

**Knowing `b` changes the driving.** In the slowest corner, C5, the minimum-time lap of an understeering car carries much less speed through the apex. As the car gets more oversteering, the Oracle, like the minimum-time lap, enters slightly slower and carries more speed through the apex, on a different line; the Randomised policy drives nearly the same way for every car.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/balance_corner.png">
  <img src="figures/light/balance_corner.png" alt="slowest corner for three cars">
</picture>

**But it gains little time inside the range.** Net of the gap the two policies already show at `b = 0`, the regret (Randomised − Oracle) over interpolated and held-out values is +0.18 s [0.07, 0.28] for W1/3, +0.24 s [−0.04, 0.45] for W2/3 and −0.07 s [−0.32, 0.18] for W1, and the net completion difference is at most +0.05 [0.01, 0.09]. The rule fixed before the evaluation (net regret ≥ 0.5 s or net completion ≥ 0.10, with the lower bound above zero) is met for no width, so **a policy with memory, which would infer `b` from its history, is not needed here**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/cost_and_regret.png">
  <img src="figures/light/cost_and_regret.png" alt="cost of randomising b and value of knowing it">
</picture>

The Oracle's clear advantage is **outside** the range, on more oversteering cars: at `b = +0.05` the Oracle W1 completes 40 of 50 laps, the Randomised W1 none.

## Mean action and stochastic policy

With the mean action, one continued-Nominal seed (seed 14) completes only 1 of 10 laps at `b = 0`, but 9–10 of 10 with the stochastic policy; this alone makes the 41/50 of the continued Nominal. Driving the protocol with scaled noise shows that:

- **clipping is not the cause**: the mean action stays inside the action box, and the clipping bias is below 0.02 everywhere and practically zero before every exit;
- **the failure is a deterministic trajectory without margin**: from every start, the mean action reaches corner C3 on the same trajectory and, at its exit, keeps steering into the corner while the throttle rises; the rear axle goes further and further beyond its peak until the car leaves the track at 2167.8 m. The noisy runs countersteer there and stay on track. A tenth of the training noise is enough to complete 24 of 30 laps;
- **the mean action is the fastest way to drive**: the gap from the limit grows monotonically with the noise for every model, and the policy keeps from the edge about the margin it needs for the noise of training, not more (28–30 of 30 laps at k = 1, 12–28 of 30 at k = 2).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/mean_vs_stochastic.png">
  <img src="figures/light/mean_vs_stochastic.png" alt="mean action against the stochastic policy in corner C3">
</picture>
