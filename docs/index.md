---
title: RL Autonomous Racing at the Limit
nav_exclude: true
permalink: /
---

# RL Autonomous Racing at the Limit
{: .fs-9 }

Model-free reinforcement learning that drives a race car at the limit of grip: PPO, a single-track Pacejka car on the
Circuit de Barcelona-Catalunya, and a minimum-time lap that measures how close it gets.
{: .fs-6 .fw-300 }

[Get started](getting_started.md){: .btn .btn-primary .fs-5 .mb-4 .mb-md-0 .mr-2 }
[View on GitHub](https://github.com/antoniooodev/rl-autonomous-racing-at-the-limit){: .btn .fs-5 .mb-4 .mb-md-0 }

<img src="{{ '/assets/video/lap_preview.gif' | relative_url }}" width="100%"
     alt="Dashboard of the policy driving a flying lap of Catalunya at the limit of grip">

<sub>The Nominal policy (seed 12) on a flying lap, in real time: chase and overhead cameras with the ghost of the
minimum-time lap, the Pacejka curve and friction circle of each axle, loads and grip used, the policy's observation,
actions and value, and the live gap to the minimum-time lap.
[Watch the full video of turns 1–3]({{ '/assets/video/lap.mp4' | relative_url }}) (30 s).</sub>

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

The simulator, the environment, the training and the evaluation are described file by file in [Method](method.md).

## What we found

**1. Trial and error alone reaches the limit.** Trained from random weights, the policy laps Catalunya about 4–5 %
slower than the fastest lap the car can do: about five seconds on a lap of 128. It completes practically every lap from
standing starts, and five independent training runs end up within two percentage points of each other. It brakes
within a few metres of where optimal control brakes and follows the same speed profile on the straights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/lap_profiles.png">
  <img src="figures/light/lap_profiles.png" alt="speed and time gap of the flying laps against the minimum-time lap">
</picture>

<sub>Speed along the lap and time lost against the minimum-time lap. The gap grows by small steps in every corner, not
in one place.</sub>

**2. What is missing is the line, not the grip.** The policy takes nearly the optimal line through every corner, but
a narrower one: it does not use the outside of the track at corner entry and exit, staying 2.5–4 m from the edge where
the optimal lap touches it. Solving the optimal lap again on a track narrowed to the width the policy actually uses
explains most of the gap; on that narrower track the policy's corner speeds are already as high as the optimum's. In
other words, the policy has learned to use the tyres; it has not learned to open the corner. Two causes are plausible:
the reward measures progress along the centreline, which favours the inside of a corner, and the policy keeps a
margin from the edges for the random noise it drives with during training. A reward that pays for a corner only once
it is completed did not widen the line consistently.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/corner_zooms.png">
  <img src="figures/light/corner_zooms.png" alt="racing lines of the policies and of the minimum-time lap in six corners">
</picture>

<sub>Lines through six grip-limited corners: the policies (colours) against the minimum-time lap (black).</sub>

**3. It drives with a safety margin on the rear.** Optimal control holds both axles at their peak slip through every
fast corner. The policy pushes the front axle to and beyond its peak but keeps the rear below it: it drives with
understeer, a stable car bought with a slower corner.

**4. A car that handles differently breaks a specialised policy.** The Nominal policy, trained on one car, drives only
cars very close to it: moving 2 % of the lateral grip to the front axle is enough for it to lose every lap. At the
limit there is no slack: every corner depends on how much grip each axle has.

**5. Training on many cars fixes it at a small cost.** The Randomised policy, which never knows which car it drives,
laps every car of its training range, including cars it never saw, within about 5 % of each car's own optimum.
On the original car it gives up a fraction of a second to about 1.7 s, more the wider the range of cars it learned.

**6. Being told the car changes how it drives, not how fast.** The Oracle adapts like optimal control does: on an
oversteering car it enters the slowest corner slower and carries more speed through the apex. Yet inside the training
range this gains less than a quarter of a second per lap, under the half second set in advance as worth a policy with
memory. Knowing the car only pays off beyond the training range, on more oversteering cars, where the Oracle still
completes most laps and the Randomised policy none.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/dark/balance_heatmaps.png">
  <img src="figures/light/balance_heatmaps.png" alt="laps completed and distance from the limit over the balance index">
</picture>

<sub>Laps completed out of 50 and distance from each car's own optimum, for cars from understeering (left) to
oversteering (right). Boxes mark the cars each policy trained on, diamonds the cars held out of training.</sub>

**What this means for learned racing drivers.** A progress reward and enough parallel experience are enough to reach
the limit of a car without demonstrations or a reference line. The remaining time is in the racing line, so that is
where the reward design matters. And randomising the car during training is a cheap, effective way to make a policy
robust to the car it meets; an explicit estimate of the car is only worth adding outside the range it trained on.

Every number, with its confidence interval and the protocol behind it, is in [Findings](findings.md); how this work
relates to recent research is in [Related work](related_work.md).
