# Fault sheets: people at a resting robot, the hybrid's way out, the led walk

22 December 2026. Base revision `6a4ef8c8c`. A fault is a departure from a requirement that was
written down before: a paper, the project's documentation or settings, the planner's inputs, physics
or counting, or measured walking behavior. More arrivals are never a reason for a change. Each sheet
below was written before the effect of its correction on arrivals was measured in this branch. Where
an effect was already known from earlier probes, the sheet says so.

## Practice

Adopted: program verification against a specification with traces and extreme conditions
([Sargent 2005](https://www.informs-sim.org/wsc05papers/014.pdf)), a failing regression test before
each correction, and paired runs on the same development starts. Waypoints keep the acceptance
radius that pedestrian simulators use ([JuPedSim, routing](https://www.jupedsim.org/stable/concepts/routing.html)).
Skipped: a full validation report after ISO 20414 and a new path planner for people. The faults are
local, and a general planner would change every scene.

## Sheet 1a: a waypoint under a resting robot

* **Requirement.** Scripted people "follow a sequence of waypoints" (`docs/single_pedestrians.md`),
  and a person "can slow down or step aside" for the robot
  (`docs/release/0.2.0/pedestrian_robot_avoidance.md`). Measured: forty adults walked through a 1.75 m wide
  corridor with a person standing still in its middle. All 148 recorded paths lead around and past that person
  ([Moussaïd et al. 2009](https://doi.org/10.1098/rspb.2009.0405), condition 2 and Fig. 2a).
* **Broken.** A scripted walker must come within 0.20 m of each waypoint. The same model stops
  a walker 0.36 m short of a resting robot. A waypoint closer to the robot than the two radii plus
  0.36 m minus 0.20 m (0.79 m between centres) can then never be reached, and the walker stands
  until the run ends.
* **Proof.** Robot parked 0.35 m from the walker's next waypoint: the walker never passes in 50 s,
  3 of 3 development starts. Robot at 0.62, 0.92 and 1.20 m: passes, 9 of 9.
* **Concerned.** Every planner that can rest near a walker's waypoint. It is a fault of the people,
  so it is corrected once for all planners. It mostly helps planners that stop for people.
* **Correction.** A waypoint counts as passed when a resting robot occupies it and the walker has come as
  close as the model lets it. Both limits follow from numbers the model already has: body radii, the
  0.36 m stopping gap and the 0.20 m arrival radius. The walker's body must also clear the
  walls on the straight way to the next waypoint. A final target is not skipped, because the walker has arrived where it can.
* **Control.** A robot 1.20 m away leaves the walk unchanged, as does a scene without a resting robot.
* **Known before.** In a side-entry scene 3 of 3 runs arrived instead of 0 of 3 when the walker also had
  somewhere to go afterwards.

## Sheet 1b: the narrow side beside a resting robot

* **Is it the same fault?** No. The robot stands far from any waypoint and correction 1a changes
  nothing. The ending is the same, the cause is another one: the walker only feels a local push. It is
  pushed to the side it already leans to, also when its body does not fit there.
* **Requirement.** As in 1a. People pick a passage by their own body width
  ([Warren and Whang 1987](https://doi.org/10.1037/0096-1523.13.3.371): below about 1.3 shoulder
  widths they no longer walk straight through), and they take the most direct way that is
  free of obstacles ([Moussaïd et al. 2011](https://doi.org/10.1073/pnas.1016507108), first rule).
* **Proof.** Empty 1.80 m footway, one oncoming walker, robot parked 0.20 m or 0.35 m from one wall with
  0.90 m or 0.75 m free on the other side. The body is 0.56 m wide. The walker enters the narrow
  side and stands there to the end, 16 of 16. With the wide side on its own side it passes, 16 of 16.
  Setting the 0.36 m stopping gap to 0 or 0.10 m does not free the walker, so that gap is not the
  cause.
* **Concerned.** As in 1a.
* **Correction.** While a resting robot blocks the straight way within the model's 3 s horizon, the
  walker heads for the shortest way around it on a side where its body fits between robot and walls.
  It aims for the middle between robot and wall, but no more than the registered 0.36 m from the robot,
  which is a passing distance in its source. In the measured corridor the mean path also runs about
  midway between the standing person and the wall (Moussaïd et al. 2009, Fig. 4a). A target closer to the
  robot than that stays reachable. If neither side fits, the walker waits as before. A tie goes to the right, the
  side people slightly prefer beside a standing person (Moussaïd et al. 2009). No new number.
* **Second cause, found in the paired runs.** The 0.36 m stopping gap is meant for a walker without a clear
  path past the robot. The check took a wall that the walker already touches for an obstacle, so a walker who slides
  along a wall kept 0.36 m and stood, with 0.62 m or more free. The check now follows the walker along that wall.
* **Third cause, found before narrow openings.** A robot rests shortly before an opening, and the walker stands at
  the wall inside although its body fits between corner and robot. The rule looked only at a straight way to the robot,
  and near the wall that way cuts the corner. Four steps correct it, without a new number:
  the way may lead around one wall corner before it reaches the robot;
  a walker who touches a wall in front of its target looks along that wall for the robot;
  on a way it has found, the walker keeps the gap that this way leaves, at most 0.36 m;
  and an occupied waypoint also counts as passed when the way onward leads around the robot.
* **Same rule, other effect.** At a waiting point 0.86 to 0.96 m from the robot's center a walker has less than the preferred
  0.36 m. In 13 of 300 random placements the walker circled the robot and never arrived. The rule now takes the gap at the
  target itself, and all 300 arrive.
* **Control.** Walkers whose straight way is free, moving robots, and a robot that leaves no gap.

## Sheet 2: the hybrid planners' way out at a wall

* **Requirement.** Both hybrid configurations switch on `static_clearance_escape` with a floor of one
  robot radius, a speed limit of 0.3 m/s and a tolerance of 0.05 m. The campaign protocol sets the floor so that
  the escape "may act" for this robot (`configs/benchmarks/campaign_v0_2_0_analysis.md`, amendment of
  11 December).
* **Broken.** The exact wall check rejects every command inside the hard margin before the escape rule
  is asked. The repository's own configuration check calls the rule unreachable. A robot that starts inside
  the margin has no permitted command, not even one that leads away.
* **Proof.** In the earlier development campaigns the hybrid with corridor subgoals (margin 0.20 m)
  did not move at all in 300 of 300 footway runs that started less than 0.20 m from a wall. No other
  planner of the ten fails to move at those starts. The standard hybrid shares the code, but its margin is 0.05 m and starts
  keep 0.10 m, so its trap needs a start that the campaigns do not draw.
* **Correction.** Ask the configured escape rule inside the exact check, with its own limits. It applies only
  when the robot is already inside the margin. The corridor mode forbids the escape so that it does not
  become the usual recovery in a stall. That lock cannot hold inside the margin, because there it
  refuses every command. Corridor subgoals keep the strict check. The frozen 0.0.8 inputs keep the
  old order. The rule calls its commands "bounded, non-worsening", but its 0.05 m tolerance was granted
  anew at every step. In the first paired runs a robot crept from 0.195 m to 0.039 m from the wall that
  way. A command must now also end no closer to the wall than it began.
* **Not corrected.** The corridor-transit rule is unreachable in the same way. It would let a robot
  enter the margin, which is no trap but an additional permission. It stays off and is reported.
* **Control.** All starts outside the margin give identical commands.
* **Known before.** One probe arrived in 19 s instead of standing for 59 s.

## Sheet 2b: the hybrid planners' stall memory

* **Requirement.** Recovery starts "only when goal progress is nonnegative and near-zero while route-arc
  progress is stalled or regressing" (`docs/context/issue_1028_corridor_subgoal_recovery.md`). The
  settings measure this over 3 s (`corridor_subgoal_goal_stall_progress_3s`,
  `deadlock_progress_threshold`).
* **Broken.** The memory holds distances to the target, but it is not cleared when the target changes. The distance
  to the next waypoint is larger than the one to the last, so a robot at full speed reads as
  standing for up to 3 s. An empty memory at the start reads as no progress in 3 s as well.
* **Proof.** In the earlier development campaigns recovery was active at the first step in 24,352 of 25,650 runs of the
  hybrid with corridor subgoals. At a T-intersection it slows to 0.25 m/s or turns on the spot after a waypoint.
* **Concerned.** Both hybrids keep the same memory. The hybrid with corridor subgoals enters its recovery mode. In both, the
  score for turning on the spot to recenter between walls reads the same verdict. No other planner of the ten
  uses this memory.
* **Correction.** Forget both distance records when the target changes, and give no stall verdict before
  the record spans the 3 s that the settings name. Thresholds stay. The frozen 0.0.8 inputs keep the old memory.
* **Control.** A robot that really stands for 3 s still enters recovery.
* **Known before.** Three development starts needed 15.5 to 18.3 s instead of 19.2 to 21.9 s at the T-intersection.

## Sheet 3: the walk in "following a person"

* **Requirement.** The source describes the scene as "A robot follows a person" with the robot task "Follow human"
  and the human behavior "Lead robot"
  ([Francis et al. 2023](https://arxiv.org/abs/2306.16740), Table III; the person walks straight ahead of the robot in Fig. 7r).
* **Broken.** The person's target is always the point 2.0 m ahead of the robot, so the robot leads and
  the person follows from the front. If the robot stops, turns or reverses, so does the person's target.
* **Concerned.** Every planner in this scene. Known before: the push of social force toward the wall
  and the slow travel of the standard hybrid in this scene come from the tied person.
* **Correction.** The person gets a walk of its own: it starts on the robot's line at the first point that clears
  the load-time distance to the robot start (8.53 m, 3.0 m), walks along that line and steps aside to
  the map's own end point before the arrival area. The source gives no speed, so the person keeps the
  model's 1.30 m/s.
* **Other roles.** *Leading a person* (Table III: the human behavior is "Follow robot") and the approach from behind describe a
  person who follows the robot, so the tie is right. *Accompanying a peer* appears only in Fig. 7t, side by side, without a stated
  behavior. Nothing written is broken, and it stays as built. *Join*, *leave* and *wait* do not refer to the robot.
* **Control.** The parallel walk ("down path") and the leading scene give identical paths.

## Effects measured afterwards

Complete paired development runs on starts 1001 to 1005. A is an arrival, T a timeout and C a contact, one letter per
start. They illustrate the corrections and decided none of them. Rows left out ended the same before and after.

| Sheet | Scene | Planner | Before | After |
| --- | --- | --- | --- | --- |
| 1a | blind corner, 2.50 m | hybrid | TTTTT | AAAAA |
| 1a | the same | hybrid with corridor subgoals | TTTTT | AAAAA |
| 1b, 2 | 1.80 m footway, two oncoming | hybrid with corridor subgoals | TTTTT | AATAA |
| 1b | the same | risk-DWA | AAAAA | AAATA |
| 1b | 1.22 m beside an obstacle, one oncoming | prediction planner | AAATA | AAAAA |
| 1b | the same | predictive CEM | TTTTT | TTTTC |
| 1b, 2 | the same | hybrid with corridor subgoals | TTTTT | ATTTT |
| 2 | 1.80 m footway, one in the same direction | hybrid with corridor subgoals | TATAA | AATAA |
| 3 | following a person | goal baseline | AAAAA | CCCCC |
| 3 | the same | prediction planner | TTTTT | AAAAA |
| 3 | the same | predictive CEM | AATAA | AAAAA |
| 3 | the same | social force | AACAC | AAAAA |
| 3 | the same | GA3C-CADRL | AACAA | AAAAA |

* **Sheet 2b.** The hybrid with corridor subgoals needs 46.6 instead of 52.4 s in a merging scene and 16.9 instead of 18.4 s at
  a T-intersection. The standard hybrid drives identical paths, because its recentering score never decided there.
* **Sheet 3.** Both hybrids need 23.5 instead of 51 s. The goal baseline is faster than the person it follows and runs into them.
* **Places at a corridor mouth.** In 1,200 random placements of a resting robot, a walker and its targets, with a way as wide
  as the body in each, 270 walkers did not arrive before and none does now.
* **Places before a narrow opening.** In 1,427 random placements of a robot center 0.2 to 1.35 m before an opening of 0.90 to 2.20 m, each
  with a way as wide as the body, 628 walkers did not arrive before and 14 do not now. Nobody enters a wall. Bodies
  overlap in 3 cases instead of 11, all of them also before.
* **Robot drives off again.** In 6,678 paired cases a resting robot restarts straight ahead while walkers pass. Bodies overlap in 453
  instead of 1,517, and in no case that was free before.
* **Unchanged.** Identical paths in 27 of 27 runs with planners and scenes not concerned, in 16 of 16 runs of the frozen 0.0.8 version
  and in 240 of 240 crowd tests without a robot (single file, bottleneck, two-way corridor).

**What remains.** At a thin wall the way may have to round two corners. The rule knows one, so 13 of the 1,427 walkers still wait
there. One more misses the opening and stands at the wall beside it. A robot in the middle of a 1.80 m footway leaves 0.55 m on both sides, one centimetre less than the body, and both wait.
In the 1.22 m passage robot and walker cannot pass each other, and nobody steps back. A walker whose script ends beside
the robot still stands there. While the robot still moves, a walker keeps choosing its side by the local push alone. The hybrid's
escape drives along the wall at 0.3 m/s when straight on scores best. A start 0.195 m from the wall then takes the whole time limit.

## Switches for counter-experiments

Each switch is off by default, changes one rule or number, leaves the default record and commands
unchanged and is recorded with the run when it is on.

| Question | Setting | Default | Other value |
| --- | --- | --- | --- |
| What happens without a permitted move? | `orca_no_free_velocity_rule` (planner) | `safest_possible` | `stop` |
| The same, other way round | `sampling_no_free_motion_rule` (planner) | `stop` | `least_blocked` |
| Does the gap to people decide? | `sampling_pedestrian_margin` (planner, metres) | none, equal to the wall margin | for example 0.10 |
| Does ORCA's missing gap to people who walk decide? | `orca_walking_margin_m` (planner, metres) | 0.0 | 0.12, the margin it keeps to walls and to people who stand |
| Do people step aside? | `pedestrian_robot_steering` (simulation) | true | false |
| Does seeing a person trigger the turn? | `sacadrl_hide_people` (GA3C-CADRL) | false | true |
| Does the 0.6 m/s band near people cost time? | `v4_moderate_band_people` (both hybrids) | `all` | `ahead`; the profile `no_moderate_band` switches it off |
| Do people change speed, mostly by braking? | `pedestrian_robot_braking` (simulation) | true | false |

**Why ORCA and the bounded sampler exchange their rules.** The choice rests on the rules, not on results. The
exchange needs planners that detect the moment themselves. Otherwise a new detector would be a second change.

| Planner | Rule without a permitted move |
| --- | --- |
| ORCA | Takes the velocity that breaks its constraints least ([van den Berg et al. 2011](https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf), section 5.3). It keeps moving. |
| Bounded sampler | Brakes, turns on the spot towards a free heading or holds. It stands still. |
| Both hybrids | Stop. They reject commands for reasons of different kinds, so "least bad" would need a new ranking. |
| Risk-DWA, predictive CEM | Rank all commands by the clearance left, braking included. They may stand or move. |
| Prediction planner | Weighs costs and always has a stop command. It knows no such moment. |
| Social force, goal baseline, GA3C-CADRL | Do not check whether a move is permitted. |

ORCA and the sampler each hold one half of the comparison, and each already has the measure that the other
rule needs: the violated half-planes and the free part of a rollout. ORCA stops only when its solver's velocity lies outside one
of its half-planes by more than single-precision rounding (1e-4 m/s). The sampler's moment has come when it would
stand still and no moving sample, forward or backward, stays clear to the end of its rollout. It then drives the
moving sample with the longest free part, at the speed of that sample. A sampler that stands because standing is
cheaper than a clear move keeps standing.
