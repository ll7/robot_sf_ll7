# Fault sheets: scripted people and their scenes

22 December 2026. Base revision `6a4ef8c8c`. A fault is a departure from a requirement that was
written down before: a paper, the project's documentation or settings, physics or counting, measured
walking behavior, or the written purpose of a scene. More arrivals are never a reason for a change.
Each sheet below was written before the effect of its correction on arrivals was measured in this
branch. Where an effect was already known from earlier probes, the sheet says so.

Three changes are not repairs of a fault. They are new versions of a scene, because the old scene kept every rule written down for it:

| Sheet | Scenes | Kind |
| --- | --- | --- |
| 1 to 5d, 9 | scripted walks, stops, groups, the record of who is seen | repair of a fault |
| 6 | `classic_realworld_double_bottleneck_high`, "double bottleneck with a moved eastbound source (v4)" | new version of the scene |
| 7 | `wave_2_approach_*`, "oncoming approach and pass on a fixed path" | new version of the scenes |
| 8 | `francis2023_accompanying_peer`, "companion beside the robot's route" | new version of the scene |

Runs of the old and the new version of such a scene are results of two different scenes. A report names the version.

## Practice

Looked up on 22 December 2026.

* Pedestrian simulators end a walk at an exit. In JuPedSim "agents will be removed from the simulation
  when they reach the designated exit area"
  ([routing](https://www.jupedsim.org/stable/concepts/routing.html)), and waiting is a stage of its
  own that ends with a release. Vadere switches between targets that absorb a person and targets that do
  not, and a person at a target that does not absorb stays there
  ([issue 285](https://gitlab.lrz.de/vadere/vadere/-/issues/285)). A SUMO person stops for a
  stated duration ([persons](https://sumo.dlr.de/docs/Specification/Persons.html)).
* Scenario formats are checked by rules before a run. ASAM OpenSCENARIO XML lists "semantic and
  syntactic requirements that shall be applied to a scenario"
  ([checker rules](https://openscenario.asam.net/ASAM_OpenSCENARIO_XML/v1.3.1/12_annexes/12_03_checker_rules.html)).
  It has no rule about where a person ends.
* Program verification against a specification, with traces and event checks
  ([Sargent 2005](https://www.informs-sim.org/wsc05papers/014.pdf)).

Adopted: every wait has an end, every walk ends off the robot's way, a rule check over all scenarios
that runs in the test suite, a failing test before each correction, and paired runs on the same
development starts. Skipped: removing people at an exit. The number of people is fixed during an
episode in this simulator, and a person who vanishes in sight of the robot would be a new artifact.

## Sheet 1: scripts that end in the robot's way

* **Requirement.** A scene shows the interaction in its written purpose
  (`docs/scenario_matrix_v0_2_0.md`, `docs/scenario_norm_set_v0_2_0.md`,
  `docs/footway_scenario_coverage_v0_2_0.md`). A paired control lacks the event and nothing else. A
  person who has finished an errand on a footway does not stand in the middle of it for the rest of
  the episode.
* **Broken.** A scripted person stays at the last waypoint until the episode ends. Of 157 scripted walkers
  in the 146 scenarios of the three 0.2.0 suites, 68 in 47 scenarios end with less than 0.5 m between
  their body and a robot on its route. 48 of them end on the route itself. In six delayed-second controls
  the first walker parks beside the route although the control should be free.
* **Also found here.** The same count misses the six turn-back events. Their last waypoint lies beyond
  the goal, but after the reversal the person returns to the starting point 0.34 m beside the route and stands
  there.
* **Proof.** The authored end points against the robot routes. A robot that follows its route and ignores
  people runs into the parked first walker in the 1.80 m delayed-second controls (2 of 3 development
  starts).
* **Concerned.** All planners alike, because the people are the same for all. The correction helps planners that
  stop for people more than those that drive on.
* **Correction.** Each scenario is decided by its purpose. The list is in
  `docs/analysis/scripted_walk_ends.csv`. The old end stays as a waypoint and the person walks on from
  there. A crossing person who steps out of a doorway pauses for 2.0 s at the old end, the dwell the stopping
  leader of the same suite already has, because at the longer headways the meeting happens there. After that the
  person walks along the footway away from the robot. A person who comes toward the robot walks on past the robot's start area.
* **The interaction stays.** Up to the old end every path is the same to the last bit. The meeting point, time and
  speed can only differ after the person has left the old end.
* **Control.** Scenarios without such an end give identical episodes.
* **Known before.** In the 2.50 m side entry and delayed-second scenes, runs of the standard hybrid that timed out
  arrived when the people walked on and a waypoint under a resting robot counted as passed. In the
  norm-width suite no archived standoff happened at a parked oncoming walker.

## Sheet 2: stops within one step

* **Requirement.** Measured braking. Pedestrians who stop abruptly decelerate at 2.5 m/s² on average
  ([Parisi, Negri and Bruno 2016](https://doi.org/10.1103/PhysRevE.94.022318), Table II), the
  value the model already uses in front of a resting robot. Most stops at an intersection take longer, about 3 s
  over six steps ([Goldhammer et al. 2014](https://doi.org/10.1109/ITSC.2014.6957947), abstract).
* **Broken.** A person who reaches a waypoint with a wait gets zero speed in the next step:
  1.30 m/s in 0.1 s, or 13 m/s². This affects ten walkers in nine reference scenarios.
* **Proof.** `_hold_position` writes a zero velocity. The recorded speeds show it.
* **Concerned.** All planners. It can favor those whose forecast assumes a steady walk or a gentle stop.
* **Correction.** The person brakes at 2.5 m/s² so that the walk ends at the authored waypoint. The authored stop stays
  where it is. The wait starts when the person stands. Scripted stops keep their own registered rates where a scenario
  sets one.
* **Choice.** 2.5 m/s² is the upper end of ordinary stopping. A gentle stop over 3 s would begin 2 m earlier and
  shift every timed meeting by more than a second. The registered number changes each arrival by about a quarter
  of a second and adds no new parameter.
* **Control.** Scenarios without waits and the frozen 0.0.8 model stay identical.
* **Known before.** Nothing about arrivals.
* **Later addition.** When a resting robot occupies the waypoint, the walker stops at the 0.36 m gap instead. The braking still
  measured the distance to the waypoint itself, so that stop came within one step (13 m/s²). It now measures the distance to
  the gap. Of 196 random robot places that occupy a waiting point, 195 broke the rate before and none does now.

## Sheet 3: the person who joins a group

* **Requirement.** People in a standing group leave the space between them empty and stand around it (the o-space and
  p-space of an F-formation, [Setti et al. 2015](https://arxiv.org/abs/1409.2702)). The other two
  members of this group stand 0.90 m from its center.
* **Broken.** The joining person aims at the center of the group before and after joining. The bodies of the others push
  back, so the person bounces for the rest of the episode.
* **Proof.** Acceleration above 5 m/s² in 7, 14 and 21 steps on three development starts, and in 1, 1 and 1 when
  the person stops aiming at the center after joining.
* **Concerned.** All planners in one scenario, `francis2023_join_group`.
* **Correction.** The person who has come within the authored joining radius brakes as in sheet 2 and then stands
  like the other members. If the group moves away, the person follows again.
* **Control.** The other scenes with groups stay identical.
* **Known before.** Nothing about arrivals.

## Sheet 4: the mark for who is seen in the full-view campaign

* **Requirement.** The record says for every person and step whether the planner's observation contained that person.
* **Premise corrected.** The search that reported this fault read every mark other than `visible` as hidden. The record of the
  full-view campaign says `not_applicable` with the reason `observation_visibility_disabled` (92,928 of
  92,928 marks in 150 archived episodes). It does not say `occluded`.
* **Broken.** The record gives no answer although the planner received an observation, so a reader has to guess.
* **Correction.** With full view the runner compares the observation with the true positions by the same
  rule as in the other campaigns and writes `visible` or `occluded`. The behavior is untouched. The frozen
  0.0.8 records keep their old text.
* **Control.** The same episode has the same path before and after. Campaigns with limited sight keep their marks.

## Sheet 5: the turn of the first walker in the delayed-second scenes

* **Requirement.** The scenes release a second person from behind a wall after the first has cleared the robot's way
  (`docs/footway_scenario_coverage_v0_2_0.md`, family 20). Nobody is meant to run into a wall. A person who brakes abruptly slows by 2.5 m/s² (sheet 2).
* **Broken.** The first walker comes at 1.5 m/s and turns by 90 degrees at a point 0.12 m before wall contact. The wall takes
  0.57 to 0.78 m/s in one step from this person.
* **Proof.** The script alone, with a robot nobody reacts to: 12 of 12 scenes, 5 of 5 development starts.
* **Concerned.** All planners alike, events and controls.
* **Correction.** The walker brakes at the turning point like at any scripted stop and walks on at once: one wait rule of 0 s per
  scene. No new number. The walking model needs 0.75 m for this turn at 1.5 m/s, and the 1.80 m footway leaves 0.62 m behind the
  robot's route line. Moving the turning point would therefore change where the walker crosses the robot's way.
* **Control.** With the script alone the first walker crosses the route line at the same time. The second person starts in the same step and
  crosses the line within 1.1 ms and 2 mm (60 of 60 plays with this correction alone). In the 1.80 m scenes the way is clear 0.1 s later, at least 1.6 s before
  the second person starts. Afterwards the first walker is 0.5 s behind the old walk, still at least 2.3 m ahead of a robot
  that never slows.
* **Known before.** Nothing about arrivals.

## Sheet 5b: the end of the crossing in the side-entry and delayed-second events

* **Requirement.** In the side-entry and delayed-second events the person crosses, pauses for 2.0 s at the end of the crossing and
  "the robot reaches the pedestrian at that point" at the longer headways (`docs/footway_scenario_coverage_v0_2_0.md`).
  The authored point at 1.80 m is (14, 1.48), 0.42 m beside the robot's route line and 0.20 m before wall contact.
* **Broken.** At 1.80 m the person arrives at 1.42 m/s, overshoots the point by 0.20 m and runs into the wall. The wall takes 0.32 to 0.72 m/s in one
  step. At the headways of 1.0 and 1.6 s the robot therefore meets a person who has just been moved out of its way.
* **Proof.** The script alone: 27 of 30 plays (six scenes, five starts).
* **Concerned.** All planners. The overshoot helps those that drive on without slowing.
* **Correction.** The person brakes to the authored point at 2.5 m/s². The pause starts when the person stands. One line per
  scene, and in its control. The setup check of these events used to refuse every stop of the crossing person. It now
  refuses only a stop at or before the robot's way.
* **Control.** Release and crossing of the robot's route line stay in the same step, within 0.01 m. Gap to a robot that never slows, script alone, five
  starts (negative: the bodies would overlap):

  | Event | Headway | 1.80 m before | 1.80 m now | 2.50 m before | 2.50 m now |
  | --- | --- | --- | --- | --- | --- |
  | side entry | 0.6 s | -0.42 to -0.34 m | the same | -0.58 to -0.44 m | the same |
  | side entry | 1.0 s | -0.19 to -0.07 m | -0.25 to -0.21 m | -0.31 to -0.12 m | -0.37 to -0.16 m |
  | side entry | 1.6 s | -0.03 to -0.01 m | -0.21 m | -0.13 to -0.02 m | -0.21 to -0.01 m |
  | delayed second | 0.6 s | -0.56 to -0.46 m | the same | -0.55 to -0.49 m | the same |
  | delayed second | 1.0 s | -0.09 to -0.01 m | -0.21 to -0.19 m | -0.27 to -0.05 m | -0.30 to -0.13 m |
  | delayed second | 1.6 s | -0.11 to -0.01 m | -0.21 to -0.19 m | -0.12 to -0.02 m | -0.15 to -0.02 m |

  A robot that keeps to its route and only waits for the person finishes after 15.0 to 20.8 s. The time limit is 59.4 s.
* **The 2.50 m events.** They carry the same line, so that both widths follow one rule. The person never reached the wall there, so this is no repair
  of an impact. Over all corrections the crossing of the robot's route line shifts by at most 2.4 ms and 21 mm (60 plays). The line does not
  bring the person to the authored point (14, 1.83) as at 1.80 m. The person walks at 1.6 to 2.25 m/s and needs 0.6 to 1.1 m to stop, and the point lies
  0.42 m behind the route line. The person still goes up to 0.32 m too far (before up to 0.37 m) and comes back.

## Sheet 5c: the turn into the lane in the 2.50 m blind-corner events

* **Requirement.** The person rounds a hidden corner onto the robot's route and then leaves it for the lane beside it. Nobody is
  meant to run into a wall.
* **Broken.** The person comes at 1.6 or 2.25 m/s and reaches the lane 0.12 m before wall contact. The wall takes 0.28 to 1.11 m/s in one step.
* **Proof.** The script alone: 15 of 15 plays.
* **Concerned.** All planners alike.
* **Correction.** The person brakes at the point where the lane begins and walks on at once. One line per scene, and in its control.
* **Control.** The walk is the same to the last bit until at least 1.3 s after the closest approach of a robot that never slows. That approach
  keeps its time, place and gap (-0.55 to -0.26 m). The robot's way is free at most 0.1 s later.

## Sheet 5d: the end of the walk

* **Requirement.** A person who has passed the robot walks on out of its way and comes to rest.
* **Broken.** In 21 scenes the person nearest to the end of the map runs into the wall there. 17 last targets lie 2 cm from
  wall contact. The other four people overshoot theirs by 0.2 m. The wall takes 0.31 to 1.03 m/s in one step.
* **Proof.** The script alone: 105 of 105 plays.
* **Concerned.** It happens after the encounter and adds a stop within one step to the record. A robot that drives its route at the design speed
  has left by then. A slower robot may still be there. Its runs were not compared.
* **Correction.** The person brakes at the last target. One line per scene. The footway set is generated, so its generator sets it.
* **Control.** With the script alone every walk is the same to the last bit for at least 15.5 s. The robot has left the map by then
  and the person is 0.4 m from the last target. Afterwards the people behind stand at most 0.3 m elsewhere.

## Sheet 6: a moved crowd source in the double bottleneck (new version of the scene)

* **Kind.** Not a repaired fault. The rule for restarts asks for 2.42 m between a restarting person and the robot, both bodies and one second of
  walking. The old source kept this rule. The scene is now the "double bottleneck with a moved eastbound source (v4)".
* **Reason.** A group that has finished its route starts again in the source of the route. For the robot these are new people. In
  a real place people come into view from the edge or from behind something. SUMO's trip generator can let all traffic enter
  and leave [at the fringe of the network](https://sumo.dlr.de/docs/Tools/Trip.html). In the old scene the eastbound source lay across the robot's
  route line, directly in front of the robot's start area, so people appeared out of nothing in front of it.
* **What was seen.** 17,100 recorded reference runs (ten planners, 30 development starts) hold 44,254 restarts in 23 scenes. In 21 of them the person
  appears within 3 m and 45 degrees in front of the robot, the nearest 2.48 m away. All 21 are in this scene, in 300 runs. It is
  also the only scene with a contact within 5 s of a restart: eight runs of the goal baseline and one of GA3C-CADRL. The 3 m and 45 degrees are
  a measure chosen for this count.
* **Concerned.** All planners. Those that brake for people avoid the contact.
* **Change.** The eastbound source is the mirror image of the westbound one about the route line, 2.75 m beside it. The other 22 scenes
  keep 2.9 to 18.6 m. No new number and no new rule in the simulator. The source shrinks from 32 to 11 m², so people who start again do so closer together.
* **Unchanged.** 31 people as before, at the same start places (five of five starts). Routes and their waypoints stay the same.
* **Check.** `tests/benchmark/test_crowd_sources.py` compares every source with the robot's route in every live matrix. It finds
  this scene in its old form and no other. It is a check of the drawing: a robot that has left its route can still see a person start again near it.

## Sheet 7: an oncoming approach on a fixed path (new version of the scenes)

* **Kind.** Not a repaired fault. The first card of `wave_2_approach_*` asked for "a walker's robot-relative target", and the old script did that. The scenes
  now show an oncoming approach and a pass on a fixed path. The person no longer pursues the robot, and no scene of this set shows a pursuit any more.
* **Reason.** The old target was a point 0.8 m behind the robot that turned with the robot. As long as the person is in front, each turn of the
  robot sends the person to its other side. After the meeting the person turns round and trails the robot to its goal. People on a footway
  have a way of their own.
* **What was seen.** 600 recorded runs (ten planners, 30 development starts): in 118 the person swings to the side by more than 0.5 m three times or more.
  104 of the 127 runs that do not arrive end within 1.5 s of the first meeting.
* **Concerned.** All planners. Those that wait or turn in front of the person feel it most.
* **Change.** The person heads for the point 0.8 m behind the robot's start, where the old target lay at the first moment. After
  passing the robot the person walks on to the end of the footway, like the oncoming walkers of the footway set. The person starts
  0.2 s later, because a walker with a way of its own starts at walking speed and the old one started from rest.
* **What stays.** With the usual avoidance a robot that never slows meets the person at the same time, 2.5 s at 1.80 m and 2.4 s at 2.50 m, and within 0.08 m of the old
  place. Until then the walks differ by at most 0.11 m. The gap at the meeting grows from 0.06 to 0.11 m at 2.50 m.
* **Check.** `tests/benchmark/test_scripted_people.py` holds the scenes to the meeting and to the walk past the robot without a turn.
* **Other people tied to the robot.** Two are left, both in reference scenes and both on purpose. Sheet 8 is about them.

## Sheet 8: the person who walks beside the robot (new version of the scene)

* **Purpose.** Francis et al. ([2023](https://arxiv.org/abs/2306.16740), Fig. 7t) show robot and person side by side, both heading the same way. The note in
  `francis2023_accompanying_peer` says "side-by-side with robot". The person walks 1.0 m to the left of the robot.
* **Kind.** Not a repaired fault. The old place was 1.0 m to the left in the robot's own frame, as the setting `role_offset` is documented.
* **Reason.** A person who walks beside a robot does not run a circle around it because the robot turns on the spot. The place follows from where the two
  are going. More arrivals are not the reason.
* **What was seen.** In 54 of 300 recorded runs the person changes between ahead and behind twice or more, all with the prediction planner or the predictive CEM.
  All 44 time-outs there belong to these two planners.
* **Change.** The 1.0 m are measured across the robot's route at the place where the robot is. The switch `offset_along_route` in the metadata of the
  person sets this. It is off everywhere else. No new number.
* **Not changed.** In `francis2023_leading_human` a person follows 1.5 m behind the robot. No robot turns round there and all 300 recorded runs
  arrive. The same switch would move the person's target in 298 of these runs, by up to 1.25 m, because the heading always differs a little from the route.
* **Check.** `tests/sim/test_companion_place.py` turns the robot on the spot and holds the place still. `tests/benchmark/test_scripted_people.py` turns the
  robot in every scene, looks at the targets the simulator sets and allows only the person of `francis2023_leading_human` to move with it.
* **Expected, written before the runs.** The eight planners that arrive in every recorded run still do so, in the same time. The prediction planner still
  does not arrive. It turns little, so the swing is not its reason. With the predictive CEM the person no longer changes sides, and its arrivals change by at most 3 of 10.

## Sheet 9: walls in every campaign and in the generated scenes

* **Requirement.** Rule 4: no script leads a person into a wall. The check played the main campaign, the events and the footways only.
* **Looked at.** All campaigns in which people have other speeds, bodies, neighbours or walls: 30 starts with drawn speeds and with a crowd, three for the
  others, 2,040 walks. And all scenes from the generators.
* **How the cause is found.** A person whom a wall stops walks the same script again with the same speed, while everybody else stands far away. If the
  wall stops this person again, the script is the cause. If not, other people are.
* **Campaigns: no fault of a script.** Alone, only two people run into a wall. One walks to the back wall of the elevator. The other has a body of 0.60 m in front of
  the 0.58 m doorway, which is meant to be too narrow. Everybody else is pushed by other people. In the scaled doorways and the bottleneck
  somebody waits in the opening, and with drawn speeds the next person arrives at another moment and squeezes past (`classic_doorway_medium_scaled_v1` in 14 of 30
  starts, `classic_bottleneck_high_scaled_v1` in one). In the double bottleneck two streams meet, and in the denser crowd all eight scripted people are pushed against a post in
  some starts. The wait in the opening is the subject of these scenes. Taking it away or leading people around it would change the
  meeting, so the scenes stay as they are and the test names them.
* **Generated scenes: a fault.** In 8 of 20 doorway variants and 42 of 60 passages the script leads a person into the wall, mostly at the end of the walk.
* **Correction.** In the generators, see `docs/scenario_passage_set.md`, Section 2. No scene is left with an impact.
* **Control.** The time gaps hold within 0.05 s as before, 14 of 60 start times are new. Every passage still has a way for the robot.
* **Check.** `tests/benchmark/test_scripted_people.py` plays every campaign that changes how people walk and every matrix from a generator. A new campaign
  that does so fails until it is listed.

## Results

Written after the corrections. The robot starts and the first positions of all people are the same before
and after the change.

### What stayed the same

* A robot that drives its route and that nobody reacts to meets every changed person at the same time and at the
  same walking speed as before (last two columns of `scripted_walk_ends.csv`). Three cases differ. The
  station platform and the scaled doorways shift by 0.1 s to 0.3 s through the braking of sheet 2. In the delayed-second scenes the
  robot no longer passes a parked first walker.
* Apart from the braking, and outside the delayed-second events, every walk is the same to the last bit until the person
  leaves the old end. In the delayed-second events the second person feels that the first one is farther away. The second person crosses the
  route line in the same 0.1 s step and within 1 cm of the old place.
* The goal baseline had 151 contacts with people in 325 runs before. 13 of them were with a parked first walker, and these are gone.
  The other 138 happen in the same step with the same person, 121 of them within 1 mm of the old place and 17 within 5 cm.
* The pause of 2.0 s covers the meeting. The robot is closest to the crossing person at most 0.9 s after the person arrives
  at the end of the crossing.
* Crowd checks without a robot (single file at five densities, bottlenecks of 1.0 m and 1.2 m, head-on, crossing,
  standing person, groups, lanes) give the same 150 result rows. The changes do not touch the walking model.
* Every first state (robot, goal, people, speeds, groups) is the same before and after the change: 3,696 resets of 14 scenarios in the reference
  campaign and thirteen comparison campaigns, and 1,632 resets of all 68 footway events in two campaigns, with two starts and all
  planners. Between campaigns the robot and all scripted people start in the same places. The campaigns still differ
  where they are meant to: higher density adds people, another pedestrian radius places the crowd differently,
  and another robot radius moves the sampled goal.

### Waits

The ten waiting walkers now slow down by at most 2.5 m/s², where they went from 1.2 or 1.3 m/s to zero before. Nine stand within 1 cm of the authored
point, where they stopped 0.08 m to 0.14 m short of it before. The tenth turns toward its point on the station platform and stands
0.12 m from it, before 0.20 m. The wait begins 0.3 s to 0.6 s later and keeps its length. In the scaled bottleneck with one
walker, the case with the smallest time margin, the goal baseline still draws level with the person during the wait in 200 of 200
development starts.

### Joining

The person comes to rest 0.80 m from the middle of the group, 0.12 m from the nearest member, and stays there. No step exceeds
2.5 m/s² after the approach.

### The turn in the delayed-second scenes

Ten planners, twelve scenes, development starts 1001 to 1005, 1,200 paired runs. The first walker ran into the wall in 600 of 600 runs
before and in none now. Every planner arrives as often as before (467 of 600 in all). Four endings change: GA3C-CADRL touches a wall instead of a person twice, and
the predictive CEM swaps one arrival and one time-out. The second person crosses the robot's way within 0.1 s of the old time in 247 of 259 runs. In the other
12 the prediction planner or the predictive CEM already drove differently before the release, because they see the first walker 0.5 s further back.

### The 1.80 m events and the 2.50 m blind corners

Ten planners, nine event scenes, starts 1001 to 1005, 450 paired runs. The wall no longer stops the person at the end of the crossing or at the turn
(115 of 450 runs before, none now). The person crosses the robot's route line in the same step in 409 of 410 runs and 0.1 s earlier in one.

* **Blind corners.** Every planner arrives as often as before (90 of 150 runs in all).
* **Events at 1.80 m.** 201 of 300 runs arrive instead of 210. At a headway of 0.6 s it is 73 instead of 71 of 100, at 1.0 s 59 instead of 64 and at 1.6 s 69
  instead of 75. The robot now meets a person who stands 0.42 m beside its route line, as written. For the goal baseline this means six more contacts, and
  five of its other contacts come 0.1 s earlier.

| Planner | Arrivals of 30 before | Now |
| --- | ---: | ---: |
| Goal baseline | 16 | 10 |
| GA3C-CADRL | 5 | 0 |
| Social force | 18 | 16 |
| ORCA | 15 | 14 |
| SocNav sampling | 20 | 25 |
| Risk-DWA | 29 | 29 |
| Hybrid | 30 | 30 |
| Hybrid with corridor goals | 24 | 24 |
| Prediction planner | 30 | 30 |
| Predictive CEM | 23 | 23 |

### The 2.50 m side-entry and delayed-second events

Ten planners, six event scenes, starts 1001 to 1005, 300 paired runs. The person crosses the route line in the same step in 263 of 268 runs and 0.1 or 0.2 s
earlier in five. 221 runs arrive instead of 208. Written before the runs was a change of at most 2 of 30 per planner. Two planners go beyond it.

| Planner | Arrivals of 30 before | Now |
| --- | ---: | ---: |
| Goal baseline | 15 | 13 |
| GA3C-CADRL | 5 | 5 |
| Social force | 7 | 16 |
| ORCA | 14 | 12 |
| SocNav sampling | 17 | 25 |
| Risk-DWA, both hybrids, prediction planner, predictive CEM | 30 each | 30 each |

All 21 changed endings are close calls: where the bodies did not touch, at most 0.11 m lay between them. In the 17 runs that are gained the
person had gone too far and was touched 0.06 to 0.19 m on the way back to the authored point. The likely reason for the gain is that the person now goes less far and
so comes back less. At 1.80 m the same line costs arrivals, because there the wall no longer moves the person out of the robot's way.

### The source in the double bottleneck

The old and the new version of the scene, fifty paired runs, ten planners, starts 1001 to 1005. Restarts within 3 m in front of the robot fall from 6 to 0, and the nearest one in front
moves from 2.59 to 5.21 m. In 225 runs with the new source there is none either, the nearest at 4.14 m. 27 runs arrive before and 26 now. With 30
starts for seven planners 101 of 210 runs arrive before and 98 now: 20 are gained and 23 lost. Nothing points to an effect on one planner. The
paths differ from the first restart on, and small changes grow in a crowd of 31 people.

### The approach scenes, old and new version

Ten planners, two scenes, starts 1001 to 1005, 100 runs in each of three versions: the old target, the old target without its turning (0.8 m behind the robot
along the route), and the new version.

| | Old version | Old version without the turning | New version |
| --- | ---: | ---: | ---: |
| Runs that arrive | 79 | 81 | 84 |
| Time-outs, contacts with the person, contacts with a wall | 2, 10, 9 | 0, 8, 11 | 1, 6, 9 |
| Runs in which the person swings to the side by more than 0.5 m three times or more | 22 | 8 | 0 |
| Median time to arrive, hybrid | 40.2 s | 40.2 s | 19.8 s |
| Median time to arrive, prediction planner | 25.7 s | 27.1 s | 18.9 s |

Of the 21 runs that do not arrive in the old version, 18 end within 1.5 s of the first meeting. Without the turning, four of the 21 arrive and two others no
longer do. In the new version eight of the 21 arrive and three others no longer do. So most failures come at the meeting itself. How much the turning adds to them cannot be
read from these few runs, and the later start was not tested on its own. The effect on time is clear: the hybrids spent about 38 s
within 1 m of a person who trailed them, and now 2 s. The new version is easier after the meeting because the pursuit is gone.

### The person who walks beside the robot, old and new version

Ten planners, starts 1001 to 1010, 100 paired runs. 84 runs arrive in the old version and 81 in the new one. The expectation of sheet 8 is met.

| Planner | Arrivals of 10, old | New | Median time or way, old | New |
| --- | ---: | ---: | --- | --- |
| Goal baseline, GA3C-CADRL, ORCA, social force, SocNav sampling, risk-DWA | 10 each | 10 each | 19.7 to 22.0 s | the same within 0.3 s |
| Both hybrids | 10 each | 10 each | 51.9 s | the same within 1.6 s |
| Predictive CEM | 4 | 1 | time limit, 35.2 m reached | time limit, 33.6 m reached |
| Prediction planner | 0 | 0 | time limit, 28.4 m reached | time limit, 15.2 m reached |

The person changes sides in 5 of 10 runs with the predictive CEM before and in none now. Before, this planner turned by 606 degrees (median of the largest turn), now by 153.
All its runs end near the time limit of 64.4 s. The prediction planner now stands still for most of the run, with the person 1.0 m beside and 0.16 m ahead of it. Robot and person wait for each other,
because the person only moves on with the robot. The likely reason is that this planner gives way to a person it expects within 0.95 m. In the old version its small
turns moved the person back and forth, which let it go on from time to time.

### A robot that never leaves its start

Oncoming walkers now have to get past a robot that still stands in its start area. All of them reach the old
end. In the 1.80 m footway 35 of 60 reach the new end, because the robot in the middle leaves no room for a body on the walker's
side. In the 2.50 m footway 54 of 60 do. No walker touches the robot. A separate correction leads walkers around a resting robot on
the free side. In a trial merge with it 52 and 58 of 60 reach the new end.

### Illustration

Endings of five development starts (1001 to 1005) in the 65 affected scenarios and their controls, before → after. The counts show that the
corrections act. They are no measure of a planner.

| Scenes | Runs | Goal baseline arrives | ORCA arrives | Standard hybrid arrives | Standard hybrid times out |
| --- | ---: | ---: | ---: | ---: | ---: |
| Side entry | 30 | 17 → 17 | 15 → 15 | 6 → 25 | 24 → 5 |
| Side entry, control | 30 | 30 → 30 | 30 → 30 | 30 → 30 | 0 → 0 |
| Delayed second | 30 | 10 → 14 | 12 → 14 | 6 → 28 | 24 → 2 |
| Delayed second, control | 30 | 21 → 30 | 24 → 30 | 18 → 30 | 12 → 0 |
| Blind corner (footway) | 30 | 8 → 8 | 10 → 10 | 15 → 15 | 15 → 15 |
| Turn-back | 30 | 6 → 6 | 26 → 26 | 26 → 27 | 4 → 3 |
| Non-yielding | 10 | 4 → 4 | 6 → 6 | 6 → 6 | 0 → 0 |
| Norm set, oncoming | 75 | 21 → 21 | 30 → 30 | 30 → 30 | 45 → 45 |
| Reference scenarios | 60 | 45 → 45 | 56 → 57 | 57 → 55 | 3 → 4 |

Most of the remaining timeouts of the hybrid in the events have another cause: the person's next waypoint lies under the resting robot. In
the trial merge with the correction of that fault all 60 runs in the side-entry and delayed-second events arrive, 27 of 30 at the
blind corner and 27 of 30 in the turn-back events. In the group scene the hybrid timed out in two of the five starts after the change, 0.14 m from a standing member whose place did not change. On 15 further
starts it arrived 14 times before and 14 times after.

### Rules that stay

`tests/benchmark/test_scripted_people.py` holds every 0.2.0 scenario to these rules, except the sixth.
`tests/benchmark/test_crowd_sources.py` holds them to the sixth.

1. Nobody ends less than 0.5 m beside a robot on its route, unless the scene names the person and the reason
   under `metadata.robot_way`. Three entries exist, all for members of a standing group.
2. No script changes a speed faster than the walking model can.
3. A robot that ignores people arrives in every control. Two families need a condition. In "sudden stop" and "turn-back" the
   robot closes on a slower walker ahead, with or without the event. At 1.67 m/s a robot that ignores people runs into that
   walker. At 0.90 m/s it arrives.
4. No script leads a person into a wall. A wall may be touched, but it must not take more speed than a person can brake
   away in that step (0.25 m/s). The test names the two people for whom this still happens, and the scenes in which other people push
   somebody against a wall, with the reasons (sheet 9).
5. Nobody aims at a point that turns with the robot, except the person who follows the robot in `francis2023_leading_human` (sheet 8).
6. The source of a route crowd keeps at least the restart distance, 2.42 m, from the robot's route line. This rule is new.
7. Only the encounter times the pause after a crossing. The setup check refuses a second wait there, which would end the pause early.

### Open

* Scripted walkers overshoot a waypoint at a sharp turn and at the end of a walk. Sheet 9 names the scenes in which a wall still takes speed from
  one of them.
* People who are pushed against a post lose up to 1.2 m/s in one step. A real person would turn the shoulders or wait. The walking model does neither.
* In seven reference scenarios a person ends in or beside the robot's start area. A robot that has left does not meet that person again.
* People also vanish near the robot when they reach the end of their route. In the 17,100 runs of sheet 6 this happens 270 times within 3 m and 45 degrees in front of
  the robot, in 13 scenes, 116 times in the two T-intersections and 90 times in the double bottleneck. The nearest was 0.67 m away.
* A snapshot of a running footway event does not hold the event's clock. This was so before and now includes the pause.
