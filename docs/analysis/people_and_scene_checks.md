# Fault sheets: scripted people and their scenes

22 December 2026. Base revision `6a4ef8c8c`. A fault is a departure from a requirement that was
written down before: a paper, the project's documentation or settings, physics or counting, measured
walking behavior, or the written purpose of a scene. More arrivals are never a reason for a change.
Each sheet below was written before the effect of its correction on arrivals was measured in this
branch. Where an effect was already known from earlier probes, the sheet says so.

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
