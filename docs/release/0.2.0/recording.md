# Reading 0.2.0 episode records

The [main configuration](../../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml)
requests force recording and gzip analysis traces. Its [robot](plant_register.md)
has radius 0.35 m. Commands take effect without added delay. In
`latency_200ms`, the simulator queues commands for two 0.1 s steps.

The [development fixture](../../../configs/scenarios/sets/foundation_recording_dev_v1.yaml)
declares an 18 kg mass for collision reporting and enables decision timing.
Its [one-step override](../../../configs/scenarios/sets/foundation_recording_latency_one_step_v1.yaml)
is a separate example. Mass does not set the robot's motion limits.
Check the recorded settings before assuming these optional fields are present.

## Rows and trajectories

Keep the effective physics and algorithm metadata with each outcome. The
field `scenario_params.backward_driving` says whether the campaign lets the
planner drive backward. Reverse time and distance describe what it actually
did. See [backward driving](../../benchmark_planner_family_coverage.md#backward-driving-in-the-020-comparison).

With `telemetry.analysis_trace: gzip`, the runner writes one compressed JSON
trajectory per result row and records the path relative to the result file,
the SHA-256 of the compressed bytes and the compressed file size. Preserve the
adjacent `*.trajectories` directory alongside the results. Each trajectory
contains the reset frame and each post-step frame. Positions, headings and
velocities use meters, radians and meters per second. Group membership uses
simulator actor identifiers. A person who reaches the end of a route is set back
to its start and keeps the identifier, so each person also carries
`route_restarts`, the number of times this has happened. The identifier and
this count together name one continuous track. The contact solver's cumulative fallback and
unresolved-step counts are included on frames when the solver exposes them.
When the run records robot force samples, they are stored in the gzip file.
Gzip recording leaves the existing benchmark metric projection independent of
trajectory capture. Runs that explicitly request the native simulation-step
trace keep it inline for replay of native metrics such as timeout progress.

## Sight and command timing

Use `steps[k].pedestrians[i].observed` for first sight, including reset at k = 0.
A fresh measurement is `measured`, a track carried forward for up to 0.5 s is
`remembered`, and `absent` means there is no row for this person. A full list
can also exclude someone. Null means the sensor supplied no evidence.
`observed_row` indexes the observed list for this frame only. Track a person
by `id` and `route_restarts` across frames. The decision using frame k appears
in frame k + 1, if there is another step. A first sight on the terminal frame
therefore has no subsequent command.

The reset frame also holds the [initial route and walker settings](../../counter_experiments.md#how-a-trip-starts).
Use [force sample identifiers](../../counter_experiments.md#which-person-a-force-of-the-robot-pushes)
to join forces to walkers. For the two predictive planners read the
[forecast gap](../../counter_experiments.md#what-the-forecasting-planners-record-at-each-step)
on the command frame.

When the runner can compare observed positions with the simulated people,
`visibility_state` reports `visible` or `occluded`, including in full view.
This older mark is a position match. It cannot distinguish memory from a fresh measurement. `occluded` means that no observed position matched.
The person may be behind a wall or another person, beyond the 10 m range, or
continued from memory at an estimated position. Noise can also affect the match.
Neither `null` nor `not_applicable` establishes that a person was hidden.

On each post-step frame, `controls.requested` records the available speed
and turn-rate request. `controls.applied` records the speed and turn rate the
simulated robot reached after the step, in meters per second and radians per
second. `controls.environment_action` records the environment action for the
step, before any configured delay. For differential drive, the fields
`linear_velocity` and `angular_velocity` keep their historical names but hold
accelerations in m/s² and rad/s². Each such frame says so: `kind` is
`acceleration` and `units` maps the two fields to `m/s^2` and `rad/s^2`. With
action latency the environment queues the planner's speed and turn-rate
setpoint instead; the record still holds the acceleration that setpoint
requests at the robot's speed on that step, the value the nominal profile
records for the same request. Setpoints themselves appear only under
`controls.requested`. Frames without `kind` come from recordings made before
the field existed; for differential drive their values are also accelerations.

Each `trace_failure_*` column uses the existing trace predicate in
`robot_sf/analysis_workbench/trace_failure_predicates.py`. `valid` means the
predicate emitted an event. `no_predicate_observed` means the predicate ran
without emitting an event. `not_available` marks missing evidence. Read these
columns separately from the benchmark's exact event ledger. The two surfaces
have different observation and geometry requirements.

`planner_decision_timing` reports the number of completed planner calls and
mean, median, 95th percentile and maximum elapsed milliseconds within those
calls, excluding simulator execution. With timing enabled, each new JSONL row
also includes `planner_decision_step_durations_ns`, the same completed calls in
simulation order as integer nanoseconds. Array index 0 times the planner call
for simulation step 1. Older rows may only have the summary.
`action_latency.effective_steps` records the resolved command delay.

For each typed collision, the event ledger records `robot_mass_kg` when the
scenario declares a mass. It records `relative_speed_at_first_contact_m_s`
when the relative displacement can be measured, regardless of mass
availability. First contact is the first recorded step in an uninterrupted
contact with the same partner. A pedestrian respawn breaks contact continuity
and leaves onset speed unavailable for any contact that starts on the teleport
step. The existing per-step speed stays available
as `relative_speed_at_contact`.

## First pedestrian contact

When a pedestrian contact occurs in a map-based simulation, the row has
`first_pedestrian_contact`, which describes the first one. A row without a
pedestrian contact lacks this field. Every contact still counts toward the
existing collision outcome and totals. The diagnostic treats a robot slower
than 0.05 m/s as at rest. The simulator uses the same speed: below it, the
clearance correction treats the robot as a fixed obstacle that pedestrians
brake for (`ROBOT_REST_SPEED_M_S`).

- `active` means the robot was at or above the threshold at contact.
- `passive` means the robot was below the threshold and the record does not show
  enough room for the pedestrian to stop.
- `passive_friendly` means the robot was below the threshold and the pedestrian
  had room to stop when the robot came to rest. The stopping distance
  `v²/(2 a)` must be strictly smaller than the gap between the two bodies.
  Here `v` is the pedestrian's speed when the robot came to rest and `a` is
  the simulator's braking limit for pedestrians approaching a stopped robot
  (2.5 m/s²). The calculation assumes immediate braking at that limit.
  [Parisi, Negri and Bruno (2016), Table II](https://link.aps.org/pdf/10.1103/PhysRevE.94.022318#page=7).
  [Robot avoidance force register](../../../robot_sf/ped_npc/ped_robot_force.py).

The record includes both speeds at contact, the pedestrian's speed when the
robot came to rest and the duration of that continuous stop. A robot that
starts at rest can use the reset sample. Mean deceleration is the drop in
robot speed over the preceding second, or over the elapsed time for a shorter
episode, divided by that time. The stop sample is unavailable for a pedestrian
who respawned after it. Campaign tables count each class once per eligible
episode with a recorded class.

The labels draw on passive safety and the added requirement to leave another
agent room to stop. Responsibility-Sensitive Safety applies a braking-distance
test to road vehicles. [Bouraine, Fraichard and Salhi (2012), *Provably safe
navigation for mobile robots with limited field-of-views in dynamic environments*](https://link.springer.com/article/10.1007/s10514-011-9258-8).
[Mitsch, Ghorbal and Platzer (2013), *On Provably Safe Obstacle Avoidance for
Autonomous Robotic Ground Vehicles*](https://m.roboticsproceedings.org/rss09/p14.html).
[Shalev-Shwartz, Shammah and Shashua (2017), *On a Formal Model of Safe and
Scalable Self-driving Cars*](https://arxiv.org/abs/1708.06374).
