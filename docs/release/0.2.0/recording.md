# Foundation episode recording

| Register setting | Nominal | Sensitivity | Basis |
| --- | --- | --- | --- |
| `simulation_config.action_latency_steps` | 0 steps | 1 step (0.1 s at a 0.1 s time step) | Declared modelling assumption. The nominal simulator continues to apply a command within the current step. The sensitivity profile applies the previous step's command and starts with a zero command. |
| `robot_mass_kg` | 18 kg | 18 kg | Declared operating assumption for a nominal 0.45 m sidewalk delivery robot. Page 1 of [Kiwi Campus's operating plan](https://cav.mdot.maryland.gov/wp-content/uploads/2023/02/Kiwibot-July-2022-Emergency-Response-Plan-MSU-Baltimore.pdf#page=1) lists a 403 mm dimension and 18.2 kg including the battery. The register uses the rounded figure as a nominal mass for collision records. |

Use the explicit `robot_mass_kg`, `simulation_config` and `telemetry` settings from
[`foundation_recording_dev_v1.yaml`](../../../configs/scenarios/sets/foundation_recording_dev_v1.yaml)
in the foundation campaign scenario manifest. For the one-step sensitivity run,
use the override in
[`foundation_recording_latency_one_step_v1.yaml`](../../../configs/scenarios/sets/foundation_recording_latency_one_step_v1.yaml).
The campaign records existing learned planners as trained.

Both development profiles use the [plant register's](plant_register.md) 0.45 m
collision radius through `robot_config.radius`. The physical reference robot
supplies the mass assumption independently, and the simulator does not use the
mass in its dynamics.

With `telemetry.analysis_trace: gzip`, the runner writes one compressed JSON
trajectory per result row and records the path relative to the result file,
the SHA-256 of the compressed bytes and the compressed file size. Preserve the
adjacent `*.trajectories` directory alongside the results. Each trajectory
contains the reset frame and each post-step frame. Positions, headings and
velocities use metres, radians and metres per second. Group membership uses
simulator actor identifiers. The contact solver's cumulative fallback and
unresolved-step counts are included on frames when the solver exposes them.
When the run records robot force samples, they are stored in the gzip file.
Gzip recording leaves the existing benchmark metric projection independent of
trajectory capture. Runs that explicitly request the native simulation-step
trace keep it inline for replay of native metrics such as timeout progress.

On each post-step frame, `controls.requested` records the available speed
and turn-rate request. `controls.applied` records the speed and turn rate the
simulated robot reached after the step, in metres per second and radians per
second. `controls.environment_action` preserves the input passed to the
environment before any configured delay. For differential drive, the raw fields
`linear_velocity` and `angular_velocity` hold accelerations in m/s² and rad/s²,
respectively.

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
