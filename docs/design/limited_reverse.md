# Limited reverse driving

<!-- AI-GENERATED NEEDS-REVIEW -->

Opt in through `robot_config` in a scenario, or the drive settings passed to
`RobotSimulationConfig`:

```yaml
robot_config:
  type: differential_drive
  limited_reverse: true
  max_reverse_speed: 0.5
```

`limited_reverse` selects the `limited_reverse.v1` plant. The independent reverse
cap defaults to 0.5 m/s; 0.3 m/s is also supported. The cap is a design choice,
not a standards-derived human-safety limit. Forward speed and acceleration settings
keep their existing meanings. Negative commands use the same signed acceleration
limits as positive commands; explicitly asymmetric braking remains supported.

Omitting the flag retains legacy behavior. The new InitVars do not add default
fields to legacy dataclass serialization.

One switch (issue #10675): the plant's signed speed floor decides reverse. Every
map-runner command projection binds to it for the episode
(`robot_sf.robot.reverse_drive.plant_reverse_binding`), so an algorithm
configuration can neither add nor remove reverse. In a scenario `robot_config`,
`allow_backwards: true` is a deprecated alias: it is read as `limited_reverse: true`
with `max_reverse_speed` equal to the forward cap, and the loader logs a warning.
Contradictory pairs fail closed: `allow_backwards` true with `limited_reverse`
false, `allow_backwards` false with `limited_reverse` true, or both true with a
reverse cap other than the forward cap. A drive settings object built in code with
both selectors on and unequal caps fails when an episode binds it. The 0.2.0
profile `configs/scenarios/classic_interactions_francis2023_foundation_reverse_v1.yaml`
sets the reverse cap to 0.50 m/s. The profile lists the sources behind this operating choice.
Learned planners keep a symmetric action space. The plant enforces the 0.50 m/s reverse cap
on the robot's motion. [Maintainer ruling](https://github.com/ll7/robot_sf_ll7/pull/10709#issuecomment-7525553560)

Environment identity and actuation provenance add
a versioned reverse block only for the opt-in plant. A cap without the flag does
not activate reverse. Both differential and bicycle drive settings support it;
unicycle `(v, omega)` command projection and the velocity-to-acceleration adapter
use the same cap. This does not change the pedestrian unicycle model.

The ORCA world-velocity adapter uses reverse as an opt-in escape, not whenever a
goal is behind it. It enters after three consecutive stationary steps (speed
below 0.05 m/s) with mean combined occupancy penalty at least 0.95 over two forward probes
just beyond the robot radius (0.15 and 0.30 m, shortened with lookahead), and a
heading error of at least 110 degrees, inclusive within numerical tolerance.
It exits when the forward heading error is no greater than the reverse heading
error (90 degrees), or after three consecutive clear forward probes.
The robot's own rear-aligned rotation increases forward error; the angular exit
responds to a swing in the goal or ORCA world target. This hysteresis prevents switching at every
90-degree crossing; free space retains the forward turn toward the goal.
Bound static geometry intersecting a 0.30 m forward footprint sweep, or an
observed pedestrian ahead of the robot centre overlapping that projected footprint, also establishes
obstruction without a grid; this supports canonical tracked-agent observations.
Backward travel turns toward the reverse travel axis and checks the rear
footprint and constant-velocity pedestrian prediction through a braking horizon.
The pedestrian rear check includes lateral and rear positions at each predicted
sample, including crossings from ahead; pedestrians still ahead of that sample
do not refuse movement away from a nose obstruction.
Absent rear geometry/grid data or an obstructed rear sweep restores the complete
forward command, including its turn. HRVO inherits this adapter.
This projection is an adapter heuristic; it does not preserve ORCA's holonomic
feasibility guarantee. In the 0.2.0 main profile, Hybrid v4 selects forward-only
candidates even with a reverse-capable plant. Setting `v4_reverse_candidates_enabled: true`
in the planner params with a reverse-capable plant enables the experimental negative
dynamic-window and static-escape candidates. Hybrid v4 predicts signed drive-limited
rollouts and checks braking toward zero from either sign. Its existing continuous static and pedestrian gates apply
to backward trajectories too. Forward safety caps also bound reverse candidates.
Hybrid v4 holds a travel direction for a minimum dwell time before it may command
the opposite sign; stopping and turning in place stay allowed, and a candidate set
that only offers the opposite sign is kept. The dwell is derived from the plant:
`v/a_decel + v/a_accel` at the reverse cap `v`, the time a full direction change
takes (0.70 s at the main campaign's reverse cap, with 1.0 m/s² acceleration and
2.5 m/s² braking). `reverse_direction_dwell_s` overrides it;
0 disables it. Without it, a development smoke run rocked back and forth 13 times
in one narrow-hallway episode and timed out.

Changed adapters: ORCA, inherited HRVO, hybrid v4, shared map-runner feasibility
binding, and `PlannerActionAdapter`. Legacy hybrid variants remain forward-only.

Adapters that only dropped reverse in our conversion now offer the bound plant's
reverse range (#10675). Each reads the plant's lower speed bound through
`plant_reverse_speed` and caps reverse by that bound and by its own forward cap;
a forward-only plant keeps every historical command. RiskDWA lowers the dynamic
window below zero and mirrors its speed samples. Predictive MPPI samples speed
in [-reverse cap, speed cap]. The prediction planner mirrors its lattice speeds,
and the occupancy path of a reverse candidate now runs behind the robot. Social
force v2 drives the signed along-heading component of its force. SocNav sampling
`bounded_v2` adds rear-facing reverse samples for headings behind the robot;
forward samples win ties, and a three-step latch (as in ORCA) stops the
direction from flipping every step. PPO lifts its non-negative speed clamp only for checkpoints
whose training plant allowed reverse: the guarded-PPO checkpoint does, the plain
release PPO checkpoint does not. The 0.2.0 analysis plan sets the procedure for
selecting and reporting retrained PPO policies.

Still forward-only: the goal baseline and SACADRL (the published methods cannot
reverse), social force v1, SocNav sampling `legacy_v1`, and the forward-trained
PPO checkpoints. A learned/native negative command can only reverse if every
upstream projection permits it. Canonical map-runner binding warns once, naming
any adapter that is not reverse-aware, when its live plant allows
reverse. Hybrid v3 also gets this warning; hybrid v4, ORCA/HRVO and the adapters
above do not.
Plain policies without a bound planner adapter do not emit an adapter warning.

The default LiDAR angle portion is 1.0 (a full 360-degree scan). Reverse guards
use observed pedestrian state and static map/grid geometry rather than assuming
that a rear sector is empty. The opt-in plant changes benchmark semantics:
comparisons against existing release results are diagnostic, not interchangeable.
The development gate compares off, 0.3, and 0.5 m/s on seeds 1001–1030 only,
with actor-free sweeps and paired failure classification. No frozen release
configuration or golden oracle is updated to make this feature pass.
