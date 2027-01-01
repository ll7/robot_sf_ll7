# Observation Contract

This document defines the observation schemas used by Robot SF environments. It is the
source of truth for shapes, keys, and normalization conventions expected by policies
and downstream tooling.

## Simulation steps and recorded targets

- **Order.** In RobotEnv, pedestrian controllers and forces use the preceding robot pose.
  Pedestrians integrate first, then the robot moves and navigation advances. The returned
  observation describes the updated state. With `action_latency_steps=N`, the queue applies
  zero actions for the first N steps and the first request on step N + 1.
- **Trace time.** For zero-based map-runner step `i`, `goal.current` and `goal.next` are
  sampled before policy inference, at `i * dt`. The same row's `time_s`, poses and contact
  flags describe the endpoint, `(i + 1) * dt`. At a waypoint switch, compare those goals
  with the index before motion. A planner may select a different `planner_target_xy`.
- **Contact.** RobotEnv tests endpoint geometry. A first hit is reported at that sample.
  A brief overlap between clear endpoints can go undetected. Tangency counts when the
  computed distances are equal, and decimal inputs can round to either side. The map
  runner gives collision priority over arrival and arrival over the step budget. Raw
  event flags can coincide.
- **Finer check.** To probe a 100 ms interval, set `simulation_config.time_per_step_in_secs`
  to `0.05`, double any explicit step budget and apply the same acceleration on both
  steps, stopping on termination. Scale step-based delays to preserve elapsed time.
  Each step also updates dynamics, timers and sensing. An intermediate sighting can
  therefore affect the next decision through memory.

### Routes and pedestrian schedules

- **SVG coordinates.** The default `legacy` import ignores transforms. For translated
  groups use `convert_map(path, geometry_contract="corrected")` or set
  `map_geometry_contract: corrected` with an SVG `map_file`. Nested translations add.
  Unsupported transforms raise an error in corrected mode.
- **Navigation.** The robot radius plus `goal_radius` sets the switching distance and
  can shift the initial target along the route. A switch advances at most one waypoint
  and does not guarantee line of sight. With `footprint_clearance_v1`, final target
  sampling also checks the body radius plus the clearance margin.
- **Arrival.** Robot routes can finish with intermediate points pending.
  `waypoint_radius_v1` checks distance to the final point. `goal_zone_entry_v1` checks
  whether the centre lies in the goal rectangle, including its boundary.
- **Waits.** A start delay counts down before integration, so movement can appear on
  the expiration step. A scheduled zero-second waypoint wait still requests a stop
  on arrival. Omit the wait rule to advance immediately.
- **Pairing.** Turning off robot repulsion leaves pedestrian interactions and explicit
  robot-relative roles active. Matching random inputs do not guarantee identical
  placements after radius or density changes, or aligned draws after different
  numbers of renewals or noisy measurements.

## Default Observation Mode (`ObservationMode.DEFAULT_GYM`)

**Producer:** `robot_sf/sensor/sensor_fusion.py`  
**Consumer:** `robot_sf/gym_env/robot_env.py`

### Keys and Shapes

| Key | Shape | Description |
| --- | --- | --- |
| `drive_state` | `(timesteps, 5)` | `[speed_x, speed_rot, target_distance, target_angle, next_target_angle]` |
| `rays` | `(timesteps, num_rays)` | LiDAR ranges stacked over time |

### Target Semantics

- Robot environments set `target_distance` and `target_angle` from the robot pose to the current
  route waypoint, and `next_target_angle` from that waypoint toward the following route waypoint
  when `SimulationSettings.use_next_goal` is enabled.
- Pedestrian environments set the ego-pedestrian target to the robot position. When
  `use_next_goal` is enabled, `next_target_angle` points from that robot target toward the robot's
  current route waypoint. This preserves the ego-pedestrian "track the robot" goal contract while
  exposing the route direction of the moving target.

### Stacking Rules

- `timesteps` equals `observation_stack.stack_steps` on the environment config.
- Stacking is chronological with newest samples appended and older samples shifted.

### Normalization

- `drive_state` and `rays` are normalized by dividing by the corresponding
  `orig_obs_space.high` values (per-dimension).
- Normalized values are expected to fall within `[-1, 1]` or `[0, 1]` depending
  on the underlying raw bounds.

## SocNav Structured Observation Mode (`ObservationMode.SOCNAV_STRUCT`)

**Producer:** `robot_sf/sensor/socnav_observation.py`  
**Consumer:** `robot_sf/gym_env/robot_env.py`

### Keys and Shapes (Structured)

| Key | Shape | Description |
| --- | --- | --- |
| `robot.position` | `(2,)` | Robot position `(x, y)` clipped to a per-axis representable bound of at least 50 m, expanded to the map dimensions on larger maps |
| `robot.heading` | `(1,)` | Heading in radians, wrapped to `[-pi, pi]` |
| `robot.speed` | `(2,)` | Pair copied from the selected robot model's `current_speed`; component meanings and units are model-specific (see the flat-field note below) |
| `robot.velocity_xy` | `(2,)` | Robot translational velocity `(vx, vy)` in world coordinates |
| `robot.angular_velocity` | `(1,)` | Robot yaw rate in radians per second |
| `robot.radius` | `(1,)` | Robot radius |
| `goal.current` | `(2,)` | Current goal position |
| `goal.next` | `(2,)` | Next goal position (or zeros if none) |
| `pedestrians.positions` | `(max_pedestrians, 2)` | Pedestrian positions, sorted by distance |
| `pedestrians.velocities` | `(max_pedestrians, 2)` | Ped velocities in robot frame |
| `pedestrians.radius` | `(1,)` | Ped radius |
| `pedestrians.count` | `(1,)` | Count of visible pedestrians |
| `pedestrians.track_id` | `(max_pedestrians,)` | Optional episode-local observation-derived IDs; `-1` means padded or unavailable |
| `map.size` | `(2,)` | Declared map width and height in meters |
| `sim.timestep` | `(1,)` | Simulation step duration in seconds |

`max_pedestrians` is derived from `SimulationSettings.max_total_pedestrians` or defaults to 64.
The default ordering remains the legacy closest-first order.  Set
`RobotSimulationConfig.observation_visibility.ordering_tie_break` to `"stable"` to use a
stable distance/content-key order with the source index as the final tie-break.  Set
`include_track_ids=True` to declare and emit `pedestrians.track_id`; the channel is absent
when disabled, so existing observations and learned checkpoints keep their original shape.

### Frame Semantics

- `robot.position`, `goal.current`, `goal.next`, and `robot.velocity_xy` are expressed in the
  global/world frame.
- `pedestrians.velocities` are rotated into the robot ego frame.
- `robot.heading` is always present, including for holonomic robots.
- In holonomic `vx_vy` mode, heading is *not* independently actuated. When the robot is moving,
  heading aligns with the current world-frame velocity direction. With zero translational velocity,
  the previous heading is retained.
- `robot.speed` is not a duplicate of `robot.velocity_xy`. It preserves the benchmark-wide
  `(linear_speed, angular_speed)` contract even when the robot is holonomic.

### Flattened Keys (SB3 Compatibility)

When `RobotEnv` constructs a flat SOCNAV observation, nested dicts are flattened with
underscore separators by `robot_sf/gym_env/robot_env.py` (including when occupancy-grid
leaves are added). The production wrapper uses these same leaf names. It only renames keys
and preserves the leaf values; it does not translate, rotate, subtract robot velocity,
rescale, or normalize them. For example, `robot.position` becomes `robot_position` with the
same world/map coordinates.

### Standard Flat SOCNAV Map-Runner Fields

The following table characterizes the producer-to-flat-adapter contract for the standard
SOCNAV leaves. Vector fields use the shape shown; one-element scalar fields retain their
array shape in the observation payload.

| Flat key | Source key | Shape | Frame / unit | Contract |
| --- | --- | --- | --- | --- |
| `robot_position` | `robot.position` | `(2,)` | world/map XY, m | Robot position, clipped per axis to `[0, max(50 m, corresponding map dimension)]`. |
| `robot_heading` | `robot.heading` | `(1,)` | world/map orientation, rad | Robot heading wrapped to `[-pi, pi]`. |
| `robot_speed` | `robot.speed` | `(2,)` | kinematic-model-specific component units | Pair copied from the selected robot model's `current_speed`; see the model-specific note below. |
| `robot_velocity_xy` | `robot.velocity_xy` | `(2,)` | world/map XY, m/s | Robot translational velocity in world coordinates; no ego rotation or robot-velocity subtraction is applied. |
| `robot_angular_velocity` | `robot.angular_velocity` | `(1,)` | rad/s | Robot yaw rate. |
| `robot_radius` | `robot.radius` | `(1,)` | m | Robot radius. |
| `goal_current` | `goal.current` | `(2,)` | world/map XY, m | Current goal position, clipped per axis to `[0, max(50 m, corresponding map dimension)]`. |
| `goal_next` | `goal.next` | `(2,)` | world/map XY, m | Next goal position clipped to the same per-axis representable bound, or zero when no next goal is available. |
| `pedestrians_positions` | `pedestrians.positions` | `(max_pedestrians, 2)` | world/map XY, m | Visible pedestrian positions clipped to the same per-axis representable bound, sorted and padded with zero rows. |
| `pedestrians_velocities` | `pedestrians.velocities` | `(max_pedestrians, 2)` | robot-ego XY, m/s | Source world velocities rotated by negative robot heading only; robot translational velocity is not subtracted. Padded rows are zero. |
| `pedestrians_radius` | `pedestrians.radius` | `(1,)` | m | Shared pedestrian radius used by the observation contract. |
| `pedestrians_count` | `pedestrians.count` | `(1,)` | dimensionless count | Number of visible, presented pedestrian rows before padding. |
| `map_size` | `map.size` | `(2,)` | world/map extent XY, m | Declared map width and height. |
| `sim_timestep` | `sim.timestep` | `(1,)` | s | Simulation step duration. |

`robot_speed` is not a universal `(linear_speed, angular_speed)` pair. For example,
`BicycleDriveRobot.current_speed` returns `(velocity, orient)` (m/s, rad), while
`HolonomicDriveRobot.current_speed` returns `(linear_speed, angular_speed)` (m/s, rad/s).
Use the selected robot model's contract when interpreting these components. The separate
`robot_velocity_xy` field is the world-frame translational velocity.

The position bound uses `max(SOCNAV_POSITION_CAP_M, map dimension)` independently for each
axis, with `SOCNAV_POSITION_CAP_M = 50 m`. On maps smaller than that floor, the representable
position range can therefore extend beyond the declared `map_size`; this is a clipping bound,
not a claim that those coordinates lie inside the physical map.

The producer may expose additional opt-in leaves (for example, observation-derived
`pedestrians_track_id` or `route_waypoints`); those are outside this standard field set and
must retain their own explicit contract. This table is a producer-to-flat-adapter
characterization slice for issue #9786. It does not certify the downstream planner
consumers or resolve issue #9752.

### Optional Occupancy-Grid Leaves

When `use_occupancy_grid=True` and `include_grid_in_observation=True`, `RobotEnv` adds the
following already-flat leaves. The raster frame and origin are condition-dependent, so
consumers must read the metadata on the same observation rather than infer a frame from the
tensor shape.

| Flat key | Source key | Shape | Frame / unit | Contract |
| --- | --- | --- | --- | --- |
| `occupancy_grid` | `RobotEnv.occupancy_grid.to_observation()` | `(channels, height, width)` | raster values, dimensionless `[0, 1]` | Occupancy raster. Its axes and origin use robot-ego XY when `occupancy_grid_meta_use_ego_frame=1`; otherwise they use world/map XY. |
| `occupancy_grid_meta_origin` | `OccupancyGrid.metadata_observation().origin` | `(2,)` | raster-frame XY, m | Lower-left raster origin. It is ego-frame centered when the ego flag is set; in world-frame mode it is zero or robot-centered according to `occupancy_grid_meta_center_on_robot`. |
| `occupancy_grid_meta_resolution` | `OccupancyGrid.metadata_observation().resolution` | `(1,)` | m/cell | Physical cell resolution. |
| `occupancy_grid_meta_size` | `OccupancyGrid.metadata_observation().size` | `(2,)` | raster extents, m | Physical width and height represented by the raster. |
| `occupancy_grid_meta_use_ego_frame` | `OccupancyGrid.metadata_observation().use_ego_frame` | `(1,)` | boolean encoded as `0`/`1` | Selects robot-ego axes/origin versus world/map axes/origin for the raster. |
| `occupancy_grid_meta_center_on_robot` | `OccupancyGrid.metadata_observation().center_on_robot` | `(1,)` | boolean encoded as `0`/`1` | In world-frame mode, selects a robot-centered origin without rotating the world axes. |
| `occupancy_grid_meta_channel_indices` | `OccupancyGrid.metadata_observation().channel_indices` | `(4,)` | integer indices, dimensionless | Channel lookup in canonical order `(obstacles, pedestrians, robot, combined)`; `-1` means unavailable. |
| `occupancy_grid_meta_robot_pose` | `OccupancyGrid.metadata_observation().robot_pose` | `(3,)` | world/map XY, m + heading, rad | World-frame robot pose used to generate the raster, including when the raster itself is ego-frame. |

## Opt-in Observation-Derived Pedestrian Tracking

`robot_sf/sensor/pedestrian_tracking.py` provides a default-off tracking side channel for
prediction experiments.  SOCNAV can opt into this channel through
`ObservationVisibilitySettings.include_track_ids`; the tracker remains observation-derived
and does not read simulator identities.  Callers provide a `PedestrianObservationSnapshot` containing only observed positions,
optional velocities/covariances/radii, valid/visible masks, a causal timestamp and step index,
and the same-step global robot pose. The snapshot contains no simulator object, route, goal,
simulator identity, or PySocialForce state.

The tracker normalizes positions, velocities, and covariances into `global_xy`. Input values may
be in `global_xy` or `robot_ego_xy`; ego-frame positions use the robot pose for rotation and
translation, while ego-frame velocities use rotation only. History arrays are
`oldest_to_newest`, and the transform helpers require a pose for each historical row so a later
robot pose cannot rewrite earlier observations. Malformed empty histories, non-finite values, and
materially indefinite covariance inputs fail closed; accepted covariance round-off is projected to
the positive-semidefinite boundary.

`PedestrianTracker` assigns monotonic episode-local IDs using constant-velocity prediction,
gated Hungarian association, deterministic tie handling, and explicit tentative/confirmed/
lost/retired lifecycle states. `OracleTrackingEvaluator` is a separate post-tracking diagnostic
path: simulator identities may be supplied there for continuity checks, but never enter the
actor-side tracker. The module's tests are implementation-integrity and smoke evidence only;
they do not establish tracking quality, goal-force inference, calibration, forecast benefit, or
benchmark performance. Runtime latency diagnostics are measured wall-clock values and are not
part of deterministic identity/state comparisons.  IDs reset with the observation fusion cache;
they are not simulator IDs or evidence of scientific tracking quality.  Existing
`memory_for_lost_pedestrians` remains presentation memory for temporary visibility gaps, while
the tracker owns identity and estimator lost state; an ambiguous remembered row stays `-1`.
When memory is enabled (off by default) with a positive horizon, a route replacement
discards the previous occupant’s sighting. With `include_track_ids` enabled, an
unmatched detection keeps `-1` even if a lost track last occupied the same slot.

## Occupancy Grid Augmentation

When `use_occupancy_grid=True` and `include_grid_in_observation=True`, the observation
dict includes the grid itself plus flattened metadata fields.

With SocNav visibility enabled, the pedestrian and combined channels use the reported
positions at reset and after each step, including any remembered positions. Padding and
hidden true positions contribute no cells. The default grid radius stays 0.35 m. When a
backend supplies individual radii, this filtered view uses the public SocNav radius because
the reported rows can be sorted, truncated or extrapolated. Collision checks use physical state.
The effective physics record retains grid radii for all simulated people, including those
outside the reported rows.

### Grid Keys

| Key | Shape | Description |
| --- | --- | --- |
| `occupancy_grid` | `(channels, height, width)` | Occupancy grid tensor |

### Metadata Keys

Each metadata key is prefixed with `occupancy_grid_meta_`:

- `occupancy_grid_meta_origin` - `(2,)`
- `occupancy_grid_meta_resolution` - `(1,)`
- `occupancy_grid_meta_size` - `(2,)`
- `occupancy_grid_meta_use_ego_frame` - `(1,)`
- `occupancy_grid_meta_center_on_robot` - `(1,)`
- `occupancy_grid_meta_channel_indices` - `(4,)`
- `occupancy_grid_meta_robot_pose` - `(3,)`

Sources: `robot_sf/nav/occupancy_grid.py`, `robot_sf/gym_env/robot_env.py`.

## Route replacement and robot clearance

Generated route groups normally avoid the live robot when they re-enter, even with pedestrian
repulsion off. To remove this dependence in a map-runner scenario, set
`peds_have_robot_repulsion: false` and `simulation_config.ignore_robot_on_nonreactive_respawn: true`.
Physical overlaps at re-entry still appear in the spawn ledger. A matching collision within
one second invalidates an incomplete run under the existing spawn-validity rule. Merely
entering the reaction buffer does not. Reset clearance, walls, pedestrian clearance rules,
collision detection and explicitly robot-relative roles are unchanged.

## Configuration Hooks

- Observation mode: `RobotSimulationConfig.observation_mode`
- Stacking: `RobotSimulationConfig.observation_stack.stack_steps`
- Grid: `RobotSimulationConfig.grid_config`, `use_occupancy_grid`, `include_grid_in_observation`
- SocNav identity options: `RobotSimulationConfig.observation_visibility.ordering_tie_break`,
  `include_track_ids`, and `tracking_config`

## Benchmark Observation Levels

Benchmark runs may also declare an observation level. The level records the
perception assumption separately from the raw environment observation mode:

| Level | Meaning |
| --- | --- |
| `oracle_full_state` | Privileged simulator state. |
| `tracked_agents_no_noise` | Perfect tracked-agent state without synthetic noise. |
| `tracked_agents_with_noise` | Tracked-agent state with benchmark observation-noise metadata. |
| `lidar_2d` | Range-sensor or lidar-style projection metadata. |
| `occluded_partial_state` | Partial-state contract with visibility/occlusion assumptions. |

The vocabulary lives in `robot_sf/benchmark/observation_levels.py` and is wired
through planner compatibility metadata. Unsupported planner/level combinations
fail before episodes are written. These levels are benchmark provenance labels;
they are not detector, camera, lidar, or sim-to-real certification claims.

## Checkpoint Observation Contract (Model Registry)

Learned-policy checkpoints that use dict-family observation modes (`dict`, `native_dict`,
`multi_input`) must declare their observation contract in the model registry. This prevents
running checkpoints with the wrong observation producer and ensures reproducibility.

### When Observation Contract is Required

A checkpoint requires `benchmark_promotion` metadata with observation contract fields when:
- The checkpoint uses `obs_mode: dict`, `native_dict`, or `multi_input`
- The algorithm's default observation mode is not `socnav_state`

For example, `guarded_ppo` uses `obs_mode: dict` with default `sensor_fusion_state`, so its
checkpoint must declare the observation level and mode used during training.

### Model Registry Metadata

Add a `benchmark_promotion` block to the model registry entry (`model/registry.yaml`):

```yaml
- model_id: ppo_expert_br06_v3_15m_all_maps_randomized_20260304T075200
  # ... other fields ...
  benchmark_promotion:
    claim_boundary: benchmark_candidate  # or benchmark_promoted, research_only
    benchmark_track: grid_socnav_v1
    track_schema_version: observation-track.v1
    observation_level: tracked_agents_no_noise
    observation_mode: dict
    allowed_observation_keys:
    - occupancy_grid
    - occupancy_grid_meta_origin
    - occupancy_grid_meta_resolution
    - occupancy_grid_meta_width
    - occupancy_grid_meta_height
    - robot_position
    - robot_heading
    - robot_velocity_xy
    - robot_speed
    - robot_angular_velocity
    - robot_radius
    - goal_current
    - goal_next
    - pedestrians_positions
    goal_encoding: polar
    sensor_geometry: differential_drive
    privileged_input_status: none
```

### Required Fields

- `observation_level`: Must be a valid level from `robot_sf/benchmark/observation_levels.py`
- `observation_mode`: The planner-side observation mode (`dict`, `socnav_state`, etc.)
- `allowed_observation_keys`: List of observation keys the checkpoint expects
- `goal_encoding`, `sensor_geometry`, `privileged_input_status`: Additional metadata

### Resolution Behavior

The observation contract is resolved by `resolve_learned_checkpoint_observation_contract`
in `robot_sf/benchmark/algorithm_metadata.py`. Resolution follows this priority:
1. Explicit `observation_mode` or `observation_level` override (command-line or config)
2. `algo_config.observation_contract` dict
3. `algo_config.benchmark_promotion` dict
4. Model registry `benchmark_promotion` metadata (lookup by `model_id`)
5. Algorithm default observation mode (fallback when metadata not required)

If none of the above sources provide metadata and the checkpoint requires it,
a ValueError is raised with guidance on where to add the metadata.

### Regression Testing

The test `test_guarded_ppo_checkpoint_observation_contract_resolves_from_registry`
in `tests/benchmark/test_algorithm_metadata_contract.py` validates this contract.
See issue #4837 for context on why this metadata is required.

## Reference Files

- `robot_sf/sensor/sensor_fusion.py`
- `robot_sf/sensor/socnav_observation.py`
- `robot_sf/gym_env/robot_env.py`
- `robot_sf/nav/occupancy_grid.py`
- `robot_sf/benchmark/observation_levels.py`
- `robot_sf/benchmark/algorithm_metadata.py`
- `robot_sf/models/registry.py`
- `model/registry.yaml`
