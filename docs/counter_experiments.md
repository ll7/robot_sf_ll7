# Counter-experiments of the 0.2.0 study

Start with the [17 comparison campaigns](release/0.2.0/release_notes.md).
The [condition table](../configs/benchmarks/counter_experiments_v0_2_0.yaml)
names the parent campaign, overrides, planner keys, scenes and draws for each
separate test. Pair each trip with its reference by planner, scene and start.
A repeat checks reproducibility and contributes no additional evidence.

## Run a condition

From the checkout root after the [quickstart](../README.md#quickstart),
activate the environment. Stage the [forecast weights](../configs/training/predictive/predictor_v0_2_0_world_v3_h20.md#using-the-checkpoint)
if the condition uses them. This runs the goal planner on one blind corner
with a development start. The generated paths depend on the `tree` link.

```bash
set -e
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/fast-pysf"
VERSION=$(git rev-parse HEAD)
ROUND=$(mktemp -d)
ln -s "$PWD" "$ROUND/tree"
python scripts/tools/build_counter_experiment_parts.py --round a --out "$ROUND" \
  --only blind_corner_full_view --planners goal --starts 1 --every 100
while read -r part; do
  [ -n "$part" ] || continue
  python scripts/tools/run_camera_ready_benchmark.py --config "$ROUND/cfg/$part.yaml" \
    --output-root "$ROUND/results" --campaign-id "$part" \
    --arm-isolation subprocess --skip-publication-bundle
done < "$ROUND/queue_ra_here.txt"
```

Check the row counts against `$ROUND/want_ra.json`. To run a whole condition
choose its name with `--only`, remove the three trial filters and supply
the [corresponding draw files](#which-starts-a-condition-takes). Use a new
directory per condition. For an exact repeat with matching keys use
`python scripts/validation/compare_trips.py --first OUT_A --second OUT_B`.
A changed rule can legitimately change the path. Report the first difference.

## Which condition to select

| Condition keys for `--only` | Change or comparison |
| --- | --- |
| `doorway_route_again`, `doorway_route_again_after_standing` | [Replan at a blocked segment](#a-new-route-during-the-trip) immediately for all planners or after standing for Prediction Planner, CEM and Risk-DWA. [Four CEM variants](#cem-after-a-late-route-change) require completed late trips. |
| `main_no_people`, `doorway_no_people`, `sidewalks_empty` | Remove walkers from main, repeat the three scaled doorways, or use empty sidewalks. |
| `hidden_people` | Hide people from GA3C-CADRL while keeping them in the simulation. |
| `mirrored_leader`, `mirrored_footway`, `mirrored_doorway` | [Reflect the encounter](#mirrored-side-test) and check the first contact side. |
| `orca_stops`, `sampling_moves_on` | With no free choice, stop ORCA or let the sampler take the least blocked move. |
| `risk_dwa_brakes`, `predictive_cem_brakes` | Request a drive-limited stop when all final candidates fail. |
| `orca_walking_gap`, `orca_walking_gap_events` | Add 0.12 m for moving people in main or the 38 footway events. |
| `risk_dwa_gap_015`, `no_moderate_band`, `moderate_band_ahead` | Reduce Risk-DWA's gap from 0.35 to 0.15 m, or remove the hybrid's moderate speed band or restrict it to people ahead. |
| `doorway_no_pause`, `leader_robot_parked`, `leader_robot_slow` | Remove the selected doorway pause, park the follower, or cap it at 0.4 m/s. |
| `people_only_brake`, `people_only_step_aside`, `people_neither`, `people_neither_rest` | Retain only the speed response, only steering, or neither. See the continuation rule below. |
| `sampling_wider_gap`, `sampling_wider_gap_delay`, `following_rule` | Add 0.10 m for people with or without command delay, or enable the pedestrian following-speed rule. |
| `blind_corner_full_view` | Remove visibility limits in six footway events. |
| `planter_short_*`, `planter_turn_*` | [Change stopping place, departure rule and pedestrian response](#the-planter). Supply an exact key, for example `planter_short_edge_on`. |
| `corridor`, `corridor_hold_outside`, `corridor_orca_horizon_1s` | Run the corridor reference, make the hybrids wait, or shorten ORCA's horizon for people to one second. |
| `corridor_person_later`, `corridor_robot_backs_out`, `corridor_person_waits_outside` | Delay the walker, then separately make the robot retreat or the walker wait in that scene. |
| `narrow_courses`, `passages_people`, `passages_empty_and_probes` | [Planner-specific widths](#narrow-courses-without-people) or the [passage set](scenario_passage_set.md) with people or empty including probes. |
| `doors_people`, `doors_empty`, `doors_person_alone` | Drive with and without people, or park the robot and disable the pedestrian response. |
| `half_step`, `half_step_and_half_decision_period` | [Halve the motion step](#halved-step), then also the decision period. |
| `repeat_main` and `repeat_` plus each other campaign suffix | Repeat two scenes per campaign on the first start. The table also defines separate brake, full-view, margin and planter repeats. |
| `other_computer`, `without_recording`, `passable_passages`, `computing_time` | Check another computer, turn off the analysis trace, check seven openings, or measure decision time on an idle computer. |

The builder expands `campaigns` and `conditions_from` before applying `--only`.
To list every accepted key in the checkout, run

```bash
python -c 'from scripts.tools.build_counter_experiment_parts import conditions; print(*sorted(conditions()), sep="\n")'
```

Run narrow courses, the side test, the empty reference, route planning, interventions and pedestrian replay
separately. The loader rejects mixed conditions. Replay checks each recording before grouping
trips. The standing trigger belongs to route planning. Waiting outside and backing out each
require their own trip.

For the commands below, set `VERSION` to the full simulator commit recorded when preparing
the run. Supply it independently of the files being checked. The turn selector, paired sides,
route check, narrow export and pedestrian replay all require `--expected-version "$VERSION"`.
For example, to replay one share of the recorded trips, run

```bash
python -m scripts.tools.drive_people_without_robot --recorded "$MAIN" --out "$REPLAY" \
  --share 0/4 --expected-version "$VERSION"
```

## Which starts a condition takes

`--starts-file` holds the 30 starts of the campaigns and `--new-starts-file` the ten for new scenes and
doors, each a YAML list in the order in which they were drawn. A condition takes the first ones of its
draw, after those that `skip_starts` leaves out. Without files both draws are the development starts from
1001 on. `draw: development` always takes these.

Three entries are not driven like the others:

| Entry | When | How |
| --- | --- | --- |
| `people_neither_rest` | Only if one of the 570 trips of `people_neither` differs from `ped_inattentive` | The other nine of the first ten starts, 5,130 trips: `--only people_neither_rest` |
| `doorway_no_pause` | After the reference is complete and its trip is drawn: the corridor hybrid's arrival at the doorway with three people that delays them most | `--only doorway_no_pause` with a starts file that holds this one start. Then `drive_people_without_robot` on its output for the same walk without the robot |
| `doorway_no_people` | With the others, as a repeat check | Its 900 trips are also part of `main_no_people`, which gives every number |

The first case out of many, for example the first departure with a contact, follows
`configs/benchmarks/case_order_v0_2_0.yaml`: campaign, scene, ascending start number, time.
`scripts/tools/first_departures.py` picks in this order, however the output is split into files.

## Where a change is written down

| Change | Set in | Recorded in every row |
| --- | --- | --- |
| Rule or number of a planner | its profile | `algorithm_metadata.config` |
| People, robot, interventions, step | `simulation_config`, `robot_config`, `dt` | `scenario_params` |
| Scene, route, people removed | scenario file | `scenario_id`, `scenario_params`, map digest |

`algorithm_metadata.episode_interventions` counts the steps that an intervention changed. A planner
switch adds its own count to the planner's diagnostics. A count of zero means that the switch
never acted, so the trip says nothing about the rule.

### Risk-DWA and Predictive CEM when all final candidates fail (6.3)

The main profiles use `emergency_choice: least_shortfall` by default. After the ordinary
search and escape checks, each planner ranks rejected commands by their worst clearance margin
and breaks ties by progress. For CEM the test concerns the final comparison, which can reject
the first command held constant even when a sampled sequence passed.

`risk_dwa_brakes` and `predictive_cem_brakes` each change one profile setting to
`emergency_choice: brake`. They request zero linear speed and zero yaw rate on that decision.
The drive still limits the change in velocity. Risk-DWA's usual reachable braking candidate
can itself have nonzero speed or turn rate.

The brake runs write `algorithm_metadata.planner_runtime.emergency`. Its `choice` is the
active rule. The one-based command numbers in `acted_steps` include every use, even if the
ordinary winner was already zero. The subset in `changed_steps` counts only replacements of
a nonzero command on that same observation. After paths diverge this comparison is local to
the brake trip. Compare paired runs separately for the first differing command and the ending.
The reference keeps its original record, including `no_admissible_command` in the step trace.
Use `repeat_risk_dwa_brakes` and `repeat_predictive_cem_brakes` for two scenes on the first start per planner.

### ORCA with a gap to people who walk (6.4)

ORCA keeps `orca_obstacle_margin`, 0.12 m, to walls and to people who stand, and nothing to people
who walk. `orca_walking_gap` drives the 57 reference scenes and `orca_walking_gap_events` the 38
event scenes without their controls, both with `orca_walking_margin_m: 0.12`: people who walk get the
same margin, people who stand and walls keep theirs. Standing is a velocity of exactly zero. The value
was not tuned. The partners are ORCA's own trips of `main` and `wave_2` on the same starts. They stay
the entry of ORCA in the comparison of the planners. Use `--only repeat_orca_walking_gap,repeat_orca_walking_gap_events` to repeat the first start of
two reference scenes and two event scenes, four trips.

`algorithm_metadata.config` holds the margin. A row without the entry used 0.0, which also holds for
all rows from before the setting existed: the default is not written, so their settings and hashes
keep their meaning. With a margin the row also records what the solver held:

| Field | Meaning |
| --- | --- |
| `planner_runtime.walking_margin_m`, `walking_margin_steps` | the margin; decisions with at least one person who walks |
| `planner_runtime.solver_radius_person_steps` | person-steps by group (`walks`, `stands`) and radius in metres |
| `steps[k].planner.solver_radius_m`, `solver_stands` | radius of each person in this decision, read back from the solver, and whether the person stood; same order as `observed_row` of the frame before |

A trip counts only if every radius is 0.40 m, the body of 0.28 m and the margin:

```bash
python -m scripts.validation.check_solver_radii --trips OUT --radius 0.40 --expected-version "$VERSION"
```

### Late sight at the blind corners (7.5)

`blind_corner_full_view` drives the six blind corners of `wave_2` with the event once more, for all
ten planners, with `observation_visibility: {enabled: false}`, the switch of the campaign with full
view. Compare each trip with the same scene and start of `wave_2`. The recording shows whether the
switch acted: `observed` is `measured` in every frame, also while the person stands behind the wall.
`repeat_blind_corner_full_view` repeats the two h10 scenes on the first start for all ten planners.

### What the recording says about sight

Every person of every frame of a recorded path carries two fields from the robot's own sensor, the
first frame included. Frame k holds the observation for the command that leads to frame k + 1.

| `observed` | Meaning | `observed_row` |
| --- | --- | --- |
| `measured` | this observation holds a measurement of the person, exact or with noise | place in the planner's list |
| `remembered` | not measured now; the row is carried on from the last measurement, for at most 0.5 s | place in the planner's list |
| `absent` | no row: never seen, forgotten, or cut off because the list is full | null |

The list is sorted by distance, so the place can change from frame to frame. Follow the person by `id`.
Both fields are null if a sensor does not tell. The older marks `visibility_state` and
`track_confidence` stay as they were. They go by the distance between a person and any place in the
observation: somebody who stands still and has just disappeared stays `visible` there, and a noisy
measurement more than 0.3 m away counts as `occluded`. Use `observed` for first sight.

### What the forecasting planners record at each step

These values stand under `steps[k].planner` of the recorded path. They are records only: no command,
motion or ending depends on them, and the gap is worked out after the decision has been timed.

| Field | Planner | Meaning |
| --- | --- | --- |
| `forecast_gap_m` | prediction planner, predictive CEM | Smallest gap between the surfaces of the robot and any pedestrian in the forecast, in metres, if the robot held the issued command for the whole look-ahead. Negative where the bodies would overlap. Null when the forecast holds nobody or nothing was planned. |
| `moves_tried` | predictive CEM | Command sequences that the search rounds of this decision sampled and judged. The few held commands of the final comparison are not in it. |
| `moves_rejected_pedestrian` | predictive CEM | Those among them that break a limit to a pedestrian, whether or not they break a wall limit too. |
| `moves_rejected_wall_only` | predictive CEM | Those that break only a wall limit. |

At steps between two decisions the values are those of the last decision.

### How a trip starts

The first frame of the recorded path, the reset, holds a `start` block. Two trips begin alike if this block and the
places, headings and groups of their first frames are equal.

| Field | Meaning |
| --- | --- |
| `start.robot.route`, `next_point`, `goal`, `goal_zone` | All points of the robot's route in order, the number of the one it heads for, the last point and the goal area. A larger robot can move a point on the way while the goal stays. |
| `start.pedestrians[i]` | Person in row i of the frame: `id`, the older position match (`visibility_state` and its evidence), present, desired and largest speed, the point they walk toward, how their way is decided (`walks`) and the points of a route or of a path of their own |

The decision made at frame k is recorded in frame k + 1. For a first measurement use
`steps[k].pedestrians[i].observed`, including k = 0. Read `planner.forecast_gap_m` in frame k + 1 if it
exists. This is the smallest gap over the forecast, which may concern a different person.

### Which person a force of the robot pushes

`robot_force_samples[k]` belongs to command k, between frames k and k + 1. Row i of `ped_ids`, `peds_pos`, `peds_vel` and
`forces` is the same person: identifier, place and velocity from which the force was worked out, and the force. People
who reached the end of their route are set back to its start first. For them the place is not that of frame k but
the new one, and `route_restarts` in frame k + 1 is one higher.

## Where starts may differ

`configs/benchmarks/start_shifts_v0_2_0.yaml` names for each of the 17 campaigns its partner, the one setting it
changes, and the scenes in which starting points, groups, goals and routes may move as a result: all scenes for
the robot and pedestrian sizes, the 25 with a background crowd for `density_high`, none for the others.

```bash
python scripts/validation/check_step_zero_seed_pairing.py --config "$MAIN_YAML" \
  --arm latency_200ms="$DELAY_YAML" --shifts configs/benchmarks/start_shifts_v0_2_0.yaml --out report.json
```

It compares the robot's pose, goal and whole route with the next point, and for each person the place, group,
walk and three speeds. `--reference wave_2` goes with the events and `wave_2_cvref`.
A difference elsewhere is a fault and ends the check with exit code 1. Numbers are equal within 1e-9: between two
types of computer the last binary digit of a speed at reset can differ.

## Mirrored side test

The ordinary campaigns keep their original orientation. These three entries generate only the
mirrored partners. All three record the condition `mirrored_side_test`.

| Entry | Planners | Scenes | Trips |
| --- | --- | --- | ---: |
| `mirrored_leader` | GA3C-CADRL, ORCA | Stopping leader at 1.80 m and 1.0 s, and the same leader without the stop | 120 |
| `mirrored_footway` | GA3C-CADRL | Obstacles at 1.80 and 2.50 m, walker holding course at 2.50 m | 90 |
| `mirrored_doorway` | GA3C-CADRL | High-density scaled doorway | 30 |

The loader resolves the script and draws its variations in the original coordinates. The map
runner reflects y about half the map height. Sampling the robot route in the original coordinates
also pairs retries whose random seed depends on the rejected goal. Walkers keep their groups,
and a left or right choice at an exact pedestrian interaction tie reflects with them. The planner
receives the resulting scene and chooses its own turns. No mirrored map or second script is stored.
Applying the side test again leaves the reflected map in place. An `accompany` walker needs an
explicit `role_offset` because its default puts the walker on the left in both orientations.

Before driving either orientation, run `python scripts/dev/check_fast_pysf_runtime.py` on
each machine in the Python environment that will run the trips. If the installed copy is stale,
reinstall with `uv sync --frozen --all-extras --reinstall-package robot-sf` and repeat the check.
A mirrored trip requires a pedestrian model that supports `SocialForce.mirror_y`.

From the checkout root, set `POOL` to the same YAML list of 30 starts used for the ordinary
campaigns and `MAIN` and `WAVE` to those two output directories. Use a fresh directory for this
round. The generated queue can be resumed with the same campaign IDs.

```bash
set -e
python scripts/dev/check_fast_pysf_runtime.py
ROUND="$(dirname "$PWD")/side"
mkdir -p "$ROUND"
ln -s "$PWD" "$ROUND/tree"
python scripts/tools/build_counter_experiment_parts.py --round side --out "$ROUND" \
  --only mirrored_leader,mirrored_footway,mirrored_doorway --starts-file "$POOL"
while read -r part; do
  python scripts/tools/run_camera_ready_benchmark.py --config "$ROUND/cfg/$part.yaml" \
    --campaign-id "$part" --output-root "$ROUND/results" --workers 1 --arm-isolation subprocess
done < "$ROUND/queue_rside_here.txt"
python -m scripts.validation.paired_sides --original "$MAIN" "$WAVE" \
  --mirrored "$ROUND/results" --starts-file "$POOL" --out "$ROUND/sides.jsonl" \
  --expected-version "$VERSION"
```

The mirrored episode row has `scenario_params.side_test` in its identity and a `side_test` result.
The map digest identifies the source file in both orientations. The last command checks the
inventory, settings, draws, recording digests and reset poses. Both trips and their recordings
must identify the same simulator commit. Planner fallback or degraded execution invalidates a
pair. Pedestrian positions must reflect within 1 µm through the first step where applied speeds
differ or turn rates cease to be opposites (absolute tolerance 1e-9 in m/s and rad/s).
Pedestrians move before the robot acts in that step. Later paths may diverge.

The reader recomputes sides from both paths and writes one row per orientation, with
`condition`, `original_scene`, `planner`, `start`, `orientation`, `first_contact_side` and
`contacts`. It prints counts for every cell. A null side means no contact. Keep the row file
with the private starts.

Within the collision step, linearly interpolate positions and the shortest heading change to
first touch. Bearing is measured from the robot nose, positive to the left. The lateral sectors
have absolute bearing greater than 45° and at most 135°. The other sectors are front and rear.
Keep the first touch of each partner type in time order, including a wall and person in one step.
Compare sides separately for each partner type with lateral contact in both orientations.
These pairs do not enter the ordinary success counts or planner order.

## Interventions in a running episode

`simulation_config.interventions` takes these parts. A wrong entry fails when the scenario loads.

| Part | What it does |
| --- | --- |
| `hold_outside` | From the first step on which a person walks toward the robot until this person has left the passage, the forward speed is limited so that the robot's front stops `gap_m` before the entry. The limit counts one step of delay and goes to zero without a jump. Turning and everything else stay the planner's. |
| `robot_backs_out` | A robot whose front is in the passage while somebody ahead is in it or less than `near_exit_m` beyond it drives back along `line_y_m`, at most at `speed_m_s`, until its front is `gap_m` before the entry. The study uses 0 m, so it starts when a part of both is inside. It waits there until this stretch is free, and stops for people behind it with `behind_m` to spare. The planner is asked as usual with a robot that has no backward gear; only its command is replaced, and only then the wheels may turn backward. The record names these steps in `changed_steps`. This is the one place where the study moves a hybrid backward. |
| `person_waits_outside` | While a part of the robot is in the passage, a person who comes toward it and has not entered goes to a place with the body `gap_m` before their entry and `aside_m` beside their line, on the side of their start, and waits until the robot has gone past. That is longer than until the robot is out and favors the robot; the record gives the difference as `extra_wait_s`. Then they return to their line and walk on. A person who is already in is left alone. |
| `delay_release` | Zero command from `step` on for `seconds`. From step 0 and for the whole trip it parks the robot. |
| `clear_passing_side` | One walker chooses the side of a resting robot anew at each step from `first_step` to `last_step`. The simulation drops the remembered side by itself when the robot moves, so clearing it only at the restart changes one step at most. |
| `planter_stop` | [Hold the robot before the planter](#the-planter) until the chosen clock, edge or path rule releases it. |
| `decision_period_s` | The planner decides at this period and reads it as its time step, while the simulation uses the shorter `dt`. |

Steps count from 0. Step k is the k-th command after the reset.

## People without the robot

`drive_people_without_robot` replays a trip with its recorded commands, takes the robot out when it arrives and
lets everybody walk on to the time limit. An arrival at another step, of the
robot or of a pedestrian, is the only reason to reject a replay. `robot_drift_m` and `people_drift_m` hold the
largest distance to the recorded places. Less than 0.01 mm is rounding; from there on `drift_to_report` is
true and the replay is still read. A recording whose people stand elsewhere at the reset belongs to another
start and is listed as not read.

## The main set without people

`main_no_people` drives the 57 scenes of the main set with every person removed. Names, maps, routes,
starts, goals and time limits stay the same, so each trip has a partner with people. It shows which
planners already miss their goal although nobody is there. All ten planners use all 30 starts (17,100 trips).

## CEM after a late route change

The ordinary part builder leaves out `late_turn_profiles`. Run the following in a private job
after `doorway_route_again_after_standing` has finished. Give it only the late-route outputs
and the original draw file. Use a fresh output directory with an existing parent.

```bash
python -m scripts.tools.select_late_turns --trips "$LATE" --starts-file "$POOL" --out "$ROUND" \
  --expected-version "$VERSION"
ln -s "$PWD" "$ROUND/tree"
```

The selector checks all 90 CEM records, their paths and the draw. Contacts count toward the
inventory and do not qualify for the timeout queue. A successful call is silent. A refusal
reports the cause without identifying starts or revealing results.
It writes the usual campaign files, inventory and queue inside an owner-only directory.
Keep the directory, queue lengths, runner output and results private. Use the [queue loop](#run-a-condition) with
`queue_rturn_here.txt` in place of `queue_ra_here.txt`. An empty queue needs no run. A missing, duplicate, damaged
or mismatched input stops selection. Never substitute another trip.

A trip qualifies when the planner received a command opportunity after a successful late
route change, timed out standing and ended with no part of any body in the opening. The last
4.9 seconds must lie within 5 cm of the final position. Earlier entries do not exclude a trip.
Every qualifying trip gets each of four profiles. The route and time limit stay the same.

| `late_route_turn` | Change after the new route |
| --- | --- |
| `offer` | Append a turn in place to each search round. Divide the bearing error by the horizon duration and clip to the yaw limit. Keep all original samples. |
| `no_penalty` | Set only the cost weight for leaving the reference command to zero. |
| `both` | Apply both changes. |
| `priority` | When standing with a zero command and the point more than 90° behind the heading, give a feasible turn in place priority. Clip five times the signed bearing error to the yaw limit. Check the held turn against all margins at each decision until the target changes or the error is below 0.02 rad. |

The default is `off`. A turn profile requires replanning after standing. Binding rejects a fixed
or immediate route. A failed search leaves the turn inactive. The command following route
step k is numbered k + 1 in the path file.
`algorithm_metadata.planner_runtime.late_route_turn` records the mode, each affected command
number in `acted_steps` and the first search in `first`. For priority only an override counts.
For each round, the first commands and full sequence costs correspond by index. The added
turn comes last. Lower cost wins. The record includes the winning plan, the final candidates
and costs, the ordinary command and the issued command. With no search the first record is null.

## Halved step

`half_step` moves people and robot every 0.05 s and lets planners decide every 0.1 s. It asks whether
the motion step is small enough. `half_step_and_half_decision_period` halves both and also changes the
planners, because these quantities count decisions or have a fixed 0.1 s:

* both hybrids: the 6 last commands of the oscillation check, 2 steps of holding a route recovery;
* ORCA: 10 steps for which it keeps a chosen side; 3 steps before it starts or ends to reverse,
  if reversing is on;
* risk-DWA: `dynamic_window_dt` of 0.1 s in the profile, so it plans with twice the speed change that
  one step allows.

Forecasts, rollouts, reaction times and progress checks are in seconds. In the simulation, waits,
start delays, reaction delay, command delay and the 0.5 s memory for hidden people are in seconds. Time
limits are in steps; the schedule doubles them. Three measures count samples and cover half the time
at 0.05 s: the smoothing over 5 samples in the person-impact measure, the window of 10 in the
standstill report and the window of 15 in the low-progress measure. Endings do not use them. Position
noise is drawn per step; the test does not use noise.

## Forecasts

`robot_sf/benchmark/forecast_comparison.py` accepts a trip of a predictive planner only if every part looks
2.0 s ahead, the speed limit is the robot's and the forecast that was asked for ran. It compares a learned
forecast with constant velocity only trip by trip, and only if no other setting differs. It reads what the
rows recorded. Whoever accepts finished parts must call it.

## A new route during the trip

In the reference the robot keeps the route it gets at the start. `simulation_config.robot_route_again_margin_m`
plans it again after every step at which a wall is nearer than the robot radius to the straight line from the
robot to its next route point. The new route leads to the goal and takes the place of all route points that were
left, also of points that an author set for a detour. All planners get it in the way they get the fixed route.
People are not part of it, and the goal, the time limit and the rule of arrival stay.

The new route is the shortest way over the corners of the widened walls. Walls are widened by the robot radius
plus the margin and keep square corners. A way that rounds a corner on a circle can be a little shorter: 17.05 m
instead of 17.11 m around a square of 2 m by 4 m. From its first point on, the whole way has this room, the goal
included; sampled goals have it. A robot nearer to a wall joins the way at the nearest place with this room, at most
√2 times the margin away, which is as far as beside a square corner. Its line to the first point needs the room of its
body only. If there is no such way, the old route stays.

`robot_route_again_after_standing: true` lets the rule wait until such a wall is in the way of a robot that has
stood for 4.9 s, all places within 5 cm of the latest one. A robot that waits with a free line ahead does not start
it. `robot_sf/nav/standing.py` holds the rule for standing, and the counting of trips that end standing uses the same
one. Until then the trip equals the reference, so if the robot then drives on, the missing near point held it, and
not the place where it waited. From the first new route on, the rule stays on.

Both settings are off when they are left out. Only a number and `true` are accepted, because another spelling would
give the same trip another identity and checksum.

`algorithm_metadata.robot_route_again` records the step after which the rule was on, every new route with its
step, place and points, how often the route was planned, and every change of the next route point from the first
new route on. A route that was only confirmed at the next step is not listed again.

The point at the opening can come back after it was passed. The return is part of why the new route works: a point
counts as reached 1.35 m before the robot is there, and the rule sets it again until the way to the next one is free.
Without the return, some robots stay outside again; this was seen with the prediction planner and predictive CEM in
development trips. A robot that hovers where the line just clears a wall can get another point at every step.

The late start is driven for every start. The evaluation reads the trips that stand outside at the end of the
reference, so the number of trips tells nothing about the result. This command works for both conditions:

```bash
uv run python scripts/validation/check_new_route_trips.py --reference REFERENCE --trips NEW_ROUTE \
  --expected-version "$VERSION"
```

It drives the rule again over the recorded places and compares the record and the point of every command with it. Path,
forces and events must equal the reference until the route changed, and to the end if it never changed.

Practice: navigation stacks plan again at a fixed rate or when the path is blocked, see the
[behavior trees of Nav2](https://github.com/ros-navigation/navigation2/tree/main/nav2_bt_navigator/behavior_trees).
The second kind is used here because it needs no rate. The way comes from a visibility graph.
[Theta*](https://arxiv.org/abs/1401.3843) approximates the same way on a grid.

## Backward driving

`configs/benchmarks/backward_driving_v0_2_0.yaml` is the only place that says which planners may drive
backward. Every 0.2.0 campaign names it under `backward_driving`. The robot is the same for all and can drive backward at up to 0.50 m/s. ORCA
and social force may use it, because their methods choose any direction; the other eight were published or first
configured with forward speeds only, and the campaign keeps the gear from them. It refuses a profile of ORCA
or of a hybrid that says something else. Turning on the spot stays for all. Every row records the state under
`scenario_params.backward_driving`.

## Narrow courses without people

The condition `narrow_courses` uses the main campaign and its backward-driving table.
`configs/benchmarks/narrow_widths.yaml` records the first width with three arrivals by
20 s for each planner and course, the date and the pilot ledger digest. Each planner
also drives 10 cm below that width if the opening is wider than the 70 cm disc.
The parts builder makes these pairs before scheduling work. Running every planner on
the entire scenario file would include extra pairs.

The map gives the axes of a straight passage or a left turn. The loader reflects the
left map about y = 6 m for a right turn, including the zones. The robot enters heading
east. For a bend the shortest path around the square inside corner uses the vertex of
the wall expanded by half the width less 1 cm. The simulator checks the whole route
against the walls. The next target becomes active within 1.35 m. The final target is
the centre of the goal zone, with at least 0.35 m between the robot surface and a wall.
The campaign counts entry into the zone or arrival within 0.20 m of that target.

Use a private YAML list of ten new, distinct trial keys in the same order everywhere.
The ten axial positions are the midpoints of equal intervals over the pilot approach.
With three development trials the builder reproduces the pilot positions instead.
Keep the panel, campaign files, attempts, logs and outputs private. The following commands
run from the repository root with its Python environment active. Choose a new directory
outside the checkout and set `PANEL` to the private file.

```bash
umask 077
export PYTHONPATH="$PWD:$PWD/fast-pysf"
ROUND="$(mktemp -d)"
ln -s "$PWD" "$ROUND/tree"
python scripts/tools/build_counter_experiment_parts.py --round n --only narrow_courses \
  --out "$ROUND" --starts-file "$PANEL"
mkdir -p "$ROUND/logs"
while read -r part; do
  log=$(mktemp "$ROUND/logs/attempt.XXXXXXXX")
  python scripts/tools/run_camera_ready_benchmark.py --config "$ROUND/cfg/$part.yaml" \
    --output-root "$ROUND/results" --campaign-id "$part" --arm-isolation subprocess >"$log" 2>&1 || exit 1
done < "$ROUND/queue_rn_here.txt"
python -m scripts.validation.narrow_rows "$ROUND/results" --fresh-panel "$PANEL" \
  --out "$ROUND/trips.jsonl" --expected-version "$VERSION"
```

The same campaign ID resumes an interrupted part. The private export checks all 550
trips against the expected revision. It uses `key`, `kind`, `cm` and panel index `i` to identify a trip.
`arrival_s` is null for wall contacts and timeouts. `arrived_by_20s` includes step 200.
Keep later arrivals through step 492 separate. Each record links to its raw line by
SHA-256 and includes the reset, path, live targets, commands and events. Keep the raw
files for the full settings and provenance. The exporter checks for development keys.
Freshness against earlier private panels is the panel owner's responsibility.

For the 165 development trips replace `--starts-file "$PANEL"` with `--starts 3`
and `--fresh-panel "$PANEL"` with `--development` in a separate directory.
To reproduce the table from the original CSV and rebuild its maps and schedules, run

```bash
python scripts/tools/import_narrow_widths.py "$CELLS" --date 2026-12-23
python -m robot_sf.benchmark.scenario.narrow_courses
```

## Slots that wait

The table ends with conditions that can only be written after something has been seen, such as the
step of a restart. Each slot lists what must be registered before the run.

## Practice

Switches follow the usual rules for [feature toggles](https://www.martinfowler.com/articles/feature-toggles.html):
off means the known behavior, the current state can be read, and both the off state and the states
that will be used are tested, not every combination. Splitting the simulation step from the control
step follows [dm_control](https://arxiv.org/abs/2006.12983). There is no switch service and no toggle
removal date: the switches are settings of one study, and the study's files must stay repeatable.

## The planter

The twelve conditions named `planter_{short,turn}_{clock,edge,path}_{on,off}` and the two
named `planter_short_edge_{only_brake,only_step_aside}` each use the goal driver and the same
three widths. The last two isolate the speed response and steering at the short stop with the edge rule.
In 60 development trips there were 26 contacts in 30 trips with braking alone and none in 30 with steering
alone. Keep these development counts separate from the comparison. Use the same campaign draw throughout.
Generate the complete set with the usual counter-experiment builder and the campaign draw.
The free-travel limit is 515 steps in each scene. Regenerate the maps, scene matrix and
separate schedule with `python -m robot_sf.benchmark.scenario.counter_scene_cells`.

The front brakes to 2.25 m (`short`) or 0.75 m (`turn`) before the planter.
With `on` the walker responds to the robot. With `off` the robot force is disabled.
The widths are 1.00, 1.18 and 1.30 m. The driver still controls turning.
Clock frees the command at 7 s. Edge waits for the entire pedestrian disc to leave on the
near side. Path extends her observed velocity for one second in map coordinates. It waits
until the distance from that segment to the robot's remaining route exceeds the sum of
the radii. Use only a current track. A tangent still blocks the route. Losing sight gives
no permission. None of the three rules can lift the hold after the recording has ended.

Read `algorithm_metadata.episode_interventions.planter_stop`. A decision at step k reads
frame k and controls the move to frame k+1. The observations end with the release decision
or the last available command. They record the rule, time and, for the two position tests,
whether the observation was live and the signed margin when available. `release` is null
if the trip ended first. `last_held` is the last decision before permission, even if the
planner asked for less than the cap. `steps_changed` counts only actual cuts to speed.
Keep permission, realized stop and subsequent motion distinct.

For solo walks and checked continuation use only the fourteen planter outputs together, with
no repeats or other conditions in the input directories. Run inside the private workspace.
Prefix each of the fourteen keys with `repeat_` for the first start of every scene, 42 trips.
`repeat_planter_braking_on` and `repeat_planter_braking_off` repeat the opening rule short of the turn at 1.18 m on the
other 29 starts, 58 trips: the braking test starts from these two. Compare all of them with
`scripts/validation/compare_trips.py`.

```bash
python -m scripts.tools.replay_planter --recorded "$PLANTER" --out "$WALKS" --expected-version "$VERSION"
```

This reader distinguishes the fourteen goal recordings by condition, preserves the source row
and removes only the planter cap on the replay copy. Recorded environment actions already
include its effect. The ordinary replay guard remains in force. Each complete matched set
has one solo walk. Only clean arrivals undergo command replay. Check the expected number
of sets separately, since a whole absent set has no recording to inspect.
