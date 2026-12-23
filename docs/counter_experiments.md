# Counter-experiments of the 0.2.0 study

A counter-experiment changes one thing and drives the same planner, scene and start again.
`configs/benchmarks/counter_experiments_v0_2_0.yaml` holds every condition: which 0.2.0 campaign it
starts from, what it changes, which scenes and planners it needs and how many starts.

```bash
uv run python scripts/tools/build_counter_experiment_parts.py --round a --out ROUND --use study
uv run python scripts/validation/compare_trips.py --first OUT_A --second OUT_B
```

The first command writes campaign files in parts of about an hour, the second compares two outputs
start by start.

## Where a change is written down

| Change | Set in | Recorded in every row |
| --- | --- | --- |
| Rule or number of a planner | its profile | `algorithm_metadata.config` |
| People, robot, interventions, step | `simulation_config`, `robot_config`, `dt` | `scenario_params` |
| Scene, route, people removed | scenario file | `scenario_id`, `scenario_params`, map digest |

`algorithm_metadata.episode_interventions` counts the steps that an intervention changed. A planner
switch adds its own count to the planner's diagnostics. A count of zero means that the switch
never acted, so the trip says nothing about the rule.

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
    --campaign-id "$part" --output-root "$ROUND/results" --workers 1
done < "$ROUND/queue_rside_here.txt"
python -m scripts.validation.paired_sides --original "$MAIN" "$WAVE" \
  --mirrored "$ROUND/results" --starts-file "$POOL" --out "$ROUND/sides.jsonl"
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
| `delay_release` | Zero command from `step` on for `seconds`. From step 0 and for the whole trip it parks the robot. |
| `clear_passing_side` | One walker chooses the side of a resting robot anew at each step from `first_step` to `last_step`. The simulation drops the remembered side by itself when the robot moves, so clearing it only at the restart changes one step at most. |
| `decision_period_s` | The planner decides at this period and reads it as its time step, while the simulation uses the shorter `dt`. |

Steps count from 0. Step k is the k-th command after the reset.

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

## Backward driving

`configs/benchmarks/backward_driving_v0_2_0.yaml` is the only place that says which planners may drive
backward. Every 0.2.0 campaign names it under `backward_driving`. The robot is the same for all and can drive backward at up to 0.50 m/s. ORCA
and social force may use it, because their methods choose any direction; the other eight were published or first
configured with forward speeds only, and the campaign keeps the gear from them. It refuses a profile of ORCA
or of a hybrid that says something else. Turning on the spot stays for all. Every row records the state under
`scenario_params.backward_driving`.

## Slots that wait

The table ends with conditions that can only be written after something has been seen, such as the
step of a restart. Each slot lists what must be registered before the run.

## Practice

Switches follow the usual rules for [feature toggles](https://www.martinfowler.com/articles/feature-toggles.html):
off means the known behavior, the current state can be read, and both the off state and the states
that will be used are tested, not every combination. Splitting the simulation step from the control
step follows [dm_control](https://arxiv.org/abs/2006.12983). There is no switch service and no toggle
removal date: the switches are settings of one study, and the study's files must stay repeatable.
