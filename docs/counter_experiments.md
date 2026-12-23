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
    --output-root "$ROUND/results" --campaign-id "$part" >"$log" 2>&1 || break
done < "$ROUND/queue_rn_here.txt"
python -m scripts.validation.narrow_rows "$ROUND/results" --fresh-panel "$PANEL" \
  --out "$ROUND/trips.jsonl"
```

The same campaign ID resumes an interrupted part. The private export checks all 550
trips and one revision. It uses `key`, `kind`, `cm` and panel index `i` to identify a trip.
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
