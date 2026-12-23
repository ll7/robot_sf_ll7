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
| `robot_backs_out` | A robot whose front is in the passage while somebody ahead is in it or less than `near_exit_m` beyond it drives back along `line_y_m`, at most at `speed_m_s`, until its front is `gap_m` before the entry. With the 1.71 m of the study it starts before the person is inside. It waits there until this stretch is free, and stops for people behind it with `behind_m` to spare. The planner is asked as usual with a robot that has no backward gear; only its command is replaced, and only then the wheels may turn backward. The record names these steps in `changed_steps`. This is the one place where the study moves a hybrid backward. |
| `person_waits_outside` | While a part of the robot is in the passage, a person who comes toward it and has not entered goes to a place with the body `gap_m` before their entry and `aside_m` beside their line, on the side of their start, and waits until the robot has gone past. That is longer than until the robot is out and favors the robot; the record gives the difference as `extra_wait_s`. Then they return to their line and walk on. A person who is already in is left alone. |
| `delay_release` | Zero command from `step` on for `seconds`. From step 0 and for the whole trip it parks the robot. |
| `clear_passing_side` | One walker chooses the side of a resting robot anew at each step from `first_step` to `last_step`. The simulation drops the remembered side by itself when the robot moves, so clearing it only at the restart changes one step at most. |
| `decision_period_s` | The planner decides at this period and reads it as its time step, while the simulation uses the shorter `dt`. |

Steps count from 0. Step k is the k-th command after the reset.

## The main set without people

`main_no_people` drives the 57 scenes of the main set with every person removed. Names, maps, routes,
starts, goals and time limits stay the same, so each trip has a partner with people. It shows which
planners already miss their goal although nobody is there. It takes the first five starts.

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
