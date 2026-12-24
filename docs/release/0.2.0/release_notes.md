# Robot SF 0.2.0

This source release defines a simulator and a set of comparisons. For a first
episode, follow the [README](../../../README.md#quickstart). For changes since
0.0.7 and the steps to migrate, see the [changelog](../../../CHANGELOG.md#020).

The [published 0.2.0 release notes](https://github.com/ll7/robot_sf_ll7/releases/tag/0.2.0)
are the place to look for publication dates, verified results, the exact set
of completed campaigns and links to the software and data records with their
DOIs. The software tag must point to the source commit recorded by every
published run. The counts below describe inputs only.

## Which files to use

Start with the [main campaign](../../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml).
In `configs/benchmarks/`, append the name in the
table and `.yaml` to `paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_`.
The 17 campaigns request 256,500 episodes in total. Fifteen use ten
planners and two use only the forecasting planners. Each requests 30 seeds
per planner and scenario. A matching
`_w28` file changes only the worker count from 40 to 28. Count each comparison once.

| Campaign | Scenarios | What changes from main |
| --- | ---: | --- |
| `main` | 57 | Reference settings below, 17,100 requested rows |
| `radius_030`, `radius_040`, `radius_045` | 57 each | Robot radius in meters, 0.30, 0.40 or 0.45 |
| `ped_radius_025`, `ped_radius_030` | 57 each | Pedestrian radius in meters, 0.25 or 0.30 |
| `speed_spread` | 57 | Draw eligible [walking speeds](pedestrian_speed_model.md) with mean 1.30 and SD 0.26 m/s, redrawing outside 0.65–1.95 m/s |
| `density_high` | 57 | More pedestrians in 25 scenarios, the other 32 unchanged |
| `obs_noise_010` | 57 | Position noise with 0.10 m standard deviation |
| `latency_200ms` | 57 | Delay commands by two steps |
| `perfect_perception` | 57 | Give planners full pedestrian visibility |
| `ped_inattentive` | 57 | Disable pedestrian response to the robot |
| `ped_late_reaction` | 57 | Delay perceived robot state by 0.5 s for avoidance |
| `norm_set` | 21 | Sidewalk scenarios |
| `wave_2` | 68 | Footway encounters |
| `main_cvref`, `wave_2_cvref` | 57, 68 | Only the two predictive planners, with constant-velocity forecasts over the same two seconds |

The unsuffixed publication configuration, `norm_width`, `legacy_plant`,
`legacy_planner_caps`, `rq3_P0`, `rq3_P0r`, `rq3_P1`, `ppo_retrained` and
`ppo_replacement` are separate configurations. So are the
[counter-experiments](../../counter_experiments.md), including repeated trips
and conditions selected from earlier records. A shared version number does
not make their rows part of the comparison.

## Which planners run

Use the exact keys when joining tables. Both hybrids share an implementation
but have different settings. The last column says whether the planner may
drive backward. [One table](../../../configs/benchmarks/backward_driving_v0_2_0.yaml)
decides it for all campaigns. The methods of ORCA and social force choose any
direction. The other eight planners were published or first configured with
forward speeds only. All may turn on the spot.

| Key | Controller | Backward |
| --- | --- | --- |
| `goal` | Goal seeking | No |
| `social_force` | Social force | Yes |
| `orca` | Optimal reciprocal collision avoidance | Yes |
| `socnav_sampling` | Bounded sampling | No |
| `sacadrl` | GA3C-CADRL | No |
| `risk_dwa` | Risk-aware dynamic window | No |
| `hybrid_rule_v4_fast_progress_static_escape` | Rule-based hybrid | No |
| `hybrid_rule_v4_fast_progress_static_escape_continuous` | Hybrid with corridor subgoals | No |
| `prediction_planner` | Prediction-based search | No |
| `predictive_cem` | Cross-entropy method (CEM) | No |

The last two use [predictive_v0_2_0_world_v3_h20](../../../configs/training/predictive/predictor_v0_2_0_world_v3_h20.md)
on CPU with up to 16 agents and 20 steps of 0.1 s each. The two seconds
describe the forecast horizon. Check checkpoint provenance before
running. The demo needs neither the campaign inputs nor this model.

## Main settings and limits

- The [robot](plant_register.md) is a differential-drive disc of radius 0.35 m.
  Its default forward limit is 1.67 m/s. The overtaking scenario
  `francis2023_pedestrian_overtaking` caps the robot at 0.70 m/s.
  A planner that may drive backward is limited to 0.50 m/s in that
  direction, every other one to zero. Acceleration and braking limits are 1.0 and
  2.5 m/s². Turn rate and angular acceleration are limited to 1.0 rad/s and
  3.2 rad/s². Under `goal_zone_entry_v1` the robot has arrived when its
  center enters the goal rectangle or comes within 0.20 m of the sampled
  target. Sampled goals must leave 0.35 m between the robot body and walls
  or map edges. Arrival does not require every intermediate waypoint. A 0.58 m
  doorway deliberately blocks the 0.70 m diameter robot.
- A pedestrian has radius 0.28 m. Ordinary walkers aim for 1.30 m/s.
  [Desired speed, initial speed and speed cap](pedestrian_speed_model.md)
  are separate. [Pedestrian reactions](pedestrian_robot_avoidance.md) differ
  from what the robot can see.
- The robot observes 360° out to 10 m. Walls and nearer pedestrians can hide
  people. Lost tracks continue for up to 0.5 s. A remembered position is
  an estimate. Full visibility removes that observation restriction.
- One step lasts 0.1 s. The [main schedule](../../../configs/benchmarks/horizon_schedules/release_v0_2_0_main_free_travel_v1.yaml)
  allows 517 to 1,625 steps depending on the scenario. Read the schedule
  referenced by each campaign, even when its filename contains `h600`.

## One practice trip per planner

Start at the repository root after the [quickstart](../../../README.md#quickstart).
Stage the [v3 weights](../../../configs/training/predictive/predictor_v0_2_0_world_v3_h20.md#using-the-checkpoint)
by hand for offline use. The example creates a separate configuration for a
single head-on encounter with development seed 1001. It removes the full
inventory check from this copy only. Use a fresh output directory for each trial.

```bash
uv run python - <<'PYTHON'
from pathlib import Path
import yaml

source = Path("configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml")
cfg = yaml.safe_load(source.read_text())
cfg.update(name="practice", workers=1, scenario_candidates=["francis2023_frontal_approach"])
cfg.pop("episode_inventory")
cfg["seed_policy"] = dict(mode="seed-set", seed_set="practice", seed_sets_path="output/practice/seeds.yaml")
out = Path("output/practice")
out.mkdir(parents=True, exist_ok=True)
(out / "seeds.yaml").write_text(yaml.safe_dump({"practice": [1001]}))
(out / "main.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PYTHON
uv run python scripts/tools/run_camera_ready_benchmark.py --config output/practice/main.yaml \
  --output-root output/practice/results --campaign-id practice \
  --arm-isolation subprocess --skip-publication-bundle
```

Look for one `episodes.jsonl` row per planner under
`output/practice/results/practice/runs/`. Check the planner status as well as
the ending. A collision or timeout is a valid simulation outcome.

## Running and reading a comparison

Use a clean checkout of the recorded revision. A campaign needs three inputs
that a fresh checkout does not contain.

- Materialize the register of expected settings with the first command below.
- Supply the ordered list of 30 evaluation seeds from the matching data record
  under the YAML key `release_eval_0_2_0` in `output/release/seed_sets_v0_2_0.yaml`.
  [D13](../../../configs/benchmarks/campaign_v0_2_0_analysis.md#evaluation-seeds-d13)
  defines the panel. Until it is available use the practice example above.
- For the two learned profiles, supply the [v3 checkpoint](../../../configs/training/predictive/predictor_v0_2_0_world_v3_h20.md#using-the-checkpoint).
  Staged preflight checks the cache and can fetch missing weights once published.
  The two constant-velocity controls need no weights.

```bash
set -e
uv run python scripts/tools/check_foundation_register.py materialize
arm=main
config=configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_${arm}.yaml
uv run python scripts/tools/run_camera_ready_benchmark.py --config "$config" \
  --mode preflight --checkpoint-preflight-mode enforced_staged
uv run python scripts/tools/run_camera_ready_benchmark.py --config "$config" \
  --arm-isolation subprocess --skip-publication-bundle
```

Set `arm` to any suffix in the table. The matrix from #10673 is included,
despite the historical “pending” comments in main, its worker variant and
the legacy caps file. Disregard the eight-step comment in the
[Prediction Planner](../../../configs/algos/prediction_planner_release_v0_2_0_h20_pred_cv.yaml)
and [CEM](../../../configs/algos/predictive_cem_release_v0_2_0_h20_pred_cv.yaml)
control profiles. Both specify `predictive_horizon_steps: 20` and
`predictive_rollout_dt: 0.1`. Keep campaign and planner files byte-for-byte
intact because their digests identify the inputs.
Use subprocess isolation for these campaigns. Resume only with identical
inputs. Match by planner, scenario and seed, check the
[allowed differences at reset](../../counter_experiments.md#where-starts-may-differ)
and verify the [recorded settings](foundation_identity.md#verify-the-plant-against-raw-episode-records).
The [assumption register](assumptions_register.md) gives the reasons for the defaults.

Keep the JSONL records with their [compressed trajectories](recording.md).
The rows describe outcomes, effective settings, the first pedestrian contact
if there was one, and [comfort](interaction_comfort.md). Inspect the frames for paths,
commands and individual force samples. A contact classification describes
motion and stopping room. It does not assign fault.
