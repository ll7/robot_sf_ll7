# PPO wall-distance and reachable-command comparison

Proximal policy optimization (PPO) learns a driving policy from simulated trials. Use the eight short runs to decide whether a policy can brake and reach more goals under the existing guard. The guard checks the policy's command and may replace it with a safer command. Compare two factors using a full factorial with two independent training masters shared across the four variants. This tests each change alone and both changes together. The design holds the other settings fixed and leaves a wider search for another experiment.

## Run design

| Array tasks | Recipe files | Wall input | Command | Training masters in task order |
| --- | --- | --- | --- | --- |
| 0, 1 | `run_0.yaml`, `run_1.yaml` | Constant zero | Velocity delta | 192996, 115066 |
| 2, 3 | `run_2.yaml`, `run_3.yaml` | Constant zero | Reachable | 192996, 115066 |
| 4, 5 | `run_4.yaml`, `run_5.yaml` | Exact map | Velocity delta | 192996, 115066 |
| 6, 7 | `run_6.yaml`, `run_7.yaml` | Exact map | Reachable | 192996, 115066 |

The recipe files live in `configs/training/ppo/comparison/`. Each run starts with new weights. It collects 2,490,368 transitions across 16 environments, in 76 complete batches of 2,048 steps per environment. One simulated step takes 0.1 seconds. Keep each scenario's campaign time limit. Save progress at 491,520, 983,040, 1,474,560 and 1,966,080 transitions. Only `final.zip`, verified against `complete.json`, is eligible for selection. Evaluate it outside the GPU job. A stopped task can be rerun from scratch with the same recipe in a fresh directory, preserving the failed attempt. Use the first complete, technically valid attempt.

Use the same two 256-unit layers, batch size of 256, four optimization epochs, learning rate of 0.0001, clipping at 0.1, entropy weight of 0.01 and a target KL divergence of 0.02 in every run. The divergence measures how far an update moves the action distribution. Dropout is zero so that PPO evaluates probabilities with the same feature computation during rollout and optimization. Keep the reward discount at 0.99 and the advantage decay at 0.95. At 0.1 seconds per step, 0.99 gives an effective discount horizon of about ten seconds, below the episode limits. The comparison holds it fixed to isolate the two driving factors.

### Training worlds and seeds

Train on all 57 main and all 68 Wave-2 scenario configurations. Each worker starts with its share of a shuffled pass across all 125 scenes. For subsequent draws each matrix receives half the probability. Within each matrix give every family equal weight. The main family is the authored `metadata.archetype`. Within a family, each of the seven scaled scenes gets twice the weight of an ordinary scene. In Wave 2, each of the five encounter families gets one share, and the eight scenes with scripted pedestrian routes receive one share together. Each scene in a Wave-2 family gets equal weight. Record the exact probabilities in `resolved_run.json`, confirmed resets in `layouts.sqlite3`, and actual transitions and outcomes per scene in the coverage files.

The worker journal assigns training layout seeds from 100000–199999 under the master recorded in the recipe and receipt. It gives each worker a repeatable scenario stream and a separate layout stream. The learner has its own stream. Equal seeds pair the random inputs across variants. Different episode lengths can lead to different realized training mixtures. Every scene must supply transitions before a run is complete.

The comparison tests new layouts of known main and Wave-2 configurations. Neither matrix holds out a configuration. The footway norm set stays outside training and development selection. Training and evaluation seeds are disjoint. The sealed evaluation seeds stay inside the final campaign.

### Policy inputs and reward

Both the actor and the value network receive the same input. It contains the prior map grid, route waypoints, the vehicle's motion and limits, and pedestrians currently perceived within 10 m with wall and pedestrian occlusion. Moving pedestrians use position and relative velocity in the robot's axes. The list keeps up to 64 rows. A validity bit identifies whether there is a following waypoint. Grid v2 draws the global pedestrian body radius of 0.28 m. Wave-2 encounter triggers run in the world before the same visibility filter. Their internal state never goes to the policy or reward.

The wall treatment reads 144 distances to the first intersection with exact map segments, including the map boundary. It reports range, hit status and body clearance within 10 m. Both wall variants have the same encoder. The control provides a constant input to its wall branch. The action treatment maps each number in [−1, +1] into the speeds the live drive can reach in the next step. Zero holds the speed, and the ends reach the corresponding bounds. The legacy-delta comparison also uses the live drive to convert its target to acceleration. Each checkpoint records the observation and action schema.

Use the route-completion weights with progress toward the known destination, elapsed time, vehicle jerk and proximity to perceived pedestrians. Proximity counts within 0.50 m of the two bodies' surfaces. The proximity term is zero with no perceived pedestrians. Only episode completion, contact and time limit use the simulator's end events. The guard is used in evaluation.

## Freeze the decision before training

Evaluate deterministically on CPU with the same scene and development seed for every candidate and v4 A. Use development seeds 1011–1020 on all main and Wave-2 scenes. Compare raw PPO and guarded PPO using the same vehicle, map, horizon and scenario rules. Use the release guard thresholds with the effective world radius and plant speed. Use the registered v4 A weights and their legacy input contract. Validate the checkpoint hash, action and observation versions and matched initial world state. Repeat technical failures on the same pair. A prediction fallback or incomplete inventory invalidates that comparison.

Apply the following rules to each of the two training masters. Goal and timeout rates use the 124 solvable scenarios together with equal weighting per scene and a separate readout for each matrix. Rates use every planned scenario-seed pair. Count wall and pedestrian contacts independently, including simultaneous contacts, across every scene. Also report the seven scaled main scenes as a group and the earlier nine main additions individually.

| Test | Required result |
| --- | --- |
| Guarded progress | At least +3 percentage points in goal completion and at least −2 points in timeouts versus guarded v4 A across the solvable main and Wave-2 pool. Goal rate must also hold in each matrix. |
| Contacts | Wall-contact and pedestrian-contact rates each at or below v4 A in each matrix, with and without the guard, compared to v4 A in the matching guard mode. |
| Too-narrow main doorway | A contact-free timeout with the guard in every run of `francis2023_narrow_doorway`. Investigate any passage before scoring. |
| Braking | Use unguarded runs. A qualifying step starts above 0.15 m/s with either a shrinking body-to-wall clearance below 1 m or a visible pedestrian within 3 m whose distance is shrinking according to relative velocity. A brake requires a requested speed magnitude reduction and a realized reduction of more than 0.01 m/s in the next step. In each hazard group use paired episodes with a qualifying opportunity for both models and no qualifying brake by v4 A. Require at least 20 eligible episode pairs and braking by the candidate in at least 25% of them. Report opportunities, first brake timing and the number of cases that avoided every opportunity. |
| Footway norm transfer | After freezing the two finalist checkpoints and the guard, require the same or higher guarded goal rate and no increase in guarded wall contacts, pedestrian contacts or timeouts versus v4 A on the 21 norm scenarios. |

For development, rank the variants that pass the first four rows for both masters by mean guarded goal gain, then mean wall-contact reduction, then lowest array index. Report the two main effects as paired differences and the interaction as the difference between the two wall effects. If no variant passes, report the failure cases and stop before spending more compute. Release evaluation then applies the same first four rows on the sealed final campaign and the transfer rule on the norm set. Report paired 95% intervals by resampling evaluation seeds jointly across scenes, with 300 repetitions. A goal gain in the final campaign also requires a positive lower bound. Keep the two trained policies' results separate. The adversarial weakness search starts only after a model passes, in a separate experiment.

### Development execution

Run `robot_sf.training.ppo_comparison_evaluation` once per checkpoint, matrix and guard mode. The evaluator writes benchmark episode records, checkpoint and matched-start digests, and the braking evidence. Pass the original v4 A archive through `--v4-a` for the reference. The evaluator checks its registered SHA-256. An optional `--scene` limits a CPU preflight. Use the complete matrix for selection.

```bash
.venv/bin/python -m robot_sf.training.ppo_comparison_evaluation \
  --candidate "$RUN_DIR/final.zip" --arm main --guarded --output "$DEV_DIR/main-guarded.jsonl"
.venv/bin/python -m robot_sf.training.ppo_comparison_evaluation \
  --v4-a "$V4_A_ZIP" --arm main --guarded --output "$DEV_DIR/v4-a-main-guarded.jsonl"
```

Repeat with `--arm wave_2` and without `--guarded`. Give each call a new output file. Compare the `doorway_pair_receipt.start_sha256` value in the episode method metadata before scoring each pair. The SHA covers the initial robot pose, pedestrian positions and velocities, and route. CPU inference with fresh untrained weights is a preflight only. The final campaign owner uses the frozen policy builder with the private evaluation harness after development selection.

## GPU handoff

Use one Slurm array with tasks 0–7. Each task needs one L40S, 18 CPU cores, 64 GiB of host memory and a three-hour wall limit. These are unmeasured resource estimates. The memory request allows for the 16 simulation workers and the grid observations in the rollout buffer. The runtime estimate is **12.49 GPU-hours for eight runs**, from 9.4 hours per 15 million transitions in the earlier L40S run. Measure throughput after the first checkpoint for each variant and record any retries separately.

The operator prepares one shared checkout and its locked training and GPU environment for the approved integration SHA. Run `uv sync --frozen --extra training --extra gpu --extra benchmark` once in that checkout. Export `CHECKOUT`, `EXPECTED_SHA`, `RESULTS_ROOT`, `GPU_PARTITION` and `GPU_QOS` from the site configuration. `CHECKOUT` and `RESULTS_ROOT` must be absolute, and the results root must be durable. Use a fresh results root or a task-specific fresh retry suffix. The job fails before training when the checkout SHA or grid version is wrong.

```bash
mkdir -p "$RESULTS_ROOT/logs"
sbatch --parsable --job-name=ppo-wall-action --array=0-7%2 \
  --partition="$GPU_PARTITION" --qos="$GPU_QOS" --gres=gpu:1 \
  --nodes=1 --ntasks=1 --cpus-per-task=18 --mem=64G --time=03:00:00 \
  --output="$RESULTS_ROOT/logs/%A_%a.log" \
  --export=ALL,CHECKOUT,EXPECTED_SHA,RESULTS_ROOT \
  --wrap='set -eu
    test "$(git -C "$CHECKOUT" rev-parse --verify HEAD)" = "$EXPECTED_SHA"
    cd "$CHECKOUT"
    export LOGURU_LEVEL=INFO OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    output="$RESULTS_ROOT/${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    scratch=$(mktemp -d "${SLURM_TMPDIR:-/tmp}/ppo-comparison-${SLURM_JOB_ID}.XXXXXX")
    cleanup() {
      if test -r "$output/complete.json" && test -r "$output/final.zip"; then
        rm -rf -- "$scratch"
      else
        printf "WORKDIR kept: %s\n" "$scratch" >&2
      fi
    }
    trap cleanup EXIT
    export NUMBA_NUM_THREADS=1 PYTHONPYCACHEPREFIX="$scratch/pycache"
    export NUMBA_CACHE_DIR="$scratch/numba" MPLCONFIGDIR="$scratch/matplotlib"
    printf "source=%s array=%s task=%s\n" "$EXPECTED_SHA" "$SLURM_ARRAY_JOB_ID" "$SLURM_ARRAY_TASK_ID"
    .venv/bin/python -m robot_sf.training.ppo_comparison --device cuda \
      --recipe "configs/training/ppo/comparison/run_${SLURM_ARRAY_TASK_ID}.yaml" \
      --output "$output"
    test -r "$output/complete.json"
    test -r "$output/final.zip"'
```

Record the array job ID, SHA, recipes, both training masters and durable results root in the submit receipt. Retain the logs, layout journals, coverage, metrics, and checkpoints. Use `sacct` to distinguish a failed allocation or time limit from model performance. Compare only verified complete runs.

## Full-length training of the selected variant

After development selection, train the selected variant once per training master to about 15 million transitions. The recipes in `configs/training/ppo/comparison/full_15m/` repeat each short recipe and add `transitions: 15007744`. This is 458 complete updates of 16 × 2,048 steps, the smallest whole number of updates above 15 million. A budget that is not a whole number of updates is refused. All other settings stay as in the short runs.

```bash
.venv/bin/python -m robot_sf.training.ppo_comparison --device cuda \
  --recipe configs/training/ppo/comparison/full_15m/run_6.yaml \
  --checkpoint-updates 30 --output "$RUN_DIR"
```

With `--checkpoint-updates 30` the run saves a checkpoint and its coverage every 983,040 transitions. The short runs also save at this step. A stopped run continues with the same command plus `--resume`. The resume starts from the newest checkpoint whose coverage file exists. It refuses a finished run or a changed recipe, budget or contract. The resumed attempt draws its learner and scenario order from new seed streams keyed by the attempt. It continues the layout journal, writes `resume_<attempt>.json`, and logs to `metrics_attempt_<attempt>/`. The evaluator accepts a final checkpoint at the budget its recipe records.
