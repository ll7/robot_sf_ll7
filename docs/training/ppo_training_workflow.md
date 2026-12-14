# Canonical PPO Training Workflow

Use the config-driven PPO trainer for current expert-policy training:

```bash
uv run python scripts/training/train_ppo.py \
  --config configs/training/ppo/expert_ppo_issue_576_br06_v3_15m_all_maps_randomized.yaml
```

For a fast local pipeline check, add `--dry-run`:

```bash
uv run python scripts/training/train_ppo.py \
  --config configs/training/ppo/expert_ppo_issue_576_br06_v3_15m_all_maps_randomized.yaml \
  --dry-run \
  --log-level WARNING
```

`scripts/training/train_ppo.py` is the supported PPO expert training entrypoint. The legacy
`scripts/training_ppo.py` entrypoint fails closed with a migration command so old notes or shell
history cannot silently launch an unsupported run.

## B1002 retraining on the frozen 0.2.0 world

Use `expert_ppo_release_contract_b_v0_2_0.yaml` for the B1002 PPO recipe on the
0.2.0 world. The recipe keeps the B1002 training scene names, reward, network,
step budget and evaluation cadence. The `_main` campaign defines the live maps,
pedestrian and robot physics, and episode horizons for those scenes. All 48
B1002 scenes passed construction and reset with a training seed.

For an impulse-based comfort cost, select the
[`expert_ppo_release_contract_b_v0_2_0_impulse.yaml` variant](../../configs/training/ppo/expert_ppo_release_contract_b_v0_2_0_impulse.yaml)
in the launch command below. It inherits the B1002 recipe and selects
`route_completion_v4`. Its step cost grows with the sum of force magnitudes
the robot applies to pedestrians, multiplied by the step duration.
[Reward definition and development comparison](../release/0.2.0/interaction_comfort.md#ppo-retraining)

Before launching the impulse recipe, run the known-force smoke test in the training environment.
It requires positive recorded episode impulse, a matching negative comfort cost, and zero invalid
force steps. A backend that always returns an empty force recording fails the positive control.

```sh
uv run pytest -q 'tests/sim/test_interaction_comfort.py::test_impulse_reward_matches_recorded_episode[below-threshold-force]'
```

PPO outputs changes to linear and angular velocity. Its action space is symmetric
and shared across scenes so workers can switch maps. The differential-drive plant
applies the active scene's speed limits, including the 0.50 m/s reverse limit.
The existing checkpoint evaluation adapter for the frozen campaign keeps its
registered model bindings. `evaluate_campaign_checkpoint` in
`robot_sf.training.ppo_campaign_world` runs a development episode through the
benchmark runner with a retrained checkpoint and its recorded action schema.

### Launch and selection

The [analysis plan](../../configs/benchmarks/campaign_v0_2_0_analysis.md#retrained-learned-planners)
declares two training masters per reward arm, the development panel and the selection rule.
Train once per master. Choose one checkpoint from each run's periodic development evaluations.
Find the most successes, then choose the fewest collisions among candidates within five
successes of that leader. Break remaining ties by more successes, then the earlier step.

Set `PPO_MASTER`, `PPO_RUN_ID`, and `PPO_RUN_DIR` for each run. Give each run its
own artifact directory so that its checkpoints and seed journal remain together.
For each run, preserve the configuration, logs and journal with the checkpoints.

```bash
ROBOT_SF_ARTIFACT_ROOT="$PPO_RUN_DIR" uv run --extra training python scripts/training/train_ppo.py \
  --config configs/training/ppo/expert_ppo_release_contract_b_v0_2_0.yaml \
  --run-id "$PPO_RUN_ID" \
  --training-master-seed "$PPO_MASTER" \
  --training-seed-journal "$PPO_RUN_DIR/layouts.sqlite3"
```

The journal logs the master and assigns training layouts in `100000–199999`.
The recipe's periodic evaluations use the B1002 development seed manifest.

### Retraining at the 0.35 m main radius

The analysis plan's [radius amendment](../../configs/benchmarks/campaign_v0_2_0_analysis.md#amendment-2026-12-11-robot-radius-035-m-and-radius-sensitivity-series)
moves the main robot to 0.35 m. The weights above were trained at 0.45 m. Their recipes now
use `_radius_045` for the current 0.45 m sensitivity arm. To verify the original selection records,
use the checkout at `c9ab17d9e4168ae7d0854b32910fe234cdc7cbd2`. The records pin the recipe
SHA-256, and the original base recipe there references the historical 0.45 m `_main` world.
Retrain both reward arms at 0.35 m with
`expert_ppo_release_contract_b_v0_2_0_radius_035.yaml` (route_completion_v3) and
`expert_ppo_release_contract_b_v0_2_0_impulse_radius_035.yaml` (route_completion_v4). They
differ from the 0.45 m recipes only in `campaign_world` (`_main`) and `policy_id`.

1. Draw two masters per arm from `100000–199999` and declare them before the first launch,
   as for the 0.45 m runs. The selection script checks each run against its declared master,
   so `DECLARED_MASTERS` in `scripts/training/select_ppo_retrain_checkpoint.py` and the model
   IDs for the 0.35 m policies need a separate change before selection.
2. Launch each run with the command above and the 0.35 m recipe. The journal and the startup
   log record the master and run ID.

```bash
ROBOT_SF_ARTIFACT_ROOT="$PPO_RUN_DIR" uv run --extra training python scripts/training/train_ppo.py \
  --config configs/training/ppo/expert_ppo_release_contract_b_v0_2_0_radius_035.yaml \
  --run-id "$PPO_RUN_ID" \
  --training-master-seed "$PPO_MASTER" \
  --training-seed-journal "$PPO_RUN_DIR/layouts.sqlite3"
```

Budget (unmeasured estimate): four runs of 15 million steps. A 0.45 m run on one desktop GPU
with 10 workers measured about 270 steps per second, which gives about 15 hours of training and
16–18 hours with the periodic evaluations per run, so about 64–72 GPU-hours for four runs.

### Select a checkpoint and run the addendum

`scripts/training/select_ppo_retrain_checkpoint.py` applies the selection rule once per
run. Pass the arm's recipe and one run directory. The script checks the completed run
manifest against the training master declared for its label. Every checkpoint
saved at a periodic evaluation is a candidate. Its score is that evaluation's
development episodes, read from the run's episode log. Any non-development seed
stops the selection. A checkpoint without logged episodes, for example after a
resume, also stops it. `--source reevaluate` then runs the same evaluation code
again for every candidate and saves the episodes next to the record. Pass the
training device with `--device`: in the smoke run, a CPU rerun of a checkpoint
trained and evaluated on CUDA counted two more collisions in 100 episodes.

```bash
SELECTION_DIR=output/ppo_retrain_selection
uv run --extra training python scripts/training/select_ppo_retrain_checkpoint.py select \
  --arm v3_a --config configs/training/ppo/expert_ppo_release_contract_b_v0_2_0.yaml \
  --run-dir "$PPO_RUN_DIR" --output-dir "$SELECTION_DIR" \
  --stage-model-id ppo_release_contract_b_v0_2_0_selected_a
```

Repeat the command with the run directory and registry ID for each label. The suffixes
`a` and `b` follow the order of the masters in the analysis plan.

| Label | Training recipe | Staging model ID |
| --- | --- | --- |
| `v3_a` | `expert_ppo_release_contract_b_v0_2_0.yaml` | `ppo_release_contract_b_v0_2_0_selected_a` |
| `v3_b` | `expert_ppo_release_contract_b_v0_2_0.yaml` | `ppo_release_contract_b_v0_2_0_selected_b` |
| `v4_a` | `expert_ppo_release_contract_b_v0_2_0_impulse.yaml` | `ppo_release_contract_b_v0_2_0_impulse_selected_a` |
| `v4_b` | `expert_ppo_release_contract_b_v0_2_0_impulse.yaml` | `ppo_release_contract_b_v0_2_0_impulse_selected_b` |

Each `selection_record_<arm>.json` contains every candidate's score, the decision trace,
and the chosen checkpoint and its SHA-256. Staging copies the checkpoint to the model's registry
path and writes a `.sha256` sidecar, which `sha256sum -c` checks from that directory.

Apply the selection rule to the four chosen checkpoints to identify the replacement weights:

```bash
uv run --extra training python scripts/training/select_ppo_retrain_checkpoint.py replacement \
  --record "$SELECTION_DIR/selection_record_v3_a.json" \
  --record "$SELECTION_DIR/selection_record_v3_b.json" \
  --record "$SELECTION_DIR/selection_record_v4_a.json" \
  --record "$SELECTION_DIR/selection_record_v4_b.json" \
  --output "$SELECTION_DIR/replacement.json"
```

The `replacement` command also writes `selection_record_digests.json` beside its output: the
SHA-256 of each of the four selection records, keyed by label. Post or commit this file before
unsealing the release evaluation seeds. Keep the records and their artifact locations private.

The addendum campaign
`configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_ppo_retrained.yaml`
copies the `_main` settings for four selected policies across 57 scenarios and 30 release seeds
(6,840 episodes). The two policies per reward arm provide the arm mean and the master-seed spread.
Before evaluation, pin each registry entry's `sha256` to its record's selected checkpoint hash.
Run checkpoint preflight, then `verify-staged`. It checks each record against its published
digest and each arm's computed `checkpoint_sha256` against its record's selected checkpoint.
Any missing label, arm or hash, or any mismatch, exits with status 2. Start the campaign only
after it exits 0.

```bash
uv run python scripts/benchmark/preflight_campaign_checkpoints.py \
  --config configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_ppo_retrained.yaml \
  --report-path "$SELECTION_DIR/addendum_preflight.json"
uv run python scripts/training/select_ppo_retrain_checkpoint.py verify-staged \
  --digests "$SELECTION_DIR/selection_record_digests.json" \
  --record "$SELECTION_DIR/selection_record_v3_a.json" \
  --record "$SELECTION_DIR/selection_record_v3_b.json" \
  --record "$SELECTION_DIR/selection_record_v4_a.json" \
  --record "$SELECTION_DIR/selection_record_v4_b.json" \
  --preflight-report "$SELECTION_DIR/addendum_preflight.json"
uv run python scripts/tools/run_camera_ready_benchmark.py \
  --config configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_ppo_retrained.yaml
```

All four registry entries declare `action_schema: campaign_velocity_delta_v1`. The
`ppo` planner then accepts reverse commands and the scene's speed limits, as
the training action wrapper does.

### Replacement run

The analysis plan reruns PPO and guarded PPO with the replacement weights, under the planner
keys `ppo_v0_2_0` and `guarded_ppo_v0_2_0`. These rows replace the old-weight `ppo` and
`guarded_ppo` rows of `_main` in the reported results. The campaign
`configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_ppo_replacement.yaml`
copies the `_main` settings for these two arms across 57 scenarios and 30 release seeds
(3,420 episodes). Both arms load the registry entry `ppo_release_contract_b_v0_2_0_replacement`.
Guarded PPO keeps every guard and fallback setting of `_main` and changes only its weights. The
`ppo_v0_2_0` arm runs the same checkpoint on the same seeds as one addendum arm, so comparing
the two sets of rows checks that the evaluation is reproducible.

### From finished runs to the submitted evaluation

Run these steps in order on the clone at the campaign commit. Keep the frozen evaluation seeds
sealed until the last step.

1. **Check each finished run.** A run is finished when its directory holds the run manifest
   `benchmarks/ppo_imitation/runs/<run_id>.json`, the episode log
   `benchmarks/ppo_imitation/episodes/<run_id>.jsonl` and the step checkpoints under
   `benchmarks/expert_policies/checkpoints/<policy_id>/`. Training writes the manifest and the
   episode log only at the end.
2. **Pick one checkpoint per run.** As soon as a run is finished, run `select` for its label
   with `--stage-model-id` as shown above. Each run gives a record with the chosen checkpoint, its SHA-256 and a staged
   copy at the registry path.
3. **Choose and stage the replacement weights.** Once all four records exist, run
   `replacement` with the four records. Add `--stage-model-id ppo_release_contract_b_v0_2_0_replacement`.
   It copies the winning checkpoint to that entry's registry path and refuses bytes that
   differ from the selected hash. It writes `replacement.json` (winner, its recipe and hash)
   and `selection_record_digests.json`. Publish the digests file before the seeds are unsealed.
4. **Pin the hashes in one public commit.** Set `sha256` of the four selected entries and of
   the replacement entry in `model/registry.yaml` to the staged hashes (`sha256sum -c` in each
   staging directory checks them). Set the replacement entry's `config_path` to the winning
   recipe named in `replacement.json`. Change nothing else. The campaign configs reference
   model IDs, so they stay unchanged. Merge this commit and freeze at a commit that contains it.
5. **Check the staged weights.** Run checkpoint preflight for both campaigns. Then run
   `verify-staged` for the addendum and `verify-replacement` for the replacement run. Both
   must exit 0.

   ```bash
   REPLACEMENT=configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_ppo_replacement.yaml
   uv run python scripts/benchmark/preflight_campaign_checkpoints.py \
     --config "$REPLACEMENT" --report-path "$SELECTION_DIR/replacement_preflight.json"
   uv run python scripts/training/select_ppo_retrain_checkpoint.py verify-replacement \
     --digests "$SELECTION_DIR/selection_record_digests.json" \
     --replacement "$SELECTION_DIR/replacement.json" \
     --preflight-report "$SELECTION_DIR/replacement_preflight.json"
   ```

6. **Freeze, pilot and submit.** The release operator freezes each of the two campaigns
   against the seed commitment already published for 0.2.0. Each campaign becomes its own
   experiment with its own receipts. The freeze manifest records the computed hash of every
   staged checkpoint, so a later byte change stops the run. Each experiment then runs a dry-stop
   probe and a measured pilot on development seeds, and is submitted with the same
   commitment. Run the analysis on the addendum with `--comparison ppo_retrained` against
   `_main`.
7. **Report with the replacement rows.** Run the analysis of `_main` with
   `--replacement-root <replacement campaign>`, and with `--replacement-expected-commit` when
   the replacement run was frozen at another commit. The reported tables and the ranking then
   show the replacement rows under `ppo` and `guarded_ppo` and name their checkpoint hash. The
   old-weight rows get their own tables. The analysis refuses a replacement run that lacks a
   scenario or seed of `_main`, has a fallback or degraded row, or whose rows name a checkpoint
   hash other than the one `model/registry.yaml` pins. The `ppo_retrained` addendum still
   compares with `ppo` on its existing weights.

## Multi-Map Train/Test Protocol

Issue #4982 adds a declared geometry-held-out PPO protocol at
`configs/training/ppo/issue_4982_multi_map_train_test_protocol.yaml`. It keeps named training and
held-out scenario IDs disjoint, evaluates both splits at every checkpoint, and writes
`zero_shot_success_rate_decay` to the training manifest. Positive decay means the final held-out
success rate was lower than the train-split success rate. This metric is a run readout, not
generalization evidence until a predeclared campaign completes.

The same config declares training-only domain randomization for pedestrian speed multiplier,
route-spawn density multiplier, and route-spawn jitter. The sampled values are applied when a
training scenario environment is created; held-out evaluation remains unrandomized. The protocol
and randomization profile are recorded in the copied config, training-manifest notes, and optional
Weights & Biases run config.

For the environment boundary, reward ownership, benchmark-outcome distinction, and reviewer
run-record checklist, see
[Robot SF Environment Contract And Training Provenance](environment_contract.md).

## Training layout seeds

For a PPO training campaign, set both fields in the training YAML and give the
launch a stable `--run-id`. For a YAML file in `configs/training/ppo`:

Set `training_master_seed` to the run's declared master and
`training_seed_journal` to its own SQLite file. Relative journal paths are resolved
from the YAML file. For the frozen 0.2.0 recipe, the launch command above supplies
both settings. The journal and startup log record the master and run ID.

The master gives the learner, each worker's scenario sampler and each layout
pass separate random streams. A pass is a shuffle of all seeds from 100000
through 199999. The journal stores each shuffle so a draw can be checked later.

With subprocess workers, the worker index and its own episode number determine
the position in those shuffles. Both start at zero. For example, with four
workers, worker 2 takes positions 2, 6, 10 and so on, even if it resets first.
The training record gives the number of workers as `training_layout_stride`
and the calculation as `training_seed_derivation`. Dividing the position by
100000 gives the pass number and the remainder gives the index within the pass.
A worker with shorter episodes can enter the next pass while another is still
in the previous one. A seed can recur across passes, never within one pass.
In-process workers keep their fixed reset order.

The journal owns all training layout seeds in this mode. Omit `seeds`,
`scenario_sampling.episode_seed_pool`, explicit simulator seeds, and
`--training-seed`. Set `randomize_seeds: false` if the config inherits a value.
Use the default `auto` worker mode, or choose `dummy` or
`subproc` explicitly. Keep the journal on persistent storage that supports
[SQLite locking and durable writes](https://sqlite.org/useovernet.html).
Journal connections wait up to 30 seconds for SQLite locks. If a lock persists,
SQLite raises `database is locked`. For recurring
lock errors, use faster persistent storage with the same locking guarantees or
reduce the worker count.

To resume, pass `--resume-from` with the checkpoint and reuse the original
`--run-id`, master, journal, worker mode and worker count. Preserve the journal
through the last write of the previous attempt. Each subprocess continues after
its last committed draw, even when that draw happened after the checkpoint.
The first resume of an older journal upgrades it in place. The new streams
start one position past the last global draw (`run.stream_start`, zero for a
fresh journal). Keep a copy before upgrading if you need to run the old code.

If the run crashes before its first checkpoint, start a new run with a fresh
`--run-id` and journal path. Keep the previous journal as the record of that
attempt.

The journal's `draws` table records the pass, draw number, worker, attempt,
scenario and seed before the simulator uses it. Rows with `reset_ok = 1` confirm a
successful reset. A crash or failed reset can leave an unconfirmed reservation.
Those reservations still count toward the pass.

### Replaying a training run

Start with a fresh journal and the same master. Use the same commit, recipe,
resolved worker count, machine, device and library versions. Resuming a checkpoint
preserves the draw history but does not restore an episode in progress.

For repeatable numerical results, set these variables before starting each run.
They fix the thread counts and the workspace used by CUDA matrix operations.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
```

Journaled training requests deterministic PyTorch algorithms and disables
cuDNN autotuning. A GPU operation without a deterministic implementation can
stop training. Keep the same device for both runs. CPU and GPU results can
differ.

## Evaluation Cadence

PPO training YAML files loaded through `load_expert_training_config()` must define
`evaluation.step_schedule`; this field controls checkpoint and evaluation cadence in training
timesteps. `evaluation.frequency_episodes` is deprecated and ignored when present. It may remain in
older YAML files for compatibility, but it does not control current checkpoint cadence.

`frequency_episodes` was episode-count based, which made cadence harder to compare across scenario
mixes, variable episode lengths, and worker-count changes. Use `evaluation.step_schedule` instead so
checkpointing and evaluation are tied to the same timestep surface that Stable-Baselines3 and the
training manifests report.

Implementation note: the `EvaluationSchedule` dataclass still keeps `frequency_episodes` as a
required constructor field and `step_schedule=()` as a default for compatibility with older helper
construction paths. The config loader enforces the current PPO training YAML contract and rejects
configs that rely on `frequency_episodes` alone.

## Startup Summary

At startup, the canonical trainer logs the resolved run-critical settings needed for provenance:
policy id, config path, scenario config, total timesteps, reward profile, requested and resolved
`num_envs`, worker mode, seed randomization, resume source, and scenario-sampling keys.

## Diagnose v4 A before training

Stage the v4 A ZIP in the local path given in the model registry. From the repository root,
run the paired diagnostic on CPU.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
  scripts/dev/run_worktree_shared_venv.sh --profile training -- \
  uv run --extra training python -m scripts.analysis.ppo_v4_diagnosis \
  --workers 4 --out output/ppo_v4_diagnosis
```

The script verifies the registered weights before loading them. It runs the twelve selected
scenarios on development seeds 1001–1004 and adds seeds 1005–1008 once if fewer than 20
reference episodes include a near wall or fewer than 20 include a nearby moving pedestrian.
Each compressed trace contains one matched start across six arms. The reference trace also
records predictions made on copies of the input before each action. Compare like scenarios
and starts across arms, and report the narrow-doorway safety probe on its own. These traces
describe this checkpoint on these starts. They provide no estimate of a training effect.
