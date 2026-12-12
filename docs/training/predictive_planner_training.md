# Predictive Planner Training Workflow

This runbook documents the reproducible training/evaluation flow for the predictive local planner.

For the full concept + architecture + implementation walkthrough, see:

- `docs/training/predictive_planner_complete_tutorial.md`
- See especially:
  - Section 6 for dataset semantics (`state/target/mask/target_mask`),
  - Section 8 for deterministic prediction behavior,
  - Sections 9-10 for benchmark integration and steering building blocks,
  - Section 11 for pipeline exit-code meaning (`0` vs `2`),
  - Section 12 for FAQ + consequences (MCTS vs sampled rollout, probabilities,
    training-stop reasons, zero-loss diagnosis, and recommended full-profile length).

## Scope

- Data collection for trajectory prediction training
- Model training and checkpoint selection
- Hard-seed diagnostics and campaign evaluation

## Identity-supervision admission (#10262, prerequisite for #10033)

- The legacy nearest-neighbor predictive collectors **do not preserve person identity**
  during crossings. Their previous v1 datasets remain immutable and **must not be
  described as identity-corrected**.
- Both collectors now take an *oracle-side*, observation-aligned simulator source-slot
  mapping from `SocNavObservationFusion.current_source_indices`. This is distinct from
  the optional observation-derived tracker and does not change planner-facing features.
  A route respawn (`FollowRouteBehavior.respawn_group_at_start`) teleports a group to its
  route start while keeping its simulator row, so each respawn gives the row a new identity
  (`...:simulator-slot-N:respawn-K`, counted in `FollowRouteBehavior.respawn_epochs`) and the
  pre-respawn target is masked.
  IDs are namespaced per reset episode. The target join uses those IDs only; absent
  identities have `target_mask=0` instead of borrowing another pedestrian’s target.
  Collection fails closed if that mapping is missing or invalid. Observation memory
  extrapolations must be disabled for identity-supervised collection.
- The new datasets embed `supervision_metadata_json`, including
  `dataset_schema=predictive_planner_dataset_v2_identity`, collector ID/version,
  `matching_method=episode_scoped_simulator_source_slot`, identity source, and
  `velocity_coordinate_frame=robot_ego_xy_rotation_only`. NPZ manifests and summaries
  retain the same contract; pedestrian velocities are already rotated into ego axes
  by SOCNAV, not additionally rotated by either collector.
- The mixed builder rejects any unmarked/corrected mixture. Training and model
  registration reject unmarked or incompatible supervision by default. The explicit
  `--allow-legacy-supervision` option is solely for reproducing historical, unverified
  data/training; it never allows legacy rows mixed with corrected rows. Re-registering an existing v1
  checkpoint (`--checkpoint-only-register`) against its v1 dataset needs the same flag.
- Outputs default to separate `_identity_v2.npz` filenames and refuse replacing an
  existing NPZ; do not overwrite archived datasets or checkpoints.
- **Hold retraining under #10033** until both collectors pass the crossing,
  reordering, disappearance/reappearance, reset, source-index and mixed-provenance
  regression tests, and the expected collector/manifest evidence is reviewed.
  None of these fixes by themselves establishes a planner or model improvement.

## Prerequisites

- `uv sync --all-extras`
- SocNav scenario matrix available (for example `configs/scenarios/classic_interactions.yaml`)
- Write permissions for `output/tmp/predictive_planner/`

## Canonical config-first run (recommended)

Run the full predictive pipeline (all maps + randomized seeds + W&B logging + final summary):

```bash
uv run python scripts/training/run_predictive_training_pipeline.py \
  --config configs/training/predictive/predictive_br07_all_maps_randomized_full.yaml \
  --log-level INFO
```

This single command performs:
- base dataset collection over all scenarios with randomized seeds,
- hard-case dataset collection,
- mixed dataset creation,
- predictive model training with proxy selection and W&B logging,
- final evaluation, hard-seed diagnostics, and success campaign,
- final performance summary artifact under the run directory.

Runtime note:
- The pipeline exits `0` only when all post-training gates pass.
- It exits `2` when at least one gate fails (for example evaluation success-rate threshold),
  while still writing full diagnostics (`final_performance_summary.json/.md`).

## Experimental interaction residual for the 0.2.0 world

This predictor starts with constant velocity and adds a fitted displacement at each
future step. Four vectors describe recovery toward walking speed, predicted close
approaches to the robot and other walkers, and separation from neighbours. With
`--history`, two more vectors describe small and large changes in velocity.

Run the CPU recipe from the repository root with a new output file.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m scripts.training.fit_interaction_residual \
  --workers 4 --history --output output/interaction.pt
```

Omit `--history` for the single-frame model. The default fit uses eight 0.1 s
steps. Use `--horizon 20` to fit additional leads through 2 s. The recipe uses
the first twelve development seeds and holds out eight complete scenario families.
It applies the campaign's common robot speed limit to all training scenarios.
The goal-seeking controller runs for at most 240 steps. The checkpoint records the
split, input digests, valid target counts and any episodes excluded because the
contact solver used its emergency correction.

For a local trial, set these fields in a copy of either predictive planner's
0.2.0 configuration. Keep the forecast variant disabled. For predictive MPPI,
also set `rollout_dt` to `0.1` and `horizon_steps` to `8`.

```yaml
predictive_model_id: null
predictive_checkpoint_path: output/interaction.pt
predictive_feature_schema_name: predictive_ego_v1
predictive_rollout_dt: 0.1
predictive_horizon_steps: 8
predictive_device: cpu
```

The history model expects one fresh observation every 0.1 s and a new or rebound
planner per episode. It projects each walker one step backward using the observed
velocity. Only a unique match within 0.1 mm contributes acceleration. Missing or
ambiguous matches contribute zero. This relies on the simulator moving walkers
with their updated velocity. Noise, occlusion and remembered tracks can break
the match. Simulator identities serve only to align training targets.

Compare both displacement errors against constant velocity on the same held-out
observations before using a checkpoint. A forecast improvement alone does not
establish better navigation or transfer to measured human tracks.

## Bounded GPU optimization smoke comparison

For the one-fixture FP32/loader/AMP equivalence check from issue #7254, use the
config-first runner:

```bash
uv run python scripts/training/run_predictive_optimization_smoke.py \
  --config configs/training/predictive/predictive_optimization_smoke_issue_7254.yaml
```

The runner generates one deterministic predictive fixture, invokes the canonical trainer for
the repeated FP32 control, FP32 loader-optimization, and AMP loader-optimization arms, and writes
`comparison.json` plus `comparison.md` under the configured output root. Each arm records the
exact commit, source/config hashes, dataset and split/order digests, checkpoint-load result, loss
traces, post-warm-up examples/steps per second, and CUDA peak-memory fields when available. The
runner refuses tracked source drift and rejects any cross-arm split, training-order, update-count,
or environment mismatch. The control-repeat dispersion and absolute tolerance rule are frozen in
the YAML before outcomes are inspected.

This is diagnostic training-tooling smoke evidence only. It does not establish policy equivalence,
general GPU speedup, benchmark improvement, or a paper/dissertation claim. Do not use it as a
replacement for the config-first predictive pipeline or a benchmark campaign.

## Training health checks (must verify)

Before trusting a long run, confirm:

1. Dataset ratios are non-zero:
   - `active_agent_ratio > 0`
   - `active_target_ratio > 0`
2. Training metrics are non-zero and changing:
   - `train_loss`, `val_loss`, `val_ade`, `val_fde`
3. Proxy checks are being executed at configured cadence.

Hard stop condition:
- If all train/val metrics are exactly `0.0` for many epochs, treat as data ingestion failure
  and stop the run.

Observation format compatibility:
- Data collectors now support both nested SOCNAV observations (`obs["pedestrians"]`) and
  flattened keys (`pedestrians_positions`, `pedestrians_velocities`, `pedestrians_count`).
- This avoids silent all-zero pedestrian masks in environments returning flattened payloads.

## 1) Collect training data (manual path)

Base rollout data:

```bash
uv run python scripts/training/collect_predictive_planner_data.py \
  --episodes 200 \
  --output output/tmp/predictive_planner/datasets/predictive_rollouts_full_identity_v2.npz
```

Hard-case-focused data:

```bash
uv run python scripts/training/collect_predictive_hardcase_data.py \
  --scenario-matrix configs/scenarios/classic_interactions.yaml \
  --seed-manifest configs/benchmarks/predictive_hard_seeds_v1.yaml \
  --output output/tmp/predictive_planner/datasets/predictive_rollouts_hardcase_identity_v2.npz
```

Mixed dataset:

```bash
uv run python scripts/training/build_predictive_mixed_dataset.py \
  --base-dataset output/tmp/predictive_planner/datasets/predictive_rollouts_full_identity_v2.npz \
  --hardcase-dataset output/tmp/predictive_planner/datasets/predictive_rollouts_hardcase_identity_v2.npz \
  --output output/tmp/predictive_planner/datasets/predictive_rollouts_mixed_identity_v2.npz
```

## 2) Train predictive model

```bash
uv run python scripts/training/train_predictive_planner.py \
  --dataset output/tmp/predictive_planner/datasets/predictive_rollouts_mixed_identity_v2.npz \
  --output-dir output/tmp/predictive_planner/training/predictive_proxy_selected_v2 \
  --select-by-proxy \
  --proxy-scenario-matrix configs/scenarios/classic_interactions.yaml \
  --proxy-seed-manifest configs/benchmarks/predictive_hard_seeds_v1.yaml
```

Outputs:
- `predictive_model.pt`
- `training_summary.json`
- optional `proxy_eval/*.jsonl`

## 3) Register model id

Ensure `model/registry.yaml` has a matching `model_id` entry and `local_path` for the checkpoint.

Current expected id for benchmark config:
- `predictive_proxy_selected_v2` (default profile)
- `predictive_proxy_selected_v2_full` (full profile)

## 4) Evaluate benchmark behavior

Single evaluation:

```bash
uv run python scripts/validation/evaluate_predictive_planner.py \
  --checkpoint output/tmp/predictive_planner/training/predictive_proxy_selected_v2_full/predictive_model.pt \
  --scenario-matrix configs/scenarios/classic_interactions.yaml
```

Hard-seed diagnostics:

```bash
uv run python scripts/validation/run_predictive_hard_seed_diagnostics.py \
  --scenario-matrix configs/scenarios/classic_interactions.yaml \
  --seed-manifest configs/benchmarks/predictive_hard_seeds_v1.yaml \
  --checkpoint output/tmp/predictive_planner/training/predictive_proxy_selected_v2_full/predictive_model.pt
```

Planner/config campaign:

```bash
uv run python scripts/validation/run_predictive_success_campaign.py \
  --checkpoints output/tmp/predictive_planner/training/predictive_proxy_selected_v2_full/predictive_model.pt \
  --scenario-matrix configs/scenarios/classic_interactions.yaml \
  --hard-seed-manifest configs/benchmarks/predictive_hard_seeds_v1.yaml \
  --planner-grid configs/benchmarks/predictive_sweep_planner_grid_v1.yaml
```

## 5) Quality gates

At minimum:
- No regression in global benchmark success on classic scenario matrix.
- Hard-seed success and failure taxonomy are tracked and compared to baseline.
- Planner adapter tests pass.

## Notes on reproducibility

- Keep algorithm configs explicit (full YAML) for A/B comparisons.
- Always archive campaign summary/report artifacts from `output/tmp/predictive_planner/campaigns/`.
- Prefer the config-first pipeline command above for paper-facing comparable runs.
