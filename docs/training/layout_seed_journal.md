# Training layout journal and development seed panels

The stock PPO trainer can opt into a per-run layout journal for the development screen in
[issue #9628](https://github.com/ll7/robot_sf_ll7/issues/9628). The earlier train010 successor
profiles keep their original seed schedules.

## Training configuration

Use the following fields in the training config, alongside the scenario, model and optimizer
settings. Supply a stable `--run-id` for the run and its subsequent resume attempts. Use a distinct
journal directory for each arm and master.

```yaml
training_seed_range: [100000, 199999]
training_master_seed: 4208001
training_seed_journal:
  directory: artifacts/journal
  attempt: 0
evaluation:
  evaluation_episodes: 0
```

Campaign masters are 4208001 and 4208002. Master 4208003 is reserved for replication. The journal
profile requires empty scalar seeds and reset pools. Resolved scenario simulation settings
must leave the pedestrian, route spawn, archetype, response-law and desired-speed seeds unset.
Those substreams derive from each reservation. The profile supports single-process and spawned
subprocess trainer paths. Configure checkpoints through `evaluation.step_schedule`.
The training manifests omit evaluation scores and reports. The development evaluator runs separately.

The master drives NumPy SeedSequence keys 0 for PPO, 1 for scenario choice, 2 for the PCG64 layout
permutation, and 3 for scenario domain randomization. Keys 1 and 3 also take the worker index and
next layout ordinal. Cyclic scenario choice indexes by the count of construction reservations.
The layout permutation contains the entire inclusive range. Worker `i` takes the stride slice
`permutation[i::worker_count]`. `manifest.json` binds these roles, the master, learner seed,
worker count and the SHA-256 digests of the permutation and every slice. List and manifest
digests use compact UTF-8 JSON with sorted object keys.

The native Gym factory builds an initial pedestrian population. A seeded Gym reset repopulates
it. Each is a separate draw and writes a distinct reservation before entering the simulator.
Scoped Python and NumPy initialization during construction uses that construction identity
without changing the learner RNG state. Initializing those RNGs does not consume another seed.
Each worker exclusively owns `worker-N.jsonl`. A reservation carries `role: layout`, the worker,
zero-based ordinal, scenario ID, layout seed, attempt and phase (`construction` or `reset`).
The runtime syncs the journal path up to its filesystem mount root. Each reservation
is flushed and fsynced before passing its seed to the factory or reset. Size the
budget by draws per worker, since a short episode can consume a construction and a reset seed.

## RLREC checkpoint and recovery contract

1. Collect `env.env_method("layout_seed_cursor")` with workers idle after the intended PPO update.
   Each cursor contains `manifest_sha256`, `attempt`, `worker`, `next_ordinal` and
   `prefix_sha256`. The latter hashes the exact first `next_ordinal` JSONL lines including newlines.
2. Save the checkpoint and call `write_layout_checkpoint_watermark(checkpoint, cursors)` while that
   state is still current. The trainer syncs the checkpoint file and its directory chain through
   the filesystem mount root before publishing the sidecar.
   The sidecar is `<checkpoint-stem>.layout-seeds.json`. It includes the checkpoint file SHA-256,
   manifest digest, checkpoint attempt and every worker prefix in index order. Publish the verified
   checkpoint and watermark together through the recovery owner's custody mechanism.
3. For resume, point `resume_from` at that checkpoint and set `training_seed_journal.resume_watermark`
   to its sidecar. Retain the same run ID, journal directory, master and worker count. Use the
   previous published `attempt.json` number plus one. Only the supervisor advances attempts.
4. Resume requires the original durable files and an exact checkpoint prefix for each worker.
   The allocator scans the full journal and starts after every valid reservation, including
   reservations beyond the checkpoint and draws abandoned mid-attempt. An old live worker,
   changed stream identity, stale worker plan, malformed journal or exhausted slice stops admission.
   Keep the journal and artifacts for inspection if storage corruption prevents validation.

The watermark proves layout-seed consumption continuity. RLREC owns checkpoint custody, optimizer and
learner RNG continuation beyond the saved model, and restart monitoring.

## RLPAR ordered evaluator binding

Supply the seed block below in the camera-ready config. Use `rlexec-transfer-v1` for the transfer
manifest and `rlexec-primary-v1` for the primary manifest. Both lock the exact order shown.

```yaml
export_publication_bundle: false
seed_policy:
  mode: fixed-list
  development_panel: rlexec-primary-v1
  panel_sha256: 4615ed3c5063ab66c2c52c8fb9a2f1d553145b504b0be35d41c59691b8467a4f
  seeds:
    [1101, 1102, 1103, 1104, 1105, 1106, 1107, 1108, 1109, 1110, 1111, 1112, 1113, 1114, 1115,
     4001, 4002, 4003, 4004, 4005, 4006, 4007, 4008, 4009, 4010, 4011, 4012, 4013, 4014, 4015]
```

The digest is SHA-256 over the UTF-8 compact JSON array with no trailing newline. The evaluator
rechecks the explicit list, positive development bands, exact ordered roster and digest before
evaluator setup. The development panel is recorded in preflight, campaign manifest and run metadata.
RLPAR binds the scenario inventory and its ordered scenario/seed matrix.
