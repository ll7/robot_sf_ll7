<!-- AI-GENERATED (robot_sf#5061, 2026-07-10) - NEEDS-REVIEW -->

# Issue #5034 — Control-action-latency fidelity sweep: fail-closed blocker (2026-07-10)

Historical fail-closed decision packet for issue #5034 ("execute the
control-action-latency fidelity sweep"), captured at base commit `e128d3fa2`.
This is a **launch/readiness artifact only** — it is not
benchmark evidence, not simulator-realism evidence, not sim-to-real evidence, and
not paper-facing evidence. No benchmark episodes were run to produce it.

- `status`: `blocked`
- `result_classification`: `blocked_not_benchmark_evidence`
- `evidence_tier`: `diagnostic_only`
- `paper_facing`: `no`
- `schema_version`: `control-action-latency-sweep-preflight.v1`

## What this records

`control_action_latency_sweep_preflight.json` is the deterministic preflight
packet built from the shipped study config
`configs/research/fidelity_sensitivity_v1.yaml` at base commit `e128d3fa2`.

The sweep this issue asks to execute requires a `control_action_latency` axis in
the fidelity-sensitivity study config whose variants exercise the 0/100/300
ms-equivalent delays (action-latency steps 0, 1, 3). That axis is wired by
**PR #5026** (parent issue #4977). It was absent at the recorded base commit,
so that historical preflight failed closed:

- `decision`: `blocked`
- `axis_present`: `false`
- `missing_latency_steps`: `[0, 1, 3]`
- exact unmet prerequisite: merge PR #5026 (adds the axis and the
  `sim_config.action_latency_steps` field).

## Why not just run the campaign runner

The fixed-scope runner was launchable on this host at the recorded base commit,
but only over the five fidelity axes present then — it had nothing to do with
control-action latency. Observed on `workstation` at base commit `e128d3fa2`:

```text
uv run python scripts/benchmark/run_fidelity_sensitivity_campaign.py \
  --fixed-scope-plan-only --require-launchable --plan-out output/fidelity_latency_plan
# preflight_decision=preflight_ready executable=True launched=False run_cells=126
# axes: clearance_radius, integration_timestep, observation_noise,
#       pedestrian_integration_scheme, social_force_speed_archetypes
```

Executing that 126-cell plan would produce a fidelity sweep with **no latency
axis** and could be mistaken for the sweep issue #5034 requires. The new
preflight (`scripts/benchmark/preflight_control_action_latency_sweep.py`) is the
guard that prevents that: it fails closed until the latency axis exists, and
flips to `ready` automatically once PR #5026 lands the same config.

## Regenerate

```bash
uv run python scripts/benchmark/preflight_control_action_latency_sweep.py \
  --config configs/research/fidelity_sensitivity_v1.yaml \
  --out output/issue_5034_preflight --require-ready
# Historical result at e128d3fa2: decision: blocked (exit 2).
```

The `git_head` and `date` fields vary by checkout/run; all other fields are
deterministic for a given config. A checkout containing the axis should instead
report `decision: ready`; that remains readiness proof only, not campaign
evidence.

## Next empirical action (post-#5026)

1. Re-run the preflight above after the `control_action_latency` axis and
   `sim_config.action_latency_steps` are present; expect `decision: ready`,
   `observed_latency_steps: [0, 1, 3]`.
2. Preflight the fixed-scope plan
   (`--fixed-scope-plan-only --require-launchable`) and, if launchable, execute
   (`--fixed-scope-execute`) — a campaign run, out of scope for the
   implementation lane.
3. Promote the compact latency-cell evidence (success / collision /
   min-clearance per latency step) and update parent issue #4977 with the
   result classification.
