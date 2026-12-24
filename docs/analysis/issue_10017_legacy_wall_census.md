# Legacy pedestrian wall-blockage census

This packet preregisters a development-only baseline replication across 48 release
scenario cells and ten seeds per cell. Read the resulting census as a stationary-robot
diagnostic of assigned pedestrian movement. Planner rankings, calibration, release
admission and claims about subsequent wall laws are outside the study design.

Require the versioned denominator, usable source-bound rows, the original trace bytes
and a checksum-verifiable receipt before interpreting coverage. Skip a new force law
because the wall PR stack owns that experiment.

## Historical evidence and dispatch decision

| Evidence | Coverage and custody decision |
| --- | --- |
| [September pedestrian-model audit](https://github.com/ll7/robot_sf_ll7/issues/10017) | The issue records 48 scenarios, ten development seeds and a stationary robot. The issue refers to a private raw archive. The lane could not reach that archive and could not verify row bytes, producer or route and gap denominators. If the custodian can reproduce the required census from that inventory, preserve and reuse it. |
| [Rehearsal doorway measurement](https://github.com/ll7/robot_sf_ll7/issues/10061#issuecomment-5921162115) | Five development seeds in the 48 cells and a separate width slice. The comment reports aggregate flow and planner outcomes and names an abbreviated rehearsal revision. The revision is unavailable in the public repository. Row-level route and gap custody and source compatibility remain unverified. |
| [Lone-walker doorway probe](../context/evidence/issue_10056_wall_order_2026-09/portable/doorway_plausibility.json) | A bound archive digest and recorded source identify the 1.2 m force-balance probe and crowd observations. Its synthetic geometry is a control for the stand-off mechanism. |
| [#10295 contact evidence](https://github.com/ll7/robot_sf_ll7/pull/10295#issuecomment-6096939210) and [tracked slots](../../scripts/validation/issue_10017_wall_contact/slots.json) | The 72 legacy slots span 40 synthetic apertures, 30 three-width diagnostics and two release-cell/scenario slots. The contact receipt binds a different producer and records different progress observables. It supplies the fixture and measurement conventions. |

Before dispatch, the orchestrator must ask the preserved audit's custodian for the
source, route assignments and raw trajectories or verified rows. A complete
source-bound historical receipt with sufficient coverage and equivalent measurement
semantics satisfies the census request without any new submission. Identify that
historical producer in the resulting report. If only some rows meet the v1 source and
metric bindings, import their checksum-verified archives and dispatch just the missing
keys. Preserve incompatible historical diagnostics under their own source. Zero
historical rows met the v1 intake binding in the materials accessible to this lane.

## Design

- The [v1 config](../../configs/benchmarks/issue_10017_legacy_wall_census_v1.yaml)
  lists the 48 scenario identities in the exact order resolved from the published
  0.0.8 F2 commit `66f402ba176b13e45210d0da0b2cf20fcdc0cc02`. The two
  scope dimensions are the release cell and development seed 1001–1010. The v1
  identity is stable across future paired comparisons. Source, resolved scenario,
  map geometry, initial state, configuration and observer digests attach to each row.
- The [#10295 harness](../../scripts/validation/issue_10017_wall_contact/README.md)
  supplies the 70 s interval, 0.1 s timestep, fixed initial robot choice, zero robot
  actions, one-walker aperture and body-clearance convention. The F2 producer supplies
  the scenario loads and native simulator, including the legacy law (factor 10,
  threshold −0.57 m, sigma 0), 0.35 m force radius and 0.40 m physical body radius.
  No policy checkpoint is required. The producer's locked environment and source
  imports must match before the plan binds any inputs.
- Each actor contributes its first continuous trip from the initial state. The
  remaining authored waypoints or direct goal define intended movement. Background
  crowd actors without a fixed route and explicitly held or role-driven actors retain
  their own assignment categories and signed contact geometry. Native respawns end
  the observed trip at the last pre-respawn sample so a reset jump cannot count as a
  crossing. Initial scripted delay is excluded from at-risk time.
- The intended path uses the 0.40 m footprint against producer obstacles and
  segments. An invalid path, including an invalid starting footprint, is
  `no_route`. This classification refers to the observed assignment and its geometry.
  A geometrically valid assignment can be `goal_reached` (centre within 1 m),
  `stalled` (last 10 s below both 0.25 m net movement and 0.05 m/s mean
  speed, with goal still unreached), or `unfinished`. Actor time at risk
  ends at first arrival, first native respawn or the 70 s boundary.
- The config preregisters passage sections in the bottleneck, classic doorway,
  Francis doorway and hallway, room and elevator maps. The plan checks each
  section's jambs against the loaded map. A gap assignment requires the intended
  polyline to pass the centre plane and clear the far face by one body radius
  within the same aperture in one traversal. A retreat across the centre plane or
  a lateral departure from the aperture ends that attempt. Gate risk counts time
  from the first observed sample after any scripted delay until the first crossing,
  the last pre-respawn sample, or the 70 s boundary, whichever comes first. The
  actor clock stops at first arrival within 1 m of the goal. The gate clock can
  continue after that arrival so the gate records whether the body clears the far
  face. A crossing requires passing the centre plane inside the aperture and
  clearing its far face by one radius. Swept contact during traversal gives a
  separate `crossing_with_overlap` outcome. The remaining categories include an
  upstream stall, invalid assignment and unfinished exposure. Cells without a
  registered section contribute actor-route and contact counts, with zero measured
  gap assignments. The gate inventory covers the named constrictions only.
- Each actor retains its signed initial and final body-edge clearance, minimum
  sampled signed clearance, minimum swept clearance, and an independent overlap
  flag. A centre inside a polygon has negative signed depth to the boundary minus
  body radius. Signed distance along the gap axis describes stand-off separately
  from wall contact. An upstream stall does not establish wall-force causality.

### Review-time denominator check

The [published census summary](https://github.com/ll7/robot_sf_ll7/pull/10610#issuecomment-7437657920)
reports 154 assignments from the original observer. Replaying startup on the pinned
producer for all 130 slots with registered gates reproduced that count. The
continuous-traversal rule drops one assignment in `classic_doorway_high`, leaving
153 overall and 93 across the three classic doorway cells. A one-episode replay
with development seed 1002 classified the removed assignment as a clean crossing
under the original observer. That replay identifies the outcome affected by the
denominator change. The published counts and receipt describe the original observer.

## Plan, acquire and verify

Use the [Slurm job](../../SLURM/issue_10017_legacy_wall_census.sbatch) with the
repository submission wrapper and two clean commit-pinned checkouts. Build the
producer virtual environment once with `uv sync --locked` and use it read-only
at runtime. Configure one CPU and 4 GiB per cell, a 15-minute allocation, a
12-minute process limit and private scratch. Start with up to eight concurrent cells.
Place the Slurm log path and evidence root on durable storage outside both checkouts.

The [census command](../../scripts/validation/issue_10017_wall_contact/legacy_census.py)
uses four entry points.

| Stage | Required behaviour |
| --- | --- |
| `plan` | Require an explicit custody decision. For reuse, provide `--prior` and `--prior-sha256` for a coverage receipt with intact archives. With custody exhausted, use `--custody-reviewed-no-matching-rows`. The immutable `plan.json` records 480 bindings, existing receipts and indices of cells with missing slots. An empty index list requires zero job submissions. |
| `smoke` | Run one named release cell and one deterministic fixture with approved benchmark development seed 1011, outside the census schedule. The fixture must stall upstream with positive final clearance and zero overlap. |
| `cell` | Use only the planned seed slots of one cell. Verify existing archives and skip them. Exclusively publish each new durable archive after local validation. A mismatch, dirty or wrong source, missing planned prior row, or degraded result fails the task. |
| `verify` | Require exactly the preregistered census for complete intake. Compute the archive checksums, preserve a structured missing list for an explicit `--allow-partial` readback, and write cell totals for route categories, crossings, at-risk seconds and overlap. |

Each `rows/<scenario>/<seed>.zip` holds a `row.json` and a digest-bound
`trace.npz` with numerical state and censor ticks. `coverage.json` lists the
shard checksums and the original plan digest. Preserve both when transferring
evidence. The job writes completed archives directly to durable storage and removes
its scratch after verifying the cell. On interruption, inspect the existing slots and
schedule only cells with missing rows. Preserve any completed archive bytes.
