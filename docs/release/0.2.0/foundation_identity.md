# Foundation 0.2.0 development identity

The release identity binds the source commit, the 0.2.0 main campaign in #10680,
the scenario matrix and authored episode budgets in #10689, and the foundation
register. The development rehearsal uses seed 1001. Its identity and associated
metadata are ineligible for publication.

## Stage the register and generate the identity

Run from the clean commit that contains the campaign and matrix inputs. If
either input changes, review and update its pin in the identity template before
generating the identity.

```bash
uv run python scripts/tools/check_foundation_register.py materialize
source_commit="$(git rev-parse --verify HEAD^{commit})"
uv run python scripts/tools/resolve_benchmark_release_identity.py generate \
  --template configs/benchmarks/releases/benchmark_data_release_v0_2_0.template.yaml \
  --output output/release/v0_2_0_dev/release_identity.resolved.json \
  --source-commit "$source_commit" \
  --release-tag "development-rehearsal-$source_commit" \
  --concept-doi 10.5281/zenodo.99000001 --version-doi 10.5281/zenodo.99000002 \
  --development-rehearsal --development-seeds 1001
uv run python scripts/tools/resolve_benchmark_release_identity.py verify \
  --identity output/release/v0_2_0_dev/release_identity.resolved.json
```

The generated identity is the release runner's manifest argument. The staged
register, resolved identity, and metadata live under ignored `output/release/`.
The two DOI coordinates are reserved for local development identities.

## Verify the plant against raw episode records

The tracked [register](../../../configs/benchmarks/releases/foundation_register_v0_2_0.yaml)
maps each concrete value to a path in the recorded episode. Materialization
writes the frozen `[id, kind, value]` triples as compact sorted-key JSON at
`output/release/foundation_register_v0_2_0.yaml`. JSON is valid YAML. The
campaign hashes those exact bytes, so its per-episode digest agrees with the
`register_sha256` in the resolved manifest. The projection sorts triples by ID
and includes only `metric`, `outcome-rule` and `plant-rule` entries. Status,
notes, and other metadata are outside the projection.

```bash
uv run python scripts/tools/check_foundation_register.py check "$episode_jsonl"
```

For main, pass all planner files from that campaign together. This checks the
recorded plant and observation settings. Use the same expectations for the norm
set, the PPO addenda and wave 2, which change the tasks or roster. Their own
inventories establish which episodes belong in each campaign. Both frozen
0.2.0 waves use grid v1, which draws pedestrians at 0.35 m. Field
`effective_physics.radius_roles.occupancy_grid.radii_m` records the grid radii,
with an empty list when the simulator has no pedestrians.

For a comparison that changes the plant or observations, supply the campaign
suffix without the initial underscore. For example, the noise comparison uses

```bash
uv run python scripts/tools/check_foundation_register.py check --arm obs_noise_010 "$episode_jsonl"
```

The register lists the changes under each affected entry. The three radius
comparisons change both recorded radii. The speed spread changes both the speed
distribution and its recorded name. Planner caps, perfect perception, position
noise and command delay each have their own expected settings. The delay must
agree in steps and milliseconds. In the inattentive-pedestrian arm the record shows
the robot force switched off. The late-reaction arm records the 0.5 s reaction
delay, a field that main records must not contain. Use `legacy_plant`, `rq3_P0`,
`rq3_P0r` or `rq3_P1` for the historical comparisons. A field marked `$absent`
must be missing from that record. A field present with a null value fails that
requirement.

Keep the receipt with the inventory. It records the shared reference digest and,
for a comparison, the arm and its explicit changes. The digest alone covers only
the projection described above. Every other concrete field must still agree.
An unknown comparison, a mismatch, a missing required field, empty input or a
pending entry stops the command with exit code 2 and no receipt.
