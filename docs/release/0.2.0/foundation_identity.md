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

Pass every arm's raw `episodes.jsonl` to check a campaign. The command writes a
JSON receipt to standard output only after every supplied episode matches every
concrete value and every pending entry is resolved. It exits 2 on a mismatch,
missing field, empty input, or pending entry. The register records scope notes
for decisions that apply outside an individual episode. A development manifest
contains the expected digest before episodes run. Use the comparator's receipt
to establish runtime agreement.
