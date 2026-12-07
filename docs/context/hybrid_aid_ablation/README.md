# Hybrid-v4 aid-ablation producer evidence

This copy supports independent review of PR #10584. It covers the four-arm
fixed-roster development diagnostic reviewed at
`d6338a3e636c2d218837e8c34e7a1498702f7249`, with episodes acquired at
`f513f2fcf880a01282fed14f63e6f9b04fe7e639`.

Each arm has 540 paired episodes across 30 development blocks, 15 confinement
cells and three crowding controls. The 18-confinement-cell target in #10536
remains open. The earlier guard/escape stall count, held-out confirmation and
release-row replay are outside this packet.

## Custody and scope

- [`SHA256SUMS`](SHA256SUMS) verifies the files in this review copy.
- [`SOURCE_SHA256SUMS`](SOURCE_SHA256SUMS) is the original producer checksum
  list. The original manifest SHA-256 is
  `788379eea61a86e2dd17e6f84776c198337861645b0c144eddb1250b9d86c1ef`.
  The full producer files and manifest are retained separately. This list
  binds their original bytes and the recorded results. The review copy has
  its own checksums because it contains selected fields from those files.
- [`campaign_manifest.json`](campaign_manifest.json) retains the acquisition
  revision, campaign and input digests, completion and physics-witness counts.
  [`producer_provenance.json`](producer_provenance.json) retains the per-arm
  input, raw stream and sidecar hashes, campaign identities and job counts.
- Each compressed arm file retains the effective planner configuration, map
  digest, authored budget, plant and pedestrian settings, adapter and
  fallback evidence, endpoint, termination and stalled time for every
  acquired episode. Each record also has its original line number and
  SHA-256, a hash of the source episode ID, and the source sidecar's
  configuration hash, revision and horizon. The public file uses one-based
  block positions in the tracked development roster. It omits private
  execution metadata, last-decision telemetry and fields outside the analysis.
  The original and retained planner metadata both passed the same fallback
  check during export.

## Verify the results

From the repository root in the project Python environment, verify this copy,
restore the development block identities from the tracked study, and run the
reviewed analyzer against the restored records. No simulation is needed.

```bash
export REVIEW_PACKET="$PWD/docs/context/hybrid_aid_ablation"
export REVIEW_REPLAY="$(mktemp -d)"
(cd "$REVIEW_PACKET" && sha256sum -c SHA256SUMS)
python - <<'PY'
import gzip
import json
import os
from pathlib import Path
import shutil

import yaml

packet = Path(os.environ["REVIEW_PACKET"])
replay = Path(os.environ["REVIEW_REPLAY"])
study_path = Path("docs/context/guard_escape_ablation/inputs/study.yaml")
seeds = yaml.safe_load(study_path.read_text())["seeds"]
shutil.copyfile(packet / "map_hashes.json", replay / "map_hashes.json")
shutil.copyfile(packet / "campaign_manifest.json", replay / "campaign_manifest.json")
for source in sorted(packet.glob("*.jsonl.gz")):
    arm = source.name.removesuffix(".jsonl.gz")
    destination = replay / "runs" / f"{arm}__differential_drive" / "episodes.jsonl"
    destination.parent.mkdir(parents=True)
    with gzip.open(source, "rt") as records, destination.open("w") as output:
        for line in records:
            row = json.loads(line)
            row["seed"] = seeds[row.pop("development_block") - 1]
            output.write(json.dumps(row) + "\n")
PY
python tests/validation/issue_10536_hybrid_aids.py analyze \
  --inputs "$REVIEW_REPLAY" --run "$REVIEW_REPLAY" --output "$REVIEW_REPLAY/results"
(cd "$REVIEW_REPLAY" && awk '$2 ~ /^results\// && $2 != "results/independent_check.json"' \
  "$REVIEW_PACKET/SOURCE_SHA256SUMS" | sha256sum -c -)
```

The collector checks the complete pairing, frozen candidate, switch-offs,
map digests, authored budgets and execution status. All six regenerated
analysis files should match the recorded producer checksums byte for byte.
