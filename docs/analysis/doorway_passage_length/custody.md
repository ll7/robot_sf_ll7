# Doorway passage-length replay archive

## Retrieve the replay

With access to the private Weights & Biases project, retrieve artifact
`doorway-passage-length-9af0a8c270e69e50:v0`. It contains the position traces
and measures behind the published results for all 2,250 episodes.

| Record | SHA-256 |
| --- | --- |
| Archive (`doorway-evidence.tar.gz`) | `1900d4206c4083e1984e8379ac68418c1bdf584eacff8e3a546d29514189eab7` |
| File list (`SHA256SUMS`) | `9af0a8c270e69e5093380e7c6c0e1074ef38252763c19f9d3a3c1d695e208c95` |
| Replay measures (`episode-measures.jsonl.gz`) | `a001d40af6556243bfa3226bc9bf0cfff75b9a5db499e6f986259b27a6121ea1` |
| Published replay [execution table](execution.csv) | `b10319047916fa46182131baec0db9b1c0ff57d3d2a99c3ceb3d8da93fa19d66` |

Check the SHA-256 values, which identify files by their contents, against the
table. Open the archive and run `sha256sum --check --strict SHA256SUMS` from the
archive directory to verify all 2,267 listed files.

## Run inputs and verification

The replay uses producer commit `5c9156a24ba3bf9949d6d9c487bb0cb572175048`,
the published [scenario set](../../../configs/scenarios/sets/doorway_passage_length.yaml),
and development seeds `1001–1030`. A seed sets the random draws for a run. The
[study manifest](manifest.json) gives SHA-256 values for the maps, settings and
saved policy file.

The independent reviewer checked the archived files, the simulator commit and
the SHA-256 values of 14 inputs stored in Git. The
[study analysis](README.md#evidence-and-reproduction) reproduced all five
result files and the manifest exactly from the archived traces.
The contents of the compressed per-episode files also matched.
[Independent replay verification](https://github.com/ll7/robot_sf_ll7/pull/10600#issuecomment-7445340955)

## Superseded acquisition

The original acquisition is superseded because its traces and per-episode
measures were unavailable for verification. None of its 2,250 trace SHA-256
values matched the replay. Four episodes with the learned PPO planner ended
in collision in the original and in success in the replay. Across the summary,
437 fields differ. At the highest density, the 2 to 3 m increase in time to
goal for successful runs was 3.88 s in the original and 3.99 s in the replay.
The archive contains both sets of tables and lists every difference.
