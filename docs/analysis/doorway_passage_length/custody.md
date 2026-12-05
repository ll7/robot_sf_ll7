# Doorway passage-length custody

## Durable retrieval

The campaign custodian, who looks after the archive, saved a replay in the
private Weights & Biases project. On a lab host with project access, retrieve
artifact `doorway-passage-length-9af0a8c270e69e50:v0`. The archive contains
the position traces and measures for all 2,250 episodes.

| Record | SHA-256 |
| --- | --- |
| Archive (`doorway-evidence.tar.gz`) | `1900d4206c4083e1984e8379ac68418c1bdf584eacff8e3a546d29514189eab7` |
| File list (`SHA256SUMS`) | `9af0a8c270e69e5093380e7c6c0e1074ef38252763c19f9d3a3c1d695e208c95` |
| Replay measures (`episode-measures.jsonl.gz`) | `a001d40af6556243bfa3226bc9bf0cfff75b9a5db499e6f986259b27a6121ea1` |
| Published [execution table](execution.csv) | `fbe3dbab79ec57e88f498bcab97a95bf98cf2098da902e760779ee9e8a96f208` |

The file list gives a SHA-256 value computed from the contents of each file.
A fresh download matched the archive and file list values above. After opening the
archive, `sha256sum --check --strict SHA256SUMS` verified all 2,267
listed files.

## Run inputs

The replay uses producer commit `5c9156a24ba3bf9949d6d9c487bb0cb572175048`,
the published [scenario set](../../../configs/scenarios/sets/doorway_passage_length.yaml),
and development seeds `1001–1030`. A seed sets the random draws for a run. The
[study manifest](manifest.json) gives SHA-256 values for the maps,
settings and saved policy file. The replay matched these inputs and used the
recorded software versions. The archive contains the replay's input record
and the comparison with the published tables.

## Comparison with published results

The replay differs from the published summary in 437 values. Four episodes
with the learned planner ended in success in the replay and in collision in
the published run. At the highest crowd density, the mean time to goal among
successful runs rose by 3.99 seconds from 2 to 3 m in the replay. The published
increase was 3.88 seconds. The archive lists every difference.

The counts of groups with changed starting positions matched, as did the
plot of which agent left the passage first. The plots of waiting and how
often the robot turned back have different SHA-256 values. Each new trace
file also has a different SHA-256 value from the published execution table.

The original trace files and per-episode measures could not be located. The
replay’s execution table links each trace to its episode. Run the second
command in the [study instructions](README.md) to check the source commit
and map for each trace and calculate the measures again. Independent review
of the replay and acceptance of the separate behaviour receipt are pending.
