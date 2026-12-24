# Assumption register for 0.2.0

The benchmark rests on modeling assumptions: how large a pedestrian is, how fast the robot may
drive, what the planner can see, when a route counts as complete. The
[assumption register](../../../configs/benchmarks/assumptions_register_v0_2_0.yaml) lists each
of them once, next to the campaign configurations it describes. It is versioned with the code,
so a change to an assumption and the change to its configuration go into the same pull request.

For the [17 campaigns](release_notes.md#which-files-to-use), start with A-78
(v3 and the two matched constant-velocity controls), A-91 (goal clearance)
and A-93 to A-95 (waypoint distances and grid resolution). A-92 describes
the separate [route change](../../counter_experiments.md#a-new-route-during-the-trip).
The [condition table](../../../configs/benchmarks/counter_experiments_v0_2_0.yaml)
specifies the other overrides and repeats. The register also covers historical
and development arms. Its arm count is not the size of the comparison.

## What a row says

| Field | Meaning |
| --- | --- |
| `id` | Stable row identifier, `A-01` onwards. |
| `assumption` | The assumption in plain words. |
| `value`, `unit` | The value the 0.2.0 benchmark uses. |
| `set_in` | Each file and key path that sets the value: a dotted YAML path, or a Python constant or `Class.field`. |
| `source_only` | `true` when no single configuration key holds the value (for example the disc shape of the robot). |
| `source` | `standard` (a norm or regulation), `paper` (a published study), `measurement` (a measured or published property of people, a real robot or our own runs) or `convention` (a project choice), with the citation by name. |
| `status` | `decided` (settled for 0.2.0), `provisional` (in force, but waiting on a named pull request, re-check or citation) or `open` (a question about the value is unresolved). |
| `varied_by` | The campaign arms that change this value, declared under `arms` with their configuration file, open pull request or planned issue. |
| `pending` | The open pull request that implements the value, and the value the configuration holds until it merges. |
| `foundation_register` | The matching entry of the [foundation register](../../../configs/benchmarks/releases/foundation_register_v0_2_0.yaml), which checks the same values in the episode records. |

The robot radius shows how the fields combine. Row `A-43` gives 0.35 m, half the length of a
Starship-class delivery robot. The radius arms 0.30, 0.40 and 0.45 m vary it.
Treat `pending` as an optional field for a proposed change.

## How the register stays in step

[`tests/benchmark/test_assumptions_register_v0_2_0.py`](../../../tests/benchmark/test_assumptions_register_v0_2_0.py)
reads every `set_in` key and fails when the configured value differs from the row. While a
row is `pending`, the test also accepts the value before that pull request; once the pull
request merges, delete the `pending` block. The test also checks the row schema, unique
ids, that every arm a row names is declared, that every 0.2.0 campaign configuration is
declared as an arm, and that each `foundation_register` id exists.

To change an assumption, change the configuration and the row together. To add one, add a
row with the next free id; give `set_in` when a configuration key holds the value, and
`source_only: true` otherwise.
