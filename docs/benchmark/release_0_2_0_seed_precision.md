# Seed precision for the 0.2.0 benchmark

Use **125 seeds per planner and scenario** if the main campaign needs the
per-planner precision targets below. The published 0.0.8 data project a maximum
of 123 for those pooled targets. With 30 seeds, the overall matrix meets most
of the targets, but individual planner estimates can be wider. In either plan,
show the observed intervals and label individual scenario results as descriptive
when their intervals are wider than the target.

## Evidence and targets

The pilot is the [published 0.0.8 main archive][release], version DOI
[10.5281/zenodo.23150472][doi]. Its SHA-256 matches the
[release disclosure][disclosure] and the dissertation evidence pin
`release-paper-matrix-v2-h600-s30-373dbfde`. The analysis reads the
`payload/runs/*/episodes.jsonl` files from the archive and verifies the digest,
unique planner/scenario/seed keys and one shared set of 30 historical seeds.
This gives 20,160 episodes, or 14 planners × 48 scenarios × 30 seeds. The
separate three-width doorway track was excluded from the published main archive.
The script emits no seed identities. These are historical rows for estimating
variance. The new evaluation seeds come from the parent campaign.

A **cell** is one planner and scenario at the recorded drive configuration.
**Pooled** means averaging over the fixed scenarios for a planner, or over the
whole fixed matrix. The precision target is half the width of a pointwise 95%
interval. For rates, use 10 percentage points per cell as a coarse description
and 2 points per pool for the release's planner-level estimates. Two points
keeps the pooled reporting scale below the 5-point success effect used in the
[earlier guard study][guard-rule]. Use 0.10 m for minimum surface clearance,
0.50 s per cell and 0.25 s per pool for close-clearance exposure, and 5% of the
scenario time limit per cell and 2.5% per pool for time to goal. For the typed
contact counts, use 0.10 and 0.05 events per episode. These are planning choices
about useful report resolution. They are separate from safety thresholds and
the test for a paired guard effect.

| Measure | Stored field and denominator |
| --- | --- |
| Collision-free success | `metrics.success`, all runs |
| Any collision | `outcome.collision_event`, all runs, checked against `total_collision_count > 0` |
| Pedestrian and obstacle contacts | `ped_collision_count` and `obstacle_collision_count`, each averaged over all runs |
| Minimum pedestrian surface clearance | Mean of `min_clearance`, the smallest gap between the robot and a pedestrian in a run. Negative values denote overlap. Runs without pedestrians have no gap. |
| Close-clearance exposure | `near_misses × 0.1 s`, the time spent in the release's close-clearance band. This includes zero exposure in runs without pedestrians. |
| Time to goal | `time_to_goal_norm`, a fraction of the scenario's own time limit, with failures assigned 1. The conditional form uses `time_to_goal_norm_success_only` and divides by successful runs only. |

These readings follow the release measure definitions in
[`robot_sf/benchmark/metrics.py` at the producer commit][metrics] and the
reported outcomes, contact counts, exposure and time-to-goal summaries in the
thesis results chapter. The failure-at-limit convention is a summary of task
performance. The competing-event time analysis for the successor is a separate
work item ([#10671][time-issue]).

## Calculation

Use sample-size planning by interval width. Keep the scenarios fixed and use
whole seed blocks, meaning all rows that share a seed, when calculating pooled
uncertainty. A scenario population model would answer a different question.

- **Cell rates.** Set `p` to the pilot proportion and `z` to the 97.5th
  percentile of the standard normal distribution. Find the first integer `n`
  for which the Wilson half-width
  `z × sqrt(p(1−p)/n + z²/(4n²)) / (1 + z²/n)` meets the target. For a
  guarantee on width at any observed rate, substitute `p = 0.5`.
  [Wilson score interval][wilson]
- **Cell means.** Find the first `m ≥ 2` with
  `t(0.975, m−1) × s / sqrt(m) ≤ target`, where `s` is the pilot sample
  standard deviation of the eligible values. For incomplete support, divide
  `m` by the pilot eligible fraction and round up to get the required episode
  count. This projects the *expected* number of eligible runs. A mean with
  fewer than two eligible pilot runs cannot be sized from this pilot.
  [Student-t interval for a mean][student]
- **Pooled means and rates.** Let `S_i` be the sum of eligible values for pilot
  seed `i`, and `C_i` its eligible count. The pooled mean `mu` is
  `sum(S_i) / sum(C_i)`. Apply the same t formula to the sample standard
  deviation of `U_i = (S_i − mu × C_i) / mean(C_i)`, the first-order
  contribution of a whole seed to the ratio. This reduces to the standard
  deviation of the seed means when support is constant. The pooled rate uses
  this block calculation, just like a pooled mean of zeroes and ones. The
  thesis's reported pooled intervals use seed-block resampling. The t formula
  here sizes their precision from the observed variation. It keeps all shared
  seed identities together and conditions on this matrix.

The counts assume that 0.0.8 is a useful pilot for variability in 0.2.0. A new
plant, changed scenarios, and rare events can change that variability. For a
constant pilot series the continuous formula gives its minimum of two, which
records zero measured variation. The recommendation draws on the pooled
estimates and retains the common seed budget in every cell. Each projection covers one pointwise interval within the fixed matrix.
Pairwise effects and simultaneous intervals need their own precision analysis.

## Seed counts from the published rows

The [full table](release_0_2_0_seed_precision.csv) contains all 672 cells,
14 planner pools and the full matrix. It gives the pilot mean, number of
supporting episodes, half-width at the historical 30 seeds and projected number
of seeds. `—` means the pilot could not size that entry. `>600` means the target
was outside the allowed seed range checked. For pooled rows, the required count
is the number of shared seeds to run **in each cell**, while support is the total
number of observed episode values in that pool.

<!-- BEGIN GENERATED SEED TABLES -->

| Metric (unit) | Target cell / pool | Cell n median / p90 / max | Cells at ≤30 | Undefined | Planner pool n min–max | Matrix n |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Success (fraction) | 0.1 / 0.02 | 22 / 73 / 93 | 459 | 0 | 13–123 | 14 |
| Any collision (fraction) | 0.1 / 0.02 | 16 / 37 / 93 | 601 | 0 | 3–33 | 4 |
| Pedestrian contacts (events/episode) | 0.1 / 0.05 | 2 / 28 / 102 | 613 | 0 | 2–11 | 3 |
| Obstacle contacts (events/episode) | 0.1 / 0.05 | 2 / 16 / 102 | 623 | 0 | 2–9 | 3 |
| Minimum pedestrian surface clearance (m) | 0.1 / 0.1 | 19 / >600 / >600 | 368 | 14 | 28–102 | 33 |
| Close-clearance exposure (s) | 0.5 / 0.25 | 7 / 395 / >600 | 429 | 0 | 3–40 | 9 |
| Time to goal with failures at the limit (fraction) | 0.05 / 0.025 | 10 / 88 / 231 | 450 | 0 | 4–25 | 6 |
| Time to goal among successes (fraction) | 0.05 / 0.025 | 8 / 37 / 540 | 480 | 118 | 4–9 | 4 |

| Pilot rate | 0/30 | 1/30 | 2–28/30 | 29/30 | 30/30 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Success | 108 | 10 | 267 | 60 | 227 |
| Any collision | 487 | 31 | 97 | 5 | 52 |

<!-- END GENERATED SEED TABLES -->

In a cell with 0 or 30 events, the Wilson pilot half-width is 5.7 points.
Its inward endpoint is 11.4 points from the observed 0% or 100%. The sizing
formula gives 16 seeds at those boundaries and 22 with one event or one
non-event in 30. A cell near 50% needs up to 93. Keep the endpoints in the
result table, especially for cells with no observed collisions.

The aggregate matrix can hide imprecision for an individual planner. For
example, the fixed-matrix success estimate needs 14 seeds for the two-point
target. At 30 seeds, six of the 14 planner success estimates meet that target,
and the widest projected interval has a 4.2-point half-width. The most
variable planner needs 123 seeds. Minimum
surface clearance needs 33 for the full matrix and up to 102 for a planner.
A common 125 covers these pilot pool targets. Some individual clearance and
exposure cells exceed even 600 seeds at the specified widths. Keep those cells
with their measured intervals instead of expanding the whole grid to fit them.
If the campaign budget holds at 30, the least expensive partial fix is to keep
all 30 paired blocks and report the observed widths with the per-planner and
cell results. The full-matrix clearance target would still be missed under the
pilot projection.

## Episode cost

Each additional seed adds one episode per planner/scenario/drive combination.
The [parent roster proposal][roster] has 49 scenarios, 11 core planners, two
learned arms in their own table and up to two conditional planners. With one
drive configuration, the costs are as follows. The actual count comes from
the final parent roster.

| Scope | 30 seeds | 125 seeds | Increase |
| --- | ---: | ---: | ---: |
| Pilot-shaped grid (14 × 48) | 20,160 | 84,000 | 63,840 |
| Proposed 0.2.0 main and learned (13 × 49) | 19,110 | 79,625 | 60,515 |
| Proposed 0.2.0 with both conditional arms (15 × 49) | 22,050 | 91,875 | 69,825 |

Add the [guard and no-robot campaign](release_0_2_0_rq3_controls.md) separately.
A paired historical plant run under [#10648][parent] has its own cost.

## Reproduction

Download the `*publication_bundle.tar.gz` asset from the linked published
release. Run from the repository root with the project environment and pass the
archive path as `bundle`.

```bash
uv run python scripts/analysis/release_seed_precision.py "$bundle"
uv run python scripts/analysis/release_seed_precision.py "$bundle" --format csv
uv run pytest -q tests/analysis/test_release_seed_precision.py
```

[release]: https://github.com/ll7/robot_sf_ll7/releases/tag/paper-matrix-v2-h600-s30-2026-10-373dbfde4f39667cf9e8732dabe7df5118bdeab1
[doi]: https://doi.org/10.5281/zenodo.23150472
[disclosure]: ../release/0.0.8/publication_disclosure_main_only.md
[guard-rule]: ../context/evidence/issue_10534_10535_rsfeval1_2026-12-02/payload/PREREGISTRATION.md
[metrics]: https://github.com/ll7/robot_sf_ll7/blob/373dbfde4f39667cf9e8732dabe7df5118bdeab1/robot_sf/benchmark/metrics.py
[time-issue]: https://github.com/ll7/robot_sf_ll7/issues/10671
[roster]: https://github.com/ll7/robot_sf_ll7/issues/10646
[parent]: https://github.com/ll7/robot_sf_ll7/issues/10648
[wilson]: https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm
[student]: https://www.itl.nist.gov/div898/handbook/prc/section2/prc221.htm
