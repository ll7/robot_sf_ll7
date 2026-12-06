# Continuous hybrid-v4 aid ablation

[Back to the research guide](research-guide.md)

Issue #10536 studies the continuous hybrid-v4 controller on the reviewed
18-cell guard/escape development roster and authored horizons. It compares the
existing frozen candidate with three one-at-a-time interventions: disable the
route guide, set the freezing penalty weight to zero, or set the oscillation
penalty weight to zero. These controls already exist; the default planner and
simulator are unchanged. Guide-off also removes the route geometry required
by corridor-subgoal recovery, so its effect includes that downstream loss.
Setting the freezing weight to zero removes that score penalty; other configured
route and recovery mechanisms can still affect standstill. The intervention
therefore isolates the freezing penalty, not every behavior related to stalls.
The study must keep the comparisons paired and vary one named control at a
time, reuse the existing runner, and retain a checksum manifest of the inputs
and outputs. Wilson intervals must use the existing hybrid diagnostic
implementation, with an independent numerical cross-check. A general workflow
engine or provenance database is unnecessary for this fixed study; the runner
and file manifest provide the needed custody.

The diagnostic runner prepares all arms from the existing candidate and roster;
it does not edit either. Set `INPUTS`, `RUN_ROOT` and `RESULTS` to fresh paths,
then run from the repository root in the project environment:

```bash
python tests/validation/issue_10536_hybrid_aids.py prepare --output "$INPUTS" --workers 6
python scripts/tools/run_camera_ready_benchmark.py \
  --config "$INPUTS/campaign.yaml" --output-root "$RUN_ROOT" \
  --campaign-id hybrid_aids --log-level WARNING
python tests/validation/issue_10536_hybrid_aids.py analyze \
  --inputs "$INPUTS" --run "$RUN_ROOT/hybrid_aids" --output "$RESULTS"
```

The input generator accepts at most eight simulation workers. It uses only the
existing development split, verifies every referenced map exists, and records
map digests. The analyzer rejects missing or duplicate pairs, altered budgets
or map digests, unexpected effective configuration changes, invalid outcomes,
wrong adapter binding, and fallback or degraded episodes. It reports success,
collision and timeout counts with pointwise Wilson intervals; lost and gained
endpoints are matched by cell and development block. Results are reported per
cell, group, pooled confinement cells and full roster. The intervals treat
individual episodes as binomial observations and do not account for dependence
between cells sharing a block. Early means fewer steps than the authored
budget, including successful arrivals; the output separates termination reasons.
The exposure table also counts recorded low-speed time, including a separate
count for at least three cumulative seconds. The source metric totals time
below 0.05 m/s anywhere in the observed episode; the three-second cutoff is
descriptive rather than a registered deadlock criterion. `summary.md` is a
compact table for review; the CSV files retain the per-cell counts and paired
transitions.

The original compact guard/escape packet supports observed-step and early-end
counts, but does not retain stalled time or trajectories. Its count of episodes
observed for at least three seconds measures observation time only; it does not
establish that a stall occurred. If its four original
producer files are available, the optional `historical-stalls --raw-root` mode
verifies their file and row digests against the packet before counting the
recorded low-speed time. Pass `--packet docs/context/guard_escape_replication`
for the separate replication archive; do not combine the two without preserving
their distinct provenance. Three seconds in this output is **cumulative**
low-speed time, not necessarily one continuous stall. Neither observed time
nor its missing remainder establishes what would have happened after an early
end.

The `identity` mode compares complete recorded simulation and planner traces
from two single-episode inputs as canonical bytes, alongside the configuration,
map, outcome and termination. Such a check establishes identity only for the
executed sample. All campaign results are fixed-roster development diagnostics,
not release, population-safety, or manuscript-admission evidence.

The [producer evidence for PR #10584](context/hybrid_aid_ablation/README.md)
includes a checksum-verified review copy and instructions for reproducing the
analysis from the acquired episodes. The development roster has 15 confinement
cells and three crowding controls. The 18-confinement-cell target in #10536
remains open.
