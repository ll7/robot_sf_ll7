# Continuous hybrid-v4 aid ablation

Part of #10536. The campaign estimates individual aid effects on a fixed
development roster. Use one-factor-at-a-time matched comparisons on the same
map, plant settings, authored horizon and development identity. Use the traced
exposure denominator below for the historical guard-off question. The issue
asks for individual effects, so the campaign omits an exhaustive interaction
study.

## Development campaign

The four differential-drive arms are the frozen continuous candidate, route
guide off (`route_guide_enabled=false`), anti-standstill penalty off
(`freezing_weight=0.0`), and anti-oscillation penalty off
(`oscillation_weight=0.0`). Route-guide off also removes route geometry from
the corridor-subgoal path. Turning off one penalty leaves the other score
terms and recovery mechanisms active.

The versioned [plan](../../configs/benchmarks/issue_10536_hybrid_aids_v1.yaml)
retains the 15 confinement cells from the
[reviewed diagnostic](../context/hybrid_aid_ablation/README.md) and adds
`classic_head_on_corridor_low`, `classic_head_on_corridor_medium` and
`narrow_passage`. The two corridor densities share the authored successor
map and 500-step budgets. The narrow-passage stress case supplies an
actor-free 320-step opening test with its authored robot radius. The
[static-constriction diagnostic](../../configs/benchmarks/rare_event/issue_4163_static_constriction_smoke.yaml)
already identifies the low-density corridor and narrow passage as target
mechanisms. The 18 cells exclude the three prior crowding controls and the
infeasible narrow doorway. Run all four arms on each of the 30 development
identities, for 540 slots per arm and 2,160 rows.

Verify the full resolved baseline against the frozen candidate and require
each switch-off to change just its declared setting. At ingestion require
the exact slot census, execution SHA and selected map digest, applied
configuration, authored scenario settings and budgets, valid endpoints and the
expected adapter with zero fallback or degraded execution. Match the runtime
timestep, kinematics, robot radius and pedestrian kernel to the authored
settings, then require physics parity across arms. The runtime changes are
opt-in. The packet adds five files and preserves the default and released
source files byte for byte.

For each endpoint (success, collision, timeout), count matched events lost
and gained against the baseline. The switch-off minus baseline difference
in percentage points is `100 * (gained - lost) / pairs`. The denominator
includes every validated slot in its group. Report per-cell transitions,
aggregate transitions, and pointwise Wilson intervals for observed arm
rates. Those intervals do not model dependence between cells that share an
identity. This is diagnostic development evidence on the fixed roster.

## Historical exposure from preserved guard-off traces

Analyze the existing guard/escape producer archive read-only. The compact
packet supplies the exact episode identity, observed steps, authored budget
and terminal reason. Use the reviewed raw producer and line checksum
verification before reading the cumulative `stalled_time` metric. If those
producer bytes are unavailable, report exposure and leave the stall
numerator and fraction unavailable.

For each guard-off arm at its fixed escape setting, split early endings
(`observed steps < authored budget`) by terminal reason. The eligibility
window is 30 observed 0.1 s steps. Within each stratum report the eligible
episode count and how many ended before eligibility. Also report observed
steps, missing steps through the 30-step window, and unobserved steps
through the authored budget. Early collisions and successful arrivals
remain distinct. The stall numerator counts eligible episodes with at
least 3.0 cumulative observed seconds below the producer's 0.05 m/s speed
threshold. Divide by the eligible early-episode count in the same stratum.
An empty denominator has an unavailable fraction. This measure describes
cumulative low-speed observation within the recorded follow-up. It cannot
establish continuous stall, actual activation of recovery, or what would
have happened after termination.

## Operator readback

From the exact source checkout with its prebuilt project environment:

```bash
python -m scripts.benchmark.run_issue_10536_hybrid_aids plan
python -m scripts.benchmark.run_issue_10536_hybrid_aids verify --output "$RESULTS"
python -m scripts.benchmark.run_issue_10536_hybrid_aids history --raw-root "$GUARD_ESCAPE_RAW"
```

The [batch job](../../SLURM/issue_10536_hybrid_aids.sbatch) requires an
exact checkout under the configured evidence root. Use the local pilot on a
clean commit with private scratch and an output path outside the checkout.
The batch job writes directly to a new private durable directory per job
and checks every file against the sealed inventory before removing scratch.
An incomplete directory remains available for diagnosis without a verified
receipt. Preserve the acquisition manifest, arm episode streams, input
copies, paired estimates, exposure summaries and checksum inventory. Keep
the original producer metadata under private custody.

The existing verified receipt covers the reviewed 15 confinement cells and
three crowding controls. Reuse it for that scope with no repeat acquisition.
The full corrected roster requires a matching verified 18-confinement-cell
receipt or an orchestrator-run acquisition. The historical analysis requires
the preserved raw guard/escape bytes and uses no new episodes.
