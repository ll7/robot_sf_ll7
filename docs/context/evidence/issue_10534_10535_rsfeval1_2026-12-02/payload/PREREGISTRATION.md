# Guard and escape evaluation on the 0.0.8 plant

Each block contains every arm on the same host, scenario, and evaluation seed. Keep differential
drive, the released pedestrian model, maps, authored budgets, and timing. For each of the four
release hybrid configurations, cross hard guard on/off with the native escape bundle on/off.
Guard off follows the archived development patch: bypass collision, clearance and braking vetoes
while retaining the speed caps, rollouts and soft scoring. Escape off disables native static escape,
recentering, corridor transit and corridor subgoals wherever enabled. Preserve the adaptive ORCA
branches and existing scenario overrides. Report cells routed to ORCA, or with native escape
already disabled, as unaffected by the corresponding treatment. The all-on controls use the exact
frozen algorithm config files. For PPO hold the checkpoint, observations, action conversion,
and plant projection fixed. Toggle the guarded action-selection stage only.

The primary endpoint is collision-free route completion. Retain the native success flag, route
completion, collision, pedestrian-contact and obstacle-contact counts, timeout and termination
reason, and effective budget. Scope the hybrid confirmation to the 18 prespecified cells in
`groups.yaml` (8 static constriction, 7 portal, 3 crowding controls). Treat the additional main
comparison cells as descriptive for the hybrids. Report a descriptive hybrid contrast for those
30 cells and another across all 48 cells. Only the prespecified groups enter the hybrid
decision rule. For PPO use all 48 cells and report paired
guard-on minus guard-off effects on collision-free completion, pedestrian and obstacle contacts,
and timeout.

Analyze each hybrid configuration independently. Average the guard on-minus-off contrast over
both escape levels and the escape on-minus-off contrast over both guard levels. Report both
conditional differences and their interaction. Use equally weighted cells within each group
and paired whole-seed-block percentile 95% intervals with 10,000 resamples. Use the first
declared evaluation seed as the bootstrap RNG seed; this does not add a simulation seed.
A factor qualifies if the absolute point estimate is at least 5 percentage points and the
interval excludes zero in at least one confinement group. Contradictory qualifying effects
across confinement groups preclude a confinement-specific claim. The absolute crowding-control
point effect must be strictly smaller than every qualifying confinement effect. A smaller or inconclusive
effect goes back to the author; do not retune, extend the seed set, or change the dissertation.
Use the same paired bootstrap for the PPO contrasts with no added threshold.

Report checkpoint fallback, planner degradation, compromised observation integrity,
and acquisition errors separately from simulated collisions and timeouts. Any compromised
or missing row blocks an inferential result for the registered grid. Native guarded PPO
interventions are reported separately under the release runtime contract.
