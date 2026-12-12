# Foundation planner speed caps

Set `scenario_overrides.planner_speed_profile: plant_bound` in the
foundation campaign. The planner reads the live robot's forward speed cap
after environment reset. The extra comparison arm selects
`scenario_overrides.planner_speed_profile: legacy_planner_caps` on the same
scenario grid. That profile uses the original release planner bindings,
including scenario overrides and the guarded PPO fallback. Both profiles
require a valid live plant cap and record the selected profile and plant cap
with the episode. Historical scenarios without a profile keep their existing
behavior.

## Paired development comparison

Use matched pairs over the 57 scenarios and authored horizons of the
0.2.0 main campaign (#10680), including the width-scaled confinement cells from #10722.
Use that campaign's release planner bindings. Run every binding with both
profiles and the same scenario and seed (1001–1030). Keep the plant,
observations, checkpoints and execution environment identical across arms.
Read the forward cap from each scenario's plant. The campaign defaults to
1.67 m/s and keeps any authored scenario-specific plant cap.

The published 48-scenario 0.0.8 matrix can exercise the runner before the
foundation inputs are frozen. Those episodes are outside the comparison
and do not inform the speed-setting decisions.

Per planner, report the number of complete pairs and both arms' success,
collision and timeout rates over all pairs. Report mean time to goal across
joint successes and mean episode minimum pedestrian clearance across pairs
where both clearances are finite. Report denominators for both continuous
metrics. Report all differences as plant-bound minus legacy. Read higher
success and clearance, fewer collisions and timeouts, and shorter successful
times as favorable. A success decrease or collision increase strictly greater
than two percentage points retains the old speed setting for that planner and
must be disclosed. The other outcomes describe the trade-off. Incomplete,
duplicate or degraded pairs prevent a decision for that planner.

This is a matched development comparison with a census of the specified
scenarios and seeds. It uses the predeclared percentage-point rule and
skips hypothesis tests because the decision uses an operational threshold.
