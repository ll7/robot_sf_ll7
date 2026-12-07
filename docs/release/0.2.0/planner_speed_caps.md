# Foundation planner speed caps

The foundation campaign selects `planner_speed_profile: plant_bound` on each
scenario passed to the map runner. The planner reads the live robot's forward
speed cap after environment reset. The same scenarios can select
`planner_speed_profile: legacy_planner_caps` for the extra comparison arm.
That profile uses the original release planner bindings, including scenario
overrides and the guarded PPO fallback. Both profiles require a valid live plant
cap and record the selected profile and plant cap with the episode.
Historical scenarios without a profile keep their existing behavior.

## Paired development comparison

Use matched pairs over the 48 scenarios and authored horizons of
`configs/benchmarks/releases/benchmark_data_release_s30_h600.template.yaml`.
Use the release planner bindings from its canonical campaign. Run every
binding with both profiles and the same scenario and seed (1001–1030).
Keep the differential-drive plant identical across arms with a 1.67 m/s
forward cap. Keep the two learned policies and their checkpoints fixed.
Use the normal map runner and the same execution environment for both arms.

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
