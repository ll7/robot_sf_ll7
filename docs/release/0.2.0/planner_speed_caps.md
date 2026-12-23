# Foundation planner speed caps

Set `scenario_overrides.planner_speed_profile: plant_bound` in the
foundation campaign. The planner reads the live robot's forward speed cap
after environment reset. The extra comparison arm selects
`scenario_overrides.planner_speed_profile: legacy_planner_caps` on the same
scenario grid. That profile uses the original release planner bindings,
including scenario overrides. Both profiles
require a valid live plant cap and record the selected profile and plant cap
with the episode. Historical scenarios without a profile keep their existing
behavior.

## Comparing profiles

The [main campaign](../../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml)
uses `plant_bound`. The [legacy caps configuration](../../../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_legacy_planner_caps.yaml)
is a separate development comparison. Both use the same 57 scenarios and
horizon schedule. The forward default is 1.67 m/s. Preserve any lower
scenario cap. A planner may choose to drive more slowly.

For a paired comparison, match planner, scenario and seed and verify the
remaining settings and checkpoint identities. Report incomplete pairs.
Compare time to goal only for pairs where both reached the goal and
report how many pairs contributed. The [campaign analysis plan](../../../configs/benchmarks/campaign_v0_2_0_analysis.md)
documents the comparison rules.
