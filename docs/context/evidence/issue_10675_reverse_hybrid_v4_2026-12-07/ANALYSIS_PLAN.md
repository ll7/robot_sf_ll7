# Analysis plan (written before the run, 2026-12-07)
Arms (all forward cap 1.67 m/s, 0.0.8 release scenarios, horizon 600, dt 0.1, dev seeds 1001-1010):
- off: reverse off (0.0.8 release file + max_linear_speed 1.67)
- on: foundation reverse profile (limited_reverse, cap 1.67), plant-derived direction dwell (default)
- on_nodwell: as on, reverse_direction_dwell_s: 0 (the pre-hysteresis behaviour; control only)
Variants: the four frozen hybrid v4 configs. Scenarios: narrow_hallway, narrow_doorway (impossibility probe),
frontal_approach, pedestrian_obstruction.
Comparisons, paired by (variant, scenario, seed):
1. on vs off: S/C/T counts; S->T and T->S flips; new collisions.
2. on vs on_nodwell: rocking = direction_changes per episode (mean, max, episodes with >= 4 changes); S/C/T.
Default reading:
- Hysteresis works if no 'on' episode has >= 4 direction changes and 'on' has no more S->T flips than on_nodwell.
- Reverse harms a variant if (S->T flips) > (T->S flips) or collisions rise vs off; reported as-is, not tuned away.
- Doorway probe: success expected 0 in all arms; only collisions and rocking are read there.
