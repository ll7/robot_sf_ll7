# GA3C-CADRL (SA-CADRL) checkpoint

Purpose: Provide the pretrained GA3C-CADRL/SA-CADRL policy checkpoint used by the
`SACADRLPlannerAdapter` integration for benchmark-ready baselines.

## Contents
- `IROS18/network_01900000.data-00000-of-00001`
- `IROS18/network_01900000.index`
- `IROS18/network_01900000.meta`

## Provenance
Source repository: `gym-collision-avoidance` (MIT ACL)
Path in source repo:
`gym_collision_avoidance/envs/policies/GA3C_CADRL/checkpoints/IROS18/`

The upstream README states this checkpoint corresponds to the SA-CADRL policy
(referred to as CADRL in that repo).

## License
See `LICENSE` in this folder (MIT License from the upstream repository).

## Other-agent order

To feed the closest agent last, as in Everett, Chen and How (IROS 2018,
Section III-B, Figure 2), set this in the `sacadrl` algorithm configuration.

```yaml
sacadrl_sorting_method: closest_last
```

Robot SF defaults to `closest_first` for compatibility. Both modes retain the
nearest `sacadrl_max_other_agents` pedestrians by surface distance. The option
changes the order of those rows in the recurrent input, with zero padding
after the active rows. Equal distances use ascending lateral position in the
goal frame. Changing the order can change the selected action.
