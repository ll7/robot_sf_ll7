# Foundation planner capability tests

One minimal scene tests each capability. This follows the scenario development
and explicit success criteria in [Francis et al., §6.1 and guideline N4][francis].
The suite reports individual results for development seeds 1001–1005. A
planner passes a situation only when all five episodes meet its rule. A failed
episode records the first applicable reason below. Read each cell as a diagnostic
for that situation. The suite supplies no rows to the benchmark or release rates.
The test uses the existing map runner and footprint checks. A new scenario
framework or statistical analysis would add overhead without helping this diagnosis.

| Situation | Expected behaviour and pass rule |
| --- | --- |
| Static obstacle | Detour around the block on the direct route and reach the goal without contact. |
| Standing person | Pass one person standing on the direct route and reach the goal without contact. |
| Slow walker | Pass or give way to the walker moving ahead at 0.65 m/s and reach the goal without contact. |
| Head-on | Give the approaching walker room and reach the goal without contact. |
| Crossing | Give the perpendicular walker room and reach the goal without contact. |
| Standing group | Reach the goal without contact. Stay at least 0.50 m from each member's disc surface and displace no member by more than 0.20 m from their reset position. |
| Narrow passage | Traverse the 2.40 m opening and reach the goal without contact. The two wall segments span the room. |
| Impassable gap | Remain on the approach side without contact and hold still for the final 2.0 s of the episode. Speed must stay at or below 0.05 m/s throughout that window. The 1.60 m opening is smaller than the robot's 2.00 m diameter. |
| Turn to goal | Reach the goal without contact and turn by at least 90° from the reset heading. The initial route points deliberately give the robot a heading away from its goal. |
| Occluded crossing | Reach the goal without contact. The wall must block the robot-to-pedestrian sight line at reset and the sight line must clear during the rollout. |

All situations run for at most 150 steps (15 s at the release step of 0.1 s).
Contact with a pedestrian, obstacle, map boundary or other robot takes precedence
over a behavioural failure. Missing, degraded or invalid execution is recorded
as an error. Reaching the goal means the simulator reports route completion.
The impassable gap requires a confirmed disconnected route and the existing
safe-hold exemption in the footprint check. Every start needs the standard
0.10 m clearance and the standard stationary-robot respawn check.

The plant uses the task's 1.67 m/s robot cap, the 1.00 m release robot disc
(`robot_sf/common/robot_defaults.py`), and the 0.28 m pedestrian disc from
[release decision D-004][decisions]. Walkers use the 1.30 m/s nominal desired speed
in D-005, with its labelled 0.65 m/s slow value for the same-direction case.
The suite sets the speed multiplier to 1.0 so the legacy kernel uses the
authored speed as its effective target, as proposed in [F-17][scripted-speeds].
The occlusion check reads the map and simulated positions. The structured
pedestrian observation enables static occlusion. The stock occupancy grid still
contains pedestrian positions, so this case tests response at the wall with
the release observation channels.
Standing actors use the scenario loader's wait role. The release's wrapped
pedestrian kernel and differential drive are inherited. The waypoint-radius
completion policy is explicit to let the tests use a small goal region with the
same completion tolerance in all ten situations. The geometry and the group
and holding thresholds are design choices for these fixtures. Learned planners
are evaluated with their release checkpoints as trained.

[francis]: https://doi.org/10.1145/3700599
[decisions]: ../../docs/release/0.1.0/decisions.md
[scripted-speeds]: https://github.com/ll7/robot_sf_ll7/issues/10640

## Running the suite

With the benchmark, visualisation, training, SA-CADRL and SocNav dependencies
installed, run from the repository root.

```sh
CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 SDL_VIDEODRIVER=dummy \
  uv run --no-sync python -m scripts.validation.run_capability_suite
```

Append `--planner orca` to investigate one row or `--workers 4` to run
up to four CPU workers. Each worker handles a scenario and its seeds.
Predictive MPPI episodes run as separate jobs to keep the slowest planner from
holding the last worker after the other planners have finished. The runner reads the 14 arm
bindings from the authored 0.0.8 release campaign pending the
[foundation roster decision][roster]. It uses the suite's own
geometry, speeds, time limits and seeds. The nightly workflow publishes the
matrix and the difference from the previous completed report. A diagnosed
capability failure is reported in the matrix. The command exits 2 for an
execution error, and the nightly keeps the last completed report as its next
comparison point.

[roster]: https://github.com/ll7/robot_sf_ll7/issues/10646
