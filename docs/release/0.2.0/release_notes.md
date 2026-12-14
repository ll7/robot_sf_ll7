# Robot SF 0.2.0 release notes

Robot SF 0.2.0 is a code release. It contains the simulator, robot model, scenario
matrix, campaign configurations, metrics and training code for the 0.2.0 benchmark.

**Benchmark results are not part of this release.** They will follow as a separate data
release once the 0.2.0 campaigns have run and been checked. This release makes no claim
about how any planner performs.

## What changed since 0.0.7

- **Simulator and pedestrian model.** Pedestrians have separate desired, maximum and
  initial speeds. A new wall and contact profile measures wall forces from the nearest
  wall point and stops pedestrians from overlapping one another. Pedestrians anticipate the robot's motion and keep clear of a robot that
  has stopped. Planners see pedestrians within 10 m in all directions, with walls and
  nearer pedestrians blocking the view.
- **Robot model.** The robot is a 0.35 m disc with separate acceleration and braking
  limits. It may reverse at up to 0.50 m/s. Planners read the robot's size and speed cap
  from the simulated world.
- **Benchmark matrix and campaigns.** The 0.2.0 matrix keeps the 0.0.8 scenarios and adds
  new ones, including width-scaled doorway, bottleneck and hallway cells; the main
  campaign covers 10 planners on 57 scenarios. Its impassable doorway accounts for
  300 episodes, one per planner and seed. Campaigns stream results, resume after
  an interruption and can store a compressed trajectory for every episode.
- **Metrics.** Comfort events count only the force from the robot to pedestrians. Each
  campaign row reports how the first pedestrian contact happened.
- **Training.** PPO can be retrained on the 0.2.0 world, with an opt-in reward for the
  force the robot applies to pedestrians. The 0.2.0 campaigns leave out models trained for
  another world: PPO and guarded PPO with their old weights do not run, and the two
  predictive planners forecast pedestrians with a predictor retrained on the 0.2.0 world.
  Retrained PPO comes as separate campaigns.
- **Fixes.** Scenario validation, checkpoint staging and campaign resume were repaired
  for the 0.2.0 campaigns, along with many smaller fixes.

The 0.1.x line was prepared but never released; 0.2.0 replaces it. The full list with
pull request numbers is in the `0.2.0` section of `CHANGELOG.md`.

## Install

```bash
pip install "git+https://github.com/ll7/robot_sf_ll7@0.2.0"
```

No package is published to PyPI or TestPyPI with this release.
