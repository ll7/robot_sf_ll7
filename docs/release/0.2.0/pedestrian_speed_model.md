# Pedestrian speed values for 0.2.0

In release 0.0.8 one number did two jobs for each pedestrian. The simulator
multiplied the spawn speed by 1.3 (`max_speed_multiplier`, an inherited
PySocialForce default) and used the result both as the speed the pedestrian
tries to walk at and as its hard speed limit. A crowd pedestrian spawned at
0.5 m/s therefore walked at 0.65 m/s, and a scripted pedestrian authored at
0.3 m/s walked at 0.39 m/s. The 0.2.0 model keeps three separate values for
every pedestrian ([#10526](https://github.com/ll7/robot_sf_ll7/issues/10526)):

- the **desired speed** v0, which the goal force steers toward;
- the **speed cap** v_max, which only limits the velocity that the forces produce;
- the **initial speed**, the walking speed at the start of an episode.

The foundation wall profile selects this model
(`simulation_config.obstacle_force_law: moussaid_2009_nearest_v1`, see
`docs/dev/foundation_wall_profile.md`). The model can also be selected on its own
with `simulation_config.pedestrian_speed_model: foundation_v0_cap_v1`. The
frozen 0.0.8 matrix keeps `legacy_spawn_coupled_v1`, the default, and replays
the recorded trajectories (`tests/sim/test_pedestrian_speed_model_0_2_0.py::test_frozen_0_0_8_release_replays_recorded_trajectories`).

| Value | 0.2.0 | Frozen 0.0.8 | Source |
| --- | --- | --- | --- |
| Desired speed of an ordinary walker | 1.3 m/s, the same for everyone (main arm) | 1.3 x spawn speed = 0.65 m/s | [Author decision, 2026-12-07](https://github.com/ll7/robot_sf_ll7/issues/10526#issuecomment-7486258337). The 2009 wall pair uses the same constant 1.3 m/s (Moussaïd et al. 2009, p. 2757, as cited in `docs/dev/foundation_wall_profile.md`). |
| Desired speed of a scripted actor with `speed_m_s` | the authored `speed_m_s` | 1.3 x `speed_m_s` | [Author decision, 2026-12-07](https://github.com/ll7/robot_sf_ll7/issues/10640). |
| Speed cap | 1.3 x the pedestrian's own desired speed | equal to the desired speed | "Speeds were limited to v_α^max = 1.3 v_α^0" (Helbing and Molnár 1995, Sec. IV; checked in arXiv cond-mat/9805244v1, p. 7). The cap acts through Eqs. (11)–(12) of that paper. |
| Initial speed | the desired speed, toward the first target; 0 for waiting actors | 0.5 m/s toward the goal (crowd); `speed_m_s` or 0.5 m/s (scripted) | [Author decision, 2026-12-07](https://github.com/ll7/robot_sf_ll7/issues/10526#issuecomment-7486258337). |
| Spread arm (selected, not default) | one draw per pedestrian from N(1.30, 0.20) m/s, clipped to [0.8, 1.8] m/s | none | [Author decision, 2026-12-07](https://github.com/ll7/robot_sf_ll7/issues/10526#issuecomment-7486258337). The clipping bounds have no literature source; they are the author's choice. |

A separate cap lets a pedestrian who was slowed down catch up a little faster
than its desired speed, and lets other forces push it up to the cap. In 0.0.8 a
pedestrian could never exceed its desired speed.

**Waiting actors.** An actor with role `wait`, with a start delay, or without a
goal and trajectory (including the robot-relative roles `follow`, `lead`,
`accompany`, `join` and `leave` when they have neither) starts at rest. Generated
walkers start at their desired speed along their spawn heading. Scripted walkers
start at their desired speed toward their goal or first active waypoint. They
skip coincident starting waypoints when those waypoints have no wait or hold,
and start at rest if there is no distinct target or the starting waypoint has a
wait or hold. The episode records the magnitude of the initialized velocity.

**Spread arm.** Select it with `simulation_config.pedestrian_speed_arm: spread_normal_v1`.
Every pedestrian row draws once from the named stream
`pedestrian_desired_speed_spread_v1`, which is derived from the episode's
desired-speed seed and consumes no other random stream. Authored speeds still
override the draw. For scenarios certified in both arms, starts, goals and the
robot start are identical for the same seed. Generated starts keep their clearance from the
robot with the nominal cap 1.3 x 1.3 = 1.69 m/s in both arms, so a fast draw
cannot move a generated start. Each episode's `effective_physics.pedestrian_speed_model.foundation_speed_record`
stores every row's desired speed, cap, initial speed, source and spread draw.

**Authored starts are never moved
([#10644](https://github.com/ll7/robot_sf_ll7/issues/10644)).** Under this model a
scenario fails at load when an authored start is closer to any possible robot
start than robot radius + pedestrian radius + 0.1 m + 1 s at the upper bound on
the actor's cap. Load and reset use the same seed-independent bound. It is the
actor's exact cap for authored or uniform speeds, 2.34 m/s for an unpinned
spread-arm actor, or 3.90 m/s when the configured population sampler clips
desired speeds at 3.0 m/s.
The error names the scenario and the actor. The 0.0.8 reset guard kept that
reserve by moving the actor, which silently changed the scenario. Generated
starts keep the 0.0.8 behaviour: the reset guard still moves them.

**Changed from 0.0.8.** `max_speed_multiplier` (`peds_speed_mult`) no longer
derives a desired speed or a cap under the foundation model. It survives only in
the frozen 0.0.8 path. Scripted speeds in the release scenarios therefore change:
the two slow actors walk at their authored 0.3 m/s instead of 0.39 m/s, the
overtaking actor at 0.8 m/s instead of 1.04 m/s, and the double-bottleneck
actors at 0.7 m/s instead of 0.91 m/s, until the 0.2.0 scenario matrix sets the
values the author decided.
