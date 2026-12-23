# Fault sheet for repeatable LiDAR scans

**Requirement.** A seeded reset must replay noisy scans even when another
environment runs between scans. People, routes and goals must keep their draws.

**Cause — proven for fixed ranges.** With 10,000 unit ranges and default noise,
repeating the Python seed did not repeat the scan. The prediction was that
adding only a seed inside Numba would restore equality. Repeating the entire
probe with that change gave equal arrays. The compiled function drew from
Numba's own stream. Moving pedestrians cannot explain a difference on fixed
ranges.

**Repair.** Each scanner's occupancy owns a NumPy generator. Construction and
seeded reset derive it from the environment seed and scanner index in a separate
seed sequence branch. A reset without a seed continues the stream. Neither
shared settings nor the crowd generator supply random draws. Direct calls to
`range_postprocessing` without a generator keep their previous behavior.
Drawing or recording a frame scans once more. That scan restores the stream
afterwards, so an episode sees the same noise with and without a picture.

## Practice

Adopt [Gymnasium's reset rule](https://gymnasium.farama.org/api/env/#gymnasium.Env.reset)
and NumPy's independent seed sequences, checked in the installed Gymnasium
source and Numba's `TestRandomGenerators` tests.

Skip global reseeding because it would couple environments running on one thread.

## Checks

The scanner tests compare reset observations and interleaved scans, isolate
noise on equal ranges, exercise two threaded vector workers and check exact
clipping with noise off.

**Planner impact — likely explained by the inputs.** The ten main planners
read goal or SocNav observations. A change to shared random draws could still
move a person or a goal. To check that possibility, the prediction before
replay was exact equality at every step. The two runs used the main 0.2.0
matrix, its overrides, planner files and scheduled horizons, development seed
1001, and the low-density head-on corridor and doorway. Only the scanner
change separated the two runs from base `dcf08c4fa`.

| Planner | Corridor steps | Doorway steps |
| --- | ---: | ---: |
| Prediction planner | 235 | 114 |
| Goal | 194 | 83 |
| Social force | 197 | 99 |
| ORCA | 192 | 84 |
| SocNav sampling | 207 | 86 |
| SA-CADRL | 192 | 80 |
| Hybrid static escape | 209 | 101 |
| Hybrid continuous escape | 209 | 101 |
| Predictive CEM | 238 | 150 |
| Risk DWA | 200 | 89 |

All 3,060 ordered step comparisons matched exactly. Each comparison covered
robot pose, goal and pedestrian positions before and after the step, the
action, reward and both end flags. Equal lengths also rule out early stopping
on just one side. This check covers the two scenes above. It does not establish
equality on every map or for a policy that consumes noisy ranges.
