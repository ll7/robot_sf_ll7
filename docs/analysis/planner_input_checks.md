# Planner input regression checks

22 December 2026. The comparison starts at `107a7f4bb`. The input tests in `5f7b0e7e6` reproduced twelve discrepancies with `--runxfail`. One belongs to the separate ORCA wall change. The tests use simulator segments, body radii and native drive commands as references. Arrival counts play no part in choosing a correction.

## What changed

| Change | Fault and independent check | Correction |
| --- | --- | --- |
| Sampling | In 24 of 96 straight placements the old lower bound protruded more than a cell diagonal. The recorded maximum on real maps was 51.08 cm. | The bounded sampler specifies a footprint sweep against the grid. Measure from each pose to the nearest occupied square. Keep its threshold, off-grid rejection and discrete escape rule. |
| CEM proposal | The outer scorer had the drive and map. The initial proposal saw infinite room and predicted 16.7 cm in one tick from rest. | Bind the prediction adapter after resolving its body size. The test checks line clearance and 0.5 cm of travel at 1 m/s² for 0.1 s on every placement. |
| People | The shared producer used the old 35 cm radius and tested circles at cell corners. This displaced a symmetric body 10 cm along each axis and could add or miss occupied space. | Select the configured body radius and cell centres together before generating both channels. Test the radius before quantization and the centroid afterwards. |
| Hybrid scores | Each variant credited up to 9 cm of nonexistent room in the straight passages, while the independent collision bracket passed. | Measure centre-to-segment distance on the bound map. The scoring and clearance terms still apply their own margins. Keep the grid lookup for frozen replay and grid-only input. |
| Oblique walls | Rounding both ends before drawing could fill squares that the segment missed. The 28.3415 cm intrusion exceeded a 20 cm cell diagonal by 0.0572 cm. | Trace the intervals between grid crossings for both square-distance readers. Test the original platform pose for both readers. |
| Reversal | Changing from +0.10 to −0.05 m/s gave 0.3333 cm instead of 0.2500 cm. The 1 cm position allowance for people and exact walls does not apply to a drive equation. | Use the runner's two-phase acceleration conversion for native, prediction and sampling rollouts. Check the first step against the real drive. The symmetric batch implementation already agrees. |
| Slow commands | A person-free scene removed the 0.167 and 0.334 m/s choices. At 0.36 m from the goal the standalone prediction planner could stay at rest. | Include the existing near-field speed ratios in both bound prediction lattices. Keep the heading choices and the risk cap conditional. Check the straight candidates directly. |
| CEM terminal heading | For identical trajectories ending 5 cm either side of the centre, costs differed by 1.6 after removing progress. A position-only goal requires no turn once reached. | Treat heading as satisfied inside the existing stop circle in both scalar and batched scores. Keep progress, collision checks and all weights. Test both costs and drive both predictive planners into the 20 cm circle from rest. |

## Pedestrian grid consumers

The release grid has static, pedestrian and combined layers. The combined layer is the union. Changing a person cell under an occupied wall can leave the combined layer unchanged.

* Social force checks people when validating reverse motion. ORCA reads combined occupancy for heading and motion probes. Its solver's wall implementation is unchanged.
* Prediction reads the pedestrian cost for both action and sequence search. CEM uses that proposal and scores the combined layer plus half the people layer. A changed people-only sample contributes 1.5 before weighting. Their trained forecast network reads structured rows. The tensor schema and weights stay the same.
* The goal policy and the released GA3C-CADRL network use no pedestrian raster. Bounded sampling uses the wall layer and pedestrian discs. The two hybrid scores and bound risk-DWA use continuous walls and structured people. No change to their people inputs is intended.

Outside the ten-policy roster, direct users of the combined channel include grid route, safety barrier, DWA, social MPPI and social NMPC. SIPP scores combined and pedestrian cells. The legacy and upstream sampling paths and the SA-CADRL heuristic use the shared occupancy heading search. The risk-DWA grid fallback uses combined occupancy. TEB and other static-channel readers can fall back to combined occupancy if the wall layer is absent. Wrappers inherit the inputs of the planner they call. Guarded PPO also shares the native reversal calculation.

Grid-based PPO, guarded PPO and SAC checkpoints retain their existing layout. This includes grid inputs to `GridSocNavExtractor`, its asymmetric policy and pinned actor. The separate comparison PPO producer uses the v2 radius with its training alignment and `GridSocNavWallExtractor`. Changing an existing network's raster requires matching the producer in training and evaluation, recording a new input version and retraining or validating the checkpoint before switching. The ORCA residual training contract also declares grid input. The structured forecast and GA3C models need no input conversion. A change to the trajectories used for training is a separate reason to regenerate data and validate a new model.

## Paired development runs

The measurements cover 1,860 short runs and 23,875 decisions. Each row compares 30 starts in each geometry. The starts 1001 through 1030 draw a centreline goal distance uniformly from 0.32 to 0.42 m. The robot starts at rest. The empty passage is 1.22 m wide. The other scene faces 40 degrees in world coordinates with a 1.80 m opening halfway to the goal and a stationary person 0.50 m back and 1.20 m left of its centre. These are short terminal approaches. The stopping condition is entry into the 0.20 m circle or 20 native steps of 0.10 s. Entry does not require the entire body to clear the doorway.

Each cell shows arrivals out of 30 and mean milliseconds per decision before → after. Times cover the policy call, including any lazy initialization, and exclude grid construction, the environment step and policy construction. Local concurrent work adds timing noise. The [aggregate records](planner_input_runs.csv) include total decisions, mean final distance, source revision and SHA-256 over the ordered little-endian float64 commands, poses and realized velocities.

| Change | Policy | Passage | Doorway |
| --- | --- | --- | --- |
| Square distance | Sampling | 29 → 30, 51.48 → 44.05 ms | 30 → 30, 50.79 → 41.35 ms |
| Proposal | CEM | 0 → 0, 331.27 → 358.32 ms | 10 → 0, 489.75 → 504.30 ms |
| People | Social force | 30 → 30, 1.26 → 0.84 ms | 30 → 30, 1.16 → 0.96 ms |
| People | ORCA | 0 → 0, 1.68 → 1.40 ms | 30 → 30, 6.16 → 5.79 ms |
| People | Prediction | 0 → 0, 98.19 → 95.51 ms | 0 → 0, 169.41 → 166.15 ms |
| People | CEM | 0 → 0, 358.32 → 360.49 ms | 0 → 0, 504.30 → 521.18 ms |
| Wall score | Hybrid | 30 → 30, 74.59 → 87.82 ms | 30 → 30, 97.65 → 118.93 ms |
| Wall score | Continuous hybrid | 30 → 30, 57.97 → 68.35 ms | 30 → 30, 105.29 → 119.63 ms |
| Crossings | Social force | 30 → 30, 0.84 → 0.85 ms | 30 → 30, 0.96 → 1.10 ms |
| Crossings | Sampling | 30 → 30, 52.69 → 49.56 ms | 30 → 30, 52.20 → 51.88 ms |
| Reversal | Social force | 30 → 30, 0.85 → 1.01 ms | 30 → 30, 1.10 → 1.10 ms |
| Reversal | Sampling | 30 → 30, 49.56 → 53.06 ms | 30 → 30, 51.88 → 60.31 ms |
| Reversal | Prediction | 0 → 0, 95.51 → 90.50 ms | 0 → 0, 166.15 → 162.14 ms |
| Reversal | CEM | 0 → 0, 360.49 → 370.91 ms | 0 → 0, 521.18 → 502.27 ms |
| Slow speeds | Prediction | 0 → 30, 90.50 → 116.06 ms | 0 → 0, 162.14 → 138.85 ms |
| Slow speeds | CEM | 0 → 0, 370.91 → 398.74 ms | 0 → 0, 502.27 → 484.08 ms |
| Goal bearing | CEM | 0 → 30, 398.74 → 400.52 ms | 0 → 0, 484.08 → 481.76 ms |
| Control | Goal | 30 → 30, 0.05 → 0.04 ms | 30 → 30, 0.05 → 0.03 ms |
| Control | Risk-DWA | 0 → 0, 47.43 → 39.75 ms | 0 → 0, 63.46 → 55.90 ms |
| Control | GA3C-CADRL | 30 → 30, 84.42 → 74.00 ms | 30 → 30, 84.56 → 83.16 ms |

## Additional checks and limits

Both predictive planners entered the circle on all four original 4 m empty passages at widths 0.90, 1.22, 1.80 and 2.50 m. Prediction took 59, 61, 62 and 63 ticks. CEM took 66 in each. The two-second doorway probe still ended outside tolerance for both. The CEM proposal correction cost ten doorway arrivals in this probe. No result was used to choose a parameter, revert a correction or alter a safety check.

Across 20 live decisions for every policy on each of the corridor, station platform and overtaking maps, all 600 observations passed the drive, body, visibility and goal checks. The largest nearest-wall intrusion was 27.39 cm for sampling and 26.79 cm for social force. Both hybrid distance errors were below 0.001 cm. ORCA wall distances remain outside the limit. The predictor used the registered checkpoint without fallback.

The three control policies matched all command and motion digests across 180 paired approaches. Their 180 live decisions also matched the original recording on every common field except the intentionally corrected grid radii. Both hybrid traces happened to match on these approaches despite the score correction. The grid and reversal changes also left the measured approach traces unchanged at their respective steps. These checks cover the sampled inputs, not every possible action or map.

A separate reverse probe now distinguishes a 10 cm front gap from a blocked front. At the original gap a forward arc travels at most 5.6 cm and ties a clear reverse arc. The sampler still selects forward on ties. With the wall at the body surface the same test requires reverse within the plant cap.

The scenario loader's verified 0.0.8 marker selects the original planner inputs. A spot check with the pinned plant and six affected adapters matched the baseline commands, sampled clearances and predictive candidate lists on the same synthetic scene. This was not a replay of the archived campaign. No models were retrained.

## Reproduction

Run `python -m pytest -q tests/planner/test_release_planner_inputs.py` in the project environment. The only expected failure is the existing ORCA wall test. For paired measurements run `python -m tests.planner.measure_planner_inputs` with optional planner keys. Use the same test and measurement files with the runtime sources from each listed revision, the release manifests and the registered 20-step forecast model. Run on CPU with one numerical thread. The table reuses the most recent unchanged input for each policy. The final CEM timing precedes extraction of the identical scalar and batch heading rule into a shared helper.
