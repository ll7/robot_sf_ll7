# Norm-based scenario set 0.2.0 (sidewalk micromobility)

Status: design, written on 2026-12-11 before any episode of these cells. The maintainer
reviews this design in the pull request and may correct it. Every existing 0.2.0 scenario
stays unchanged; this set is added beside the release matrix
(`configs/scenarios/classic_interactions_francis2023_release_v0_2_0.yaml`).

**Object.** A delivery robot drives along a footway and meets pedestrians in passages whose
widths come from published passage norms. The robot is a disc of 0.70 m diameter (radius
0.35 m). Each cell (one map with its robot route and its scripted pedestrians) belongs to
one *type*, and each type is tied to one norm width before any outcome is seen.

## 1. Provenance of the existing roster

**Question.** Does the literature behind the 0.2.0 roster prescribe only the functional
principle of a scenario (interaction type, roles, intended behaviour) or also its exact
geometry (widths, lengths)?

**Francis et al. 2023** (Francis, Pérez-D'Arpino et al., *Principles and Guidelines for
Evaluating Social Robot Navigation Algorithms*, arXiv:2306.16740v4; bib key
`Francis.Perez-DArpino.ea2023PrinciplesGuidelinesEvaluatingSocialRobot`). Read from the
arXiv PDF. The paper prescribes the functional principle only:

- Scenario card for Frontal Approach (Table II, p. 18): geometric layout "A space wide enough
  for the robot and human can pass each other"; labelling criterion "Sufficient clearance
  exists for robot and human to pass each other". No width is given.
- Scenario definition guidance (Sec. VI-A, p. 20): "The important features of the environment
  should be noted; features that can vary should also be noted so the scenario is not
  overspecified."
- Table III (p. 20) lists every scenario by physical environment, geometric layout
  ("Passable Space", "Room & Door", "Intersection", "Corner"), robot role, robot task, human
  behaviour and ideal outcome. It carries no dimension.
- Fig. 7 (p. 22) draws the layouts and adds: "the actual scenario card definition should be
  flexible enough to capture a range of behaviors."

**Classic interactions** (`configs/scenarios/archetypes/classic_*.yaml`, composed in
`configs/scenarios/classic_interactions.yaml`). These archetypes cite no external source for
their layout; their metadata records authoring and a plausibility check, and the density
band 0.02 / 0.05 / 0.08 pedestrians per m² of spawnable area is a repository convention
(header of `classic_head_on_corridor.yaml`).

**Consequence.** Every passage width in the current maps is our own authoring choice: the
inherited openings (doorway 3.30 m, bottleneck neck 4.31 m, narrow hallway 4.00 m, room and
elevator doors 4.00 m and 4.80 m), the width-scaled openings of #10722 (1.96 m, 2.97 m,
2.66 m; they preserve the 0.0.8 joint width, `docs/scenario_matrix_v0_2_0.md`), the
`francis2023_narrow_doorway` probe widths (2.20 m, 2.80 m, 3.60 m, #9348/#9728) and the
0.2.0 additions (2.4 m and 4.8 m pillar gaps, the 28 m plaza). None of them is a norm or a
measured passage. This set replaces that choice with published passage norms.

## 2. Types, norms and densities

Each type is tied to one norm by type. The widths are fixed here, before any outcome.

| Type | Interaction | Norm width (m) | Source (clause, page) |
| --- | --- | ---: | --- |
| F180 footway | oncoming; same direction | 1.80 | Clear walking width for two people passing (Begegnungsfall). The EFA 2002 (FGSV Nr. 288) states it; the EFA text could not be read, so the citable clause is RASt 06, Ziffer 6.1.6.1, as quoted in DVR, *Sichere Gehwege planen* (2020): "Regelbreiten ... für den Seitenraum einer Straße (nach RASt, S. 29 Bild 20)": 0.50 + **1.80** + 0.20 m. Secondary source. |
| F250 footway | oncoming; same direction | 2.50 | Total side-space width 0.50 + 1.80 + 0.20 m. RASt 06, Ziffer 6.1.6.1: "Wie im Bild 70 dargestellt ergibt sich daraus im Regelfall eine Seitenraumbreite von 2,50 m" (Gerlach, Uni Wuppertal, who adds that the EFA states the same 2.50 m). Secondary source; the two secondary sources disagree on the RASt figure number (Bild 20 / Bild 70). |
| O122 obstacle narrowing | oncoming | 1.22 | U.S. Access Board, PROWAG final rule, 36 CFR part 1190 (88 FR 53604, 8 Aug 2023), **R302.2** Continuous Clear Width, 88 FR 53655: "the continuous clear width of pedestrian access routes shall be 48 inches (1220 mm) minimum". |
| O100 obstacle narrowing | oncoming | 1.00 | DfT, *Inclusive Mobility* (Dec 2021), Sec. 4.2 Width and height clearance, p. 28: "Where there is an obstacle ... the absolute minimum width should be 1000mm, but the maximum length of such a restricted space should be 6 metres." |
| D090 building door | oncoming (people leave the building) | 0.90 | DIN 18040-1:2010-10, 4.3.3.2 Maßliche Anforderungen, which points to Tabelle 1, line 1 (p. 11): door passage, all doors, "lichte Breite ≥ 90" cm. Read in the reproduction annexed to the Bavarian building ministry's *Planungsgrundlagen des barrierefreien Bauens*. |

Two notes on the sources. The PROWAG width clause of the 2023 final rule is R302.2; the
earlier proposal had it as R302.3, which in the final rule is Passing Spaces. The request
names the EFA for 1.80 m and 2.50 m, but the EFA 2002 text itself could not be read, so both
widths are cited through RASt 06 as secondary sources. A source list kept outside this
repository was not used; every row above was checked against the source named in it.

**Free width.** The passage width minus the robot diameter (0.70 m) leaves 1.10, 1.80, 0.52,
0.30 and 0.20 m. With one pedestrian (0.56 m diameter, the 0.2.0 pedestrian radius 0.28 m)
in the passage the joint free width is 0.54, 1.24, -0.04, -0.26 and -0.36 m: robot and
pedestrian can pass side by side only on the two footways; at the obstacle and the door one
of them must wait. The door leaves 0.10 m on each side of the robot even without a
pedestrian. That cell is expected to be hard; this is allowed.

**Densities.** Three levels per type: 1, 2 and 3 scripted pedestrians (`_1`, `_2`, `_3`).
They come from the comparable 0.2.0 passage cells, the width-scaled doorway band of #10722
(`classic_doorway_{low,medium,high}_scaled_v1`), which uses one, two and three scripted
walkers in a single passage. The set follows that band instead of the route-crowd density band
(0.02 / 0.05 / 0.08 per m²) because a scripted walker makes the encounter repeatable
across seeds and planners, which the role checks of the release matrix need. The
pedestrians walk in single file on one lane at 1.30 m/s, the 0.2.0 desired speed
(`desired_speed_mean` of `_main`); no new speed value is introduced.

Cells: F180 and F250 each in two flows (oncoming, same direction), O122, O100 and D090 in
one flow, each at three densities: (2 x 2 + 3) x 3 = **21 cells**.

| Cell name | Type | Width (m) | Flow | Pedestrians |
| --- | --- | ---: | --- | ---: |
| `norm_footway_1p80m__oncoming_{1,2,3}` | F180 | 1.80 | oncoming | 1/2/3 |
| `norm_footway_1p80m__same_direction_{1,2,3}` | F180 | 1.80 | same direction | 1/2/3 |
| `norm_footway_2p50m__oncoming_{1,2,3}` | F250 | 2.50 | oncoming | 1/2/3 |
| `norm_footway_2p50m__same_direction_{1,2,3}` | F250 | 2.50 | same direction | 1/2/3 |
| `norm_footway_obstacle_1p22m__oncoming_{1,2,3}` | O122 | 1.22 | oncoming | 1/2/3 |
| `norm_footway_obstacle_1p00m__oncoming_{1,2,3}` | O100 | 1.00 | oncoming | 1/2/3 |
| `norm_building_door_0p90m__oncoming_{1,2,3}` | D090 | 0.90 | oncoming | 1/2/3 |

## 3. Templates

Two candidates were checked.

- **Hard-scenario search templates.** The repository holds no parametric hallway or doorway
  template from the hard-scenario search: the SCENSEARCH cells of the release matrix
  (`issue_10673_corridor8m_*`, `issue_10673_plaza28m_*`) are committed SVG files without a
  generator, and `robot_sf/adversarial/feasibility_first.py` ranks candidates but draws no
  geometry (searched for `SCENSEARCH`, `hallway`, `doorway` and template names in `robot_sf/`
  and `scripts/`).
- **Open PR #10778 (NORM-WIDTH arm).** `robot_sf/benchmark/scenario/norm_width_cells.py`
  derives `*_norm180_v1` and `*_norm122_v1` from the seven width-scaled cells by moving the
  two passage walls of a parent map; its tests measure the narrowest start-to-goal passage by
  bisection on a disc radius and check that the committed files are the generator's
  byte-exact output.

**Choice: the generator pattern of #10778, with parametric templates instead of parent maps.**
#10778 is the only existing generator, and its two checks (byte-exact generated files and
the measured narrowest passage) are what this set needs. Its derivation from parent maps
does not fit: those parents carry our own authored widths and layouts (Section 1), the norm
set needs flows and widths they lack (same direction, 2.50 m, 1.00 m, a door), and #10778 is
not merged, so importing it would make this PR depend on it. The new module
`robot_sf/benchmark/scenario/norm_set_cells.py` therefore draws three templates from
parameters (footway, footway with a side obstacle, footway into a building door) and reuses
#10778's conventions: generated files are never edited by hand, the robot keeps the 0.10 m
start and goal sampling margin (`SPAWN_CLEARANCE_MARGIN_M`) to every wall, and a test measures
the narrowest passage with the same bisection.

**Template geometry** (map frame in metres, x along the footway; walls 1 m thick around the
map):

- *Footway F(w).* Map 34 m x (w + 2) m; the walkable strip is y in [1, 1 + w], x in [1, 33].
  Robot spawn zone x in [4, 5], goal zone x in [28, 29], both 0.90 m across, centred on the
  strip. Robot route straight along the centreline, 24.0 m from zone centre to zone centre.
  Pedestrian lane at 0.38 m from the y = 1 wall (body 0.10 m off the wall).
  - Oncoming: pedestrians start beyond the goal zone at x = 30, 31, 32 (start delays 0, 1, 2 s)
    and walk to x = 7.5, 8.5, 9.5, ahead of the spawn zone, so that a robot standing at
    its spawn does not block them (gate G1). Since 2026-12-22 they go on from there past the
    spawn zone to x = 1.3, 2.05, 2.8 (see "Correction of the walkers' ends").
  - Same direction: pedestrians start ahead of the robot at x = 7.5, 9.8, 12.1 and walk to
    x = 30.5, 31.5, 32.5 respectively, beyond the goal zone. The robot (up to 1.67 m/s) can overtake
    or follow.
- *Footway with obstacle O(w).* F(1.80) plus a box obstacle on the wall opposite the
  pedestrian lane, x in [15.5, 17.5] (2.0 m long, within the 6 m limit of Inclusive Mobility),
  leaving clear width w to the lane-side wall. The robot route bends into the middle of the
  gap (waypoints at x = 13.5 and 19.5), so the route keeps a clearance margin of w/2 - 0.35 m
  (0.26 m and 0.15 m). Pedestrians as in the oncoming footway.
- *Building door D(w).* The footway F(1.80) runs from x = 1 to a 0.20 m wall at
  x in [16.4, 16.6]; behind it lies a lobby 4.0 m across (y in [1, 5]) up to x = 33. The door
  is the opening y in [1.9 - w/2, 1.9 + w/2] in that wall, on the robot route. Pedestrians
  start in the lobby at y = 3.5, x = 30, 31, 32 (delays 0, 1, 2 s), walk straight through
  the door centre (waypoints x = 18 and 15.5 on the centreline) and then along the footway lane
  to x = 7.5, 8.5, 9.5.

The 1.80 m strip, the lane offset, the obstacle length, the wall thickness, the lobby size and
the pedestrian start positions are authoring choices of this design; only the passage widths
come from the norms.

**Horizon.** 400 steps (40 s) for every cell, the horizon of the comparable
`francis2023_narrow_hallway_scaled_v1` (23 m route). The release rule (horizon at least
1.5 x the free driving time at 1.67 m/s, `docs/scenario_matrix_v0_2_0.md` "Horizons") needs
at least 216 steps, both for the 24.0 m straight route and for the bent obstacle route
(24.02 m).

**Per-cell settings** equal the release passage cells: `goal_zone_entry_v1`,
`social_force_kernel_version: wrapped_v2`, `robot_goal_sampling_policy:
footprint_clearance_v1`, `ped_density: 0.0`, `ped_radius: 0.28`, `authored_pose_check:
fail_closed_v1`, wall law `moussaid_2009_nearest_v1`.

## 4. Goal zones and arrival radius

The planner goal tolerance of 0.25 m has no recorded source. The Husky A200 planner settings,
the file the 0.2.0 drive limits come from (husky/husky@41e15d28,
`husky_navigation/config/planner.yaml` lines 24-25), set `xy_goal_tolerance: 0.2`. This set
does not change any planner tolerance.

Spawn and goal zones are 1.00 m deep along the route and 0.90 m across. A target-sampling
margin equal to the arrival radius therefore leaves an admissible target region of
0.60 x 0.50 m at 0.20 m and 0.50 x 0.40 m at 0.25 m. Across the route, the zone edges lie
0.45 m from the walls of the 1.80 m strip, which is the robot radius plus the 0.10 m sampling
margin, so `footprint_clearance_v1` can draw a target anywhere in the zone.
The 0.2.0 campaign replaces a target that leaves less than 0.35 m to a wall
([fault sheet](analysis/planner_input_checks.md#fault-sheet-goals-nearer-to-a-wall-than-the-planners-drive)).

The current sampler has no margin: a target can still fall just inside the entry edge, which
is the defect of #10776. Zone depth alone cannot remove that case. The completion rule of open
PR #10780 (also complete within 0.25 m of the target point) removes it for any tolerance up
to 0.25 m, so both 0.20 and 0.25 work once it lands. Until then the pilot counts goal-zone
artefacts with the #10776 definition (gate G3) and reports them.

## 5. Feasibility gates (written before any run)

Gates are checked on development seeds 1001-1010. A cell that fails a gate is reported
with the failing gate; it is not dropped or widened silently.

| Gate | Rule | Pass |
| --- | --- | --- |
| G1 pedestrians-only control | Each cell runs with the robot held still at its spawn (the `goal` planner with its command replaced by zero; the repository has no stop planner). Every scripted pedestrian starts within 1 mm of its authored start, never meets the stuck rule of the release role checks (less than 0.10 m in 5 s while its target is more than 0.5 m away), and ends within 0.5 m of its last target. | 10/10 seeds |
| G2 completion | At least one of the 12 release planners of `_main` reaches the goal. | >= 5/10 seeds |
| G3 goal-zone artefacts | Timeouts in which the robot came within 0.5 m of its sampled target and ended within 1.5 m of it outside the goal rectangle (#10776 definition). | 0 over all planners and seeds |
| G4 zones fit | Spawn and goal zones lie inside the walkable area; their admissible region for a robot disc of radius 0.35 m with the 0.10 m margin is the whole zone; zone depth >= 0.50 m. | static test |
| G5 disc path | A disc of diameter 0.70 m connects spawn zone and goal zone; the measured narrowest passage equals the norm width +- 0.02 m; the route-clearance preflight passes at radius 0.35 m. | static test |

G4 and G5 are tests in `tests/benchmark/test_norm_set_cells.py`. G1-G3 run through
`scripts/validation/run_norm_set_pilot.py` (pilot only; results in the PR body).

## 6. Campaign

`configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_norm_set.yaml`
changes the name, scenario matrix, horizon schedule with its digest and expected count
relative to `_main`. Both campaigns use a robot radius of 0.35 m, the 10 release planners and the
same sealed seed-set reference (`release_eval_0_2_0`, 30 seeds). Expected count:
21 cells x 10 planners x 30 seeds = **6,300** episodes. (Until 2026-12-14 the roster had 12
planners; the analysis-plan amendment of that date left out old-weight PPO and guarded PPO.)

## Corrections before the first episode

Made on 2026-12-11 after the design commit and before any episode, because the load-time
checks of the matrix refused the first draft:

- Same-direction starts moved from x = 7.0, 9.3, 11.6 to 7.5, 9.8, 12.1. The robot start
  clearance check of #10644 needs 2.42 m between an authored pedestrian start and the nearest
  possible robot start centre; x = 7.0 left 2.00 m.
- The door pedestrians got a second waypoint on the door centreline (x = 15.5) before they
  turn into the footway lane. The fail-closed pose check refused the first draft, whose leg
  from x = 18 to x = 15 cut the door frame (0.17 m clearance against the required 0.28 m).
- G1 holds the robot still by replacing the `goal` planner's command with zero. The first
  wording (`max_speed: 0.0`) did not hold it still: the plant-bound speed profile of the
  campaign rebinds the speed cap, and the robot drove 11 to 14 m in a test episode.

## Correction of the walkers' ends

Made on 2026-12-22 after the first campaigns. The oncoming walkers used to stand at x = 7.5, 8.5
and 9.5 m for the rest of the episode, in a footway the robot has to pass. Nothing in the purpose of the
cells asks for that. They now keep these points as waypoints and walk on past the spawn zone to
x = 1.3, 2.05 and 2.8 m. Up to the old ends every walk is the same to the last bit, and the walkers meet
a robot that drives its route 6 to 9 s before. The nearest one leaves 0.57 m to a robot at the edge
of the spawn zone. The maps are unchanged. Gate G1 and the pilot below describe the old ends. A robot that never leaves its
spawn stands in the way of the last leg, so G1 now applies up to the old ends.

## Pilot results (development seeds 1001-1010)

Run through the camera-ready campaign path with the `_norm_set` settings from a clean
checkout of commit 43e9ff29e: seeds 1001-1010 (a fixed seed list), all 12 planners, 21 cells,
2,520 episodes; campaign integrity valid. A first run from the working tree (started on
d91d2a27b) was refused by the integrity check as mixed-commit (tests were committed during
the run); every one of its 2,520 episodes has the same outcome and step count as the clean
run. G1 ran on the same maps with the robot held still (210 episodes). G4 and G5 are the tests named in
Section 5; they pass for all 21 cells. Counts per planner are completions out of 10 seeds.
Planner keys: goal, sf social_force, orca, ppo, sns socnav_sampling, sac sacadrl, pred
prediction_planner, hyb and hybc the two hybrid v4 arms, gppo guarded_ppo, cem
predictive_cem, rdwa risk_dwa.

| Cell | G1 | G2 | G3 | goal | sf | orca | ppo | sns | sac | pred | hyb | hybc | gppo | cem | rdwa |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `norm_building_door_0p90m__oncoming_1` | 10/10 | 2/10 **fail** | 0 pass | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| `norm_building_door_0p90m__oncoming_2` | 10/10 | 2/10 **fail** | 1 **fail** | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |
| `norm_building_door_0p90m__oncoming_3` | 10/10 | 3/10 **fail** | 1 **fail** | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 2 | 0 | 0 | 0 | 0 |
| `norm_footway_1p80m__oncoming_1` | 10/10 | 10/10 pass | 5 **fail** | 5 | 6 | 10 | 0 | 9 | 0 | 6 | 3 | 2 | 7 | 6 | 6 |
| `norm_footway_1p80m__oncoming_2` | 10/10 | 10/10 pass | 4 **fail** | 5 | 5 | 10 | 0 | 9 | 0 | 7 | 3 | 3 | 5 | 6 | 8 |
| `norm_footway_1p80m__oncoming_3` | 10/10 | 10/10 pass | 5 **fail** | 4 | 2 | 10 | 0 | 9 | 0 | 5 | 3 | 3 | 2 | 3 | 6 |
| `norm_footway_1p80m__same_direction_1` | 10/10 | 10/10 pass | 7 **fail** | 3 | 10 | 9 | 0 | 9 | 0 | 9 | 2 | 4 | 9 | 9 | 9 |
| `norm_footway_1p80m__same_direction_2` | 10/10 | 10/10 pass | 6 **fail** | 4 | 10 | 10 | 0 | 9 | 0 | 10 | 2 | 4 | 8 | 9 | 9 |
| `norm_footway_1p80m__same_direction_3` | 10/10 | 10/10 pass | 7 **fail** | 4 | 10 | 10 | 0 | 9 | 0 | 9 | 2 | 4 | 9 | 9 | 9 |
| `norm_footway_2p50m__oncoming_1` | 10/10 | 10/10 pass | 8 **fail** | 10 | 10 | 10 | 0 | 9 | 0 | 10 | 4 | 3 | 10 | 9 | 9 |
| `norm_footway_2p50m__oncoming_2` | 10/10 | 10/10 pass | 6 **fail** | 10 | 10 | 10 | 0 | 9 | 0 | 9 | 7 | 3 | 10 | 9 | 9 |
| `norm_footway_2p50m__oncoming_3` | 10/10 | 10/10 pass | 7 **fail** | 10 | 10 | 10 | 0 | 9 | 0 | 9 | 6 | 3 | 9 | 8 | 9 |
| `norm_footway_2p50m__same_direction_1` | 10/10 | 10/10 pass | 7 **fail** | 10 | 10 | 10 | 0 | 9 | 10 | 9 | 7 | 4 | 9 | 9 | 9 |
| `norm_footway_2p50m__same_direction_2` | 10/10 | 10/10 pass | 11 **fail** | 10 | 10 | 10 | 0 | 9 | 0 | 9 | 4 | 4 | 10 | 9 | 9 |
| `norm_footway_2p50m__same_direction_3` | 10/10 | 10/10 pass | 8 **fail** | 10 | 10 | 10 | 0 | 9 | 0 | 9 | 5 | 5 | 10 | 9 | 9 |
| `norm_footway_obstacle_1p00m__oncoming_1` | 10/10 | 0/10 **fail** | 0 pass | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `norm_footway_obstacle_1p00m__oncoming_2` | 10/10 | 0/10 **fail** | 0 pass | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `norm_footway_obstacle_1p00m__oncoming_3` | 10/10 | 0/10 **fail** | 0 pass | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `norm_footway_obstacle_1p22m__oncoming_1` | 10/10 | 0/10 **fail** | 0 pass | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `norm_footway_obstacle_1p22m__oncoming_2` | 10/10 | 0/10 **fail** | 0 pass | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| `norm_footway_obstacle_1p22m__oncoming_3` | 10/10 | 0/10 **fail** | 0 pass | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**Reading.** No cell is dropped or widened; failing cells stay in the set for the maintainer.

- *Footways (12 cells):* G1 and G2 pass. G3 fails in every footway cell. All artefacts belong
  to planners with a 0.25 m stopping tolerance; 61 of the 83 come from seed 1002, whose target
  lies 0.19 m inside the entry edge of the goal zone. This is the defect of #10776; the
  completion rule of #10780 removes it (Section 4). PPO (the 0.0.8 weights) collides in all 120
  footway episodes (104 with a wall, 16 with a walker). SACADRL collides with a wall in 110 of
  120 and completes only the 2.50 m same-direction cell with one walker. These failures occur
  at both footway widths.
- *Obstacle narrowing, 1.22 m and 1.00 m (6 cells):* G2 fails; no planner completes any seed.
  A diagnostic with the pedestrians removed (the `_1` cells, seeds 1001-1005, same campaign
  settings) separates the passage from the encounter. The passage alone is passable for
  some planners: `goal` and `sacadrl` complete 5/5 and `prediction_planner` 4/5 at both
  widths, `social_force` and `socnav_sampling` 3/5 at 1.22 m. ORCA, both hybrid v4 arms,
  `guarded_ppo`, `predictive_cem` and `risk_dwa` complete none even without a walker; they
  stop in front of the gap (ORCA, seed 1003 of the pilot: still at x = 14.9 m when the
  episode ends, long after the walker has passed). With the walker, the planners that can
  pass the gap meet the walker in it and neither side yields: the scripted walker does not
  step back (hybrid v4, seed 1003: robot and walker face to face at x = 17.3 m and 17.7 m
  until the step limit).
- *Door, 0.90 m (3 cells):* G2 fails (2-3/10 seeds) and G3 counts one artefact in each of
  the `_2` and `_3` cells. Without pedestrians `prediction_planner` completes 5/5 and `goal`,
  `social_force` and the first hybrid arm 1/5 each. With them, a walker coming out of the
  lobby and the robot block each other at the door (prediction_planner, seed 1003: robot at
  x = 17.25 m, walker pinned beside the door frame).

**Choices for the maintainer** (not made here): keep the obstacle and door cells as yielding
probes that no 0.2.0 planner passes; give the walker a wait before the passage, as the
lead walker of the width-scaled cells already has, so that the pedestrian yields; or time the
walker so that the robot reaches the passage first.
