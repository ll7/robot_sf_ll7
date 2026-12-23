# Passage set: narrow openings, passing bays, islands and doors

A delivery robot, a disc of radius 0.35 m, drives from one room through an opening to another
room and meets people on the way. The set holds 60 scenarios with people and 84 without:

| Group | Scenarios | How they were chosen |
| --- | ---: | --- |
| Random openings | 48 | drawn by the rule in Section 2, two in each of 24 cells |
| Designed situations | 12 | four each of passing bays, an island and a door |
| Empty versions | 60 | the same maps, zones, routes and time limits without people |
| Width probes | 24 | empty openings 2 and 5 cm below and above three widths |

The files are the output of `robot_sf/benchmark/scenario/passage_set_cells.py`:
`configs/scenarios/passage_set_people.yaml`, `configs/scenarios/passage_set_empty.yaml` and the
maps in `maps/successor_svg_maps/passage_set/`. They are never edited by hand.

No planner's result had any part in choosing a scenario. The set says nothing about how often
such situations occur, and passing them is no evidence of safety.

## 1. Dimensions and their sources

Read in the sources on 2026-12-22 unless a row says otherwise.

| Quantity | Values | Source |
| --- | --- | --- |
| Width of an opening | 1.00 to 2.50 m in the bands 1.00–1.26, 1.26–1.50, 1.50–1.80, 1.80–2.50 | 1.00 m: narrowest width at an obstacle, [Inclusive Mobility 2021][im], Section 4.2. 1.26 m: robot and pedestrian side by side (0.70 + 0.56 m). 1.50 m: "minimum acceptable under most circumstances", same section. 1.80 and 2.50 m: the footway widths of [the norm set](scenario_norm_set_v0_2_0.md). |
| Depth of a doorway | 0.06 to 0.40 m | Measured bottlenecks: 0.06 m in [Liddle et al. 2009][liddle], 0.40 m in [Kretz et al. 2006][kretz], who call it "rather comparable to a door than a corridor". |
| Depth of a corridor | 2.0 to 6.0 m | 2.0 m: the shorter corridor in [Liddle et al. 2009][liddle]. 6 m: longest restricted space in Inclusive Mobility 4.2, and the longest corridor of 1.20 m width in DIN 18040-1:2010-10, 4.3.2 ([reproduction][din]). |
| Path with bays | 1.00 and 1.22 m | Inclusive Mobility 4.2 and [PROWAG][prowag] R302.2 (48 inches). |
| Passing bay | 1.525 x 1.525 m beside the path, 4.0 m of narrow path before, between and after the bays | PROWAG R302.3 (60 x 60 inches, at most 61 m apart; it also allows the bay to overlap the path). No narrow part exceeds the 6 m of Inclusive Mobility 4.2. |
| Island | 1.83 m long, ways of 1.525 m, in two scenarios one way of 2.50 m | PROWAG R104.3 (at least 72 inches in the walking direction) and R302.2.1 (60 inches). |
| Door | 0.90 m wide in a wall 0.26, 0.40, 2.00 and 4.00 m deep | DIN 18040-1:2010-10, Table 1 (width at least 90 cm, reveal at most 26 cm; footnote a allows deeper ones), then the depths of Kretz et al. and Liddle et al. |
| Walking speed | 0.8 to 1.6 m/s in random openings, 1.30 m/s in designed situations | 1.30 m/s is the 0.2.0 value. The range lies within two standard deviations of it (0.26 m/s, Weidmann 1993), see [the speed model](release/0.2.0/pedestrian_speed_model.md). |

These values are choices of this design without a source: the rooms (10 m across, 8 and 9 m long),
the island's 1.5 m across, one to four people, 0.8 to 2.5 m between people, the time gap of
at most 3 s and the places where people start and end. The probed widths of 0.94, 1.10 and 1.30 m are
the limits that three planners' own settings suggest, not dimensions from a norm.

## 2. The draw

**Practice.** Scenario-based testing draws concrete scenarios from declared parameter ranges
([Menzel et al. 2018][menzel]; ISO 34502:2022, Annexes G, H and K). Stratified and Latin
hypercube sampling spread a small sample over all ranges ([McKay et al. 1979][mckay]). The BARN
data set of narrow robot worlds discards every generated world in which the robot's body has no
path ([Perille et al. 2020][barn]). The set adopts these three. It skips a scenario language such as
OpenSCENARIO, because the simulator reads its own format, and it skips any search or difficulty
score, because the draw must not depend on results.

**Rule.** A stratum is one layout (doorway or corridor) and one width band. It holds six scenarios:
two with one person, two with two, two with three or four.

- The six encounters, three directions times two kinds of sight, go to the six scenarios in random
  order. Each combination therefore occurs once per stratum and eight times in the set.
- Width, depth, speed, spacing, time gap and the lane inside the opening each use every sixth of
  their range once, in random order, with a random position inside the sixth.
- The random numbers come from Python's `random.Random`, seeded with a text that names the stream,
  the layout, the band and the position. Nothing else enters.
- A draw that fails a check of Section 5 is replaced by the next attempt for the same position and
  listed in Section 6 with its reason. No planner is involved in a check.

**Directions.** People come *toward* the robot through the opening, go the *same way* through it,
or walk *crossing* the route, 1.5 m before the wall or 1.2 m behind it. All people of a scenario
walk one way. Two simulated people side by side need 1.12 m, so in the narrowest band mixed
directions would mostly test whether the people get past each other.

**Sight.** *In view* means that no wall is between a person's start and any place where the robot can
start. *Hidden* means that a wall is in between from every such place: the wall with the
opening, or a screen beside the route if people walk the same way. The observation range of 10 m
applies in addition.

**Time gap.** The time at which the first person reaches the meeting point, minus the time at which
the robot would reach it if nothing slowed it down (from rest at 1.0 m/s² to 1.67 m/s). The meeting
point is the middle of the wall for people who come toward the robot, the entrance for the same
way, and the crossing point otherwise. The gap is drawn between the earliest value the walking
speed allows, at least -3 s, and +3 s. People who would arrive too early stand at their start and
leave later. They begin at rest, speed up again after a turn and make room for each other, which
costs 0.1 to 1.1 s against a walk at constant speed. The start times are therefore measured in the
simulator (`scripts/validation/measure_passage_release.py`, table in
`robot_sf/benchmark/scenario/passage_set_release.py`): everybody is timed against the same clock.
The first person meets the listed gap within 0.05 s. Each follower comes within 0.07 s of the time
that follows from the drawn distance, so the gap between two people who follow each other can miss
by up to 0.09 s. In four tight groups the followers come 0.2 to 0.6 s late, because nobody sets off
before the person ahead (named in the test). Where time is too short, the start lies up to 0.27 m
closer on the same line, and 1.06 m closer for the two people who step into a bay.

**Turns and ends.** Nobody is led into a wall (rule 4 of
[people and scenes](analysis/people_and_scene_checks.md)). Everybody brakes to the last point. A person
who walks along the wall to the lane and turns into the opening is carried past the turning point by
walking speed times 0.5 s, the relaxation time of the walking model. Where the far edge of the opening
is nearer than that, the person turns earlier by what is missing. The line through the opening stays the drawn one. A
stop at the turn would hold up a group. People who cross the route end 0.10 m farther from the wall than the others, because those
who stop behind push the first one toward it. The person who leaves a bay brakes before turning into the path.

## 3. The designed situations

- **Passing bays.** A path with two bays on one side. In two scenarios the person walks through and
  the robot has 4 s to make room at the first bay. In the other two the person waits for 12 s in
  the second bay and the robot can pass.
- **Island.** Two ways around it. The robot starts in line with the first way, and the route has no
  points at the island, so the planner chooses. One person comes through the first way, or one
  through each. The second way is as wide as the first or 2.50 m wide.
- **Door.** The same door in walls of four depths. One person comes through and reaches the middle
  of the wall at the same time as an undisturbed robot.

All other routes have two points on the centre line, 1.2 m before and behind the wall. They lead a
robot that starts beside the line straight through the opening.

The time limit follows the 0.2.0 rule: the longer of three times the free driving time and that time
plus 45 s, here 523 to 612 steps of 0.1 s.

- **Width probes.** Openings of 0.94, 1.10 and 1.30 m, each 5 and 2 cm narrower and wider, without
  people. Within a series only the width changes: a doorway 0.26 m deep or a corridor 4.0 m long.

## 4. Changing one thing

The generator can change a scene and leave everything else as it was:

| Function | Change |
| --- | --- |
| `without(scene, ["h2"])` | removes people; the others keep identity, start, path, speed and start time |
| `delayed(scene, "h1", 2.0)` | one person starts later |
| `shifted(scene, "h1", 0.04)` | one person's walking line moves sideways; speed and time at the opening stay |
| `with_width(scene, 1.52)` | the opening gets another width |
| `emptied([scene])` | nobody is left |

Removing a person changes neither the start nor the goal of the robot, nor the next random number of
the simulator; a test compares them. `draw_proposals(stream)` draws 48 openings for a search: in each
cell one proposal with an early and one with a late start of the first person who comes toward the
robot. `write_folder(scenes, folder)` writes any scenes with their empty versions into a folder, and
`check_passage_set.py --folder` checks it. In a proposal people can come from both sides and push each
other against the wall of a tight opening: 23 of 288 fresh proposals, all among the 114 with people from both sides. No
script leads them there. The check names these proposals. A search replaces them by the next attempt (`attempts`).

## 5. Checks

| Check | Rule | Where |
| --- | --- | --- |
| Files | equal to the generator's output, byte for byte | `tests/benchmark/test_passage_set_cells.py` |
| Dimensions | widest disc that gets through, depth, bays and both ways measured in the map, within 2 mm | same |
| Sight | measured from the map and the walking paths | same |
| Walls | nobody is led or pushed into a wall, over the whole time limit | `tests/benchmark/test_scripted_people.py` for every generated file below `configs/scenarios`, `scripts/validation/check_passage_set.py` for any folder |
| Times | the listed time of every person, measured in the simulator with a parked robot | same |
| Starts and routes | the fail-closed start check, the route clearance check and the scenario certificate accept every scenario at radius 0.35 m | same |
| People alone | nobody reacts to the robot, which stands at its start. Everybody starts in place, walks without a jump, overlap or stop, and arrives | `scripts/validation/check_passage_set.py` |
| Waiting robot | the same with people who react to the standing robot | same |
| Empty version | the `goal` baseline arrives | same |
| Goal of the robot | the rule of the campaigns, 0.35 m between body and wall (`footprint_clearance_v2`); every goal zone keeps it as a whole, so no goal is drawn again | `tests/benchmark/test_passage_set_cells.py` |
| Way for the robot | a timed path of the 0.35 m disc from every corner of the start zone, with the robot's speed and acceleration limits, at least 0.10 m from all recorded people and clear of the walls, within the time limit | same |

The last check uses the people recorded with the standing robot. The simplest path waits at the start
until the people have passed, so they meet no moving robot before it leaves. How they would react
to a robot that drives earlier is not part of the proof.

```bash
uv run python scripts/validation/check_passage_set.py --run --seeds 1001-1005 --out rows.jsonl
uv run python scripts/validation/check_passage_set.py --report rows.jsonl
```

## 6. Results of the checks

Run on 2026-12-23, after the start times were measured with the turns and ends of Section 2, with development seeds 1001-1003: the empty
versions, the people alone and the waiting robot, 612 episodes in all.

- **People.** They get through in all 60 scenarios, alone and past the waiting robot: no jump, no
  overlap with a wall or another person, nobody stuck. No draw had to be replaced.
- **Empty versions.** The `goal` baseline arrives in all 180 runs of the 60 emptied scenarios and in all
  72 runs of the 24 width probes, the narrowest of which is 0.89 m wide.
- **Way for the robot.** One exists in every scenario from the centre and every corner of the start
  zone. The latest arrival takes 53 % of the time limit. In the bay scenarios the robot can also use
  the first bay, and at the islands the free second way.
- **Encounter.** If nobody gave way, the robot's body would meet a person's in 42 of the 60 scenarios,
  32 of them among the 48 random ones. In one of them the two overlap by only 3 mm.
- **Sight.** From the first free line of sight to the closest point an undisturbed robot has 3.1 to 5.6 s
  (median 3.6 s) if the first person is in view and 0.9 to 4.3 s (median 1.8 s) if hidden.

## 7. Limits

- The people follow scripted paths. They give way to the robot by the simulator's force only and do
  not plan ahead or wait at a door.
- At most four people take part, and all of them walk one way in the random openings.
- The slowest people cannot reach the far openings early, so late arrivals are more frequent than
  early ones: the time gap is negative in 22 and positive in 26 of the 48 random openings.
- The set repeats widths and depths from published rules and experiments. It is not a sample of real
  buildings or streets.

[im]: https://assets.publishing.service.gov.uk/government/uploads/system/uploads/attachment_data/file/1044542/inclusive-mobility-a-guide-to-best-practice-on-access-to-pedestrian-and-transport-infrastructure.pdf
[prowag]: https://www.access-board.gov/prowag/technical.html
[din]: https://www.bauministerium.bayern.de/assets/stmi/buw/baurechtundtechnik/planungsgrundlagen_barrierefreies_bauen.pdf
[liddle]: https://arxiv.org/abs/0911.4350
[kretz]: https://arxiv.org/abs/physics/0610077
[menzel]: https://arxiv.org/abs/1801.08598
[mckay]: https://doi.org/10.2307/1268522
[barn]: https://arxiv.org/abs/2008.13315
