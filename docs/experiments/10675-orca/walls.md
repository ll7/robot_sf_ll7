# Walls and motion in the ORCA adapter

The current map runner gives native ORCA the static map in world coordinates
after each reset. Earlier runs used boxes around clusters of occupied grid
cells. Their gaps depended on the robot's pose, the nearest 80 points and a
corner multiplier. Clustering could hide a wall or extend it into a passage.
The verified frozen 0.0.8 plant keeps those boxes. An observation without a
bound map also keeps the grid path.

## Static geometry

The [ORCA paper, sections 5.1 and 5.4](https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf)
assigns full responsibility for avoiding a fixed wall to the robot.
[RVO2's obstacle API](https://gamma-web.iacs.umd.edu/RVO2/documentation/2.0/class_r_v_o_1_1_r_v_o_simulator.html)
requires ordered vertices. The vendored library describes nonintersecting
polygons in `third_party/python-rvo2/src/RVO.h`.

* The adapter takes segments and solid polygons, including their holes, from
  the environment's static geometry cache. It also reads the map bounds in
  their flat x-start, x-end, y-start, y-end order. Those entries are skipped
  by the grid's endpoint-pair reader. The shared cache stays unchanged.
* The union removes duplicate edges and joins touching and overlapping walls.
  A round buffer adds the registered 0.12 m once. This is the inherited
  convention in assumption A-76. It has no empirical calibration. The offset
  shrinks holes and the inside of the map border. At zero margin a bare line
  survives as two-point segments. With the release margin, round corners use
  16 chords per quarter circle.
* Outer rings run counterclockwise and holes clockwise. Solid material lies
  to the left of each directed edge. RVO2 closes the rings itself. The adapter
  drops consecutive duplicates at native float precision. The solver receives
  all the rings, including those behind the robot, and processes them before
  stepping. The adapter reuses a simulator while its scene signature matches.
* A straight 1.22 m passage leaves 0.98 m between the offset walls and 0.28 m
  of lateral travel for the center of a 0.35 m radius robot. At 0.90 m the
  body fits physically but the requested clearance cannot fit.
* If only the footprint overlaps the extra margin, RVO2 can prevent further
  approach while allowing retreat. A center on or inside a buffered wall can
  be invisible to that edge. The native obstacle query tests only the right
  side (`KdTree.cpp`). With the release dimensions that center already implies
  physical contact. The adapter neither moves nor excludes such starts.

## From observation to wheel motion

These are the settings for the current main configuration. The release
[selection record](results.md) describes the stationary share and steering
choices. [RVO2's parameter definitions](https://gamma-web.iacs.umd.edu/RVO2/documentation/2.0/params.html)
explain the neighbor and horizon trade-offs.

| Stage | What the adapter does | Interpretation |
| --- | --- | --- |
| State | Uses world positions, the observed 0.35 m robot radius and signed speed along its heading. Rotates reported pedestrian velocities back from the robot frame. Uses the world's 0.28 m pedestrian radius. | Matches the disc and velocity inputs for the differential drive and v1 observations. The adapter only sees reported tracks, subject to visibility, memory, clipping and truncation. |
| Standing people | An exactly zero velocity keeps an agent with radius 0.28 + 0.12 = 0.40 m. Any nonzero velocity restores 0.28 m. The second solve keeps half the correction and wall priority. Extra braking is off. | Deliberate release choice. Half is the reciprocal agent assumption. A person who stays put may never take their half. The octagon branch requires an unset share. |
| Preferred motion | Starts at the speed cap toward the current waypoint. Nearby people ahead can bias it sideways. Grid probes, a persistent side choice, stalls and a forward nudge can change it again before speed clipping. | ORCA takes a preferred velocity as input. These steering rules belong to the adapter. |
| Native solve | Steps at 0.1 s with 6 s for agents and 3 s for walls. Uses up to ten nearest reported people within 10 m. Walls use a separate search radius of 3 × 1.67 + 0.35 = 5.36 m. | Configurable choices. Truncation can omit relevant people. The agent cap does not limit walls. See `Agent.cpp` in the vendored library. |
| Drive | Searches seven headings over 120 degrees using 2.5 m of grid lookahead, limited to [headings that the walls permit](#the-heading-search-stays-inside-the-walls). Applies occupancy and heading slowdown, projects forward, and clips the turn to 1 rad/s. The runner projects the command and converts velocity targets to acceleration. The drive limits acceleration, braking and angular acceleration, then integrates wheel speeds. | A separate tracking policy. The realized velocity can leave the solver's feasible set. The planar collision-avoidance guarantee does not carry through this conversion. |

The release preset previously overwrote supplied planner keys. It now fills
missing keys. Explicit settings such as a zero margin survive resolution.
The world still sets the pedestrian body size and the plant-bound speed
profile still takes its cap from the live drive. The existing margin setting
also applies to stationary agents, so changing it affects both uses.

A campaign without a speed profile takes the speed limit from its planner
file. The base 0.2.0 campaign and the role checks therefore name
`orca_release_v0_2_0.yaml`, which carries 1.67 m/s. All 570 pairs of planner
and scenario in that campaign resolve to the same settings as before the
preset change. A test checks the limit in every 0.2.0 campaign.

## Development replay

The comparison used the map episode runner at `107a7f4bb` and `8f06cd220`,
with the same main 0.2.0 scenario defaults, overrides, planner files and
horizon schedule. Each row used development starts 1001 through 1030 at
0.1 s per step, with force recording off. The margin was fixed before these
runs. The four empty controls used a 46 by 6 m map with 1 m perimeter walls.
Two walls from x = 8 to 24 m left a gap centered on y = 3 m. The spawn and
goal rectangles spanned x = 3–5 and 28–30 m respectively and y = 2.8–3.2 m.
The route ran from (5, 3) to (29, 3) with a 500-step limit.

Counts are episodes with each event, for the release robot radius of 0.35 m.
At this radius no run in either column had pedestrian or wall contact.
[Larger robots](#larger-robots-touch-walls) do touch walls. All 360 ORCA
position paths changed.

| Scenario | Arrivals before | Arrivals after | Timeouts before | Timeouts after |
| --- | ---: | ---: | ---: | ---: |
| Empty 0.90 m | 0 | 0 | 30 | 30 |
| Empty 1.22 m | 0 | 30 | 30 | 0 |
| Empty 1.80 m | 30 | 30 | 0 | 0 |
| Empty 2.50 m | 30 | 30 | 0 | 0 |
| Scaled doorway, low | 30 | 30 | 0 | 0 |
| Scaled doorway, medium | 30 | 30 | 0 | 0 |
| Scaled doorway, high | 29 | 30 | 1 | 0 |
| Scaled bottleneck, low | 30 | 30 | 0 | 0 |
| Scaled bottleneck, medium | 30 | 30 | 0 | 0 |
| Scaled bottleneck, high | 30 | 30 | 0 | 0 |
| Scaled narrow hallway | 30 | 30 | 0 | 0 |
| Open plaza crossing, 135 degrees | 30 | 30 | 0 | 0 |
| Total | 299 | 330 | 61 | 30 |

For example, the medium scaled bottleneck on start 1001 began at rest facing
south. On the first step, the preferred world velocity was (−0.096, −1.667)
m/s. RVO2 returned (0.310, −0.793) m/s. The adapter requested 0.793 m/s and
0.560 rad/s. Acceleration limits and wheel integration left about 0.005 m of
actual travel in that first 0.1 s.

The corrected runs supplied two rings per map with 72 or 144 vertices before
native subdivision. Time spent looking up or building the native simulator
averaged 0.82 ms per step before and 0.24 ms after over 79,725 and 66,658
steps respectively. This excludes geometry binding and the solve itself.
In a separate stress check, 100 disjoint rectangles produced 6,800 vertices.
Binding took 24 ms and the first call took 8.8 s, versus about 0.4 ms per
cached call over the next 100 calls. A change in the agent count or speed
limits can force a rebuild. Timings depend on load and map shape.

### Checks outside the comparison

* The zero-margin configuration reached the native scene on every step of
  a separate 1.22 m corridor check. The walls were at y = 2.39 and 3.61 m.
* The verified frozen plant gave identical endings, step counts and position
  paths on `classic_doorway_low` and `francis2023_leave_group` at start 1001.
* The other nine main planners each ran the low scaled doorway and open
  plaza on starts 1001–1003. These included Goal, Social Force, SocNav
  Sampling, GA3C-CADRL, both static-escape hybrids, the prediction planner,
  predictive CEM and risk DWA. All 54 pairs matched on termination, arrival,
  timeout, both contact flags, step count and the bytes of all 12,603 robot
  positions, including the initial positions. This checks only those inputs.
  It does not cover pedestrian trajectories, timing or training dependencies.

For the other planners, each path digest used the SHA-256 of consecutive
little-endian float64 x,y pairs at the input to the metric calculation.
Sorting rows by planner key, scenario and start, then hashing tab-separated
planner, scenario, start, termination reason, steps and path digest with a
line feed after each row gave the same SHA-256 on both builds
(`58f203a0d9f9cf8bcb3606425c9d160f9fb1a54df8900f79382f4d89652fe2b0`).

## Larger robots touch walls

The absence of wall contact holds for the release radius of 0.35 m. An
independent check at that radius ran all 57 main scenarios with 30
development starts each. None of the 1,710 corrected runs touched a wall.

The radius study also uses 0.40 and 0.45 m. The same check ran 16 narrow
scenarios with 30 development starts each, before and after the wall change.

| Robot radius | Walls | Arrivals | Person contacts | Wall contacts | Timeouts |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.40 m | Before | 432 | 13 | 0 | 35 |
| 0.40 m | After | 423 | 19 | 6 | 32 |
| 0.45 m | Before | 432 | 13 | 0 | 35 |
| 0.45 m | After | 418 | 16 | 15 | 31 |

All 21 wall contacts occurred in `classic_bottleneck_high` (17),
`francis2023_narrow_doorway` (3) and
`classic_realworld_double_bottleneck_high` (1).

The cause is the conversion to wheeled motion. ORCA returns a velocity that
clears the wall. The wheeled robot cannot move sideways, and the adapter
drives forward before the robot has turned to the requested heading. The body
then leaves the path that ORCA checked. Two counter-experiments repeated the
three scenarios at both radii, 180 runs each. In the first, the body moved with
exactly the velocity that ORCA returned, without wheel or acceleration limits.
In the second, the robot turned in place before it drove. Neither gave a wall
contact. The adapter gave 21 on the same starts.

This behavior belongs to the adapter. It is reported here and not tuned.

The heading search described below is not the cause. With its correction, the
same 960 runs give 6 and 15 wall contacts again.

| Robot radius | Heading search | Arrivals | Person contacts | Wall contacts | Timeouts |
| --- | --- | ---: | ---: | ---: | ---: |
| 0.40 m | Corrected | 426 | 17 | 6 | 31 |
| 0.45 m | Corrected | 421 | 16 | 15 | 28 |

### Narrowest passage

The robot of 0.35 m radius needs 0.94 m with both margins. Each width and
angle was tried in two placements with five development starts each. The robot
crossed empty straight passages from 0.94 m (10 of 10) and passages slanted by
15 or 45 degrees from 0.95 m (20 of 20). At 0.94 m the slanted ones gave 1 arrival, 18 timeouts and
1 wall contact in 20 runs. That contact, at 45 degrees, is the only one in
these checks at 0.35 m. The adapter crossed no passage of 0.90 m. The corrected
heading search leaves all these endings unchanged.

## The heading search stays inside the walls

* **Requirement.** Section 5.4 of the
  [ORCA paper](https://gamma.cs.unc.edu/ORCA/publications/ORCA.pdf) makes the
  constraints for obstacles hard. They are not relaxed even when a crowd leaves
  no free velocity.
* **Fault.** The solver keeps its wall half-planes. The adapter then replaced the
  direction. A search over the grid tries seven headings and prefers one with
  fewer occupied cells ahead. It looks along a line without the body width and did
  not know the half-planes. Beside a person it could turn one step of 20 degrees
  towards the wall.
* **Why the real walls made it visible.** The earlier, thicker walls kept the robot
  farther away from the real ones. In the footway events below no run touched one.
* **Correction.** The search may only choose a heading in which the wall half-planes
  of this step permit the solver's speed. The solver's own direction always stays
  available. The correction adds no number. The frozen 0.0.8 plant and
  observations without a bound map keep the old search.
* **Limit.** The search checks each heading at the solver's speed. The robot drives
  slower in a strong turn, and at that lower speed the walls would permit some of the
  excluded headings. The check errs on the side of the walls and can keep ORCA from
  turning aside in a narrow passage. A check at the driven speed would be a different
  rule and is not part of this correction.

The table compares paired development runs with the release settings. The main
suite has 57 scenarios with starts 1001 to 1030. The footway events have 68
scenarios with starts 1001 to 1010.

| Suite | Runs | Walls | Heading search | Arrivals | Person contacts | Wall contacts | Timeouts |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: |
| Main scenarios | 1,710 | Real | Free | 1,626 | 51 | 0 | 33 |
| Main scenarios | 1,710 | Real | Inside the walls | 1,630 | 49 | 0 | 31 |
| Footway events | 680 | Thick | Free | 562 | 97 | 0 | 21 |
| Footway events | 680 | Real | Free | 544 | 115 | 21 | 0 |
| Footway events | 680 | Real | Inside the walls | 572 | 98 | 10 | 0 |

The real walls alone made the events worse, because the robot now uses the space
beside a person and the free search turned it into the wall. Both corrections
belong together. Compared with the thick walls they give ten more arrivals and no
timeout, at the price of ten wall contacts.

With the real walls, 1,583 of the 1,710 paths in the main scenarios do not depend
on the search. In the events, 13 wall contacts became arrivals and two arrivals
became wall contacts. Eight arrivals became contacts with a person, and 25 went the
other way.

**People.** In the footway events the real walls alone raise the contacts with
people from 97 to 115. The search inside the walls lowers them to 98, one more than
with the thick walls. The sum hides differences between the events:

| Footway event | Person contacts, thick walls | Person contacts, both corrections |
| --- | ---: | ---: |
| A person steps out of a doorway | 13 | 20 |
| A second person appears from behind a wall | 23 | 29 |
| Blind corner | 43 | 39 |
| Oncoming person who does not yield | 10 | 8 |
| Person who turns back | 5 | 1 |
| Oncoming person who yields | 3 | 1 |

In narrow encounters with a person who does not yield, ORCA now turns aside less.
On the 1.80 m footway its path spans 28.9 cm sideways instead of 30.8 cm (mean of
ten starts). On the 2.50 m footway it spans 24.9 cm instead of 29.4 cm. The real
walls alone already have this effect, the search does not change it. When the
person yields, the path spans more on 1.80 m (35.1 instead of 26.0 cm) and less on
2.50 m (26.5 instead of 31.2 cm). These runs do not show whether turning aside less
causes the additional contacts in other events.

**What remains.** The remaining ten wall contacts occur in
`wave_2_lead_stop_2p50_h06` (5), `wave_2_lead_stop_2p50_h10` (4) and
`wave_2_approach_1p80` (1). They have the cause described for
[larger robots](#larger-robots-touch-walls): the robot drives before it has turned.
Two counter-experiments repeated these events on the same starts, 30 runs each.
When the body moved exactly as the solver asked, no run touched a wall, and the
closest center stayed 0.47 m away, which is the body plus the margin. When the
robot turned in place first, no run touched a wall either.

**Unchanged.** All 360 ORCA paths of the development replay above are identical
with the corrected search. So are 42 paired runs of seven other planners, among
them the three that contain the search, and two replays of the frozen 0.0.8 plant.
