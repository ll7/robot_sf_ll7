# Footway scenario coverage for Robot SF 0.2.0

A **cell** fixes a map, a robot route and the pedestrian behavior. Each seed
varies that setup in a reproducible way. The table describes which mechanisms
the simulator exercises. It makes no claim about how often they occur or how
safely the robot handles them.

## Source and geometry

[FGSV's *Empfehlungen für Fußgängerverkehrsanlagen* (EFA), §3.1 and Figure 3][efa]
gives 1.80 m for two people to pass and 2.50 m for the full roadside space in its
residential reference case, including clearance to the road and buildings. The
norm set uses both as modeled passage widths. Wave 2 reuses these footways and
uses the widths again where the route passes a side branch. A side doorway uses
the 0.90 m clear opening for public buildings in DIN 18040-1 §4.3.3.2, as shown
in the federal [*Leitfaden Barrierefreies Bauen*, §8.2][door]. These dimensions
describe human infrastructure. The simulation tests a circular robot of radius
0.35 m moving within it.

The categories follow the scenario-card approach of [Francis et al.,
*Principles and Guidelines for Evaluating Social Robot Navigation Algorithms*][francis].
[ISO 34503, *Specification for operational design domain*][iso34503], organizes
road-driving conditions in terms of scenery, environmental conditions and moving
actors. [*SidewalkBench*][sidewalkbench] tests visual navigation in sidewalk
scenes and includes scripted pedestrian interactions. This table records the
part of the footway design space exercised by this simulator.

## Coverage table

IDs enumerate the 25 families. A named existing cell demonstrates the listed
mechanism at the scope stated in its row. **UNVERIFIED** marks proposed values
with no checked source for the claimed use. Those values do not set any cell.

| ID | Family | Coverage | Mechanism and limits |
| ---: | --- | --- | --- |
| 1 | Straight footway meeting, passing and overtaking | Existing | `norm_footway_1p80m__oncoming_1` and `norm_footway_2p50m__same_direction_1` exercise the two directions of travel. |
| 2 | Door, gate, bollard gap or short constriction | Existing | `norm_building_door_0p90m__oncoming_1` uses the clear doorway. `corridor_8m_pillar_offset_1p2m__oncoming_3` adds a pillar constriction. |
| 3 | Bend, T-junction or offset passage | Built here and existing | `wave_2_blind_corner_*` adds a pedestrian who rounds a hidden side branch. `francis2023_blind_corner` (display name `corner_5m__oncoming_1`) is the existing corner encounter. |
| 4 | Open edge at a road, grass, drop or platform | Built here, level road edge | `wave_2_clutter_*` allows travel across a virtual edge line into a flat strip and records edge crossing. Drops and grass require surface or fall mechanics. |
| 5 | Driveway or garage exit | Not built | A vehicle crossing or reversing needs its own body shape, movement and observation model. |
| 6 | Only accessible route or passing refuge | Not built | The existing `norm_footway_obstacle_1p22m__oncoming_1` represents the clear width in [PROWAG R302.2][prowag]. Access denial and the ability to reach a refuge need their own outcomes. |
| 7 | Asymmetric clutter | Built here | `wave_2_clutter_*` uses offset box footprints beside the open edge, with a pedestrian occupying the remaining passage. Street furniture and narrowed paths occur in [Weinberg et al., *Sharing the Sidewalk*][sharing]. |
| 8 | Temporary works, narrowing or closure | Built here, limited | `wave_2_clutter_*` clears the temporary pedestrian blockage after a dwell. `wave_2_closed_1p80` is a permanently blocked geometry for the infeasibility check. A work zone that appears mid-episode would require moving map obstacles. |
| 9 | Opening door or other projecting object | Not built | The modeled doorway has a fixed opening. A moving door leaf or cart needs a time-varying obstacle shape. |
| 10 | Crossing, head-on, merging or following | Existing | `plaza_28m__crossing_stream_4__angle_135`, `norm_footway_1p80m__oncoming_1` and `norm_footway_2p50m__same_direction_1` cover crossing and shared paths. |
| 11 | Sudden stop, restart, turn or reversal | Built here | `wave_2_lead_stop_*` brakes the leader to rest and lets it resume. `wave_2_turn_back_*` switches the pedestrian's target to its starting point. |
| 12 | Stationary queue and release wave | Built here | `wave_2_queue_release_*` uses three pedestrians with staggered starts. There is no vehicle or boarding geometry. |
| 13 | Wheelchair, walker, scooter or stroller | Not built | Functional passage space includes the device and the person's movement. A disc walker would omit those constraints. |
| 14 | Non-yielding or delayed response | Built here | `wave_2_non_yielding_*` uses the norm-set oncoming paths with robot repulsion switched off. The pedestrian still responds to walls. [*HuNavSim 2.0*][hunav] motivates varying responses to the robot. |
| 15 | Person approaching the robot or child-specific encounter | Built here, oncoming approach | `wave_2_approach_*` is an oncoming approach and pass on a fixed path: a walker heads for the robot from ahead, meets it, passes and walks on along the footway. The first version used a target tied to the robot, so the walker turned round and pursued it. Pursuit is no longer covered. Child-specific perception and size are outside this model. |
| 16 | Dog and handler with leash | Not built | A tether creates an obstacle between two moving bodies, which independent pedestrians cannot represent. |
| 17 | Cyclist, scooter rider or skateboarder | Not built | The rider needs a body and steering model. Protocol target speeds are **UNVERIFIED** as speed ranges for shared footways. |
| 18 | Another delivery robot | Not built | A second active robot requires its own planner and observations. |
| 19 | Emergence from a doorway | Built here | `wave_2_side_entry_*` releases a pedestrian from behind the doorway wall. [Euro NCAP's *AEB/LSS VRU Systems Test Protocol*, §2.2][euroncap] supplies the obstructed-crossing pattern. |
| 20 | Emergence from behind an object or another person | Built here, fixed occluder | `wave_2_delayed_second_*` releases the second pedestrian behind a fixed wall after the first clears the route. Occlusion caused solely by the first pedestrian is outside this setup. |
| 21 | Track loss, reacquisition and range entry | Not built | The 0.2.0 tracker can hold a lost track. This grid has no controlled loss-and-reappearance sequence. |
| 22 | Wet, icy, uneven or sloped ground | Not built | A surface-specific braking rate is **UNVERIFIED**. The drive model also omits tipping and wheels falling into gaps. |
| 23 | Darkness, glare, rain, fog or sensor obstruction | Not built | These conditions need a sensor model that changes with weather or lighting. |
| 24 | Delivery stop, restart and reversing recovery | Not built | A delivery stop needs an operational hold, a restart policy and a measure of access obstruction. |
| 25 | Stale map, localization error or lost communication | Not built | Each failure needs a defined fault and fallback. |

## Wave 2 design

The [scenario matrix][matrix] has five paired encounter families. Each has
three nominal headways and two footway widths, for six events and six controls.
The control uses the same map, seed, pedestrian start and walking speed.
A hidden pedestrian stays in the side passage in its control. A moving
pedestrian keeps its original goal. The first pedestrian in the delayed-second
pair crosses in both episodes.

Every script leaves the footway free again. A pedestrian from the side doorway
pauses for 2.0 s at the end of the crossing, the dwell of the stopping leader, and
then walks along the footway away from the robot. The pause keeps the meeting
at the longer headways, where the robot reaches the pedestrian at that point. The
first pedestrian of the delayed-second pair brakes at the turn into the footway and walks on
without a pause, in the control too. Pedestrians who walk toward the robot, and those who turn back, go on past the
robot's start area. Where the crossing needs more than 2 m/s, the pedestrian goes on at
1.6 m/s, the speed of the same scene at the longer headways. The list of all changed
walks is in [scripted_walk_ends.csv](analysis/scripted_walk_ends.csv).

The robot has the same drive as in the main campaign, including reverse up to
0.5 m/s. The script starts or changes a pedestrian's motion. After that the
pedestrian avoids the robot as in the main campaign, in both members of every
pair and in the queue, clutter and approach cells. Only the two oncoming
`wave_2_non_yielding_*` cells switch this avoidance off. That is the treatment
of their family, and the foundation register (F-14) lists it as an exception.

Several controls share identical inputs. Without the name and the encounter
switch, the 30 controls hold 15 distinct scenarios, because a control without
its script can repeat across headways. Settings also differ in more than width
and headway. On the 2.50 m footway the side-entry walker moves at 2.25 m/s at
the short headway and 1.60 m/s otherwise. The stopping leader brakes at
3.0 m/s² on the 1.80 m footway, 2.5 m/s² at the short headway on the 2.50 m
footway and 1.5 m/s² at the two longer ones.

| Encounter | Proximity reference and action |
| --- | --- |
| Concealed side entry | The robot approaches the crossing point. A stationary pedestrian starts walking through a 0.90 m side doorway. |
| Blind corner | The robot approaches a side branch. A stationary pedestrian walks out, turns toward the robot and then walks to the side of the footway. |
| Sudden stop | The robot closes on a moving leader. Its pedestrian speed cap drops in steps until the leader stops, then the leader dwells and resumes. |
| Delayed second | The first pedestrian clears the route and the robot approaches the crossing point. A second pedestrian starts walking from farther inside the same entrance. |
| Turn-back | The robot closes on a moving pedestrian. The pedestrian aims for its starting point and the walking model changes direction under its usual forces. Past the starting point it walks on behind the robot's start area. |

At the design speed of 1.67 m/s from the campaign plant, 0.6, 1.0 and 1.6 s
give 1.00, 1.67 and 2.67 m of robot travel. For a held pedestrian, the
release distance also gives the walker time to reach the robot's path. The
short headway on the wider footway uses a faster pedestrian so a straight
robot path can still meet the pedestrian after the cue. For a moving
pedestrian, the distance accounts for both body radii and the expected
forward or backward motion during the stop or turn.

Headway starts at the motion change, or at tracked visibility if the change
was hidden. It ends at first contact on the nominal straight run.
In a run, the robot may slow early, approach off center or never reach the
gate. The event is logged at its release or target change. For hidden actors,
the separate first-visible time comes from the observation tracker. The
nuisance draws vary the pedestrian's start by up to 0.06 m, walking speed by
up to 0.08 m/s and trigger time setting by up to 0.06 s. The seed fixes all
three draws, independent of planner and control assignment.

A moving event requires the robot to trail the walker within the combined
body radii laterally. Report trigger rates by planner and cell alongside the
paired outcomes. Keep unfired event episodes in their assigned arm, and use
fired episodes for timing summaries. The runner accepts straight authored
robot routes in increasing x, moving walkers in the same direction before the
event, and release holds that begin at reset. For delayed second entries, the
first pedestrian clears the route toward decreasing y.

The development calibration used Goal, which continues toward the endpoint
through the encounter. One run per event cell gave cue-to-contact intervals
of 0.6–0.7, 0.9–1.0 and 1.5–1.7 s for the three target bands. The largest
immediate braking-demand estimate at the cue was 2.40 m/s², compared with the
configured 2.5 m/s² braking limit. These measurements describe the reference
encounters on one development seed.

Goal drives straight at full speed and so reaches each encounter as early as
any planner can. With reverse and pedestrian avoidance as above, it was run on
the development seeds 1001 to 1010 in all 68 cells. Every one of the 300 event
runs fired, and no control fired. Each turn-back leader walked forward before
the trigger. At the 0.6 s headway the robot was only 1.25 to 1.45 m behind
the walker at the trigger. There the walker's avoidance of the robot cancels
most of the scripted reversal: it walked back faster than 0.10 m/s in 10 of 20
runs, against 40 of 40 at the longer headways and 20 of 20 with avoidance
switched off. That short-headway cell is therefore closer to a stop than to a
turn. Each stopping leader on the 2.50 m footway at the short headway
came to rest before contact. Each queue and blockage started moving while the
robot was still behind the front walker, 4.5 to 7.5 m away.
`tests/benchmark/test_footway_wave_2.py` repeats these retimed checks on the
same ten seeds.

The five dynamic priorities use the concealed and delayed crossings, two
non-yielding walkers, two queues with timed departure, two asymmetric
clutter cells, and the stop and turn-back events plus two robot approaches.
For the clutter cells the road-side edge is the line at `y = 1.0 m`.
A footprint extending over the line counts as an edge crossing. The flat
road-side strip carries no vehicle traffic. The closed geometry has no passage
for a 0.35 m-radius robot and lives in a [separate preflight fixture][closed].

## Episode fields

The map runner writes `algorithm_metadata.encounter` for the event and its
control. `trigger_fired` is true only for robot proximity. Trigger step and
simulated time count from reset. The trigger time is null if the event does
not fire. Impact speed is the robot's speed at its first pedestrian contact
and is null if the episode has no pedestrian contact. Minimum distance is
the standard center-to-center measure over the episode.

Required deceleration is the constant braking rate that would stop the robot
before the conflict point, leaving the sum of the two radii. It is evaluated
at the first event cue with the robot's measured speed and no reaction delay.
The moving case uses the pedestrian's position at the cue, a stationary-target
approximation. Null means the cue was absent or the target was already within
the calculated stopping boundary. This value estimates braking demand in the
simulated encounter.

The response window starts at the motion change, or at first tracked visibility
if that occurs later for a concealed actor. It ends at contact or at the target
headway plus 0.5 s, whichever comes first. The runner marks braking when speed
drops by at least 0.25 m/s over the window and evasion when the robot moves at
least 0.20 m sideways from its heading at the cue. The fields describe motion.
A control or a run without a cue has response `none`.

## Campaign size

The [wave 2 campaign][campaign] has 60 paired encounter cells plus eight
additional dynamic cells. Its inventory is **68 × 10 planners × 30 seeds =
20,400 episodes**. The blocked fixture is outside this inventory.

**Unmeasured estimate.** At the rate budgeted for the main 0.2.0 campaign in
[its run plan][main-rate] (433.5 CPU hours over 40,320 episodes from an earlier
paired run), wave 2 would use about 263 CPU hours. Dividing by 40 concurrent
workers gives 6.6 hours at full utilization. Planner mix, episode length and
worker utilization can change wall time.

[efa]: https://verlag.fgsv-datenbanken.de/tagungsbaende?_titel=Empfehlungen+f%C3%BCr+Anlagen+des+Fu%C3%9Fg%C3%A4ngerverkehrs&order%5Bfa_nr%5D=A&p=5&tagungsband=2632
[door]: https://www.leitfadenbarrierefreiesbauen.de/handlungsfelder/erschliessung/8-tueren?tx_onleitfaden_gliederungspunkt%5Bkapitel%5D=35
[francis]: https://arxiv.org/html/2306.16740v4
[iso34503]: https://www.iso.org/standard/78952.html
[sidewalkbench]: https://arxiv.org/html/2606.16953v1
[prowag]: https://www.access-board.gov/prowag/technical.html#r302
[sharing]: https://www.mdpi.com/2414-4088/7/5/53
[hunav]: https://arxiv.org/html/2507.17317v1
[euroncap]: https://cdn.euroncap.com/cars/assets/euro_ncap_aeb_lss_vru_test_protocol_v451_cb0d5dfd0a.pdf
[matrix]: ../configs/scenarios/footway_wave_2_v0_2_0.yaml
[closed]: ../configs/scenarios/footway_wave_2_infeasible_v0_2_0.yaml
[campaign]: ../configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_wave_2.yaml
[main-rate]: https://github.com/ll7/robot_sf_ll7/issues/10648
