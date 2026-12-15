# Does a longer doorway change how a robot and pedestrians pass?

This exploratory study varies the thickness of the wall around a 3.297 m doorway
from 0.1 to 3.0 m. The 2.0 m reference is byte-identical to the ordinary doorway
map used by benchmark release 0.0.8. The other four maps change only the two
interior wall rectangles. The wall centre line, opening, routes and spawn and
goal zones are fixed. The authored robot route is 10.044 m at every length.

The campaign uses the three release densities (3, 6 and 9 pedestrians) and
the goal, ORCA, SocNav sampling, hybrid v4 and PPO release configurations. It
keeps the original scenario names so the hybrid selects the same
scenario-specific settings. The five lengths use the same 30 development
seeds at each density and for each planner.

## What the measures count

The trace tracks each agent's centre in the rectangle between the two doorway
faces. Straight lines between adjacent samples give entry and exit times, even
if the agent crosses the 0.1 m threshold between samples. A missing sample
or apparent speed above 10 m/s breaks the track so a reset or jump does not
create a crossing.

- **Waiting time.** Count time before the first passage visit when an agent moves
  more slowly than 0.10 m/s, is within 1.0 m outside its approach face and is
  between the sides of the opening. The robot approaches from the right and
  the pedestrian route approaches from the left. An agent qualifies if it
  reaches that approach band or the passage. For an agent that only reaches the
  band, count waiting until the episode ends.
- **Robot backs out.** The robot enters at a doorway face and later leaves the
  passage through the same face during that visit. The episode counts once
  if this happens at least once. The rate uses episodes in which the robot
  entered. The robot can turn around to leave on the entry side.
- **First to clear.** For each robot and pedestrian visit pair that shares
  positive time inside the passage, compare when each agent reaches its
  far face from inside. An agent's far face is the opposite face from its
  entry. If a visit starts inside or enters from the side, use the authored
  route direction. Record robot first, pedestrian first, a tie, or neither
  clears. The rates use all overlapping pairs, including those where one or
  both visits end inside the passage.

Success requires collision-free goal completion. Collision rates show the
share of episodes with a pedestrian or wall collision. Close clearance is the
mean share of steps per episode with a nearest-pedestrian surface gap from
0 to under 0.50 m. Time to goal is elapsed time for successful episodes.

## Results

From 2 to 3 m, the success rate fell by 12–13 percentage points across the three densities. Robots that reached the doorway waited 0.86–2.01 seconds longer. The paired 95% intervals excluded zero for both changes at every density. At the highest density, where starting positions matched across lengths, successful runs took 3.99 seconds longer (95% interval 2.54–5.48 s).

Pedestrian waiting and pedestrian collision rates changed in different directions across densities. Robots rarely backed out. The robot and a pedestrian shared the passage in 50 pairs of visits, all at 2 or 3 m. These few visits leave the order of exit uncertain.

Pedestrian reset positions differed across lengths in 30 of 150 matched
planner-and-seed groups at each of the two lower densities. The simulator
rejects positions where the body would overlap a wall. The results describe
the combined effect of longer walls on the rollout and on that initial
placement rule. At the highest density all reset positions matched.

## Evidence and reproduction

The tables and plots come from the verified replay. The [archive record](custody.md)
identifies the replay and records how it differs from the original acquisition.

[Summary data](summary.csv) gives each length and density, both pooled across the
fixed planner roster and for each planner. The interval columns give pointwise
95% intervals from resampling whole seed blocks. The difference columns use
the same draws for each length and the 2.0 m reference. An empty value indicates
an undefined rate or mean. Zero-event intervals describe the observed seeds
and can collapse to zero.

- [Waiting time by passage length](waiting.png)
- [Robot back-outs by passage length](backout.png)
- [First to clear by passage length](clear_order.png)
- [Inputs and artifact hashes](manifest.json)
- [Episode execution flags and raw trace hashes](execution.csv)

Retrieve and verify the archived replay as described in the archive record. From
this repository, point the analysis at the archive's `raw-traces` directory.

```bash
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 \
  uv run --frozen --extra viz python -m scripts.analysis.doorway_passage_length.summarize \
  raw-traces results episode-measures.jsonl.gz
```

This study is limited to one simulated doorway, one crowd model and the named
planners. It uses development seeds and has exploratory evidence status.
