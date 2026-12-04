# Passing bays and split walkways

Robot SF is a simulator for studying how a robot moves around people. This development smoke run checks whether two new layouts expose yielding and route choice. The inputs and results apply to the development run only. A future benchmark would need its own review and pinning before these layouts could support thesis findings.

## Layouts

| Layout | Robot route | Pedestrians |
| --- | --- | --- |
| Passing bays every 12 or 20 m | A 2.40 m track and bays 4.40 m wide and 4.00 m long | One, two or three oncoming pedestrians marked at the far end |
| Symmetric island | Two waypoints with an 8 m long island between them. The branches are each 5.50 m wide. | One pedestrian per branch, in opposing directions |
| Asymmetric island | The island shifts 1.50 m across the walkway, leaving branches 4.00 and 7.00 m wide | The same opposing flows |

The 2.00 m robot and 0.80 m wide pedestrian need 2.80 m to fit side by side. The track is 0.40 m short, and the bays leave 1.60 m of combined clearance. To pass an oncoming pedestrian, one of them must yield where the track widens. The fixed counts give each tier an oncoming pedestrian and put every start at the far end. The density setting is zero because the SVG markers supply the pedestrians.

On the island maps, the straight line joining the robot waypoints crosses the island. Those waypoints give the planner a destination and leave the branch choice open. The robot's start and goal lie on the same line in both maps. The blue dashed line shows that goal direction. Orange circles show pedestrian starts when filled and goals when open. Each image is a direct PNG render of its SVG.

| Geometry | Low | Medium | High |
| --- | --- | --- | --- |
| 12 m spacing | [PNG](../../img/newgeom_micromobility/newgeom_passing_bays_12m_low.png) | [PNG](../../img/newgeom_micromobility/newgeom_passing_bays_12m_medium.png) | [PNG](../../img/newgeom_micromobility/newgeom_passing_bays_12m_high.png) |
| 20 m spacing | [PNG](../../img/newgeom_micromobility/newgeom_passing_bays_20m_low.png) | [PNG](../../img/newgeom_micromobility/newgeom_passing_bays_20m_medium.png) | [PNG](../../img/newgeom_micromobility/newgeom_passing_bays_20m_high.png) |

[Symmetric island PNG](../../img/newgeom_micromobility/newgeom_island_symmetric.png) · [Asymmetric island PNG](../../img/newgeom_micromobility/newgeom_island_asymmetric.png)

## Reproduce the development run

Use the [scenario set](../../../configs/scenarios/sets/newgeom_micromobility_dev_v1.yaml) and [smoke config](../../../configs/benchmarks/newgeom_micromobility_smoke_v1.yaml). The 0.0.8 authored planner roster supplies the ORCA, SocNav sampling, continuous hybrid v4 and goal settings. Continuous hybrid v4 had the highest observed success among the hybrids in the 0.0.8 thesis table, which was the selection criterion for this smoke run.

Use the map batch runner. It checks planner prerequisites and validates episodes against the episode schema. The camera-ready campaign wrapper additionally requires a clear authored line between waypoints, so it rejects the island maps. The footprint checks below verify a path through each branch.

From the repository root, after installing the locked environment, run the following in a fresh output directory. Goal and ORCA each use one batch. Each of the other planners uses a separate process per scenario. The acquisition ran up to ten of those single-worker batches at a time.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy
run_batch() {
uv run --locked python - "$@" <<'PY'
import sys
from pathlib import Path

from robot_sf.benchmark.camera_ready._config import (
    _load_campaign_scenarios,
    load_campaign_config,
)
from robot_sf.benchmark.map_runner.map_runner import run_map_batch

cfg = load_campaign_config(Path("configs/benchmarks/newgeom_micromobility_smoke_v1.yaml"))
scenarios = _load_campaign_scenarios(cfg)
assert len(scenarios) == 8
assert all(list(row["seeds"]) == list(range(1001, 1021)) for row in scenarios)
planner_key = sys.argv[1]
scenario_id = sys.argv[2] if len(sys.argv) > 2 else None
out = Path("output/benchmarks/newgeom_micromobility_smoke") / planner_key
if scenario_id:
    scenarios = [row for row in scenarios if row["name"] == scenario_id]
    assert len(scenarios) == 1
    out /= scenario_id
out.mkdir(parents=True)
for planner in cfg.planners:
    if planner.key != planner_key:
        continue
    summary = run_map_batch(
        scenarios,
        out_path=out / f"{planner.key}.jsonl",
        schema_path="robot_sf/benchmark/schemas/episode.schema.v1.json",
        scenario_path=Path.cwd() / "scoped_scenarios.json",
        provenance_scenario_path=cfg.scenario_matrix_path,
        horizon=cfg.horizon,
        dt=cfg.dt,
        record_forces=cfg.record_forces,
        record_simulation_step_trace=cfg.record_simulation_step_trace,
        algo=planner.algo,
        algo_config_path=str(planner.algo_config_path) if planner.algo_config_path else None,
        benchmark_profile=planner.benchmark_profile,
        socnav_missing_prereq_policy="fail-fast",
        observation_mode=planner.observation_mode or cfg.observation_mode,
        workers=cfg.workers,
        resume=cfg.resume,
    )
    if summary.get("failed_jobs") != 0:
        raise RuntimeError(f"Failed jobs or unavailable planner for {planner.key}")
PY
}

run_batch goal || exit
run_batch orca || exit
for planner in socnav_sampling hybrid_rule_v4_fast_progress_static_escape_continuous; do
  for scenario in newgeom_passing_bays_{12m,20m}_{low,medium,high} newgeom_island_{symmetric,asymmetric}; do
    run_batch "$planner" "$scenario" || exit
  done
done
```

The [manifest](manifest.json) records the source commits, locked inputs, SHA-256 digests and seeds.
The [episode table](episodes.csv) contains one row for each planner, scenario and seed.
The raw step traces are retained separately. The standalone scenario set leaves seed selection to the smoke config.

## Check the geometry

The map verifier checked all eight SVGs. A footprint check measured the distance from the robot path and every point in each start and goal zone to the closest obstacle. It subtracted the appropriate radius and checked for positive clearance. It also checked the pedestrian routes and the separation between every pair of starts. The corridor centerline and the paths into and out of each bay had at least 0.20 m of robot clearance.

The island check used feasible paths via x = 14 m before the island and x = 28 m after it. The symmetric paths used y = 3.75 m and y = 14.25 m, with 1.75 m clearance each. The asymmetric paths used y = 3.00 m and y = 13.50 m, with 1.00 m and 2.00 m clearance respectively. These paths serve only as geometry checks.

## Read the results

- Success uses the runner's success flag. A collision run has a collision outcome or at least one typed collision sample. The typed count sums pedestrian, robot and wall collision samples.
- Close-clearance share divides the number of steps with nearest pedestrian surface clearance from 0 to less than 0.50 m by all recorded steps in that scenario and planner. Time to goal averages the last trace time over successful runs.
- Island side uses the robot's first eastbound crossing of the island midpoint at x = 21 m, interpolated between recorded positions. The y coordinate places it above, below or within the island's vertical span. Runs that stop before that point are counted separately.
- A wait spans at least ten consecutive 0.1 s samples at no more than 0.10 m/s with a pedestrian center within 5 m of the robot center. A wait in a bay also stays within 1 m of a bay's center along the track and in its widened portion at y = 3.80 to below 4.60 m. A retreat into a bay means the robot entered that area with a pedestrian within 5 m after losing at least 0.40 m of forward progress in the preceding 2 s. The trace also records whether the robot entered with a backward body speed of at least 0.10 m/s. These are counts of runs with an event, and a run can count in more than one column.

The geometry fixes where people can pass. The pedestrian and robot models determine whether they yield. The 0.0.8 setup caps reverse driving at zero, even though a robot can still turn and drive back toward a bay. These runs describe the four configurations on the supplied layouts. The upper pedestrian walks against the robot’s direction, and the lower pedestrian walks with it even in the symmetric layout.
