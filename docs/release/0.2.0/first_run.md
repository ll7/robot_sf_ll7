# First planner runs on Robot SF 0.2.0

Use a Git clone of Robot SF with a clean working tree, uv and Bash. Keep this page open
in a browser. Switching to the tag loads the matching campaign files and
replaces the local documentation with the version shipped in that release.
Run the blocks in order from the checkout root in the same shell.

## One trip each for eight planners

Fetch the release tags so older clones can find the release. If you already
have the tag and are offline, skip the fetch. Check that the last command
prints `0.2.0` before continuing.

```bash
git fetch --tags
git switch --detach 0.2.0
git describe --tags --exact-match
```

Install the dependencies and give Matplotlib a writable configuration and font
cache directory. This setting applies only to Matplotlib. uv also needs
write access to its own cache.

```bash
export MPLCONFIGDIR="$PWD/output/matplotlib"
mkdir -p "$MPLCONFIGDIR"
uv sync --all-extras
```

The following block runs one head-on encounter per planner with one worker.
In a low-priority run on a shared machine, the eight trips took about six
minutes and the paired drives below took another 77 seconds. Times vary by
machine. The runner can go quiet for a while between planners.

The example reads the [campaign configuration][campaign] and the first draw
from the [development set][draws] in the 0.2.0 checkout. It writes a practice
copy without the full inventory check, then passes that copy to the runner.
Start with an unused `output/practice` directory. Move earlier results aside
before repeating the example.

[campaign]: https://github.com/ll7/robot_sf_ll7/blob/0.2.0/configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml
[draws]: https://github.com/ll7/robot_sf_ll7/blob/0.2.0/configs/benchmarks/releases/seed_sets_v0_2_0_development.yaml

```bash
(
set -e
practice_config=output/practice/practice.yaml
uv run python - "$practice_config" <<'PY'
import sys
from pathlib import Path
import yaml

benchmarks = Path("configs/benchmarks")
practice = Path(sys.argv[1])
out = practice.parent
out.mkdir(parents=True)
draw = out / "seeds.yaml"
dev = benchmarks / "releases" / "seed_sets_v0_2_0_development.yaml"
draw.write_text(yaml.safe_dump({"practice": yaml.safe_load(dev.read_text())["development_v0_2_0"][:1]}))
source = benchmarks / "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_main.yaml"
cfg = yaml.safe_load(source.read_text())
cfg.pop("episode_inventory")
cfg.update(name="practice", workers=1, scenario_candidates=["francis2023_frontal_approach"],
           seed_policy=dict(mode="seed-set", seed_set="practice", seed_sets_path=str(draw)))
forecast = {"prediction_planner", "predictive_cem"}
cfg["planners"] = [p for p in cfg["planners"] if p["key"] not in forecast]
practice.write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
uv run python scripts/tools/run_camera_ready_benchmark.py --config "$practice_config" \
  --output-root output/practice/results --campaign-id practice \
  --arm-isolation subprocess --skip-publication-bundle
)
```

Expect eight files under `output/practice/results/practice/runs/*/episodes.jsonl`,
each with one record. Check `algorithm_metadata.status` for `ok`. The top-level
`status` describes how the trip ended. A collision or timeout is a valid ending.

## Choose planners

| Planner keys | What you need after installation |
| --- | --- |
| `goal`, `social_force`, `orca`, `socnav_sampling`, `sacadrl`, `risk_dwa` | Included in the practice run |
| `hybrid_rule_v4_fast_progress_static_escape`, `hybrid_rule_v4_fast_progress_static_escape_continuous` | Both included in the practice run |
| `prediction_planner` | Requires separate v3 forecast weights |
| `predictive_cem` | Requires the same v3 forecast weights |

For a smaller run, filter `cfg["planners"]` by `key`. For all ten, first follow
the [checkpoint instructions](https://github.com/ll7/robot_sf_ll7/blob/0.2.0/configs/training/predictive/predictor_v0_2_0_world_v3_h20.md#using-the-checkpoint)
and verify the file size and SHA-256. A registry URL alone cannot confirm
availability. Only after verification, remove the filter and use a fresh output
directory. The [release guide](https://github.com/ll7/robot_sf_ll7/blob/0.2.0/docs/release/0.2.0/release_notes.md#one-practice-trip-per-planner)
describes the full set.

## Compare one drive with and without pedestrian response

After the eight-planner run, reuse its scenario, draw, pedestrian targets and
`goal` controller. Replace the scenario-specific time budget in both copies with
600 steps of 0.1 seconds (60 seconds maximum). The planner decides every 0.1
seconds. Only the pedestrian response to the robot changes between the two runs.
The robot remains present and can still collide with a pedestrian.

```bash
(
set -e
uv run python - <<'PY'
from hashlib import sha256
from pathlib import Path
import yaml

out = Path("output/practice")
cfg = yaml.safe_load((out / "practice.yaml").read_text())
cfg["planners"] = [p for p in cfg["planners"] if p["key"] == "goal"]
schedule = out / "horizons.yaml"
scene, = cfg["scenario_candidates"]
entry = {"recommended_horizon_steps": 600, "status": "practice"}
schedule.write_text(yaml.safe_dump({"scenarios": {scene: entry}}))
cfg["scenario_horizons"] = str(schedule)
cfg["scenario_horizons_sha256"] = sha256(schedule.read_bytes()).hexdigest()
sim = cfg["scenario_overrides"]["simulation_config"]
sim["interventions"] = {"decision_period_s": 0.1}
for name, active in [("respond", True), ("ignore", False)]:
    cfg["name"] = name
    sim["prf_config"] = {"is_active": active}
    (out / f"{name}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
PY
for arm in respond ignore; do
  uv run python scripts/tools/run_camera_ready_benchmark.py --config "output/practice/$arm.yaml" \
    --output-root output/practice/results --campaign-id "$arm" \
    --arm-isolation subprocess --skip-publication-bundle
done
)
```

Read the two `goal__differential_drive/episodes.jsonl` files under
`output/practice/results/{respond,ignore}/runs/`. The check below expects the
original eight planners and both paired runs. It prints the run, planner,
planner status, effective robot response and ending. Look for `True` in
`respond` and `False` in `ignore`. The endings can be the same.

```bash
uv run python - <<'PY'
import json
from pathlib import Path

root = Path("output/practice/results")
for name, expected in [("practice", 8), ("respond", 1), ("ignore", 1)]:
    files = sorted((root / name / "runs").glob("*/episodes.jsonl"))
    assert len(files) == expected, name
    for path in files:
        row = json.loads(path.read_text())
        status = row["algorithm_metadata"]["status"]
        active = row["release_design_parameters"]["pedestrian_robot_force_enabled"]
        print(name, path.parent.name, status, active, row["status"])
        assert status == "ok" and active == (name != "ignore")
        if name != "practice":
            params = row["scenario_params"]
            assert params["run_dt"] == 0.1
            assert params["simulation_config"]["interventions"]["decision_period_s"] == 0.1
        if name == "respond":
            first = row
        if name == "ignore":
            for key in ("seed", "scenario_id", "algo", "horizon"):
                assert row[key] == first[key], key
            assert row["horizon"] == 600
            assert params["single_pedestrians"] == first["scenario_params"]["single_pedestrians"]
PY
```
