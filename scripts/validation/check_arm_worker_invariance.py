"""Replay the first scenario of each isolated pilot arm at two workers.

Run on the pilot node with the campaign root as the sole argument. Findings
are advisory. Only the receipt records differences or incomplete comparisons.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from robot_sf._numerical_thread_env import THREAD_ENV_VARS
from robot_sf.benchmark.camera_ready._config import _campaign_scenario_id
from robot_sf.benchmark.worker_invariance import invariant_view
from robot_sf.training.ppo_campaign_world import is_development_seed


def _run(payload: dict[str, Any]) -> None:
    """Use the same subprocess entry point and prepared inputs as the pilot."""
    proc = subprocess.run(
        [sys.executable, "-m", "robot_sf.benchmark.camera_ready.resource_lifecycle"],
        input=json.dumps(payload),
        env={**os.environ, **dict.fromkeys(THREAD_ENV_VARS, "1")},
        capture_output=True,
        text=True,
        check=True,
    )
    if json.loads(proc.stdout)["summary"]["status"] != "ok":
        raise RuntimeError("Replay did not complete successfully")


def _rows(path: Path, scene: str, cohort: list[int]) -> dict[int, dict[str, str]]:
    """Read one complete scenario, retaining exact JSON values for field comparisons."""
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["scenario_id"] != scene:
                continue
            key = row["seed"]
            if key in rows:
                raise ValueError("Duplicate episode")
            rows[key] = {
                name: json.dumps(value, sort_keys=True)
                for name, value in invariant_view(row).items()
            }
    if rows.keys() != set(cohort):
        raise ValueError("Incomplete scenario")
    return rows


def _compare(arm: Path) -> dict[str, Any]:
    """Replay one development scenario without resuming or altering the pilot."""
    params = json.loads((arm / "arm_params.json").read_text(encoding="utf-8"))
    width = params["workers"]
    if width <= 2:
        raise ValueError("Pilot must use more workers than replay")
    scenario = json.loads((arm / "scoped_scenarios.json").read_text(encoding="utf-8"))[0]
    cohort = scenario["seeds"]
    if not cohort or not all(is_development_seed(value) for value in cohort):
        raise ValueError("Replay requires a development cohort")
    scene = _campaign_scenario_id(scenario)
    original = _rows(arm / "episodes.jsonl", scene, cohort)
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        scoped = root / "scoped_scenarios.json"
        scoped.write_text(json.dumps([scenario]), encoding="utf-8")
        episodes = root / "episodes.jsonl"
        params.update(
            workers=2,
            resume=False,
            scoped_scenarios_path=str(scoped),
            episodes_path=str(episodes),
            summary_path=str(root / "summary.json"),
        )
        _run(params)
        replay = _rows(episodes, scene, cohort)
    fields = {
        field
        for key, row in original.items()
        for field in row.keys() | replay[key].keys()
        if row.get(field) != replay[key].get(field)
    }
    return {"status": "fail" if fields else "pass", "fields": sorted(fields), "workers": [width, 2]}


def main(argv: list[str] | None = None) -> int:
    """Record every arm independently so a finding never blocks readiness."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    root = parser.parse_args(argv).campaign
    arms = {}
    for arm in sorted((root / "runs").glob("*/")):
        try:
            result = _compare(arm)
        except (
            OSError,
            ValueError,
            LookupError,
            TypeError,
            AttributeError,
            RuntimeError,
            subprocess.SubprocessError,
        ) as exc:
            # Error messages can contain run inputs. Only record the category.
            result = {"status": "error", "reason": type(exc).__name__}
        arms[arm.name] = result
    statuses = {result["status"] for result in arms.values()}
    status = (
        "error" if not arms or "error" in statuses else "fail" if "fail" in statuses else "pass"
    )
    receipt = {"worker_invariance": status, "arms": arms}
    (root / "worker_invariance.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
