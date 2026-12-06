"""Opt-in paired main-suite sweep for the map worker thread cap."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from scripts.validation.run_empty_world_sweep import DEFAULT_SEEDS, REPO_ROOT

SCENARIOS = ("francis2023_blind_corner", "classic_head_on_corridor_low")
CLOCK_FIELDS = ("timestamps.start", "timestamps.end", "wall_time_sec", "timing.steps_per_second")


def _read_episodes(root: Path) -> dict[tuple[str, str, int], bytes]:
    """Return canonical bytes of each raw record keyed by its episode slot."""
    episodes = {}
    for path in sorted(root.glob("campaigns/empty_world_main/runs/*/episodes.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            slot = (path.parent.name, row["scenario_id"], row["seed"])
            assert slot not in episodes, "duplicate raw episode slot"
            for field in CLOCK_FIELDS:
                parent, sep, key = field.partition(".")
                del (row[parent] if sep else row)[key if sep else parent]
            episodes[slot] = json.dumps(row, sort_keys=True, separators=(",", ":")).encode()
    return episodes


@pytest.mark.slow
@pytest.mark.skipif(
    not os.environ.get("RSF_WORKER_THREAD_EVIDENCE_DIR"),
    reason="Set RSF_WORKER_THREAD_EVIDENCE_DIR to run the full-trace 56-pair sweep",
)
def test_worker_thread_cap_preserves_episode_bytes() -> None:
    """Compare all raw episode fields except four wall-clock leaves."""
    evidence = Path(os.environ["RSF_WORKER_THREAD_EVIDENCE_DIR"]).resolve()
    evidence.mkdir(parents=True, exist_ok=True)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    env = os.environ.copy()
    # Keep the host's one-thread budget on both sides, including the opt-out control.
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMBA_NUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "TF_NUM_INTEROP_THREADS",
    ):
        env[name] = "1"
    # Native env vars cap intra-op work. The wrapper also caps Torch inter-op for the control.
    command = [
        sys.executable,
        "-c",
        "import torch; torch.set_num_threads(1); torch.set_num_interop_threads(1); "
        "from scripts.validation.run_empty_world_sweep import main; raise SystemExit(main())",
        "--head-sha",
        head,
        "--suite",
        "main",
        "--scenarios",
        *SCENARIOS,
        "--workers",
        "4",
        "--arm-isolation",
        "in_process",
        "--output-dir",
    ]
    labels = ("opt-out", "default")
    assert all(not (evidence / label).exists() for label in labels), (
        "Use a fresh evidence directory"
    )

    def run_sweep(label: str) -> tuple[dict[tuple[str, str, int], bytes], str, float]:
        """Run one four-worker acquisition and return its records and digest."""
        output = evidence / label
        launch_env = env.copy()
        if label == "opt-out":
            launch_env["ROBOT_SF_PIN_WORKER_THREADS"] = "0"
        else:
            launch_env.pop("ROBOT_SF_PIN_WORKER_THREADS", None)
        with (evidence / f"{label}.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(
                [*command, str(output)],
                cwd=REPO_ROOT,
                env=launch_env,
                stdout=log,
                stderr=log,
                check=False,
            )
        assert result.returncode == 0, f"{label} sweep failed. See {evidence / f'{label}.log'}"
        metadata = json.loads((output / "execution_main.json").read_text(encoding="utf-8"))
        assert metadata["complete"] and metadata["trace_requested"]
        assert metadata["expected_slots"] == metadata["written_rows"] == 56
        episodes = _read_episodes(output)
        assert len(episodes) == 56
        assert len({slot[0] for slot in episodes}) == 14
        assert {slot[1] for slot in episodes} == set(SCENARIOS)
        assert {slot[2] for slot in episodes} == set(DEFAULT_SEEDS)
        digest_manifest = "\n".join(
            hashlib.sha256(episodes[slot]).hexdigest() for slot in sorted(episodes)
        ).encode()
        return episodes, hashlib.sha256(digest_manifest).hexdigest(), metadata["runtime_s"]

    # Both acquisitions together stay within the eight-worker budget.
    with ThreadPoolExecutor(max_workers=2) as executor:
        (control, control_digest, control_seconds), (default, default_digest, default_seconds) = (
            executor.map(run_sweep, labels)
        )
    assert control.keys() == default.keys(), "episode slot sets differ"
    matching = sum(control[slot] == default[slot] for slot in control)
    receipt = {
        "source_sha": head,
        "planner_configurations": 14,
        "scenarios": list(SCENARIOS),
        "development_repetitions": len(DEFAULT_SEEDS),
        "workers": 4,
        "workers_externally_limited_on_both_sides": True,
        "excluded_fields": list(CLOCK_FIELDS),
        "paired_episodes": len(control),
        "byte_identical_episodes": matching,
        "canonical_record_digest_manifest_sha256": {
            "opt_out": control_digest,
            "default": default_digest,
        },
        "campaign_runtime_seconds": {
            "opt_out": control_seconds,
            "default": default_seconds,
        },
    }
    (evidence / "byte-identity.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    assert matching == len(control), f"{len(control) - matching} canonical episode records differ"
