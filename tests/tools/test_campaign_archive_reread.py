"""Exercise the publication re-read command with valid and changed campaign rows."""

# evidence-writer-exempt: all fixtures below are synthetic archives under pytest tmp_path.

from __future__ import annotations

import csv
import json
import tarfile
from typing import TYPE_CHECKING

import pytest

from robot_sf.benchmark.camera_ready.campaign import _CAMPAIGN_TABLE_HEADERS, _score_table_headers
from scripts.tools.benchmark_publication_bundle import main

if TYPE_CHECKING:
    from pathlib import Path

CONTACT_COLUMNS = (
    "pedestrian_contact_active_count",
    "pedestrian_contact_passive_count",
    "pedestrian_contact_passive_friendly_count",
)


@pytest.fixture
def payload(tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """Write two episodes and the independently calculated results for one arm."""
    root = tmp_path / "bundle" / "payload"
    reports = root / "reports"
    ledgers = root / "runs" / "goal__differential_drive"
    reports.mkdir(parents=True)
    ledgers.mkdir(parents=True)
    (root / "campaign_manifest.json").write_text('{"snqi_weights_path": null}', encoding="utf-8")
    arm = {"planner_key": "goal", "kinematics": "differential_drive"}
    episodes = [
        {
            "episode_id": f"episode-{index}",
            "scenario_id": f"scenario-{index}",
            "seed": 1001,
            "metrics": {"success": 1.0, "collisions": 0.0, "near_misses": near_misses},
        }
        for index, near_misses in enumerate((0.0, 2.0))
    ]
    has_diagnostics = getattr(request, "param", False)
    if has_diagnostics:
        episodes[0]["first_pedestrian_contact"] = {"classification": "active"}
        episodes[0]["metrics"].update(success=0.0, collisions=1.0)
    (ledgers / "episodes.jsonl").write_text(
        "".join(json.dumps(episode) + "\n" for episode in episodes), encoding="utf-8"
    )
    with (reports / "seed_episode_rows.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*arm, "episode_id", "scenario_id", "seed"])
        writer.writeheader()
        writer.writerows(
            {**arm, **{key: episode[key] for key in ("episode_id", "scenario_id", "seed")}}
            for episode in episodes
        )

    row = {
        **arm,
        "status": "ok",
        "episodes": 2,
        "episodes_total": 2,
        "episodes_excluded": 0,
        "success_mean": "1.0000",
        "collisions_mean": "0.0000",
        "total_collision_count_mean": "0.0000",
        "near_misses_mean": "1.0000",
        "ped_collision_count_mean": "nan",
        "obstacle_collision_count_mean": "nan",
        "time_to_goal_norm_mean": "nan",
        "path_efficiency_mean": "nan",
        "comfort_exposure_mean": "nan",
        "jerk_mean": "nan",
    }
    if has_diagnostics:
        row.update(
            success_mean="0.5000",
            collisions_mean="0.5000",
            total_collision_count_mean="0.5000",
            pedestrian_contact_active_count=1,
            pedestrian_contact_passive_count=0,
            pedestrian_contact_passive_friendly_count=0,
        )
    summary = {
        "runs": [{"planner": {"key": "goal", "kinematics": arm["kinematics"]}, "status": "ok"}],
        "planner_rows": [row],
    }
    (reports / "campaign_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    with (reports / "campaign_table.csv").open("w", encoding="utf-8", newline="") as stream:
        headers = _score_table_headers(_CAMPAIGN_TABLE_HEADERS, False)
        headers = tuple(column for column in headers if column not in CONTACT_COLUMNS)
        if has_diagnostics:
            headers += CONTACT_COLUMNS
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerow(row)
    return root


def _reread(payload: Path) -> int:
    """Create an exporter-shaped archive and call the public command."""
    archive = payload.parent.with_suffix(".tar.gz")
    with tarfile.open(archive, "w:gz") as handle:
        handle.add(payload.parent, arcname="bundle")
    return main(["reread", str(archive)])


@pytest.mark.parametrize(
    ("payload", "archived_count", "status"), [(True, "1", 0), (True, "2", 2)], indirect=["payload"]
)
def test_campaign_archive_reread_rebuilds_contact_counts(payload, capsys, archived_count, status):
    """An archived count must agree with the archived episode rows."""
    table = payload / "reports" / "campaign_table.csv"
    text = table.read_text(encoding="utf-8")
    table.write_text(text.replace(",1,0,0\n", f",{archived_count},0,0\n"), encoding="utf-8")
    assert _reread(payload) == status
    if status:
        assert "column pedestrian_contact_active_count" in capsys.readouterr().err


def test_campaign_archive_reread_requires_post_run_export(payload, capsys):
    """An archive without a final summary should point to the post-run exporter."""
    (payload / "reports" / "campaign_summary.json").unlink()

    assert _reread(payload) == 2
    assert capsys.readouterr().err == (
        "Campaign archive re-read failed: Missing reports/campaign_summary.json. "
        "After the campaign finishes, run benchmark_publication_bundle.py export "
        "--run-dir RUN_DIR and re-read that archive.\n"
    )


@pytest.mark.parametrize("seed_planner", ["=goal", "'=goal"], ids=["raw", "escaped"])
def test_campaign_archive_reread_matches_formula_like_arm_keys(payload, capsys, seed_planner):
    """Match the seed rows to the same arm with or without CSV escaping."""
    reports = payload / "reports"
    for filename, before, after in (
        ("campaign_summary.json", '"goal"', '"=goal"'),
        ("campaign_table.csv", "\ngoal,", "\n'=goal,"),
        ("seed_episode_rows.csv", "\ngoal,", f"\n{seed_planner},"),
    ):
        path = reports / filename
        path.write_text(path.read_text(encoding="utf-8").replace(before, after), encoding="utf-8")

    status = _reread(payload)
    result = capsys.readouterr()
    assert status == 0, result.err
    assert "Table rows verified = 1, episode records read = 2." in result.out


@pytest.mark.parametrize(
    ("archived_value", "status"),
    [("1.0000", 0), ("1.000000001", 0), ("1.0001", 2)],
)
def test_campaign_archive_reread_compares_float_cells(payload, capsys, archived_value, status):
    """Only numeric roundoff within the stated tolerance may pass."""
    table = payload / "reports" / "campaign_table.csv"
    text = table.read_text(encoding="utf-8")
    # The first 1.0000 is the independently specified success mean.
    table.write_text(text.replace("1.0000", archived_value, 1), encoding="utf-8")
    assert _reread(payload) == status
    result = capsys.readouterr()
    if status == 0:
        assert "Table rows verified = 1, episode records read = 2." in result.out
    else:
        assert "column success_mean" in result.err


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ("tampered", "column near_misses_mean"),
        ("missing", "1 missing"),
        ("duplicate", "Duplicate episode ID"),
        ("substituted", "1 unexpected"),
    ],
)
def test_campaign_archive_reread_rejects_changed_episode_rows(payload, capsys, change, diagnostic):
    """Detect changed metrics and changed identities even if the row count stays the same."""
    ledger = payload / "runs" / "goal__differential_drive" / "episodes.jsonl"
    first, second = ledger.read_text(encoding="utf-8").splitlines()
    if change == "tampered":
        second = second.replace('"near_misses": 2.0', '"near_misses": 4.0')
    elif change == "missing":
        second = ""
    elif change == "duplicate":
        second = first
    else:
        second = second.replace("episode-1", "unknown-episode")
    ledger.write_text(f"{first}\n{second}\n", encoding="utf-8")
    assert _reread(payload) == 2
    assert diagnostic in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "diagnostic"),
    [
        ("missing", "1 missing"),
        ("duplicate", "Duplicate arm row"),
        ("unexpected", "1 unexpected"),
    ],
)
def test_campaign_archive_reread_rejects_changed_table_rows(payload, capsys, change, diagnostic):
    """Require one CSV row per archived planner and kinematics pair."""
    table = payload / "reports" / "campaign_table.csv"
    header, row = table.read_text(encoding="utf-8").splitlines()
    if change == "missing":
        rows = []
    elif change == "duplicate":
        rows = [row, row]
    else:
        rows = [row, row.replace("goal,", "other,", 1)]
    table.write_text("\n".join([header, *rows, ""]), encoding="utf-8")
    assert _reread(payload) == 2
    assert diagnostic in capsys.readouterr().err
