"""Tests for the 0.2.0 RQ3 trajectory figures (#10762).

Spec: amendment 1 ("Show a matched four-arm trajectory set per group and controller ... Mark the
first guard and escape activation and termination in each trajectory") and amendment 2 (one
matched eight-arm set per group and controller across plants). The analyzer selects the sets;
this step draws them from the episode trajectory sidecars. Public outputs carry seed index
labels only, never seed values or episode IDs. Fixtures are synthetic, development seeds only.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from typing import TYPE_CHECKING, Any

import pytest

from robot_sf.benchmark import rq3_v0_2_0_analysis as rq3
from robot_sf.benchmark import rq3_v0_2_0_trajectories as traj
from tests.benchmark.test_rq3_v0_2_0_analysis import C_STD, _guard_helps, _run, write_inputs

if TYPE_CHECKING:
    from pathlib import Path

SEEDS = (1001, 1002, 1003)
STEPS = 20


def _trace(offset: float) -> dict[str, Any]:
    return {
        "schema_version": "episode-trajectory.v1",
        "dt": 0.1,
        "coordinate_frame": "world",
        "steps": [
            {
                "step": i,
                "time_s": round(i * 0.1, 3),
                "robot": {"position": [i * 0.5, offset], "radius_m": 0.45},
                "pedestrians": [
                    {"id": 0, "actor_id": "ped:0", "position": [5.0, 2.0 - 0.2 * i]},
                    {"id": 1, "actor_id": "ped:1", "position": [8.0 - 0.1 * i, -1.0]},
                ],
            }
            for i in range(STEPS)
        ],
    }


def _attach_sidecars(manifest: Path, *, skip: str | None = None) -> None:
    """Give every row a gzip trajectory sidecar, as the episode writer does."""
    for entry in json.loads(manifest.read_text())["arms"]:
        path = manifest.parent / entry["episodes"]
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        directory = path.with_name(f"{path.stem}.trajectories")
        directory.mkdir(exist_ok=True)
        for row in rows:
            if skip is not None and entry["arm"] == skip:
                continue
            offset = 0.1 * ("G1" in entry["arm"]) + 0.05 * ("E1" in entry["arm"])
            payload = gzip.compress(json.dumps(_trace(offset)).encode(), mtime=0)
            digest = hashlib.sha256(payload).hexdigest()
            (directory / f"{digest}.json.gz").write_bytes(payload)
            row["episode_trajectory"] = {
                "schema_version": "episode-trajectory.v1",
                "path": f"{directory.name}/{digest}.json.gz",
                "sha256": digest,
                "bytes": len(payload),
            }
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _setup(tmp_path: Path, *, skip: str | None = None) -> tuple[Path, Path]:
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    manifest = write_inputs(inputs, _guard_helps, seeds=SEEDS)
    _attach_sidecars(manifest, skip=skip)
    analysis_dir = tmp_path / "analysis"
    rq3.write_outputs(_run(manifest), analysis_dir)
    return manifest, analysis_dir / "rq3_analysis.json"


def test_seed_index_is_the_position_in_the_sorted_row_seeds(tmp_path: Path) -> None:
    """Without a seed index in the pick, the label uses the analyzer's seed-block order."""
    manifest, analysis = _setup(tmp_path)
    index = traj.render_trajectories(analysis, manifest, tmp_path / "figures")
    picks = json.loads(analysis.read_text())["controllers"][C_STD]["trajectories"]
    for figure in index["figures"]:
        seed = picks[figure["group"]][figure["set"]]["seed"]
        assert figure["seed_index"] == SEEDS.index(seed)


def test_picks_named_by_seed_index_read_the_private_selection(tmp_path: Path) -> None:
    """Analysis outputs that keep seeds private (#10769 shape) render with --private-ids."""
    manifest, analysis = _setup(tmp_path)
    result = json.loads(analysis.read_text())
    private: dict[str, Any] = {"controllers": {C_STD: {}}}
    for group, picks in result["controllers"][C_STD]["trajectories"].items():
        for set_name, pick in picks.items():
            seed = pick.pop("seed")
            pick["seed_index"] = SEEDS.index(seed)
            private["controllers"][C_STD].setdefault(group, {})[set_name] = {
                "scenario_id": pick["scenario_id"],
                "seed": seed,
            }
    public = tmp_path / "public.json"
    public.write_text(json.dumps(result))
    with pytest.raises(rq3.RQ3AnalysisRefused) as refused:
        traj.render_trajectories(public, manifest, tmp_path / "no_ids")
    assert {b["code"] for b in refused.value.blockers} == {"trajectory_seed_unresolved"}
    ids = tmp_path / "private" / "ids.json"
    ids.parent.mkdir()
    ids.write_text(json.dumps(private))
    index = traj.render_trajectories(public, manifest, tmp_path / "figures", private_ids=ids)
    assert all(arm["status"] == "drawn" for f in index["figures"] for arm in f["arms"].values())


def test_figures_for_every_group_and_set(tmp_path: Path) -> None:
    """One figure per controller, group and set (four-arm P1 and eight-arm)."""
    manifest, analysis = _setup(tmp_path)
    out = tmp_path / "figures"
    index = traj.render_trajectories(analysis, manifest, out)
    groups = json.loads(analysis.read_text())["design"]["groups"]
    assert len(index["figures"]) == len(groups) * 2
    for figure in index["figures"]:
        assert (out / figure["figure"]).is_file()
        assert (out / figure["figure"]).stat().st_size > 1000
        expected = 4 if figure["set"] == "four_arm_P1" else 8
        assert len(figure["arms"]) == expected
        assert all(arm["status"] == "drawn" for arm in figure["arms"].values())
    assert (out / traj.INDEX_NAME).is_file()


def test_markers_sit_on_the_recorded_steps(tmp_path: Path) -> None:
    """First guard, braking and escape markers use the robot position at that planner step."""
    manifest, analysis = _setup(tmp_path)
    index = traj.render_trajectories(analysis, manifest, tmp_path / "figures")
    figure = next(
        f
        for f in index["figures"]
        if f["group"] == "static_constriction" and f["set"] == "four_arm_P1"
    )
    pick = json.loads(analysis.read_text())["controllers"][C_STD]["trajectories"][
        "static_constriction"
    ]["four_arm_P1"]
    on = figure["arms"]["P1_G1E1"]
    step = pick["arms"]["P1_G1E1"]["guard_first_step"]
    assert on["markers"]["guard_first_step"]["step"] == step
    assert on["markers"]["guard_first_step"]["position"] == pytest.approx([step * 0.5, 0.15])
    assert on["markers"]["escape_first_step"]["step"] == 11
    off = figure["arms"]["P1_G0E0"]
    assert off["markers"]["guard_first_step"] is None
    assert off["markers"]["escape_first_step"] is None
    assert on["termination"]["position"] == pytest.approx([(STEPS - 1) * 0.5, 0.15])
    assert on["termination"]["reason"] == pick["arms"]["P1_G1E1"]["termination_reason"]


def test_public_outputs_carry_no_seed_values_or_episode_ids(tmp_path: Path) -> None:
    """Labels use the seed index; the index file holds neither seeds nor episode IDs."""
    manifest, analysis = _setup(tmp_path)
    out = tmp_path / "figures"
    index = traj.render_trajectories(analysis, manifest, out)
    text = (out / traj.INDEX_NAME).read_text()
    for seed in SEEDS:
        assert str(seed) not in text
    assert "episode_id" not in text
    assert '"seed"' not in text
    for figure in index["figures"]:
        assert figure["title"].count("seed index") == 1
        assert all(str(seed) not in figure["title"] for seed in SEEDS)


def test_missing_sidecar_is_marked_not_drawn(tmp_path: Path) -> None:
    """A row without a trajectory sidecar is listed, not silently skipped."""
    manifest, analysis = _setup(tmp_path, skip="G0E1")
    index = traj.render_trajectories(analysis, manifest, tmp_path / "figures")
    statuses = {label: arm["status"] for f in index["figures"] for label, arm in f["arms"].items()}
    assert statuses["P1_G0E1"] == "no_trajectory"
    assert statuses["P1_G1E1"] == "drawn"


def test_altered_sidecar_is_refused(tmp_path: Path) -> None:
    """A sidecar whose bytes differ from the row's digest stops the figure step."""
    manifest, analysis = _setup(tmp_path)
    for path in (manifest.parent).glob("*.trajectories/*.json.gz"):
        path.write_bytes(gzip.compress(b"{}", mtime=0))
    with pytest.raises(rq3.RQ3AnalysisRefused) as refused:
        traj.render_trajectories(analysis, manifest, tmp_path / "figures")
    assert {b["code"] for b in refused.value.blockers} == {"trajectory_digest_mismatch"}
    assert all("seed" not in b for b in refused.value.blockers)


def test_cli_exit_codes(tmp_path: Path) -> None:
    """Exit 0 writes the figures; exit 2 writes refusal.json."""
    manifest, analysis = _setup(tmp_path)
    out = tmp_path / "figures"
    argv = ["--analysis", str(analysis), "--arms-manifest", str(manifest), "--output-dir"]
    assert traj.main([*argv, str(out)]) == 0
    assert (out / traj.INDEX_NAME).is_file()
    for path in (manifest.parent).glob("*.trajectories/*.json.gz"):
        path.write_bytes(b"x")
    bad = tmp_path / "bad"
    assert traj.main([*argv, str(bad)]) == 2
    assert (bad / "refusal.json").is_file()
