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
import re
from typing import TYPE_CHECKING, Any

import pytest

from robot_sf.benchmark import rq3_v0_2_0_analysis as rq3
from robot_sf.benchmark import rq3_v0_2_0_trajectories as traj
from robot_sf.benchmark.analysis_trace import build_analysis_trace
from tests.benchmark.test_rq3_v0_2_0_analysis import C_STD, ROOT, _guard_helps, write_inputs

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


def _setup(
    tmp_path: Path, *, skip: str | None = None, declared: list[int] | None = None
) -> tuple[Path, Path, Path]:
    """Write inputs with sidecars and run the analyzer as its CLI does.

    Returns:
        The arms manifest, the public ``rq3_analysis.json`` and the private selection file.
    """
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    manifest = write_inputs(inputs, _guard_helps, seeds=SEEDS)
    if declared is not None:
        payload = json.loads(manifest.read_text())
        payload["seeds"] = declared
        manifest.write_text(json.dumps(payload))
    _attach_sidecars(manifest, skip=skip)
    analysis_dir = tmp_path / "analysis"
    public, private = rq3.analyze_with_private(manifest, repo_root=ROOT, bootstrap_seed=1001)
    rq3.write_outputs(public, analysis_dir, private)
    ids = rq3.default_private_dir(analysis_dir) / rq3.PRIVATE_SELECTION_FILE
    return manifest, analysis_dir / "rq3_analysis.json", ids


def _render(tmp_path: Path, name: str = "figures", **kwargs: Any) -> tuple[Path, dict]:
    manifest, analysis, ids = _setup(tmp_path, **kwargs)
    out = tmp_path / name
    return out, traj.render_trajectories(analysis, manifest, out, private_ids=ids)


@pytest.mark.parametrize("declared", [None, list(reversed(SEEDS))])
def test_picks_resolve_their_seed_from_the_private_selection(
    tmp_path: Path, declared: list[int] | None
) -> None:
    """The public pick gives the seed index; the private file gives the seed at that index."""
    manifest, analysis, ids = _setup(tmp_path, declared=declared)
    order = declared if declared is not None else sorted(SEEDS)
    picks = json.loads(analysis.read_text())["controllers"][C_STD]["trajectories"]
    private = json.loads(ids.read_text())["controllers"][C_STD]
    index = traj.render_trajectories(analysis, manifest, tmp_path / "figures", private_ids=ids)
    for figure in index["figures"]:
        pick = picks[figure["group"]][figure["set"]]
        assert "seed" not in pick
        assert figure["seed_index"] == pick["seed_index"]
        seed = private[figure["group"]][figure["set"]]["seed"]
        assert order[figure["seed_index"]] == seed
        assert all(arm["status"] == "drawn" for arm in figure["arms"].values())


def test_private_selection_that_disagrees_with_the_picks_is_refused(tmp_path: Path) -> None:
    """A private file from another run (other manifest, other seed or scenario) stops the step."""
    manifest, analysis, ids = _setup(tmp_path)
    selection = json.loads(ids.read_text())
    other = dict(selection, arms_manifest_sha256="0" * 64)
    wrong_manifest = tmp_path / "other_manifest.json"
    wrong_manifest.write_text(json.dumps(other))
    with pytest.raises(rq3.RQ3AnalysisRefused) as refused:
        traj.render_trajectories(analysis, manifest, tmp_path / "a", private_ids=wrong_manifest)
    assert {b["code"] for b in refused.value.blockers} == {"private_selection_mismatch"}
    entry = selection["controllers"][C_STD]["static_constriction"]["four_arm_P1"]
    entry["seed"] = next(s for s in SEEDS if s != entry["seed"])
    wrong_seed = tmp_path / "wrong_seed.json"
    wrong_seed.write_text(json.dumps(selection))
    with pytest.raises(rq3.RQ3AnalysisRefused) as refused:
        traj.render_trajectories(analysis, manifest, tmp_path / "b", private_ids=wrong_seed)
    blockers = refused.value.blockers
    assert {b["code"] for b in blockers} == {"trajectory_seed_unresolved"}
    assert not re.search(r"\b(" + "|".join(map(str, SEEDS)) + r")\b", json.dumps(blockers))


def test_figures_for_every_group_and_set(tmp_path: Path) -> None:
    """One figure per controller, group and set (four-arm P1 and eight-arm)."""
    manifest, analysis, ids = _setup(tmp_path)
    out = tmp_path / "figures"
    index = traj.render_trajectories(analysis, manifest, out, private_ids=ids)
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
    manifest, analysis, ids = _setup(tmp_path)
    index = traj.render_trajectories(analysis, manifest, tmp_path / "figures", private_ids=ids)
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


def test_no_public_output_carries_a_seed_value_or_episode_id(tmp_path: Path) -> None:
    """Every public output of the analyzer and the figure step names seeds by index only.

    Covers both CLIs end to end: rq3_analysis.json (including the 0.0.8 comparison),
    rq3_summary.md, trajectory_figures.json, the figure titles and every public file name. The
    seed values and episode ids exist only in the private selection file.
    """
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    manifest = write_inputs(inputs, _guard_helps, seeds=SEEDS)
    _attach_sidecars(manifest)
    rows = [
        json.loads(line)
        for path in inputs.glob("*.jsonl")
        for line in path.read_text().splitlines()
        if line.strip()
    ]
    episode_ids = {str(r["episode_id"]) for r in rows if r.get("episode_id")}
    assert episode_ids
    analysis_dir = tmp_path / "public" / "rq3_analysis"
    figures_dir = tmp_path / "public" / "rq3_trajectories"
    private_dir = tmp_path / "private"
    assert (
        rq3.main(
            [
                "--arms-manifest",
                str(manifest),
                "--output-dir",
                str(analysis_dir),
                "--private-dir",
                str(private_dir),
                "--bootstrap-seed",
                "7",
            ]
        )
        == 0
    )
    ids = private_dir / rq3.PRIVATE_SELECTION_FILE
    argv = ["--analysis", str(analysis_dir / "rq3_analysis.json"), "--arms-manifest"]
    argv += [str(manifest), "--private-ids", str(ids), "--output-dir", str(figures_dir)]
    assert traj.main(argv) == 0
    seed_pattern = re.compile(r"\b(" + "|".join(map(str, SEEDS)) + r")\b")
    public_files = [p for p in (tmp_path / "public").rglob("*") if p.is_file()]
    assert {p.suffix for p in public_files} == {".json", ".md", ".png"}
    for path in public_files:
        assert not seed_pattern.search(path.name), path.name
        assert not any(e in path.name for e in episode_ids), path.name
        if path.suffix == ".png":
            continue
        text = path.read_text(encoding="utf-8")
        assert not seed_pattern.search(text), path.name
        assert not any(e in text for e in episode_ids), path.name
        assert "episode_id" not in text, path.name
        assert '"seed"' not in text, path.name
    index = json.loads((figures_dir / traj.INDEX_NAME).read_text())
    assert index["figures"]
    for figure in index["figures"]:
        assert figure["title"].count("seed index") == 1
        assert not seed_pattern.search(figure["title"])
    # The private file holds the real ids and lies outside the public tree.
    private_text = ids.read_text()
    assert seed_pattern.search(private_text)
    assert any(e in private_text for e in episode_ids)


def test_missing_sidecar_is_marked_not_drawn(tmp_path: Path) -> None:
    """A row without a trajectory sidecar is listed, not silently skipped."""
    _out, index = _render(tmp_path, skip="G0E1")
    statuses = {label: arm["status"] for f in index["figures"] for label, arm in f["arms"].items()}
    assert statuses["P1_G0E1"] == "no_trajectory"
    assert statuses["P1_G1E1"] == "drawn"


def test_altered_sidecar_is_refused(tmp_path: Path) -> None:
    """A sidecar whose bytes differ from the row's digest stops the figure step."""
    manifest, analysis, ids = _setup(tmp_path)
    for path in (manifest.parent).glob("*.trajectories/*.json.gz"):
        path.write_bytes(gzip.compress(b"{}", mtime=0))
    with pytest.raises(rq3.RQ3AnalysisRefused) as refused:
        traj.render_trajectories(analysis, manifest, tmp_path / "figures", private_ids=ids)
    assert {b["code"] for b in refused.value.blockers} == {"trajectory_digest_mismatch"}
    assert all("seed" not in b for b in refused.value.blockers)


def test_cli_exit_codes(tmp_path: Path) -> None:
    """Exit 0 writes the figures; exit 2 writes refusal.json."""
    manifest, analysis, ids = _setup(tmp_path)
    out = tmp_path / "figures"
    argv = ["--analysis", str(analysis), "--arms-manifest", str(manifest)]
    argv += ["--private-ids", str(ids), "--output-dir"]
    assert traj.main([*argv, str(out)]) == 0
    assert (out / traj.INDEX_NAME).is_file()
    for path in (manifest.parent).glob("*.trajectories/*.json.gz"):
        path.write_bytes(b"x")
    bad = tmp_path / "bad"
    assert traj.main([*argv, str(bad)]) == 2
    assert (bad / "refusal.json").is_file()


def test_marker_frame_convention_matches_the_runner_trace_builder() -> None:
    """Review finding 3: the runner's trace builder puts the t=0 state at frame 0.

    ``build_analysis_trace`` (the envelope the map runner writes as the sidecar) prepends the
    initial state and numbers the post-action states from 1, so zero-based planner step ``k``
    decides on the state at frame ``k``; a marker for step 0 sits at the start position.
    """
    legacy = [
        {
            "step": i,
            "time_s": round((i + 1) * 0.1, 3),
            "robot": {"position": [(i + 1) * 0.5, 0.0], "heading": 0.0},
            "pedestrians": [{"id": 0, "position": [5.0, 1.0]}],
        }
        for i in range(3)
    ]
    trace = build_analysis_trace(
        steps=legacy,
        initial_robot_position=[0.0, 0.0],
        initial_robot_heading=0.0,
        initial_pedestrians=[[5.0, 1.0]],
        initial_pedestrian_ids=[0],
        dt=0.1,
        horizon=3,
        robot_radius_m=0.45,
        pedestrian_radius_m=0.25,
        scenario={"id": "synthetic", "map_file": "maps/svg_maps/classic_doorway.svg"},
        planner="hybrid",
        planner_commit=None,
        config_hash="synthetic",
        git_hash=None,
        termination_reason="max_steps",
        safety_events=[],
    )
    assert [s["step"] for s in trace["steps"]] == [0, 1, 2, 3]
    assert trace["steps"][0]["time_s"] == 0.0
    marker = {
        "collision_free_completion": True,
        "guard_first_step": 0,
        "braking_first_step": 2,
        "escape_first_step": None,
    }
    data = traj._panel_data(trace, marker)
    assert data["markers"]["guard_first_step"]["position"] == pytest.approx([0.0, 0.0])
    assert data["markers"]["braking_first_step"]["position"] == pytest.approx([1.0, 0.0])
    assert data["termination"]["position"] == pytest.approx([1.5, 0.0])
