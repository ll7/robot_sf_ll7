"""Acceptance and refusal controls for the legacy wall census."""

import importlib
import importlib.util
import io
import json
from argparse import Namespace
from hashlib import sha256
from itertools import pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from shapely.geometry import LineString, box
from shapely.ops import unary_union

from robot_sf.benchmark.seed_bands import DEV_SEEDS

MODULE = "scripts.validation.issue_10017_wall_contact.legacy_census"


@pytest.fixture
def census():
    """Load the tracked campaign entry point."""
    assert importlib.util.find_spec(MODULE) is not None, "legacy census contract is missing"
    return importlib.import_module(MODULE)


@pytest.fixture
def aperture():
    """The harness aperture with a 1.2 m opening and 0.2 m-deep throat."""
    return unary_union([box(4.9, 0, 5.1, 3.4), box(4.9, 4.6, 5.1, 8)])


def test_route_validation_and_signed_geometry(census, aperture):
    """Distinguish a valid route from wall chords and invalid spawn footprints."""
    assert census.route_clearance([(2, 4), (8, 4)], aperture, 0.4) == pytest.approx(0.2)
    assert census.route_clearance([(2, 3), (8, 3)], aperture, 0.4) == pytest.approx(-0.4)
    assert census.route_clearance([(5, 3.6), (8, 4)], aperture, 0.4) < 0
    assert census.route_clearance([(2, 3), (4.4, 4), (8, 4)], aperture, 0.4) > 0
    clear, signed = census.wall_clearance(np.array([[5, 3], [5, 4], [4.6, 3]]), aperture, 0.4)
    assert clear.tolist() == pytest.approx([-0.4, 0.2, -0.1])
    assert signed.tolist() == pytest.approx([-0.5, 0.2, -0.1])


def test_lone_walker_stand_off_and_crossing_are_separate(census, aperture):
    """Prevent stalling upstream, clipping a jamb and traversing from sharing an outcome."""
    gate = census.Gap("door", 0, 4.9, 5.1, 3.4, 4.6)
    through = [(2, 4), (8, 4)]
    assert census.gap_direction(through, gate, 0.4) == 1
    assert census.gap_direction(through[::-1], gate, 0.4) == -1
    assert census.gap_direction([(4.8, 4.5), (8, 4.5)], gate, 0.4) == 1
    assert census.gap_direction([(2, 3), (8, 3)], gate, 0.4) is None
    assert census.gap_direction([(6, 4), (8, 4)], gate, 0.4) is None

    stopped = np.array([[2, 4], [3, 4], [3, 4], [3, 4]], dtype=float)
    clearance = np.array(
        [LineString([a, b]).distance(aperture) - 0.4 for a, b in pairwise(stopped)]
    )
    stall = census.measure_gap(stopped, clearance, gate, 1, 0.4, 1.0, stalled=True)
    assert stall["outcome"] == "upstream_stall"
    assert stall["risk_s"] == 3.0
    assert stall["final_progress_from_exit_m"] == pytest.approx(-2.1)

    passed = np.array([[4, 4], [5, 4], [6, 4]], dtype=float)
    crossing = census.measure_gap(passed, np.array([0.2, 0.2]), gate, 1, 0.4, 1.0, False)
    assert crossing["outcome"] == "clean_crossing"
    assert crossing["risk_s"] == pytest.approx(1.5)
    clipped = census.measure_gap(passed, np.array([-0.1, 0.2]), gate, 1, 0.4, 1.0, False)
    assert clipped["outcome"] == "crossing_with_overlap"
    around = passed.copy()
    around[:, 1] = 4.8
    missed = census.measure_gap(around, np.array([-0.4, -0.4]), gate, 1, 0.4, 1.0, False)
    assert missed["outcome"] == "unfinished"


def test_route_retreat_does_not_assign_first_of_two_openings(census):
    """An assigned gap requires clearing that opening during one traversal."""
    walls = unary_union([box(4.9, 0, 5.9, 2), box(4.9, 4, 5.9, 6), box(4.9, 8, 5.9, 10)])
    doorway = census.Gap("doorway", 0, 4.9, 5.9, 2, 4)
    other_opening = census.Gap("other_opening", 0, 4.9, 5.9, 6, 8)
    points = [(2, 3), (5.5, 3), (2, 3), (2, 7), (8, 7)]
    radius = 0.4
    assert census.route_clearance(points, walls, radius) == pytest.approx(0.6)
    assigned = [
        gate.name
        for gate in (doorway, other_opening)
        if census.gap_direction(points, gate, radius) is not None
    ]
    assert assigned == ["other_opening"]
    assert census.gap_direction([(2, 3), (5.5, 3), (2, 3), (8, 3)], doorway, radius) == 1


def test_preregistered_expected_rows(census):
    """Keep 48 cells and ten unique allowed seeds in a stable paired ledger."""
    config = Path("configs/benchmarks/issue_10017_legacy_wall_census_v1.yaml")
    spec = census.read_spec(config)
    items = census.expected_slots(spec)
    assert len(items) == 480
    assert items[0] == ("classic_bottleneck_low", 1001)
    assert items[-1] == ("francis2023_robot_crowding", 1010)
    assert len(set(items)) == 480
    assert census.paired_id(*items[0]) != census.paired_id(*items[1])
    with pytest.raises(ValueError, match="development seed"):
        census.expected_slots({**spec, "seeds": [17, *spec["seeds"][1:]]})
    with pytest.raises(ValueError, match="unique"):
        census.expected_slots({**spec, "scenarios": [spec["scenarios"][0]] * 48})


def test_smoke_uses_approved_seed_outside_census(census, monkeypatch, tmp_path):
    """The smoke cases pass an approved, separate seed to the native observer."""
    spec = census.read_spec(Path("configs/benchmarks/issue_10017_legacy_wall_census_v1.yaml"))
    slots = census.expected_slots(spec)
    approved_smoke_seeds = set(DEV_SEEDS) - {seed for _, seed in slots}
    bindings = {f"{cell}/{seed}": {} for cell, seed in slots}
    scenarios = dict.fromkeys(spec["scenarios"])
    observed = []

    def run_slot(producer, scenario, binding, spec, scratch, *, fixture=False):
        assert binding["seed"] in approved_smoke_seeds
        observed.append(fixture)
        return b"smoke archive"

    stalled_actor = {
        "route_outcome": "stalled",
        "gaps": [{"outcome": "upstream_stall"}],
        "final_wall_clearance_m": 0.1,
        "wall_overlap": False,
    }
    monkeypatch.setattr(census, "run_slot", run_slot)
    monkeypatch.setattr(
        census,
        "archive_row",
        lambda *_args, **_kwargs: {"actors": [stalled_actor], "simulation_and_metrics_wall_s": 0},
    )
    census.smoke(Namespace(output=tmp_path, producer=None, scratch=None), bindings, spec, scenarios)
    assert observed == [False, True]


def test_reuse_intake_checks_matching_source_and_immutable_bytes(census, tmp_path):
    """Reject stale sources, tampered traces, duplicate and foreign identities."""
    spec = census.read_spec(Path("configs/benchmarks/issue_10017_legacy_wall_census_v1.yaml"))
    key = "classic_doorway_low/1001"
    initial = np.zeros((1, 7), dtype="<f8")
    trace = io.BytesIO()
    np.savez_compressed(
        trace,
        state=np.zeros((2, 1, 4)),
        last_tick=np.array([1]),
        initial=initial,
    )
    raw = trace.getvalue()
    binding = {
        "paired_id": census.paired_id("classic_doorway_low", 1001),
        "scenario": "classic_doorway_low",
        "seed": 1001,
        "source": "a" * 40,
        "map_sha256": "b" * 64,
        "spec_sha256": "c" * 64,
        "observer_sha256": "d" * 64,
        "source_sha256": "e" * 64,
        "scenario_sha256": "f" * 64,
    }
    row = {
        **binding,
        "schema": "legacy-wall-census-row.v1",
        "status": "complete",
        "fallback": False,
        "trace_sha256": sha256(raw).hexdigest(),
        "geometry_sha256": "f" * 64,
        "initial_state_sha256": sha256(initial.tobytes()).hexdigest(),
        "law": "legacy_shifted_gradient_v1",
        "steps": 1,
        "dt_s": 0.1,
        "actors": [{"pedestrian": 0, "gaps": [{"gap": "doorway"}]}],
        "gates": ["doorway"],
    }
    slot = tmp_path / "rows" / f"{key}.zip"
    slot.parent.mkdir(parents=True)
    with ZipFile(slot, "w") as archive:
        archive.writestr("row.json", json.dumps(row))
        archive.writestr("trace.npz", raw)
    digest = sha256(slot.read_bytes()).hexdigest()
    receipt = {"schema": "legacy-wall-census-coverage.v1", "rows": {key: digest}}
    assert census.inspect_coverage(tmp_path, {key: binding}, receipt, spec) == {key: digest}
    receipt_file = tmp_path / "coverage.json"
    receipt_file.write_bytes(census.json_bytes(receipt))
    output = tmp_path / "continued"
    args = Namespace(
        output=output,
        prior=receipt_file,
        prior_sha256=sha256(receipt_file.read_bytes()).hexdigest(),
    )
    census.create_plan(args, {key: binding}, spec)
    plan = census.read_plan(output, {key: binding})
    assert plan["array_indices"] == []
    assert (output / "rows" / f"{key}.zip").read_bytes() == slot.read_bytes()
    args.index = 0
    with pytest.raises(ValueError, match="outside planned missing coverage"):
        census.run_cell(args, plan, {}, {})
    with pytest.raises(ValueError, match="source"):
        census.inspect_coverage(tmp_path, {key: {**binding, "source": "0" * 40}}, receipt, spec)
    with pytest.raises(ValueError, match="unexpected slot"):
        census.inspect_coverage(tmp_path, {}, receipt, spec)
    with pytest.raises(ValueError, match="archive digest"):
        census.inspect_coverage(
            tmp_path, {key: binding}, {**receipt, "rows": {key: "1" * 64}}, spec
        )
    with ZipFile(slot, "w") as archive:
        archive.writestr("row.json", json.dumps(row))
        archive.writestr("trace.npz", raw + b"changed")
    bad_trace = {**receipt, "rows": {key: sha256(slot.read_bytes()).hexdigest()}}
    with pytest.raises(ValueError, match="trace digest"):
        census.inspect_coverage(tmp_path, {key: binding}, bad_trace, spec)


@pytest.mark.parametrize("intake", ["prior", "verify", "verify-partial"])
@pytest.mark.parametrize(
    ("gates", "actor_gates", "reason"),
    [
        pytest.param(
            ["doorway"],
            ["open_wall_end"],
            "actor gap record names an unregistered gate",
            id="foreign-actor-gate",
        ),
        pytest.param(
            ["doorway", "open_wall_end"],
            ["open_wall_end"],
            "row gate inventory does not match the preregistered cell",
            id="foreign-row-and-actor-gate",
        ),
        pytest.param(
            [], [], "row gate inventory does not match the preregistered cell", id="missing-gate"
        ),
    ],
)
def test_intake_rejects_gates_outside_registered_cell(
    census, monkeypatch, tmp_path, capsys, intake, gates, actor_gates, reason
):
    """Keep foreign assignments and incomplete gate inventories out of verified census rows."""
    scenario = "classic_doorway_low"
    seed = 1001
    binding = {"scenario": scenario, "seed": seed, "steps": 700}
    key = f"{scenario}/{seed}"
    bindings = {key: binding}
    if intake == "verify-partial":
        bindings[f"{scenario}/1002"] = {**binding, "seed": 1002}
    monkeypatch.setattr(census, "scenario_inputs", lambda *_: ({}, bindings))
    config = "configs/benchmarks/issue_10017_legacy_wall_census_v1.yaml"
    output = tmp_path / "output"
    cli = ["--producer", str(tmp_path / "producer"), "--config", config, "--output", str(output)]
    if intake != "prior":
        assert census.main([*cli, "plan", "--custody-reviewed-no-matching-rows"]) == 0

    initial = np.zeros((1, 7))
    trace = io.BytesIO()
    np.savez_compressed(trace, state=np.zeros((701, 1, 4)), last_tick=[700], initial=initial)
    raw = trace.getvalue()
    row = {
        **binding,
        "schema": "legacy-wall-census-row.v1",
        "status": "complete",
        "fallback": False,
        "trace_sha256": sha256(raw).hexdigest(),
        "geometry_sha256": "f" * 64,
        "initial_state_sha256": sha256(initial.astype("<f8").tobytes()).hexdigest(),
        "law": "legacy_shifted_gradient_v1",
        "gates": gates,
        "actors": [
            {
                "pedestrian": 0,
                "assignment": "route",
                "route_outcome": "goal_reached",
                "wall_overlap": False,
                "risk_s": 1.0,
                "gaps": [
                    {"gap": name, "outcome": "clean_crossing", "risk_s": 1.0}
                    for name in actor_gates
                ],
            }
        ],
    }
    archive_root = tmp_path / "prior" if intake == "prior" else output
    slot = archive_root / "rows" / f"{key}.zip"
    slot.parent.mkdir(parents=True)
    with ZipFile(slot, "w") as archive:
        archive.writestr("row.json", census.json_bytes(row))
        archive.writestr("trace.npz", raw)

    if intake == "prior":
        receipt = archive_root / "coverage.json"
        receipt.write_bytes(
            census.json_bytes(
                {"schema": "legacy-wall-census-coverage.v1", "rows": {key: census.file_sha(slot)}}
            )
        )
        command = ["plan", "--prior", str(receipt), "--prior-sha256", census.file_sha(receipt)]
    elif intake == "verify-partial":
        command = ["verify", "--allow-partial"]
    else:
        command = ["verify"]

    assert census.main([*cli, *command]) == 2
    assert reason in capsys.readouterr().err
    assert not (output / "coverage.json").exists()
    if intake == "prior":
        assert not (output / "plan.json").exists()
        assert not (output / "rows" / f"{key}.zip").exists()
