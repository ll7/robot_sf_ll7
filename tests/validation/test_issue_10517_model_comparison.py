"""Focused acceptance tests for the matched model comparison packet."""

import hashlib
import json
import subprocess
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios

ROOT = Path(__file__).resolve().parents[2]
PLANNERS = ("orca", "social_force", "goal")
ARMS = ("sf_slow", "sf_typical", "hsfm_slow")
CELLS = {
    "classic_bottleneck_medium",
    "classic_doorway_low",
    "classic_head_on_corridor_low",
    "classic_urban_crossing_medium",
    "francis2023_perpendicular_traffic",
}
SOURCE = "a" * 40


@pytest.fixture
def packet():
    """Load the executable owned by this study."""
    path = Path(__file__).with_name("issue_10517_model_comparison.py")
    assert path.is_file(), "The matched model comparison admission contract is absent"
    spec = spec_from_file_location("issue_10517_model_comparison", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_bound_design(packet, tmp_path):
    """Native campaign loading must retain the complete denominator and paired settings."""
    config = packet.load_design(packet.CONFIG)
    campaigns = packet.bind_campaigns(config, tmp_path, "campaign")
    assert tuple(campaigns) == ARMS
    inventories = []
    for key, campaign in campaigns.items():
        scenarios = _load_campaign_scenarios(campaign, repository_root=ROOT)
        assert tuple(p.key for p in campaign.planners) == PLANNERS
        assert len(scenarios) == 5
        assert {s["name"] for s in scenarios} == CELLS
        assert all(len(s["seeds"]) == 10 for s in scenarios)
        assert all(s["simulation_config"]["max_episode_steps"] == 600 for s in scenarios)
        assert all(
            s["simulation_config"]["pedestrian_model"]
            == ("hsfm_total_force_v1" if key == "hsfm_slow" else "social_force_default")
            for s in scenarios
        )
        assert all(
            s["simulation_config"]["desired_speed_mean"] == (1.29 if key == "sf_typical" else 0.65)
            for s in scenarios
        )
        inventories.append({(s["name"], seed) for s in scenarios for seed in s["seeds"]})
    assert inventories[0] == inventories[1] == inventories[2]
    assert all(1001 <= seed <= 1200 or 4001 <= seed <= 4600 for _, seed in inventories[0])
    assert len(ARMS) * len(PLANNERS) * len(inventories[0]) == 450


def _rows():
    """Two matched seeds with an authored SF/HSFM planner-order reversal."""
    rows = {arm: [] for arm in ARMS}
    winners = {"sf_slow": "orca", "sf_typical": "orca", "hsfm_slow": "goal"}
    for arm, winner in winners.items():
        for planner in PLANNERS:
            for seed in (1001, 1002):
                rows[arm].append(
                    {
                        "source_sha": SOURCE,
                        "scenario_id": "cell",
                        "planner": planner,
                        "seed": seed,
                        "outcome": "success" if planner == winner else "timeout",
                        "steps": 20,
                        "min_distance": 2.0,
                        "ped_force_mean": 1.0,
                        "collision": False,
                    }
                )
    return rows


def test_paired_analysis_retains_ties_and_reversals(packet):
    """A matched reversal is visible and shared ties have defined treatment."""
    result = packet.paired_analysis(_rows(), PLANNERS, bootstrap_samples=40)
    assert result["speed"]["kendall_tau_b"] == pytest.approx(1.0)
    assert result["family"]["kendall_tau_b"] == pytest.approx(-0.5)
    assert result["family"]["success_delta"]["orca"] == -1.0
    assert result["family"]["success_delta"]["goal"] == 1.0
    assert result["family"]["success_delta_interval"]["orca"] == [-1.0, -1.0]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "corruption", ["missing", "duplicate", "unexpected", "old source", "identical"]
)
def test_census_refuses_invalid_comparison(packet, corruption):
    """A bad denominator or a whole misbound arm prevents downstream analysis."""
    rows = _rows()
    arm = rows["hsfm_slow"]
    if corruption == "missing":
        arm.pop()
    elif corruption == "duplicate":
        arm[-1] = arm[0].copy()
    elif corruption == "unexpected":
        arm[-1]["seed"] = 1003
    elif corruption == "old source":
        arm[-1]["source_sha"] = "b" * 40
    else:
        rows["hsfm_slow"] = [row.copy() for row in rows["sf_slow"]]
    expected = {(planner, "cell", seed) for planner in PLANNERS for seed in (1001, 1002)}
    symptoms = {
        "missing": "missing cells",
        "duplicate": "duplicate cell",
        "unexpected": "unexpected cell",
        "old source": "source mismatch",
        "identical": "indistinguishable from sf_slow",
    }
    with pytest.raises(ValueError, match=symptoms[corruption]):
        packet.admit_comparison(rows, expected, SOURCE)


def test_witness_refuses_equal_motion(packet):
    """An HSFM label on an identical deterministic trajectory must fail."""
    frames = [[(0.0, 0.0)], [(0.01, 0.0)]]
    with pytest.raises(ValueError, match="identical pedestrian motion"):
        packet.compare_motion(frames, frames, frames, frames)
    moved = [frames[0], [(0.02, 0.0)]]
    assert packet.compare_motion(frames, frames, moved, moved) == pytest.approx(0.01)
    with pytest.raises(ValueError, match="repeat"):
        packet.compare_motion(frames, moved, moved, moved)


def _packet_command(mode, source, scratch, output):
    """Run the real packet CLI without stepping any episodes."""
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "tests.validation.issue_10517_model_comparison",
            mode,
            "--source-sha",
            source,
            "--scratch",
            str(scratch),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


@pytest.fixture(scope="module")
def campaign_plan(tmp_path_factory):
    """Read the real planned inventory for the checkout under test."""
    source = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    root = tmp_path_factory.mktemp("model-comparison-plan")
    result = _packet_command("plan", source, root / "scratch", root / "results")
    assert result.returncode == 0, (result.stdout, result.stderr)
    plan = json.loads(result.stdout)
    assert plan["expected_rows"] == 450
    return plan


@pytest.fixture
def synthetic_receipt(packet, campaign_plan, tmp_path):
    """Write a complete deterministic package for readback without native acquisition."""
    design = packet.load_design(packet.CONFIG)
    study = design["model_comparison"]
    inventory = campaign_plan["episode_keys"]
    source = campaign_plan["source_sha"]
    provenance = {**campaign_plan, "mode": "campaign", "arms": {}}
    rows = {}
    output = tmp_path / "results"
    output.mkdir()
    for arm, treatment in study["arms"].items():
        speed = treatment["desired_speed_mean"]
        winning_planner = "goal" if arm == "hsfm_slow" else "orca"
        rows[arm] = [
            {
                "planner": planner,
                "scenario_id": scenario,
                "seed": seed,
                "source_sha": source,
                "outcome": "success" if planner == winning_planner else "timeout",
                "collision": False,
                "steps": 20,
                "min_distance": 2.0,
                "ped_force_mean": 1.0,
                "horizon": design["horizon"],
                "dt": design["dt"],
                "observed_physics": {
                    "pedestrian_model": treatment["pedestrian_model"],
                    "social_force_kernel": "wrapped_v2",
                    "speed": {
                        "identity": "clipped_normal_v1",
                        "mean_m_s": speed,
                        "sd_m_s": 0.0,
                        "per_agent_caps_m_s": [speed],
                    },
                },
            }
            for planner, scenario, seed in inventory
        ]
        provenance["arms"][arm] = {
            "treatment": treatment,
            "rows": len(inventory),
            "native_status": "ok",
        }
        (output / f"{arm}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows[arm]))
    frames = study["witness_steps"] + 1
    sf = [[[0.0, 0.0]]] * frames
    hsfm = [[[0.0, 0.0]]] + [[[0.125, 0.0]]] * (frames - 1)
    witness = {
        "scenario": study["witness_scenario"],
        "seed": study["witness_seed"],
        "steps": study["witness_steps"],
        "max_position_delta_m": 0.125,
        "reset": [{"position": [0.0, 0.0], "velocity": [0.0, 0.0]}],
        "sf_slow_position_runs": [sf, sf],
        "hsfm_slow_position_runs": [hsfm, hsfm],
    }
    analysis = packet.paired_analysis(
        rows,
        PLANNERS,
        bootstrap_samples=study["bootstrap_samples"],
        bootstrap_seed=study["bootstrap_seed"],
    )
    for name, value in (("analysis", analysis), ("provenance", provenance), ("witness", witness)):
        (output / f"{name}.json").write_text(json.dumps(value, allow_nan=False))
    return source, output


def _seal_receipt(output):
    """Seal the current bytes so verification must check more than integrity."""
    manifest = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n"
        for path in sorted(output.iterdir())
    )
    (output / "SHA256SUMS").write_text(manifest)
    (output / "VERIFIED").write_text(
        f"{hashlib.sha256(manifest.encode()).hexdigest()}  SHA256SUMS\n"
    )


def test_verify_admits_complete_receipt(synthetic_receipt, tmp_path):
    """A complete sealed synthetic package passes all readback checks."""
    source, output = synthetic_receipt
    _seal_receipt(output)
    result = _packet_command("verify", source, tmp_path / "verify", output)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert "Verified durable campaign receipt with 450 paired rows" in result.stdout


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"outcome": "failed"}, "invalid episode outcome"),
        ({"outcome": "success", "collision": True}, "inconsistent episode collision flag"),
        ({"outcome": "collision", "collision": False}, "inconsistent episode collision flag"),
        ({"outcome": "collision", "collision": 1}, "inconsistent episode collision flag"),
        ({"steps": -1}, "invalid episode step count"),
        ({"steps": 0}, "invalid episode step count"),
        ({"steps": 602}, "invalid episode step count"),
        ({"steps": 20.5}, "invalid episode step count"),
        ({"steps": True}, "invalid episode step count"),
        ({"min_distance": float("inf")}, "non-finite distance or force outcome"),
        ({"ped_force_mean": float("-inf")}, "non-finite distance or force outcome"),
    ],
    ids=[
        "unknown-outcome",
        "colliding-success",
        "collision-without-event",
        "nonboolean-collision",
        "negative-steps",
        "zero-steps",
        "beyond-horizon-allowance",
        "fractional-steps",
        "boolean-steps",
        "overflowing-distance",
        "overflowing-force",
    ],
)
def test_verify_refuses_invalid_episode_result(
    packet, synthetic_receipt, tmp_path, changes, reason
):
    """Recomputing analysis and hashes cannot make an invalid episode admissible."""
    source, output = synthetic_receipt
    rows = {
        arm: [json.loads(line) for line in (output / f"{arm}.jsonl").read_text().splitlines()]
        for arm in packet.ARMS
    }
    rows["hsfm_slow"][0].update(changes)
    (output / "hsfm_slow.jsonl").write_text(
        "".join(json.dumps(row).replace("Infinity", "1e309") + "\n" for row in rows["hsfm_slow"])
    )
    study = packet.load_design(packet.CONFIG)["model_comparison"]
    analysis = packet.paired_analysis(
        rows,
        PLANNERS,
        bootstrap_samples=study["bootstrap_samples"],
        bootstrap_seed=study["bootstrap_seed"],
    )
    # Use valid JSON numbers that overflow when the verifier decodes them.
    (output / "analysis.json").write_text(json.dumps(analysis).replace("Infinity", "1e309"))
    _seal_receipt(output)
    result = _packet_command("verify", source, tmp_path / "verify", output)
    assert result.returncode == 2, result.stdout
    assert f"Admission refused: {reason}" in result.stdout


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("per_agent_caps_m_s", [0.65, 1.29]),
        ("per_agent_caps_m_s", []),
        ("identity", "unrecognized_speed_model"),
    ],
    ids=["wrong-cap", "no-caps", "speed-model"],
)
def test_verify_refuses_invalid_observed_speed(synthetic_receipt, tmp_path, field, invalid):
    """A sealed HSFM row must still substantiate the frozen speed treatment."""
    source, output = synthetic_receipt
    arm = output / "hsfm_slow.jsonl"
    first, remaining = arm.read_text().split("\n", 1)
    row = json.loads(first)
    row["observed_physics"]["speed"][field] = invalid
    arm.write_text(json.dumps(row) + "\n" + remaining)
    _seal_receipt(output)
    result = _packet_command("verify", source, tmp_path / "verify", output)
    assert result.returncode == 2, result.stdout
    assert "Admission refused: observed pedestrian speed mismatch" in result.stdout


def test_verify_refuses_truncated_witness(synthetic_receipt, tmp_path):
    """Matching repeats cannot stand in for all declared witness steps."""
    source, output = synthetic_receipt
    path = output / "witness.json"
    witness = json.loads(path.read_text())
    for key in ("sf_slow_position_runs", "hsfm_slow_position_runs"):
        witness[key] = [run[:2] for run in witness[key]]
    path.write_text(json.dumps(witness))
    _seal_receipt(output)
    result = _packet_command("verify", source, tmp_path / "verify", output)
    assert result.returncode == 2, result.stdout
    assert "Admission refused: incomplete witness trace" in result.stdout


@pytest.mark.parametrize(
    ("reset", "reason"),
    [
        (None, "invalid witness reset"),
        ([], "invalid witness reset"),
        ([{"position": [0.0], "velocity": [0.0, 0.0]}], "invalid witness reset"),
        ([{"position": [0.0, 0.0]}], "invalid witness reset"),
        ([{"position": [0.0, 0.0], "velocity": [float("inf"), 0.0]}], "invalid witness reset"),
        (
            [{"position": [0.25, 0.0], "velocity": [0.0, 0.0]}],
            "witness reset positions do not match trace frame zero",
        ),
    ],
    ids=["missing", "empty", "position-shape", "velocity-missing", "velocity-overflow", "mismatch"],
)
def test_verify_refuses_invalid_witness_reset(synthetic_receipt, tmp_path, reset, reason):
    """The reset must be valid and agree with otherwise complete, repeatable traces."""
    source, output = synthetic_receipt
    path = output / "witness.json"
    witness = json.loads(path.read_text())
    if reset is None:
        del witness["reset"]
    else:
        witness["reset"] = reset
    path.write_text(json.dumps(witness).replace("Infinity", "1e309"))
    _seal_receipt(output)
    result = _packet_command("verify", source, tmp_path / "verify", output)
    assert result.returncode == 2, result.stdout
    assert f"Admission refused: {reason}" in result.stdout
