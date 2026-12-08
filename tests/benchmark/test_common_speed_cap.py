"""Contract checks for an optional common campaign speed ceiling."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest
import yaml

from robot_sf.benchmark.camera_ready._config import _load_campaign_scenarios, load_campaign_config
from robot_sf.benchmark.common_speed_cap import materialize_common_speed_cap
from robot_sf.benchmark.map_runner_policies.map_runner_policy_resolution import (
    _resolve_policy_search_candidate_runtime,
    resolve_episode_policy_runtime,
)
from robot_sf.training.scenario_loader import build_robot_config_from_scenario
from scripts.tools import run_camera_ready_benchmark as campaign_cli
from scripts.tools.run_camera_ready_benchmark import _build_parser

ROOT = Path(__file__).resolve().parents[2]
RELEASE = (
    ROOT
    / "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_0_8_candidate_authored.yaml"
)


def _campaign(tmp_path: Path) -> Path:
    release = yaml.safe_load(RELEASE.read_text())
    source = {
        "name": "common_cap_test",
        "paper_facing": False,
        "export_publication_bundle": False,
        "scenario_matrix": release["scenario_matrix"],
        "kinematics_matrix": ["differential_drive"],
        "planners": release["planners"],
    }
    path = tmp_path / "source.yaml"
    path.write_text(yaml.safe_dump(source))
    return path


def _goal_campaign_with_noise_profile(tmp_path: Path) -> tuple[Path, Path]:
    source = _campaign(tmp_path)
    profile = source.with_name("noise.yaml")
    profile.write_text("profile: sibling_noise\npose_noise_std_m: 0.1\n")
    campaign = yaml.safe_load(source.read_text())
    campaign["planners"] = [{"algo": "goal"}]
    campaign["observation_noise"] = profile.name
    source.write_text(yaml.safe_dump(campaign))
    return source, profile


def test_campaign_cli_accepts_an_optional_common_speed_cap():
    """The treatment is requested through the normal campaign entry point."""
    args = _build_parser().parse_args(["--config", "campaign.yaml", "--common-speed-cap", "1.0"])
    assert args.common_speed_cap == 1.0
    assert _build_parser().parse_args(["--config", "campaign.yaml"]).common_speed_cap is None


def test_default_cli_passes_original_configuration_bytes_to_preflight(tmp_path, monkeypatch):
    """Without an opt-in, the runner receives the original resolved campaign and inputs."""
    source = _campaign(tmp_path)
    original = load_campaign_config(source)
    paths = {source, original.scenario_matrix_path}
    paths.update(p.algo_config_path for p in original.planners if p.algo_config_path is not None)
    before = {path: path.read_bytes() for path in paths}
    expected = json.dumps(asdict(original), sort_keys=True, default=str).encode()
    received = []

    def capture_preflight(config, **_kwargs):
        received.append(json.dumps(asdict(config), sort_keys=True, default=str).encode())
        return {
            "campaign_id": "default",
            **dict.fromkeys(
                (
                    "campaign_root",
                    "validate_config_path",
                    "preview_scenarios_path",
                    "matrix_summary_json_path",
                    "matrix_summary_csv_path",
                    "amv_coverage_json_path",
                    "amv_coverage_md_path",
                ),
                tmp_path,
            ),
        }

    monkeypatch.setattr(campaign_cli, "prepare_campaign_preflight", capture_preflight)
    assert campaign_cli.main(["--config", str(source), "--mode", "preflight"]) == 0
    assert received == [expected]
    assert {path: path.read_bytes() for path in paths} == before
    assert sorted(tmp_path.iterdir()) == [source]


def test_release_roster_resolves_common_ceiling_and_preserves_source(tmp_path):
    """Both normal and scenario-switched planners and the drive receive the cap."""
    source = _campaign(tmp_path)
    before = source.read_bytes()
    cap = 1.0
    output = materialize_common_speed_cap(source, tmp_path / "derived", cap)
    cfg = load_campaign_config(output)
    assert source.read_bytes() == before
    assert len(cfg.planners) == 14
    scenarios = _load_campaign_scenarios(cfg)
    assert scenarios
    orca_switches = set()
    for scenario in scenarios:
        # The campaign supplies a repository-root scoped_scenarios path to the runner.
        env = build_robot_config_from_scenario(
            scenario, scenario_path=ROOT / "scoped_scenarios.json"
        )
        assert env.robot_config.max_linear_speed == cap
        for planner in cfg.planners:
            algo, resolved = _resolve_policy_search_candidate_runtime(
                default_algo=planner.algo,
                algo_config_path=str(planner.algo_config_path),
                scenario=scenario,
            )
            assert resolved["max_linear_speed"] == cap, (planner.key, scenario["name"])
            if planner.algo == "hybrid_rule_local_planner" and algo == "orca":
                orca_switches.add(planner.key)
            if algo == "goal":
                assert resolved["max_speed"] == cap
            if algo in {"ppo", "guarded_ppo"}:
                assert resolved["v_max"] == cap
            if algo == "social_force":
                assert resolved["social_force_desired_speed"] == cap
            if algo == "sacadrl":
                assert resolved["sacadrl_pref_speed"] == cap
            if algo == "guarded_ppo":
                assert resolved["fallback_risk_dwa"]["max_linear_speed"] == cap
            if algo == "risk_dwa":
                assert max(resolved["linear_candidates"]) == pytest.approx(cap)
    assert len(orca_switches) == 2
    assert materialize_common_speed_cap(source, tmp_path / "derived", cap) == output


@pytest.mark.parametrize(
    ("algo", "candidate", "family", "original_cap"),
    [
        ("orca", "scenario_adaptive_orca_v1", "classic", 0.92),
        ("orca", "scenario_adaptive_orca_v1", "francis2023", 1.15),
        ("risk_dwa", "risk_dwa_camera_ready", "francis2023", 1.2),
    ],
)
def test_treatment_limits_effective_candidate_settings(
    tmp_path, algo, candidate, family, original_cap
):
    """The episode resolver sees the requested cap and keeps other planner settings."""
    source = _campaign(tmp_path)
    manifest = ROOT / "configs/policy_search/candidates" / f"{candidate}.yaml"
    campaign = yaml.safe_load(source.read_text())
    campaign["planners"] = [{"algo": algo, "algo_config": str(manifest)}]
    source.write_text(yaml.safe_dump(campaign))
    base = ROOT / yaml.safe_load(manifest.read_text())["base_config_path"]
    before = {path: path.read_bytes() for path in (source, manifest, base)}

    def resolve(campaign_path):
        config = load_campaign_config(campaign_path)
        (planner,) = config.planners
        scenario = next(
            s for s in _load_campaign_scenarios(config) if s["name"].startswith(f"{family}_")
        )
        drive = build_robot_config_from_scenario(
            scenario, scenario_path=ROOT / "scoped_scenarios.json"
        )
        runtime = resolve_episode_policy_runtime(
            default_algo=planner.algo,
            algo_config_path=str(planner.algo_config_path),
            scenario=scenario,
            seed=1001,
        )
        return drive.robot_config.max_linear_speed, runtime

    _, (original_algo, original) = resolve(source)
    assert original_algo == algo
    assert original["max_linear_speed"] == original_cap
    expected = {**original, "max_linear_speed": 1.0}
    if algo == "risk_dwa":
        assert original["linear_candidates"] == [0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
        expected["linear_candidates"] = pytest.approx([i / 6 for i in range(7)])
    derived = materialize_common_speed_cap(source, tmp_path / "derived", 1.0)
    assert resolve(derived) == (1.0, (algo, expected))
    assert {path: path.read_bytes() for path in before} == before


@pytest.mark.parametrize(
    ("algo", "manifest"),
    [
        ("goal", {"params": {"max_speed": 1.5}}),
        ("orca", {"scenario_algo_overrides": {"classic_crossing_low": {"algo": "goal"}}}),
        ("risk_dwa", {"family_overrides": {"classic": {"max_linear_speed": 1.5}}}),
    ],
)
def test_treatment_refuses_unsupported_candidate_before_writing(tmp_path, algo, manifest):
    """An unsupported manifest cannot leave behind a partially derived campaign."""
    source = _campaign(tmp_path)
    candidate = tmp_path / "candidate.yaml"
    candidate.write_text(yaml.safe_dump(manifest))
    campaign = yaml.safe_load(source.read_text())
    campaign["planners"] = [
        {"algo": "goal"},
        {"algo": algo, "algo_config": candidate.name, "key": "candidate"},
    ]
    source.write_text(yaml.safe_dump(campaign))
    output_dir = tmp_path / "derived"

    with pytest.raises(ValueError, match=rf"Unsupported {algo} candidate manifest"):
        materialize_common_speed_cap(source, output_dir, 1.0)
    assert not output_dir.exists()


def test_hybrid_treatment_preserves_flat_runtime_config(tmp_path):
    """The speed cap preserves all other settings of a flat hybrid planner config."""
    source = _campaign(tmp_path)
    planner_path = ROOT / "configs/algos/hybrid_rule_v4_clearance_braking.yaml"
    campaign = yaml.safe_load(source.read_text())
    campaign["planners"] = [{"algo": "hybrid_rule_local_planner", "algo_config": str(planner_path)}]
    source.write_text(yaml.safe_dump(campaign))

    def resolve(campaign_path):
        (planner,) = load_campaign_config(campaign_path).planners
        return resolve_episode_policy_runtime(
            default_algo=planner.algo,
            algo_config_path=str(planner.algo_config_path),
            scenario={"name": "ordinary"},
            seed=1001,
        )

    expected_algo, original_config = resolve(source)
    assert original_config["max_angular_speed"] == 1.2
    assert original_config["heading_smoothness_weight"] == 0.4
    derived = materialize_common_speed_cap(source, tmp_path / "derived", 1.0)
    assert resolve(derived) == (expected_algo, {**original_config, "max_linear_speed": 1.0})


@pytest.mark.parametrize(
    ("scenario_name", "expected_algo", "angular_speed"),
    [("ordinary", "hybrid_rule_local_planner", 0.6), ("switched", "orca", 0.9)],
)
def test_hybrid_treatment_preserves_planner_relative_base_configs(
    tmp_path, scenario_name, expected_algo, angular_speed
):
    """Both hybrid runtime branches retain settings from their source-relative base."""
    source = _campaign(tmp_path)
    source_planners = tmp_path / "source_planners"
    source_planners.mkdir()
    (source_planners / "base.yaml").write_text("max_linear_speed: 1.5\nmax_angular_speed: 0.6\n")
    (source_planners / "orca.yaml").write_text("max_linear_speed: 1.5\nmax_angular_speed: 0.9\n")
    planner_path = source_planners / "hybrid.yaml"
    planner_path.write_text(
        "base_config_path: base.yaml\n"
        "scenario_algo_overrides:\n"
        "  switched:\n"
        "    algo: orca\n"
        "    base_config_path: orca.yaml\n"
    )
    campaign = yaml.safe_load(source.read_text())
    campaign["planners"] = [
        {"algo": "hybrid_rule_local_planner", "algo_config": "source_planners/hybrid.yaml"}
    ]
    source.write_text(yaml.safe_dump(campaign))

    def resolve(campaign_path):
        (planner,) = load_campaign_config(campaign_path).planners
        return resolve_episode_policy_runtime(
            default_algo=planner.algo,
            algo_config_path=str(planner.algo_config_path),
            scenario={"name": scenario_name},
            seed=1001,
        )

    original_config = {"max_linear_speed": 1.5, "max_angular_speed": angular_speed}
    assert resolve(source) == (expected_algo, original_config)
    derived = materialize_common_speed_cap(source, tmp_path / "derived", 1.0)
    assert resolve(derived) == (expected_algo, {**original_config, "max_linear_speed": 1.0})


def test_changed_derived_inputs_cannot_be_reused(tmp_path):
    """Resuming an experiment cannot silently reuse changed treatment inputs."""
    source = _campaign(tmp_path)
    output = materialize_common_speed_cap(source, tmp_path / "derived", 1.0)
    output.write_text("changed: true\n")
    with pytest.raises(ValueError, match="Derived input changed"):
        materialize_common_speed_cap(source, tmp_path / "derived", 1.0)


def test_treatment_preserves_campaign_relative_observation_noise(tmp_path):
    """The generated campaign loads the same noise profile as its source campaign."""
    source, _ = _goal_campaign_with_noise_profile(tmp_path)
    original = load_campaign_config(source).observation_noise
    assert original is not None
    assert original["profile"] == "sibling_noise"
    assert original["pose_noise_std_m"] == 0.1
    derived = materialize_common_speed_cap(source, tmp_path / "derived", 1.0)
    assert load_campaign_config(derived).observation_noise == original


def test_treatment_refuses_resume_after_observation_noise_profile_changes(tmp_path):
    """A change to the source profile invalidates the previously generated inputs."""
    source, profile = _goal_campaign_with_noise_profile(tmp_path)
    output_dir = tmp_path / "derived"
    derived = materialize_common_speed_cap(source, output_dir, 1.0)
    assert materialize_common_speed_cap(source, output_dir, 1.0) == derived

    profile.write_text("profile: sibling_noise\npose_noise_std_m: 0.2\n")
    with pytest.raises(ValueError, match=r"Derived input changed.*input_identity\.json"):
        materialize_common_speed_cap(source, output_dir, 1.0)


def test_campaign_cli_refuses_resume_after_route_override_changes(tmp_path, capsys):
    """The run CLI rejects edited route bytes before reusing a completed episode."""
    route_path = tmp_path / "route.yaml"
    waypoints = [[13.5, 10.0], [17.5, 10.0]]
    route = {"robot_routes": [{"spawn_id": 0, "goal_id": 0, "waypoints": waypoints}]}
    route_path.write_text(yaml.safe_dump(route))
    (tmp_path / "matrix.yaml").write_text(
        "scenarios:\n"
        "  - name: empty_map_east\n"
        "    map_id: atomic_empty_frame_test\n"
        "    route_overrides_file: route.yaml\n"
        "    simulation_config: {ped_density: 0.0, max_episode_steps: 250}\n"
    )
    source = tmp_path / "campaign.yaml"
    source.write_text(
        "name: common_cap_route_resume\n"
        "scenario_matrix: matrix.yaml\n"
        "planners: [{algo: goal}]\n"
        "seed_policy: {mode: fixed-list, seeds: [1001]}\n"
        "workers: 1\n"
        "resume: true\n"
        "paper_facing: false\n"
        "export_publication_bundle: false\n"
    )
    args = [
        "--config",
        str(source),
        "--mode",
        "run",
        "--campaign-id",
        "route-resume",
        "--output-root",
        str(tmp_path / "campaigns"),
        "--common-speed-cap",
        "1.0",
        "--common-cap-config-dir",
        str(tmp_path / "derived"),
    ]
    assert campaign_cli.main(args) == 0
    result = json.loads(capsys.readouterr().out)
    (episodes,) = (Path(result["campaign_root"]) / "runs").glob("*/episodes.jsonl")
    banked_episode = episodes.read_bytes()
    assert len(banked_episode.splitlines()) == 1
    assert campaign_cli.main(args) == 0

    waypoints.insert(1, [15.5, 10.0])
    route_path.write_text(yaml.safe_dump(route))
    with pytest.raises(ValueError, match=r"Derived input changed.*input_identity\.json"):
        campaign_cli.main(args)
    assert episodes.read_bytes() == banked_episode


@pytest.mark.parametrize("cap", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_speed_caps_are_rejected(tmp_path, cap):
    with pytest.raises(ValueError, match="finite and positive"):
        materialize_common_speed_cap(_campaign(tmp_path), tmp_path / "derived", cap)
