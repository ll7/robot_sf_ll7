"""Tests for EnvSettings and SimulationSettings defaults, validation, and robot factories."""

import hashlib
import json
from dataclasses import asdict, replace

import pytest
from pysocialforce.config import (
    BODY_EDGE_EXPONENTIAL_V3,
    LEGACY_SHIFTED_GRADIENT_V1,
    SOCIAL_FORCE_KERNEL_WRAPPED_V2,
    SURFACE_DISTANCE_UNIT_NORMAL_V2,
)

from robot_sf.gym_env.config_validation import get_resolved_config_dict
from robot_sf.gym_env.env_config import (
    BicycleDriveRobot,
    BicycleDriveSettings,
    DifferentialDriveRobot,
    DifferentialDriveSettings,
    EnvSettings,
    LidarScannerSettings,
    MapDefinitionPool,
    SimulationSettings,
)
from robot_sf.gym_env.robot_env import (
    _hash_payload_without_default_goal_policy,
    _stable_config_hash,
)
from robot_sf.ped_npc.adversial_ped_force import AdversarialPedForceConfig
from robot_sf.ped_npc.ped_robot_force import PedRobotForceConfig
from robot_sf.sim.sim_config import TtcPredictiveForceConfig


def test_env_settings_initialization():
    """Default EnvSettings constructs concrete simulation, lidar, robot, and map-pool configs."""
    env_settings = EnvSettings()
    assert isinstance(env_settings.sim_config, SimulationSettings)
    assert isinstance(env_settings.lidar_config, LidarScannerSettings)
    assert isinstance(env_settings.robot_config, DifferentialDriveSettings)
    assert isinstance(env_settings.map_pool, MapDefinitionPool)


def test_env_settings_post_init():
    """Passing sim_config=None to EnvSettings raises ValueError during initialization."""
    with pytest.raises(ValueError):
        _env_settings = EnvSettings(sim_config=None)  # type: ignore


@pytest.fixture
def frozen_force_settings():
    """Keep the geometry that was present in the historical hash inputs."""
    return {
        "prf_config": PedRobotForceConfig(robot_radius=1.0),
        "apf_config": AdversarialPedForceConfig(robot_radius=1.0),
    }


def test_kernel_selector_preserves_legacy_simulation_and_environment_hashes(frozen_force_settings):
    """The absent selector stays out of legacy hashes while explicit v2 remains identity-bearing."""
    legacy = SimulationSettings(
        obstacle_force_law=LEGACY_SHIFTED_GRADIENT_V1, **frozen_force_settings
    )
    assert legacy.social_force_kernel_resolution_mode == "defaulted_missing"
    assert "social_force_kernel_version" not in asdict(legacy)
    legacy_settings_payload = asdict(legacy)
    # Freeze the historical payload projection; the new pedestrian fields carry
    # a changed simulation contract and intentionally change the current hash.
    assert legacy_settings_payload.pop("pedestrian_seed") is None
    assert legacy_settings_payload.pop("groups") is None
    # This newer field is omitted by the environment hash serializer for legacy configs.
    legacy_settings_payload.pop("robot_goal_sampling_policy")
    serialized_settings = json.dumps(
        legacy_settings_payload, sort_keys=True, separators=(",", ":"), default=str
    )
    assert hashlib.sha256(serialized_settings.encode()).hexdigest() == (
        "3862ea280966a4e790715babbb7567cbf121031eb38374b08264e4f4d3626be0"
    )

    legacy_drive = DifferentialDriveSettings(
        radius=1.0, max_angular_accel=1.0, max_linear_decel=1.0
    )
    legacy_env = EnvSettings(sim_config=legacy, robot_config=legacy_drive)
    legacy_env_payload = _hash_payload_without_default_goal_policy(asdict(legacy_env))
    legacy_env_json = json.dumps(legacy_env_payload, sort_keys=True, default=str)
    expected_legacy_env_hash = hashlib.blake2b(legacy_env_json.encode(), digest_size=8).hexdigest()
    assert _stable_config_hash(legacy_env) == expected_legacy_env_hash

    wrapped = SimulationSettings(
        obstacle_force_law=LEGACY_SHIFTED_GRADIENT_V1,
        social_force_kernel_version=SOCIAL_FORCE_KERNEL_WRAPPED_V2,
        **frozen_force_settings,
    )
    assert wrapped.social_force_kernel_resolution_mode == "explicit"
    assert wrapped.social_force_kernel_version == SOCIAL_FORCE_KERNEL_WRAPPED_V2
    wrapped_env = EnvSettings(sim_config=wrapped, robot_config=legacy_drive)
    wrapped_env_payload = _hash_payload_without_default_goal_policy(asdict(wrapped_env))
    wrapped_env_payload["sim_config"]["social_force_kernel_version"] = (
        SOCIAL_FORCE_KERNEL_WRAPPED_V2
    )
    wrapped_env_json = json.dumps(wrapped_env_payload, sort_keys=True, default=str)
    expected_wrapped_env_hash = hashlib.blake2b(
        wrapped_env_json.encode(), digest_size=8
    ).hexdigest()
    assert _stable_config_hash(wrapped_env) == expected_wrapped_env_hash
    assert expected_wrapped_env_hash != expected_legacy_env_hash

    assert replace(legacy).social_force_kernel_resolution_mode == "defaulted_missing"
    assert legacy != wrapped
    assert wrapped.to_dict()["social_force_kernel_version"] == SOCIAL_FORCE_KERNEL_WRAPPED_V2
    assert SimulationSettings(**wrapped.to_dict()) == wrapped
    assert replace(wrapped) == wrapped

    wrapped.__post_init__()
    assert wrapped.social_force_kernel_version == SOCIAL_FORCE_KERNEL_WRAPPED_V2
    assert wrapped.social_force_kernel_resolution_mode == "explicit"
    wrapped.sim_time_in_secs = 0
    with pytest.raises(ValueError, match="Simulation length"):
        wrapped.__post_init__()
    assert wrapped.social_force_kernel_version == SOCIAL_FORCE_KERNEL_WRAPPED_V2
    assert wrapped.social_force_kernel_resolution_mode == "explicit"

    positional_ttc = TtcPredictiveForceConfig()
    positional = SimulationSettings(
        200.0,
        0.1,
        0,
        None,
        "semi_implicit_euler",
        False,
        False,
        1.3,
        "social_force_default",
        positional_ttc,
    )
    assert positional.ttc_predictive_force == positional_ttc

    resolved_payload = get_resolved_config_dict(EnvSettings(sim_config=wrapped))
    assert resolved_payload["sim_config"]["social_force_kernel_version"] == (
        SOCIAL_FORCE_KERNEL_WRAPPED_V2
    )


def test_explicit_body_edge_has_distinct_simulation_identity(frozen_force_settings):
    """Opting into the corrected law retains its independently pinned identity."""
    payload = asdict(
        SimulationSettings(obstacle_force_law=BODY_EDGE_EXPONENTIAL_V3, **frozen_force_settings)
    )
    assert payload["obstacle_force_law"] == BODY_EDGE_EXPONENTIAL_V3
    payload.pop("pedestrian_seed")
    payload.pop("groups")
    payload.pop("robot_goal_sampling_policy")
    serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    # The opt-in identity must not alter the explicit-legacy assertion above.
    assert hashlib.sha256(serialized.encode()).hexdigest() == (
        "db40e197057cfe057ed28cbb0a89502cd715d0f9a307605749a2738cb3b2c71d"
    )


def test_robot_factory():
    """robot_factory builds the robot matching robot_config and rejects unsupported types."""
    env_settings = EnvSettings()
    robot = env_settings.robot_factory()
    assert isinstance(robot, DifferentialDriveRobot)

    env_settings.robot_config = BicycleDriveSettings()
    robot = env_settings.robot_factory()
    assert isinstance(robot, BicycleDriveRobot)

    with pytest.raises(NotImplementedError):
        env_settings.robot_config = "unsupported type"  # type: ignore
        env_settings.robot_factory()


def test_forecast_variant_default_and_validation():
    """forecast_variant should default to none and reject unknown variants."""

    env_settings = EnvSettings()
    assert env_settings.forecast_variant == "none"

    valid_settings = EnvSettings(forecast_variant="cv")
    assert valid_settings.forecast_variant == "cv"

    with pytest.raises(ValueError, match="forecast_variant"):
        EnvSettings(forecast_variant="unknown_variant")


def test_non_reactive_response_multiplier_default_and_validation():
    """non_reactive_response_multiplier should default to 0.0 and reject invalid values.

    This is a regression test (issue #4850) ensuring the default behavior is preserved:
    non-reactive/non-yielding pedestrians do not respond to the robot.
    """

    env_settings = EnvSettings()
    assert env_settings.sim_config.non_reactive_response_multiplier == 0.0

    # Valid multiplier values
    env_settings.sim_config = SimulationSettings(non_reactive_response_multiplier=0.1)
    assert env_settings.sim_config.non_reactive_response_multiplier == 0.1

    env_settings.sim_config = SimulationSettings(non_reactive_response_multiplier=0.3)
    assert env_settings.sim_config.non_reactive_response_multiplier == 0.3

    # Invalid multiplier values
    with pytest.raises(ValueError, match="non_reactive_response_multiplier"):
        SimulationSettings(non_reactive_response_multiplier=-0.1)

    with pytest.raises(ValueError, match="non_reactive_response_multiplier"):
        SimulationSettings(non_reactive_response_multiplier=float("inf"))


def test_oracle_force_trace_enabled_requires_a_boolean() -> None:
    """The evaluator-only trace flag must reject truthy non-boolean values."""
    assert SimulationSettings().oracle_force_trace_enabled is False
    assert SimulationSettings(oracle_force_trace_enabled=True).oracle_force_trace_enabled is True

    with pytest.raises(TypeError, match="oracle_force_trace_enabled must be bool"):
        SimulationSettings(oracle_force_trace_enabled=1)  # type: ignore[arg-type]


def test_sampler_capture_enabled_requires_a_boolean() -> None:
    """The spawn-sampler capture flag must reject truthy non-boolean values."""
    assert SimulationSettings().sampler_capture_enabled is False
    assert SimulationSettings(sampler_capture_enabled=True).sampler_capture_enabled is True

    with pytest.raises(TypeError, match="sampler_capture_enabled must be bool"):
        SimulationSettings(sampler_capture_enabled=1)  # type: ignore[arg-type]


def test_obstacle_force_law_defaults_to_legacy_and_accepts_explicit_selectors() -> None:
    """Simulation settings preserve legacy by default and allow explicit corrected laws."""
    assert SimulationSettings().obstacle_force_law == LEGACY_SHIFTED_GRADIENT_V1
    assert SimulationSettings().obstacle_force_law_resolution_mode == "defaulted_missing"
    assert SimulationSettings(obstacle_force_law=None).obstacle_force_law == (  # type: ignore[arg-type]
        LEGACY_SHIFTED_GRADIENT_V1
    )
    assert (
        SimulationSettings(obstacle_force_law=None).obstacle_force_law_resolution_mode
        == "defaulted_missing"
    )
    historical = SimulationSettings(obstacle_force_law="")
    assert historical.obstacle_force_law == LEGACY_SHIFTED_GRADIENT_V1
    assert historical.obstacle_force_law_resolution_mode == "historical_unversioned"
    corrected = SimulationSettings(obstacle_force_law=SURFACE_DISTANCE_UNIT_NORMAL_V2)
    assert corrected.obstacle_force_law_version == SURFACE_DISTANCE_UNIT_NORMAL_V2
    assert corrected.obstacle_force_law_resolution_mode == "explicit"

    with pytest.raises(ValueError, match="unsupported obstacle-force law"):
        SimulationSettings(obstacle_force_law="unsupported")


def test_obstacle_force_law_copy_preserves_selector_provenance() -> None:
    """Copying simulation settings must not turn a missing selector into an explicit one."""
    historical = SimulationSettings(obstacle_force_law="")
    copied = replace(historical)
    overridden = replace(SimulationSettings(), obstacle_force_law=SURFACE_DISTANCE_UNIT_NORMAL_V2)

    assert copied.obstacle_force_law_resolution_mode == "historical_unversioned"
    assert overridden.obstacle_force_law_resolution_mode == "explicit"


def test_desired_speed_default_preserves_legacy_behavior():
    """Default SimulationSettings must not set a decoupled desired speed (issue #4972).

    With no tier / explicit mean, desired_speed_mean stays None so the simulator
    keeps the legacy ``peds_speed_mult * initial_speed`` derivation.
    """
    settings = SimulationSettings()
    assert settings.ped_speed_tier is None
    assert settings.desired_speed_mean is None
    assert settings.desired_speed_std is None


def test_ped_speed_tier_derives_desired_speed_params():
    """A speed tier should derive literature-calibrated desired-speed params (issue #4972)."""
    settings = SimulationSettings(ped_speed_tier="typical")
    assert settings.ped_speed_tier == "typical"
    assert settings.desired_speed_mean == pytest.approx(1.3)
    assert settings.desired_speed_std == pytest.approx(0.2)

    slow = SimulationSettings(ped_speed_tier="slow")
    assert slow.desired_speed_mean == pytest.approx(0.65)

    brisk = SimulationSettings(ped_speed_tier="Brisk")
    assert brisk.ped_speed_tier == "brisk"
    assert brisk.desired_speed_mean == pytest.approx(1.6)


def test_explicit_desired_speed_overrides_tier():
    """Explicit desired_speed_mean/std must take precedence over the tier mapping."""
    settings = SimulationSettings(
        ped_speed_tier="typical", desired_speed_mean=1.0, desired_speed_std=0.1
    )
    assert settings.desired_speed_mean == pytest.approx(1.0)
    assert settings.desired_speed_std == pytest.approx(0.1)


def test_desired_speed_validation_rejects_invalid_values():
    """Bad tier keys and negative/non-finite desired-speed values must raise."""
    with pytest.raises(ValueError, match="Unsupported ped_speed_tier"):
        SimulationSettings(ped_speed_tier="sprint")

    with pytest.raises(ValueError, match="desired_speed_mean"):
        SimulationSettings(desired_speed_mean=-0.1)

    with pytest.raises(ValueError, match="desired_speed_mean"):
        SimulationSettings(desired_speed_mean=float("inf"))

    with pytest.raises(ValueError, match="desired_speed_std"):
        SimulationSettings(desired_speed_mean=1.3, desired_speed_std=-0.2)


def test_explicit_episode_step_limit_survives_config_serialization():
    """Explicit integer budgets affect identity and survive reconstruction; defaults stay legacy.

    This is a new-API serialization control, not an isolated fail-on-base bug test.
    The existing kernel-selector test pins the unchanged historical default hash.
    """
    legacy = SimulationSettings(sim_time_in_secs=20.8, time_per_step_in_secs=0.052)
    explicit = replace(legacy, episode_step_limit=400)
    assert legacy.max_sim_steps == 401
    assert explicit.max_sim_steps == 400
    assert "episode_step_limit" not in legacy.to_dict()
    assert explicit.to_dict()["episode_step_limit"] == 400
    restored = SimulationSettings(**explicit.to_dict())
    assert restored == explicit and restored.max_sim_steps == 400
    assert replace(explicit).max_sim_steps == 400
    assert (
        get_resolved_config_dict(EnvSettings(sim_config=explicit))["sim_config"][
            "episode_step_limit"
        ]
        == 400
    )
    assert _stable_config_hash(EnvSettings(sim_config=legacy)) != _stable_config_hash(
        EnvSettings(sim_config=explicit)
    )
    for invalid in (True, 0, -1, 400.5):
        with pytest.raises(ValueError, match="positive integer"):
            SimulationSettings(episode_step_limit=invalid)
