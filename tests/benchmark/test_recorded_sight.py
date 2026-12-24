"""The recording says of each person and frame whether the sensor measured, remembered or missed them."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from robot_sf.benchmark.episode_trajectory import sight_of
from robot_sf.benchmark.map_runner import map_runner
from robot_sf.benchmark.map_runner.map_runner_episode import run_map_episode
from robot_sf.sensor.socnav_observation import SocNavObservationFusion
from scripts.validation.check_step_zero_seed_pairing import _load_arm

CAMPAIGN = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_{}.yaml"


def _frames(campaign, scene, planner="goal", seed=1001, steps=30):
    arm = _load_arm(Path(CAMPAIGN.format(campaign)))
    (spec,) = (p for p in arm.planners if p.key == planner)
    row = run_map_episode(
        {**arm.scenarios[scene], "telemetry": {"analysis_trace": "gzip"}},
        seed,
        horizon=steps,
        dt=0.1,
        record_forces=False,
        snqi_weights=None,
        snqi_baseline=None,
        algo=spec.algo,
        algo_config_path=str(spec.algo_config_path) if spec.algo_config_path else None,
        scenario_path=arm.matrix,
        policy_builder=map_runner._build_policy,
    )
    return row["_episode_trajectory_payload"]["steps"]


def _sensors(rows, flags):
    return NS(current_source_indices=rows, current_pedestrian_visibility=flags)


def test_rows_of_the_observation_are_told_by_their_source_not_by_their_place():
    # The planner's list is sorted by distance and may be cut off: person 2 comes first here,
    # person 0 is only remembered, person 1 is not in it.
    told = sight_of(_sensors((2, 0), (True, False)), 3)
    assert told == [("remembered", 1), ("absent", None), ("measured", 0)]
    assert sight_of(NS(wrapped_adapter=_sensors((0,), (True,))), 1) == [("measured", 0)]


def test_a_sensor_that_does_not_tell_leaves_the_answer_open():
    assert sight_of(None, 2) == sight_of(NS(), 2) == [(None, None), (None, None)]
    with pytest.raises(ValueError, match="rows"):
        sight_of(_sensors((0, 1), (True,)), 2)
    with pytest.raises(ValueError, match="rows"):
        sight_of(_sensors((3,), (True,)), 2)


def test_a_person_who_disappears_is_remembered_for_half_a_second_and_then_absent(monkeypatch):
    calls = iter(range(10_000))
    look = SocNavObservationFusion._visible_pedestrian_mask

    def hide_the_first(self, *args, **kwargs):
        mask = np.ones_like(look(self, *args, **kwargs))
        if 10 <= next(calls) < 20:
            mask[0] = False
        return mask

    monkeypatch.setattr(SocNavObservationFusion, "_visible_pedestrian_mask", hide_the_first)
    frames = _frames("main", "classic_doorway_high_scaled_v1", steps=24)
    first = [f["pedestrians"][0]["observed"] for f in frames]
    begin = first.index("remembered")
    assert first[:begin] == ["measured"] * begin and begin > 0
    assert first[begin : begin + 10] == ["remembered"] * 5 + ["absent"] * 5
    assert set(first[begin + 10 :]) == {"measured"}
    others = {p["observed"] for f in frames for p in f["pedestrians"][1:]}
    assert others == {"measured"} and len({f["pedestrians"][0]["id"] for f in frames}) == 1
    rows = [f["pedestrians"][0]["observed_row"] for f in frames]
    assert [r is None for r in rows] == [s == "absent" for s in first]


@pytest.mark.parametrize(
    ("campaign", "scene"),
    [
        ("wave_2", "wave_2_blind_corner_1p80_h10"),
        ("obs_noise_010", "classic_cross_trap_medium"),
        ("perfect_perception", "classic_cross_trap_medium"),
    ],
)
def test_every_frame_says_what_the_sensor_measured_for_that_decision(monkeypatch, campaign, scene):
    seen = []
    look, tell = SocNavObservationFusion._visible_pedestrian_mask, SocNavObservationFusion.next_obs

    def mask(self, *args, **kwargs):
        self.test_mask = look(self, *args, **kwargs)
        return self.test_mask

    def observation(self):
        obs = tell(self)
        listed = list(self.current_source_indices)
        assert len(listed) == int(np.asarray(obs["pedestrians"]["count"]).item())
        seen.append(
            [
                "measured" if m and i in listed else "remembered" if i in listed else "absent"
                for i, m in enumerate(self.test_mask)
            ]
        )
        return obs

    monkeypatch.setattr(SocNavObservationFusion, "_visible_pedestrian_mask", mask)
    monkeypatch.setattr(SocNavObservationFusion, "next_obs", observation)
    frames = _frames(campaign, scene, steps=60)
    recorded = [[p["observed"] for p in f["pedestrians"]] for f in frames]
    assert recorded == seen[-len(frames) :]
    said = {s for f in recorded for s in f}
    if campaign == "perfect_perception":
        assert said == {"measured"}
    else:
        assert {"measured", "absent"} <= said
    # The old mark goes by the distance to any reported place. It never sees more than the sensor told.
    marks = [(p["visibility_state"], p["observed"]) for f in frames[1:] for p in f["pedestrians"]]
    assert ("visible", "absent") not in marks
