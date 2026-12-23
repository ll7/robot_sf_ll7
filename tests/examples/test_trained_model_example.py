"""The trained-model quickstart drives with the bundled policy and never with a substitute."""

from __future__ import annotations

import importlib
import io
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "examples" / "quickstart" / "02_trained_model.py"


@pytest.fixture(name="example")
def _example():
    """Import the example without running it."""
    return importlib.import_module("examples.quickstart.02_trained_model")


def test_the_run_reports_zero_fallback_steps() -> None:
    """A user who runs the script gets the policy in every step."""
    env = os.environ | {
        "ROBOT_SF_EXAMPLES_MAX_STEPS": "12",
        "ROBOT_SF_FAST_DEMO": "0",
        "SDL_VIDEODRIVER": "dummy",
        "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), os.environ.get("PYTHONPATH", "")]),
    }
    run = subprocess.run(
        [sys.executable, str(SCRIPT)],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    output = run.stdout + run.stderr
    assert run.returncode == 0, output[-2000:]
    failed = len(re.findall(r"PPO model prediction failed|Failed to load model", output))
    assert failed == 0, f"the policy did not drive in {failed} steps"
    assert "Steps driven by the policy: 12 of 12" in run.stdout


def test_every_command_comes_from_the_network(example, monkeypatch) -> None:
    """The robot receives the network's scaled output and nothing else."""
    from stable_baselines3 import PPO

    from robot_sf.gym_env.robot_env import RobotEnv

    predicted, driven = [], []
    predict, step = PPO.predict, RobotEnv.step
    monkeypatch.setattr(
        PPO,
        "predict",
        lambda self, *args, **kwargs: (
            predicted.append(predict(self, *args, **kwargs)[0]) or (predicted[-1], None)
        ),
    )
    monkeypatch.setattr(
        RobotEnv,
        "step",
        lambda self, action: driven.append(np.array(action)) or step(self, action),
    )
    result = example.drive(max_steps=400)

    assert len(predicted) == len(driven) == result["policy_steps"] == result["steps"]
    # The network adds up to 2.0 m/s of a speed scale that ends at 2.0, the robot's scale ends at 1.0.
    np.testing.assert_allclose(driven, np.array(predicted) * [5.0, 10.0], rtol=1e-6)
    # A policy that reads its input follows the route. One that does not hits a wall or a person.
    assert result["waypoints_reached"] >= 5


def test_a_second_run_takes_the_same_way(example, monkeypatch) -> None:
    """The LiDAR noise and the sampled actions repeat with the seed of the example."""
    from robot_sf.gym_env.robot_env import RobotEnv

    step, runs = RobotEnv.step, []

    def recorded(self, action):
        result = step(self, action)
        runs[-1].append((result[0]["rays"].copy(), np.array(action), self.simulator.robots[0].pos))
        return result

    monkeypatch.setattr(RobotEnv, "step", recorded)
    for _ in range(2):
        runs.append([])
        example.drive(max_steps=100)
    assert example.training_config().lidar_config.scan_noise == [0.005, 0.002]
    for first, second in zip(*runs, strict=True):
        for one, other in zip(first, second, strict=True):
            np.testing.assert_array_equal(one, other)


def test_a_changed_observation_stops_the_run(example, monkeypatch) -> None:
    """A setting the policy was not trained for ends in a clear message, not in a substitute."""
    config = example.training_config()
    config.sim_config.stack_steps = 1
    monkeypatch.setattr(example, "training_config", lambda: config)
    with pytest.raises(example.PolicyMismatchError, match="observation"):
        example.drive(max_steps=1)


def _without_one_tensor(source: Path, target: Path) -> None:
    """Copy a policy archive and leave out one tensor that the network needs."""
    import torch

    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w") as new:
        for name in old.namelist():
            content = old.read(name)
            if name == "policy.pth":
                tensors = torch.load(io.BytesIO(content), map_location="cpu")
                del tensors["log_std"]
                buffer = io.BytesIO()
                torch.save(tensors, buffer)
                content = buffer.getvalue()
            new.writestr(name, content)


@pytest.mark.parametrize("damage", ["missing tensor", "cut off", "no archive"])
def test_unusable_weights_stop_the_run(example, monkeypatch, capsys, tmp_path, damage) -> None:
    """Weights that do not load end in the same clear message, whatever the library raises."""
    weights = tmp_path / "unusable.zip"
    if damage == "missing tensor":
        _without_one_tensor(example.MODEL_PATH, weights)
    elif damage == "cut off":
        weights.write_bytes(example.MODEL_PATH.read_bytes()[:400_000])
    else:
        weights.write_bytes(b"not a zip file")
    monkeypatch.setattr(example, "MODEL_PATH", weights)
    assert example.main() != 0
    message = capsys.readouterr().err
    assert "The trained model cannot drive here." in message
    assert "unusable.zip" in message


def test_missing_weights_stop_the_run(example, monkeypatch, capsys) -> None:
    """Without the weights the script fails and names the file."""
    monkeypatch.setattr(example, "MODEL_PATH", REPO_ROOT / "model" / "absent.zip")
    assert example.main() != 0
    assert "absent.zip" in capsys.readouterr().err
