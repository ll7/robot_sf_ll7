"""Import and annotation contracts for the map runner in core installations."""

import subprocess
import sys
from textwrap import dedent


def test_map_runner_import_and_reset_type_hints_without_pygame() -> None:
    """The core map runner exposes typed reset payloads without Pygame."""
    probe = dedent("""
        import sys
        from typing import get_type_hints

        sys.modules["pygame"] = None
        from robot_sf.benchmark.map_runner import map_runner, map_runner_episode
        from robot_sf.gym_env.robot_env import RobotEnv

        assert callable(map_runner.run_map_batch)
        expected = tuple[RobotEnv, object] | None
        for boundary in (
            map_runner_episode._StepLoopSetupArgs,
            map_runner_episode._run_episode_step_loop,
        ):
            assert get_type_hints(boundary)["reset_environment"] == expected
        """)
    result = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        check=False,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
