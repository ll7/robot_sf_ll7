"""Shell scripts run by tests see only the environment the test gives them.

Bash sources the file named by ``BASH_ENV`` before every non-interactive script.
A host that sets it (for example to put its own tool directories on PATH) would
otherwise undo a test's PATH or HOME: a test that removes ``uv`` from PATH finds
it again, and a test that points HOME at a temporary directory gets startup
errors from a hook that sources files under HOME.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest


def test_test_process_carries_no_bash_startup_hook() -> None:
    """The test session itself must not pass a host Bash startup hook to children."""
    assert "BASH_ENV" not in os.environ


@pytest.mark.skipif(shutil.which("bash") is None, reason="bash is not installed")
def test_bash_child_keeps_the_path_and_home_the_test_sets(tmp_path: Path) -> None:
    """A Bash child started with a chosen PATH and HOME runs with exactly those."""
    bash = shutil.which("bash")
    assert bash is not None
    env = {**os.environ, "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}

    result = subprocess.run(
        [bash, "-c", 'printf "%s\\n%s" "$PATH" "$HOME"'],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=30,
    )

    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout.splitlines() == ["/usr/bin:/bin", str(tmp_path)]
