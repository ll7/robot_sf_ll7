"""Exercise the classic interactions demo's episode summary toggle."""

from __future__ import annotations

import pytest

from examples import classic_interactions_pygame as demo


def test_logging_toggle_reduces_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The demo prints its episode summary only when logging is enabled."""
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    monkeypatch.setenv("ROBOT_SF_FAST_DEMO", "1")

    monkeypatch.setattr(demo, "LOGGING_ENABLED", True)
    enabled_episodes = demo.run_demo(
        dry_run=False, max_episodes=1, enable_recording=False, sweep=False
    )
    assert len(enabled_episodes) == 1
    assert "Summary:" in capsys.readouterr().out.splitlines()

    monkeypatch.setattr(demo, "LOGGING_ENABLED", False)
    disabled_episodes = demo.run_demo(
        dry_run=False, max_episodes=1, enable_recording=False, sweep=False
    )
    assert len(disabled_episodes) == 1
    assert "Summary:" not in capsys.readouterr().out.splitlines()
