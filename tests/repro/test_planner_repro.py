"""Exercise the strict environment pins used by the planner comparison replay."""

import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.repro import planner_repro


def test_replay_accepts_only_pinned_root_lockfiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admit acquisition and verified replay lockfiles, and refuse any other digest."""
    monkeypatch.setattr(planner_repro, "ROOT", tmp_path)
    monkeypatch.setattr(
        planner_repro, "robot_sf", SimpleNamespace(__file__=tmp_path / "robot_sf/__init__.py")
    )
    pysocialforce_path = "fast-pysf/pysocialforce/__init__.py"
    monkeypatch.setattr(
        planner_repro, "pysocialforce", SimpleNamespace(__file__=tmp_path / pysocialforce_path)
    )
    monkeypatch.setattr(planner_repro, "verify_rvo2", lambda *_args, **_kwargs: None)

    acquisition_lock = b"acquisition lock"
    replay_lock = b"verified replay lock"
    horizon = tmp_path / "horizon.yaml"
    horizon.write_bytes(b"steps: 10\n")
    manifest = {
        "environment": {
            "python": sys.version.split()[0],
            "packages": {},
            "pysocialforce": pysocialforce_path,
            "rvo2_extension_sha256": "unused",
            "lockfiles_sha256": {"uv.lock": sha256(acquisition_lock).hexdigest()},
            "replay_root_lockfile_sha256": sha256(replay_lock).hexdigest(),
        },
        "simulator": {
            "release_horizon_schedule": horizon.name,
            "release_horizon_schedule_sha256": sha256(horizon.read_bytes()).hexdigest(),
        },
        "files_sha256": {},
        "arms": {},
    }
    root_lockfile = tmp_path / "uv.lock"
    for pinned_lock in (acquisition_lock, replay_lock):
        root_lockfile.write_bytes(pinned_lock)
        planner_repro.verify_environment(manifest, allow_rebuilt_rvo2=False)

    root_lockfile.write_bytes(b"unverified lock")
    with pytest.raises(ValueError, match=r"SHA-256 mismatch for uv\.lock"):
        planner_repro.verify_environment(manifest, allow_rebuilt_rvo2=True)
