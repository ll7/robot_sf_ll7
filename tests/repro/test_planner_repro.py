"""Exercise the strict environment pins used by the planner comparison replay."""

import sys
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.repro import planner_repro


def test_replay_accepts_only_complete_pinned_lockfile_pairs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Admit verified pairs while refusing mixed or unrecognized lockfiles."""
    monkeypatch.setattr(planner_repro, "ROOT", tmp_path)
    monkeypatch.setattr(
        planner_repro, "robot_sf", SimpleNamespace(__file__=tmp_path / "robot_sf/__init__.py")
    )
    pysocialforce_path = "fast-pysf/pysocialforce/__init__.py"
    monkeypatch.setattr(
        planner_repro, "pysocialforce", SimpleNamespace(__file__=tmp_path / pysocialforce_path)
    )
    monkeypatch.setattr(planner_repro, "verify_rvo2", lambda *_args, **_kwargs: None)

    lockfile_paths = ("uv.lock", "fast-pysf/uv.lock")
    (tmp_path / "fast-pysf").mkdir()
    acquisition = (b"acquisition root lock", b"acquisition fast-pysf lock")
    prior_replay = (b"prior root replay lock", acquisition[1])
    replay = (b"updated root replay lock", b"updated fast-pysf replay lock")

    def pins(pair: tuple[bytes, bytes]) -> dict[str, str]:
        return {
            name: sha256(value).hexdigest()
            for name, value in zip(lockfile_paths, pair, strict=True)
        }

    def install(pair: tuple[bytes, bytes]) -> None:
        for name, value in zip(lockfile_paths, pair, strict=True):
            (tmp_path / name).write_bytes(value)

    horizon = tmp_path / "horizon.yaml"
    horizon.write_bytes(b"steps: 10\n")
    manifest = {
        "environment": {
            "python": sys.version.split()[0],
            "packages": {},
            "pysocialforce": pysocialforce_path,
            "rvo2_extension_sha256": "unused",
            "lockfiles_sha256": pins(acquisition),
            "replay_root_lockfile_sha256": pins(prior_replay)["uv.lock"],
            "replay_lockfiles_sha256": [pins(replay)],
        },
        "simulator": {
            "release_horizon_schedule": horizon.name,
            "release_horizon_schedule_sha256": sha256(horizon.read_bytes()).hexdigest(),
        },
        "files_sha256": {},
        "arms": {},
    }
    for pair in (acquisition, prior_replay, replay):
        install(pair)
        planner_repro.verify_environment(manifest, allow_rebuilt_rvo2=False)

    for pair in ((replay[0], acquisition[1]), (b"unverified root lock", replay[1])):
        install(pair)
        with pytest.raises(ValueError, match=r"Lockfile SHA-256 pair"):
            planner_repro.verify_environment(manifest, allow_rebuilt_rvo2=True)
