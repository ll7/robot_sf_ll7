"""Hash the sequence of observations supplied to a map policy."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from functools import update_wrapper
from typing import TYPE_CHECKING, Any

import numpy as np

MAP_POLICY_OBSERVATION_SCHEMA = "map_policy_observation.v1"

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Protocol

    class _Digest(Protocol):
        """Hash writer used by the observation encoder."""

        def update(self, data: bytes | memoryview, /) -> None: ...


def _update_digest(digest: _Digest, value: Any) -> None:
    """Encode typed, ordered values and contiguous little-endian arrays."""
    if isinstance(value, Mapping):
        digest.update(b"{")
        for key in sorted(value):
            _update_digest(digest, key)
            _update_digest(digest, value[key])
        digest.update(b"}")
    elif isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("Planner observation arrays must have a fixed-size dtype")
        contiguous = np.asarray(value, dtype=value.dtype.newbyteorder("<"), order="C")
        header = json.dumps([contiguous.dtype.str, contiguous.shape], separators=(",", ":"))
        digest.update(b"a" + header.encode("ascii") + b"\n")
        if contiguous.size:
            digest.update(contiguous.data.cast("B"))
    elif isinstance(value, (list, tuple)):
        digest.update(b"(" if isinstance(value, tuple) else b"[")
        for item in value:
            _update_digest(digest, item)
        digest.update(b")" if isinstance(value, tuple) else b"]")
    else:
        scalar = value.item() if isinstance(value, np.generic) else value
        digest.update(b"s" + json.dumps(scalar).encode("ascii") + b"\n")


class _RecordingPolicy:
    """Hash delivered observations while forwarding the policy's live attributes."""

    def __init__(self, policy: Callable[..., Any], visibility: dict[str, Any] | None) -> None:
        self._policy = policy
        self._digest = hashlib.sha256()
        self.receipt: dict[str, Any] = {
            "schema_version": MAP_POLICY_OBSERVATION_SCHEMA,
            "sha256": self._digest.hexdigest(),
            "steps": 0,
            "visibility": visibility,
        }
        update_wrapper(self, policy, updated=())

    def __getattr__(self, name: str) -> Any:
        return getattr(self._policy, name)

    def __call__(self, observation: Any) -> Any:
        _update_digest(self._digest, observation)
        self.receipt["sha256"] = self._digest.hexdigest()
        self.receipt["steps"] += 1
        return self._policy(observation)


def record_policy_observations(
    policy: Callable[..., Any],
    *,
    visibility: dict[str, Any] | None,
) -> tuple[Callable[..., Any], dict[str, Any]]:
    """Return a policy wrapper and its episode-local observation receipt.

    Hash the input before the policy can modify it. Static maps bound separately
    to the policy and intermediate model tensors are outside this input boundary.
    """
    recorder = _RecordingPolicy(policy, visibility)
    return recorder, recorder.receipt
