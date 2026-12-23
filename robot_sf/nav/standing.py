"""The one rule that says when a robot stands.

A robot stands if all its places in the last 4.9 s lie within 0.05 m of the latest one. The 0.2.0
study counts trips that end standing with this rule, and the late start of a new route waits for
it, so that both mean the same. A limit on the speed of every single step would call a robot that
stands and twitches moving.
"""

from __future__ import annotations

from math import dist
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

STANDING_SECONDS = 4.9
STANDING_ROOM_M = 0.05
_ROUNDING_M = 1e-9


def places_needed(dt: float) -> int:
    """Return how many recorded places, the latest included, span the time at this step."""
    return round(STANDING_SECONDS / dt) + 1


def stands(places: Sequence[Sequence[float]], *, dt: float) -> bool:
    """Return whether the robot stands at the last of its places, one per step of ``dt`` seconds."""
    needed = places_needed(dt)
    if len(places) < needed:
        return False
    x, y = places[-1][0], places[-1][1]
    return all(
        dist((x, y), (place[0], place[1])) <= STANDING_ROOM_M + _ROUNDING_M
        for place in places[-needed:]
    )


__all__ = ["STANDING_ROOM_M", "STANDING_SECONDS", "places_needed", "stands"]
