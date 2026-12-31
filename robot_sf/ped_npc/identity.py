"""Episode-local pedestrian identity changes shared by sensors and collectors."""

from typing import Any


def respawn_epochs_by_row(simulator: Any) -> dict[int, int]:
    """Collect per-simulator-row route respawn counts from the pedestrian behaviors.

    Returns:
        Mapping from simulator pedestrian row to respawns this episode (absent means 0).
    """
    epochs: dict[int, int] = {}
    for behavior in getattr(simulator, "peds_behaviors", ()) or ():
        offset = int(getattr(behavior, "global_ped_offset", 0) or 0)
        counts = getattr(behavior, "respawn_epochs", None)
        if isinstance(counts, dict):
            for local_id, count in counts.items():
                epochs[offset + int(local_id)] = int(count)
    return epochs
