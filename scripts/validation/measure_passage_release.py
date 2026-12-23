"""Measure when the people of the passage set have to start to meet the listed times.

Everybody walks past a parked robot in the simulator (``check_passage_set.py``, kind ``alone``).
Whoever comes late starts earlier by whole time steps; the rest, or a start that would lie before
the episode, is taken up by a start closer to the meeting point on the same line. Nobody sets off
before the person ahead, so a follower in a tight group can stay late. The result goes to
``robot_sf/benchmark/scenario/passage_set_release.py``. Afterwards the generator writes the files:

    uv run python scripts/validation/measure_passage_release.py --workers 3
    uv run python -m robot_sf.benchmark.scenario.passage_set_cells
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from math import dist
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from robot_sf.benchmark.scenario import passage_set_cells as cells  # noqa: E402
from robot_sf.benchmark.scenario import passage_set_release as release  # noqa: E402
from scripts.validation import check_passage_set as check  # noqa: E402

MODULE = REPO / "robot_sf/benchmark/scenario/passage_set_release.py"
CLOSE_ENOUGH_S = 0.049
ROUNDS = 6
SCAN_M = tuple(round(-0.03 * k, 2) for k in range(9))  # one time step of walking
Release = tuple[tuple[float, float], ...]


def late_by(folder: str, name: str) -> list[float]:
    """Return by how many seconds each person of a scenario misses the listed time."""
    case = check.load_case(Path(folder) / "people.yaml", name)
    listed = check.listed_times(case)
    return [a - b for a, b in zip(check.measured_times(case, Path(folder)), listed, strict=True)]


def corrected(start: tuple[float, float], late: float, speed: float) -> tuple[float, float]:
    """Return the start delay and the moved start that take a person's lateness away.

    A delay changes by whole time steps and keeps at least one, because a person without a delay
    walks at full speed from the beginning. The start moves by what the steps leave over.
    """
    delay, moved = start
    if abs(late) <= CLOSE_ENOUGH_S:
        return start
    steps = round((delay - late) / cells.STEP_S)
    new = round(max(1, steps) * cells.STEP_S, 1) if delay > 0 else 0.0
    if new != delay and steps >= 1:
        return new, moved
    return new, round(moved - (late - (delay - new)) * speed, 3)


def in_order(scene: cells.Scene, starts: Release) -> Release:
    """Keep the order of the group: nobody sets off before the person ahead or starts too close.

    ``scene`` has the starts before any move. They may not come closer than they are there, or than
    the smallest drawn distance if they are farther apart.
    """
    kept = list(starts)
    for i in range(1, len(kept)):
        (delay, moved), (delay_ahead, moved_ahead) = kept[i], kept[i - 1]
        apart = dist(scene.walkers[i].start, scene.walkers[i - 1].start)
        room = min(apart, cells.SPACING_M[0]) - (apart - moved_ahead)
        kept[i] = (max(delay, delay_ahead), round(max(moved, room), 3))
    return tuple(kept)


def lateness(scenes: list[cells.Scene], pool: ProcessPoolExecutor) -> dict[str, list[float]]:
    """Write scenes into a folder of their own and measure everybody's lateness."""
    with tempfile.TemporaryDirectory() as root:
        folder, names = Path(root) / "scenes", [s.name for s in scenes]
        cells.write_folder(scenes, folder)
        check._scenarios(folder / "people.yaml")  # refuses a start in a wall before any run
        return dict(zip(names, pool.map(late_by, [str(folder)] * len(names), names), strict=True))


def built(name: str, starts: Release) -> cells.Scene:
    """Return a scene of the set with the given starts."""
    release.RELEASE[name] = starts
    return next(s for s in cells.people_scenes() if s.name == name)


def scan(drawn: cells.Scene, starts: Release, i: int, pool: ProcessPoolExecutor) -> Release:
    """Try starts along one time step of walking for person ``i`` and keep the best.

    People change direction in whole time steps, so a few centimetres at the start can change the
    arrival by up to 0.2 s and a correction by the measured lateness can overshoot for ever.
    """
    name, tries = drawn.name, {}
    for k, away in enumerate(SCAN_M):
        delay, moved = starts[i]
        changed = (*starts[:i], (delay, round(moved + away, 3)), *starts[i + 1 :])
        tries[f"{name}_{k}"] = in_order(drawn, changed)
    scenes = [replace(built(name, t), name=n) for n, t in tries.items()]
    late = lateness(scenes, pool)
    return tries[min(late, key=lambda n: max(abs(v) for v in late[n][: i + 1]))]


def measure(pool: ProcessPoolExecutor) -> dict[str, Release]:
    """Return the starts of all people in situations with listed times."""
    release.RELEASE.clear()
    scenes = {s.name: s for s in cells.people_scenes() if s.layout != "island"}
    found: dict[str, Release] = {
        name: tuple(
            (round(round(w.delay / cells.STEP_S) * cells.STEP_S, 1), 0.0) for w in s.walkers
        )
        for name, s in scenes.items()
    }
    late = {}
    for number in range(ROUNDS):
        todo = [n for n in found if max(map(abs, late.get(n, [1.0]))) > CLOSE_ENOUGH_S]
        late |= lateness([built(n, found[n]) for n in todo], pool)
        for n in todo:
            pairs = zip(found[n], late[n], scenes[n].walkers, strict=True)
            if number < ROUNDS - 1:
                found[n] = in_order(scenes[n], tuple(corrected(s, x, w.speed) for s, x, w in pairs))
        print(f"round {number + 1}: {len(todo)} situations driven", flush=True)
    for n, values in late.items():
        for i in range(len(values)):
            if abs(late[n][i]) > CLOSE_ENOUGH_S:
                found[n] = scan(scenes[n], found[n], i, pool)
                late |= lateness([built(n, found[n])], pool)
        if max(map(abs, late[n])) > CLOSE_ENOUGH_S:
            print("stays late:", n, [round(x, 3) for x in late[n]], found[n], flush=True)
    return found


def main(argv: list[str] | None = None) -> int:
    """Measure and rewrite the table.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=3)
    with ProcessPoolExecutor(parser.parse_args(argv).workers) as pool:
        found = measure(pool)
    head = MODULE.read_text(encoding="utf-8").split("RELEASE:")[0]
    rows = "".join(f'    "{name}": {starts!r},\n' for name, starts in found.items())
    table = "RELEASE: dict[str, tuple[tuple[float, float], ...]] = {\n" + rows + "}\n"
    MODULE.write_text(head + table, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
