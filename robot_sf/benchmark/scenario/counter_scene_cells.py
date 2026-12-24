"""Generate the scenes of the counter-experiments: known scenes with one thing changed.

* The three scaled doorways of the main set without people, and the one with three people without the
  scripted pause in it. The maps stay the ones of the main set.
* The five layouts of the 21 sidewalk scenes without people, on their own maps.
* A corridor 4 m long, 1.50, 1.65 or 1.80 m wide. One person comes the other way on the centre
  line or 0.16 m beside it. In a file of its own: 1.50 m wide, centre line, the person 3 s later, so
  that the robot is inside first.
* Centred doorways 0.26 m deep and 1.25, 1.35, 1.45 or 1.85 m wide with one person, and empty.

A person's times refer to a robot that starts at the middle of its start zone and that nothing
slows down. Changes keep the robot's start and goal. The switches of people and planners are in
``docs/counter_experiments.md``.

Run ``python -m robot_sf.benchmark.scenario.counter_scene_cells`` to rewrite the files.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import yaml
from loguru import logger
from pysocialforce.config import DesiredForceConfig

from robot_sf.benchmark.scenario import passage_set_cells as passages

if TYPE_CHECKING:
    from pathlib import Path

SCENARIOS = passages.REPO_ROOT / "configs" / "scenarios"
SCHEDULES = passages.REPO_ROOT / "configs" / "benchmarks" / "horizon_schedules"
MAP_DIR = passages.REPO_ROOT / "maps" / "successor_svg_maps" / "counter_set"
MAP_PREFIX = "../../maps/successor_svg_maps/counter_set/"
MAIN_SET = SCENARIOS / "classic_interactions_francis2023_release_v0_2_0.yaml"
SIDEWALKS = SCENARIOS / "sidewalk_norm_set_v0_2_0.yaml"
MAIN_SCHEDULE = SCHEDULES / "release_v0_2_0_main_free_travel_v1.yaml"
SIDEWALK_SCHEDULE = SCHEDULES / "release_v0_2_0_norm_set_free_travel_v1.yaml"
SCHEDULE = SCHEDULES / "counter_scenes_v0_2_0.yaml"
LATER_SCHEDULE = SCHEDULES / "counter_corridor_later.yaml"
NO_PAUSE_SCHEDULE = SCHEDULES / "counter_doorway_no_pause.yaml"
HALF_STEP_SCHEDULE = SCHEDULES / "release_v0_2_0_main_half_step.yaml"

DOORWAYS = tuple(f"classic_doorway_{level}_scaled_v1" for level in ("low", "medium", "high"))
#: The doorway in which the first of three people stops for 5 s.
PAUSE_DOORWAY = DOORWAYS[-1]

#: One scene for each layout. Without people the scenes of a layout are the same scene.
SIDEWALK_LAYOUTS = tuple(
    f"norm_{layout}__oncoming_1"
    for layout in (
        "footway_1p80m",
        "footway_2p50m",
        "footway_obstacle_1p22m",
        "footway_obstacle_1p00m",
        "building_door_0p90m",
    )
)

CORRIDOR_WIDTHS_M = (1.50, 1.65, 1.80)
CORRIDOR_LINES_M = (0.0, 0.16)
CORRIDOR_SPEED_M_S = 1.2
LATER_S = 3.0
DOOR_WIDTHS_M = (1.25, 1.35, 1.45, 1.85)
DOOR_DEPTH_M = passages.PROBE_DEPTH_M["doorway"]
BEFORE_ENTRY_M = 1.5
PAUSE_S = 2.0
#: So long that the robot reaches the doorway while the person still stands in it.
STANDING_S = 10.0

_NO_PEOPLE = "_diagnostic_remove_pedestrian_actors"


def _base(
    name: str, layout: str, width: float, depth: float, walker: passages.Walker, facts: dict
) -> passages.Scene:
    far_x = round(passages.OPENING_X + depth, 4)
    return passages.Scene(
        name=name,
        group="counter",
        layout=layout,
        far_x=far_x,
        walls=tuple(passages._frame(far_x) + passages._opening_walls(far_x, width)),
        route=passages._route(far_x),
        walkers=(walker,),
        facts={"width_m": width, "depth_m": depth, "people": 1, **facts},
    )


def corridor_scenes() -> list[passages.Scene]:
    """Return the corridor with one person who meets an undisturbed robot in its middle."""
    scenes = []
    depth = passages.PROBE_DEPTH_M["corridor"]
    middle, line = passages.OPENING_X + depth / 2, passages.CENTRE_Y
    ahead = passages.robot_time(middle - passages.START_X) * CORRIDOR_SPEED_M_S
    path = ((passages.OPENING_X - 1.0, line), passages._exit(passages.OPENING_X - 3.0, -1, 1))
    for width in CORRIDOR_WIDTHS_M:
        for beside in CORRIDOR_LINES_M:
            name = f"counter_corridor_{width:.2f}_line_{beside:.2f}".replace(".", "p")
            walker = passages.Walker("h1", (middle + ahead, line), path, CORRIDOR_SPEED_M_S)
            facts = {"direction": "toward", "meeting_point": [middle, line]}
            scene = _base(name, "corridor", width, depth, walker, facts)
            if beside:
                scene = replace(passages.shifted(scene, "h1", -beside), name=name)
            scenes.append(scene)
    return scenes


def planter_scenes() -> list[passages.Scene]:
    """Return the same approach, planter and scripted turn at three opening widths."""
    scenes = []
    far = 13.8
    frame = ((0, 0, 23.8, 1), (0, 11, 23.8, 1), (0, 0, 1, 12), (22.8, 0, 1, 12))
    walker = passages.Walker("h1", (far - 0.4, 6.0), ((7.90, 6.10), (7.55, 8.8)), 1.2)
    for width in (1.00, 1.18, 1.30):
        wall = (8.75, 1.0, far - 8.75, 5.0 - width / 2)
        planter = (9.0, 6.0 + width / 2, far - 9.0, 1.25)
        scenes.append(
            passages.Scene(
                name=f"counter_planter_{width:.2f}".replace(".", "p"),
                group="counter",
                layout="corridor",
                far_x=far,
                walls=(*frame, wall, planter),
                route=((5.15, 6.0), (8.6, 6.0), (14.2, 6.0), (16.0, 6.0)),
                walkers=(walker,),
                facts={"width_m": width, "depth_m": 4.8, "people": 1},
                zone_across=0.60,
            )
        )
    return scenes


def later_corridor_scenes() -> list[passages.Scene]:
    """Return the corridor of 1.50 m with the person ``LATER_S`` later, on the centre line."""
    scene = next(s for s in corridor_scenes() if s.name == "counter_corridor_1p50_line_0p00")
    walker = replace(scene.walkers[0], delay=scene.walkers[0].delay + LATER_S)
    facts = {k: v for k, v in scene.facts.items() if k != "meeting_point"}  # they meet elsewhere
    return [replace(scene, name=f"{scene.name}_person_later", walkers=(walker,), facts=facts)]


def _release(distance: float, speed: float, arrival: float) -> float:
    """Return the start delay with which a person at rest covers ``distance`` by ``arrival``.

    A person who starts later begins at rest. The goal force closes the gap to the walking speed
    with its relaxation time, one simulation step after the other. The delay is a whole number of
    steps, so the arrival is met within half a step.
    """
    share = passages.STEP_S / DesiredForceConfig().relaxation_time
    now, steps, walked = 0.0, 0, 0.0
    while True:
        now += share * (speed - now)
        if walked + now * passages.STEP_S >= distance:
            break
        walked += now * passages.STEP_S
        steps += 1
    needed = (steps + (distance - walked) / (now * passages.STEP_S)) * passages.STEP_S
    # The person already walks in the step in which the delay runs out.
    delay = (round((arrival - needed) / passages.STEP_S) + 1) * passages.STEP_S
    if delay <= 0.0:
        raise ValueError("the person would have to start before the episode")
    return round(delay, 4)


def _door_walkers() -> dict[str, tuple[passages.Walker, dict[str, Any]]]:
    """Return the five one-person variants of a doorway.

    ``crossing`` and ``toward`` meet the robot 1.5 m before the entry; ``crossing_later`` starts
    2 s later. ``from_opening`` stands in the opening and sets off toward the robot at once; they
    meet about 3.4 m before the entry. ``from_opening_later`` stands there for 10 s. A robot that
    nothing slows down is at the entry after about 5 s, so it meets a standing person.
    """
    speed, line = passages.WALKING_SPEED_M_S, passages.CENTRE_Y
    meeting_x = passages.OPENING_X - BEFORE_ENTRY_M
    arrives = passages.robot_time(meeting_x - passages.START_X)
    inside = passages.OPENING_X + DOOR_DEPTH_M / 2
    aside = passages.FIRST_ASIDE_M
    crossing = passages.Walker(
        "h1",
        (meeting_x, line + aside),
        ((meeting_x, line - passages._aside(3)),),
        speed,
        delay=_release(aside, speed, arrives),
    )
    # The walking line turns aside only behind the meeting point.
    onward = ((meeting_x - 1.0, line), passages._exit(meeting_x - 2.0, -1, 1))
    toward = passages.Walker("h1", (meeting_x + arrives * speed, line), onward, speed)
    # It leaves the line behind the first meeting point and well before the start zone.
    early_exit = ((passages.START_X + 2.5, line), passages._exit(passages.START_X + 1.0, -1, 1))
    from_opening = passages.Walker("h1", (inside, line), early_exit, speed)
    at_meeting = {"meeting_point": [meeting_x, line]}
    # Both on the line: the walker from the opening and a robot that drives from its start.
    in_opening = {"direction": "toward"}
    later = replace(crossing, delay=crossing.delay + PAUSE_S)
    return {
        "crossing": (crossing, {"direction": "crossing", **at_meeting}),
        "crossing_later": (later, {"direction": "crossing", **at_meeting}),
        "toward": (toward, {"direction": "toward", **at_meeting}),
        "from_opening": (from_opening, in_opening),
        # The person already walks in the step in which the delay runs out, so one step more.
        "from_opening_later": (
            replace(from_opening, delay=round(STANDING_S + passages.STEP_S, 4)),
            in_opening,
        ),
    }


def door_scenes() -> list[passages.Scene]:
    """Return the doorways with one person."""
    return [
        _base(
            f"counter_door_{width:.2f}_{variant}".replace(".", "p"),
            "doorway",
            width,
            DOOR_DEPTH_M,
            walker,
            facts,
        )
        for width in DOOR_WIDTHS_M
        for variant, (walker, facts) in _door_walkers().items()
    ]


def empty_door_scenes() -> list[passages.Scene]:
    """Return each doorway once without a person."""
    first = [scene for scene in door_scenes() if scene.name.endswith("_crossing")]
    return [
        replace(empty, name=scene.name.replace("_crossing", "_empty"))
        for scene, empty in zip(first, passages.emptied(first), strict=True)
    ]


def _variant(entry: dict[str, Any], tag: str, **changes: Any) -> dict[str, Any]:
    entry = deepcopy(entry)
    entry["name"] = f"{entry['name']}__{tag}"
    entry.update(changes)
    return entry


def _without_pauses(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the scene's people without their scripted stops on the way, and nothing else changed."""
    people = deepcopy(entry["single_pedestrians"])
    pauses = [person.pop("wait_at", None) for person in people]
    if not any(pauses):
        raise ValueError(f"{entry['name']}: nobody pauses here")
    return people


def _text(title: str, payload: dict[str, Any]) -> str:
    payload = json.loads(json.dumps(payload))  # shared lists would become YAML references
    return (
        f"# Counter-experiments: {title}.\n"
        "# Generated by robot_sf/benchmark/scenario/counter_scene_cells.py; do not edit by hand.\n"
        "# Use: docs/counter_experiments.md.\n"
        + yaml.safe_dump(payload, sort_keys=False, default_flow_style=None, width=100)
    )


def _steps(schedule: Path) -> dict[str, int]:
    rows = yaml.safe_load(schedule.read_text(encoding="utf-8"))["scenarios"]
    return {name: row["recommended_horizon_steps"] for name, row in rows.items()}


def _schedule(steps: dict[str, int], status: str) -> dict[str, Any]:
    rows = {n: {"recommended_horizon_steps": s, "status": status} for n, s in steps.items()}
    return {"schema_version": 1, "scenarios": rows}


def render_all() -> dict[Path, str]:
    """Return every generated file keyed by its path."""
    files: dict[Path, str] = {}
    steps: dict[str, int] = {}

    main = yaml.safe_load(MAIN_SET.read_text(encoding="utf-8"))
    for key in ("includes", "scenario_overrides_by_name"):  # these concern the other scenes
        if set(DOORWAYS) & set(main.pop(key)):
            raise ValueError(f"{key} of the reference scenes concerns a doorway")
    main_steps = _steps(MAIN_SCHEDULE)
    doors = [entry for entry in main["scenarios"] if entry["name"] in DOORWAYS]
    changed = [_variant(e, "no_people", **{_NO_PEOPLE: True}) for e in doors]
    files[SCENARIOS / "counter_doorways.yaml"] = _text(
        "the scaled doorways without people", {**main, "scenarios": changed}
    )
    walking = [
        _variant(e, "no_pause", single_pedestrians=_without_pauses(e))
        for e in doors
        if e["name"] == PAUSE_DOORWAY
    ]
    files[SCENARIOS / "counter_doorway_no_pause.yaml"] = _text(
        "the scaled doorway with three people, nobody pauses on the way",
        {**main, "scenarios": walking},
    )
    files[NO_PAUSE_SCHEDULE] = _text(
        "time limit of the scaled doorway without the pause",
        _schedule(
            {e["name"]: main_steps[e["name"].split("__")[0]] for e in walking}, "free_travel_time"
        ),
    )
    # Keep the shared schedule byte-stable for existing campaign checksums. These
    # historical limits do not register scenes or enable the retired route.
    steps |= {f"{name}__point_before_entry": main_steps[name] for name in DOORWAYS}
    steps |= {e["name"]: main_steps[e["name"].split("__")[0]] for e in changed}

    walks = yaml.safe_load(SIDEWALKS.read_text(encoding="utf-8"))
    walk_steps = _steps(SIDEWALK_SCHEDULE)
    empty = [
        _variant(e, "no_people", **{_NO_PEOPLE: True})
        for e in walks["scenarios"]
        if e["name"] in SIDEWALK_LAYOUTS
    ]
    if len(empty) != len(SIDEWALK_LAYOUTS):
        raise ValueError("a sidewalk layout has no empty scene")
    files[SCENARIOS / "counter_sidewalks_empty.yaml"] = _text(
        "the five sidewalk layouts without people", {**walks, "scenarios": empty}
    )
    steps |= {e["name"]: walk_steps[e["name"].removesuffix("__no_people")] for e in empty}

    for path, title, scenes in (
        ("counter_planter", "one person turning by a planter", planter_scenes()),
        ("counter_corridor", "one person in a 4 m corridor", corridor_scenes()),
        (
            "counter_corridor_later",
            "one person in a 4 m corridor, so late that the robot is inside first",
            later_corridor_scenes(),
        ),
        ("counter_doors_people", "centred doorways with one person", door_scenes()),
        ("counter_doors_empty", "the same doorways without a person", empty_door_scenes()),
    ):
        files |= {MAP_DIR / f"{s.name}.svg": passages.render_map(s) for s in scenes}
        body = yaml.safe_load(passages.render_matrix(scenes, title, map_prefix=MAP_PREFIX))
        if path == "counter_planter":
            for entry in body["scenarios"]:
                entry.pop("seeds", None)  # supplied by the campaign
        files[SCENARIOS / f"{path}.yaml"] = _text(title, body)
        if path == "counter_planter":
            files[SCHEDULES / "counter_planter.yaml"] = _text(
                "time limits for the planter", _schedule(_own_steps(body), "free_travel_time")
            )
        elif path == "counter_corridor_later":
            files[LATER_SCHEDULE] = _text(
                "time limits for the later corridor",
                _schedule(_own_steps(body), "free_travel_time"),
            )
        else:
            steps |= _own_steps(body)
    for matrix in (passages.PEOPLE_MATRIX, passages.EMPTY_MATRIX):
        steps |= _own_steps(yaml.safe_load(matrix.read_text(encoding="utf-8")))
    files[SCHEDULE] = _text(
        "time limits, the same rule as the main set", _schedule(steps, "free_travel_time")
    )
    halved = {name: 2 * value for name, value in main_steps.items()}
    files[HALF_STEP_SCHEDULE] = _text(
        "time limits of the main set in steps of 0.05 s", _schedule(halved, "half_step")
    )
    return files


def _own_steps(matrix: dict[str, Any]) -> dict[str, int]:
    return {e["name"]: e["simulation_config"]["max_episode_steps"] for e in matrix["scenarios"]}


def main() -> int:
    """Write all generated files and remove maps that no longer belong to them.

    Returns:
        Process exit code.
    """
    files = render_all()
    for path in set(MAP_DIR.glob("*.svg")) - set(files):
        path.unlink()
    for path, text in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    logger.info("wrote {} files", len(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
