"""Generate the norm-based 0.2.0 scenario set for sidewalk micromobility.

Design and sources: ``docs/scenario_norm_set_v0_2_0.md``. A delivery robot (disc of radius
0.35 m) drives along a footway whose passage width comes from a published passage norm:

* footway 1.80 m (clear width for two people passing) and 2.50 m (total side space), each
  with oncoming and same-direction pedestrians;
* a side obstacle narrowing the 1.80 m footway to 1.22 m (PROWAG R302.2) or 1.00 m
  (Inclusive Mobility 4.2);
* a building door of 0.90 m clear width (DIN 18040-1, 4.3.3.2 with Tabelle 1).

Each type comes with 1, 2 and 3 scripted pedestrians. The committed maps, the scenario matrix
and the horizon schedule are the byte-exact output of :func:`render_all`
(``tests/benchmark/test_norm_set_cells.py`` checks that). The generator pattern follows the
NORM-WIDTH generator of PR #10778; the geometry is drawn from parameters instead of being
derived from authored parent maps.

Run ``python -m robot_sf.benchmark.scenario.norm_set_cells`` to rewrite the files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from robot_sf.nav.spawn_clearance import SPAWN_CLEARANCE_MARGIN_M
from robot_sf.render.svg_style import style_svg

REPO_ROOT = Path(__file__).resolve().parents[3]
MAP_DIR = REPO_ROOT / "maps" / "successor_svg_maps"
NORM_SET_MATRIX = REPO_ROOT / "configs" / "scenarios" / "sidewalk_norm_set_v0_2_0.yaml"
NORM_SET_HORIZONS = (
    REPO_ROOT / "configs" / "benchmarks" / "horizon_schedules" / "release_v0_2_0_norm_set_v1.yaml"
)
MAP_REF_PREFIX = "../../maps/successor_svg_maps/"

ROBOT_RADIUS_M = 0.35
PED_RADIUS_M = 0.28
WALL_M = 1.0
LENGTH_M = 34.0
BASE_WIDTH_M = 1.80
ZONE_DEPTH_M = 1.0
ZONE_ACROSS_M = 0.90
SPAWN_ZONE_X = (4.0, 5.0)
GOAL_ZONE_X = (28.0, 29.0)
LANE_OFFSET_M = PED_RADIUS_M + SPAWN_CLEARANCE_MARGIN_M
OBSTACLE_X = (15.5, 17.5)
OBSTACLE_ROUTE_X = (13.5, 19.5)
DOOR_WALL_X = (16.4, 16.6)
LOBBY_ACROSS_M = 4.0
LOBBY_PED_Y = 3.5
HORIZON_STEPS = 400

ONCOMING_STARTS = (30.0, 31.0, 32.0)
ONCOMING_DELAYS = (0.0, 1.0, 2.0)
ONCOMING_GOALS = (7.5, 8.5, 9.5)
#: Oncoming walkers go on past the robot's start area and stand behind it, 0.75 m apart. The
#: nearest one leaves 0.57 m between its body and a robot at the edge of the start area.
ONCOMING_EXITS = (1.3, 2.05, 2.8)
SAME_DIRECTION_STARTS = (7.5, 9.8, 12.1)
SAME_DIRECTION_GOALS = (30.5, 31.5, 32.5)
#: The walker who ends next to the wall at the end of the map brakes at the last target.
BRAKES_AT_END = {"oncoming": 0, "same_direction": 2}
DENSITIES = (1, 2, 3)


@dataclass(frozen=True)
class NormType:
    """One norm-based passage type."""

    key: str
    template: str  # "footway", "obstacle" or "door"
    width_m: float
    flows: tuple[str, ...]
    norm: str
    source: str

    @property
    def width_tag(self) -> str:
        """Return the width as it appears in names, e.g. ``1p80m``."""
        return f"{self.width_m:.2f}".replace(".", "p") + "m"


NORM_TYPES: tuple[NormType, ...] = (
    NormType(
        "F180",
        "footway",
        1.80,
        ("oncoming", "same_direction"),
        "clear footway width for two people passing",
        "RASt 06 Ziffer 6.1.6.1 (EFA 2002), secondary: DVR 2020",
    ),
    NormType(
        "F250",
        "footway",
        2.50,
        ("oncoming", "same_direction"),
        "total footway side space (0.50 + 1.80 + 0.20 m)",
        "RASt 06 Ziffer 6.1.6.1 (EFA 2002), secondary: Gerlach, Uni Wuppertal",
    ),
    NormType(
        "O122",
        "obstacle",
        1.22,
        ("oncoming",),
        "minimum continuous clear width",
        "PROWAG 2023, 36 CFR 1190, R302.2 (88 FR 53655)",
    ),
    NormType(
        "O100",
        "obstacle",
        1.00,
        ("oncoming",),
        "absolute minimum width at an obstacle",
        "DfT Inclusive Mobility 2021, Sec. 4.2, p. 28",
    ),
    NormType(
        "D090",
        "door",
        0.90,
        ("oncoming",),
        "clear door passage width",
        "DIN 18040-1:2010-10, 4.3.3.2 with Tabelle 1",
    ),
)


@dataclass(frozen=True)
class Cell:
    """One cell of the set: a type, a flow and a pedestrian count."""

    norm: NormType
    flow: str
    pedestrians: int

    @property
    def map_stem(self) -> str:
        """Return the map file stem shared by the three density maps of a type and flow."""
        return f"norm_set_{self.norm.template}_{self.norm.width_tag}_{self.flow}"

    @property
    def name(self) -> str:
        """Return the registered cell name."""
        place = {
            "footway": "norm_footway",
            "obstacle": "norm_footway_obstacle",
            "door": "norm_building_door",
        }[self.norm.template]
        return f"{place}_{self.norm.width_tag}__{self.flow}_{self.pedestrians}"


def cells() -> list[Cell]:
    """Return the 21 cells in matrix order (type, flow, density).

    Returns:
        Cells of the norm set.
    """
    return [
        Cell(norm, flow, count) for norm in NORM_TYPES for flow in norm.flows for count in DENSITIES
    ]


def strip_width(norm: NormType) -> float:
    """Return the width of the walkable footway strip of a type's map."""
    return norm.width_m if norm.template == "footway" else BASE_WIDTH_M


def centre_y(norm: NormType) -> float:
    """Return the footway centreline (robot route and zone centre)."""
    return WALL_M + strip_width(norm) / 2.0


def lane_y() -> float:
    """Return the pedestrian lane: one body radius plus the 0.10 m margin off the y = 1 wall."""
    return round(WALL_M + LANE_OFFSET_M, 6)


def map_height(norm: NormType) -> float:
    """Return the map height."""
    inner = LOBBY_ACROSS_M if norm.template == "door" else strip_width(norm)
    return inner + 2 * WALL_M


def obstacle_gap_centre(norm: NormType) -> float:
    """Return the centre of the clear gap beside the obstacle (lane-side wall to obstacle)."""
    return WALL_M + norm.width_m / 2.0


def robot_route(norm: NormType) -> list[tuple[float, float]]:
    """Return the robot route from spawn-zone centre to goal-zone centre."""
    y = centre_y(norm)
    start = (sum(SPAWN_ZONE_X) / 2.0, y)
    goal = (sum(GOAL_ZONE_X) / 2.0, y)
    if norm.template == "obstacle":
        gap = obstacle_gap_centre(norm)
        return [start, (OBSTACLE_ROUTE_X[0], gap), (OBSTACLE_ROUTE_X[1], gap), goal]
    return [start, goal]


def pedestrians(cell: Cell) -> list[dict[str, Any]]:
    """Return the scripted pedestrians of a cell (id, start, goal or trajectory, delay)."""
    lane = lane_y()
    peds: list[dict[str, Any]] = []
    for index in range(cell.pedestrians):
        ped_id = f"h{index + 1}"
        if cell.flow == "same_direction":
            peds.append(
                {
                    "id": ped_id,
                    "start": (SAME_DIRECTION_STARTS[index], lane),
                    "goal": (SAME_DIRECTION_GOALS[index], lane),
                    "delay": 0.0,
                }
            )
        elif cell.norm.template == "door":
            door_y = centre_y(cell.norm)
            peds.append(
                {
                    "id": ped_id,
                    "start": (ONCOMING_STARTS[index], LOBBY_PED_Y),
                    "goal": (ONCOMING_GOALS[index], lane),
                    "trajectory": [
                        (18.0, door_y),
                        (15.5, door_y),
                        (14.5, lane),
                        (ONCOMING_GOALS[index], lane),
                        (ONCOMING_EXITS[index], lane),
                    ],
                    "delay": ONCOMING_DELAYS[index],
                }
            )
        else:
            peds.append(
                {
                    "id": ped_id,
                    "start": (ONCOMING_STARTS[index], lane),
                    "goal": (ONCOMING_GOALS[index], lane),
                    "trajectory": [(ONCOMING_GOALS[index], lane), (ONCOMING_EXITS[index], lane)],
                    "delay": ONCOMING_DELAYS[index],
                }
            )
        if index == BRAKES_AT_END[cell.flow]:
            last = peds[-1].setdefault("trajectory", [peds[-1]["goal"]])
            peds[-1]["wait_at"] = [{"waypoint_index": len(last) - 1, "wait_s": 0.0}]
    return peds


def _fmt(value: float) -> str:
    text = f"{round(value, 6):.6f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _rect(x: float, y: float, w: float, h: float, label: str) -> str:
    return (
        f'    <rect x="{_fmt(x)}" y="{_fmt(y)}" width="{_fmt(w)}" height="{_fmt(h)}" '
        f'fill="none" inkscape:label="{label}" />'
    )


def walls(norm: NormType) -> list[tuple[float, float, float, float]]:
    """Return the wall rectangles (x, y, width, height) of a type's map."""
    height = map_height(norm)
    rects = [
        (0.0, 0.0, LENGTH_M, WALL_M),
        (0.0, height - WALL_M, LENGTH_M, WALL_M),
        (0.0, 0.0, WALL_M, height),
        (LENGTH_M - WALL_M, 0.0, WALL_M, height),
    ]
    if norm.template == "obstacle":
        top = WALL_M + norm.width_m
        rects.append(
            (OBSTACLE_X[0], top, OBSTACLE_X[1] - OBSTACLE_X[0], WALL_M + BASE_WIDTH_M - top)
        )
    if norm.template == "door":
        strip_bottom = WALL_M + BASE_WIDTH_M
        lobby_bottom = WALL_M + LOBBY_ACROSS_M
        # Building facade below the footway strip, up to the door wall.
        rects.append((WALL_M, strip_bottom, DOOR_WALL_X[0] - WALL_M, lobby_bottom - strip_bottom))
        door_lo = centre_y(norm) - norm.width_m / 2.0
        door_hi = centre_y(norm) + norm.width_m / 2.0
        thickness = DOOR_WALL_X[1] - DOOR_WALL_X[0]
        rects.append((DOOR_WALL_X[0], WALL_M, thickness, door_lo - WALL_M))
        rects.append((DOOR_WALL_X[0], door_hi, thickness, lobby_bottom - door_hi))
    return [tuple(round(v, 6) for v in r) for r in rects]  # type: ignore[misc]


def render_map(cell: Cell) -> str:
    """Return the SVG text of a cell's map.

    Each cell has its own map because a matrix entry cannot remove a pedestrian that the map
    defines; the three density maps of a type and flow differ only in their pedestrians.
    """
    norm = cell.norm
    height = map_height(norm)
    y = centre_y(norm)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f"<!-- Norm set 0.2.0: generated by robot_sf/benchmark/scenario/norm_set_cells.py; "
        f"type {norm.key}, passage width {norm.width_m:.2f} m ({norm.norm}; {norm.source}). "
        "Do not edit by hand. -->",
        f'<svg width="{_fmt(LENGTH_M)}" height="{_fmt(height)}" '
        f'viewBox="0 0 {_fmt(LENGTH_M)} {_fmt(height)}" version="1.1"',
        '  xmlns="http://www.w3.org/2000/svg" '
        'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">',
        '  <g inkscape:label="obstacles">',
        *[_rect(*r, "obstacle") for r in walls(norm)],
        "  </g>",
        '  <g inkscape:label="robot">',
        _rect(
            SPAWN_ZONE_X[0],
            y - ZONE_ACROSS_M / 2.0,
            ZONE_DEPTH_M,
            ZONE_ACROSS_M,
            "robot_spawn_zone",
        ),
        _rect(
            GOAL_ZONE_X[0],
            y - ZONE_ACROSS_M / 2.0,
            ZONE_DEPTH_M,
            ZONE_ACROSS_M,
            "robot_goal_zone",
        ),
    ]
    route = robot_route(norm)
    d = "M " + " L ".join(f"{_fmt(px)} {_fmt(py)}" for px, py in route)
    lines.append(
        f'    <path d="{d}" stroke="none" stroke-width="0" fill="none" '
        'inkscape:label="robot_route_0_0" />'
    )
    lines += ["  </g>", '  <g inkscape:label="single_pedestrians">']
    for ped in pedestrians(cell):
        sx, sy = ped["start"]
        gx, gy = ped["goal"]
        lines.append(
            f'    <circle cx="{_fmt(sx)}" cy="{_fmt(sy)}" r="{_fmt(PED_RADIUS_M)}" '
            f'fill="none" stroke="none" inkscape:label="single_ped_{ped["id"]}_start" />'
        )
        # The marker names the end of the straight walk. Door cells walk by waypoints only.
        if cell.norm.template != "door":
            lines.append(
                f'    <circle cx="{_fmt(gx)}" cy="{_fmt(gy)}" r="{_fmt(PED_RADIUS_M)}" '
                f'fill="none" stroke="none" inkscape:label="single_ped_{ped["id"]}_goal" />'
            )
    lines += ["  </g>", "</svg>"]
    return style_svg(("\n".join(lines) + "\n").encode()).decode()


def map_name(cell: Cell) -> str:
    """Return the map file name of a cell."""
    return f"{cell.map_stem}_{cell.pedestrians}_v1.svg"


def render_cell(cell: Cell) -> dict[str, Any]:
    """Return the matrix entry of one cell."""
    single: list[dict[str, Any]] = []
    for ped in pedestrians(cell):
        entry: dict[str, Any] = {"id": ped["id"]}
        if "trajectory" in ped:
            entry["goal"] = None
            entry["trajectory"] = [[_round(px), _round(py)] for px, py in ped["trajectory"]]
        if "wait_at" in ped:
            entry["wait_at"] = ped["wait_at"]
        if ped["delay"]:
            entry["start_delay_s"] = ped["delay"]
        single.append(entry)
    scenario: dict[str, Any] = {
        "name": cell.name,
        "map_file": MAP_REF_PREFIX + map_name(cell),
        "simulation_config": {
            "max_episode_steps": HORIZON_STEPS,
            "ped_density": 0.0,
            "ped_radius": PED_RADIUS_M,
            "goal_completion_policy": "goal_zone_entry_v1",
            "social_force_kernel_version": "wrapped_v2",
            "robot_goal_sampling_policy": "footprint_clearance_v1",
        },
        "robot_config": {},
        "single_pedestrians": single,
        "metadata": {
            "archetype": f"norm_{cell.norm.template}",
            "flow": cell.flow,
            "spawn_mode": "markers",
            "density_level": {1: "low", 2: "medium", 3: "high"}[cell.pedestrians],
            "norm_set": {
                "type": cell.norm.key,
                "passage_width_m": cell.norm.width_m,
                "norm": cell.norm.norm,
                "source": cell.norm.source,
                "clearance_ratio": round(cell.norm.width_m / (2 * ROBOT_RADIUS_M), 4),
            },
            "design": "docs/scenario_norm_set_v0_2_0.md",
        },
        "seeds": [1001, 1002, 1003],
    }
    if cell.flow == "same_direction":
        scenario["metadata"]["goal_area"] = {
            f"end_{ped['id']}": "The walker continues beyond the far edge of the robot goal."
            for ped in single
        }
    return scenario


def _round(value: float) -> float:
    return round(float(value), 6)


_MATRIX_HEADER = """\
# Norm-based 0.2.0 scenario set for sidewalk micromobility (maintainer ruling 2026-12-11).
# Generated by robot_sf/benchmark/scenario/norm_set_cells.py; do not edit by hand.
# Design, sources and feasibility gates: docs/scenario_norm_set_v0_2_0.md.
# Passage widths: footway 1.80 m and 2.50 m, obstacle narrowing 1.22 m and 1.00 m,
# building door 0.90 m. Robot disc radius 0.35 m.
"""


def render_matrix() -> str:
    """Return the YAML text of the norm-set scenario matrix."""
    payload = {
        "map_search_paths": ["../../maps/successor_svg_maps"],
        "authored_pose_check": "fail_closed_v1",
        "scenarios": [render_cell(cell) for cell in cells()],
        "scenario_overrides": {
            "simulation_config": {"obstacle_force_law": "moussaid_2009_nearest_v1"},
            "robot_config": {
                "radius": ROBOT_RADIUS_M,
                "legacy_release_0_0_8": False,
                "limited_reverse": True,
                "max_reverse_speed": 0.5,
            },
        },
    }
    body = yaml.safe_dump(payload, sort_keys=False, default_flow_style=None, width=100)
    return _MATRIX_HEADER + body


def render_horizons() -> str:
    """Return the horizon schedule of the 21 cells."""
    scenarios = {
        cell.name: {"recommended_horizon_steps": HORIZON_STEPS, "status": "authored"}
        for cell in cells()
    }
    header = (
        "# Norm-set horizons, generated by robot_sf/benchmark/scenario/norm_set_cells.py.\n"
        "# 400 steps per cell, the horizon of francis2023_narrow_hallway_scaled_v1\n"
        "# (docs/scenario_norm_set_v0_2_0.md). Do not edit by hand.\n"
    )
    body = yaml.safe_dump(
        {"schema_version": 1, "scenarios": dict(sorted(scenarios.items()))}, sort_keys=False
    )
    return header + body


def render_all() -> dict[Path, str]:
    """Return every generated file keyed by its repository path."""
    files: dict[Path, str] = {}
    for cell in cells():
        files[MAP_DIR / map_name(cell)] = render_map(cell)
    files[NORM_SET_MATRIX] = render_matrix()
    files[NORM_SET_HORIZONS] = render_horizons()
    return files


def main() -> int:
    """Write all generated files.

    Returns:
        Process exit code.
    """
    for path, text in render_all().items():
        path.write_text(text, encoding="utf-8")
        logger.info("wrote {}", path.relative_to(REPO_ROOT).as_posix())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
