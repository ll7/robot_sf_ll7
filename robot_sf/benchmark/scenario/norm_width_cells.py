"""Derive the NORM-WIDTH comparison cells from the seven width-scaled 0.2.0 cells.

The width-scaled cells (``*_scaled_v1``, #10722) keep openings of 1.96 m (doorways), 2.97 m
(bottleneck necks) and 2.66 m (hallway). Published clear widths for pedestrian ways are
narrower: the EFA clear footway width of 1.80 m and the PROWAG minimum of 1.22 m. This module
derives two variants of each scaled cell, ``*_norm180_v1`` and ``*_norm122_v1``, whose
task-relevant narrowest passage equals that clear width. Nothing is edited by hand: the
committed maps, the scenario matrix and the horizon schedule are the byte-exact output of
:func:`render_all`, and ``tests/benchmark/test_norm_width_cells.py`` checks that.

Derivation rule (one rule for all cells):

1. The two walls that bound the passage are moved symmetrically about the parent passage
   centreline until the opening equals the target width. No other obstacle changes.
2. A lateral coordinate (across the passage) is kept when the body that uses it still fits
   into the narrower opening with a margin; otherwise it moves to the nearest coordinate that
   fits. The robot needs ``radius + 0.10 m`` to each wall (0.10 m is the start and goal
   sampling margin ``SPAWN_CLEARANCE_MARGIN_M``); its route, spawn zone and goal zone move
   together by the same offset. A pedestrian lane needs ``0.28 m + 0.10 m``. Only pedestrian
   points whose lateral coordinate lies inside the parent opening are lane points; points
   outside it (goals off to the side) stay where they are.
3. Everything else (horizon, pedestrian timing and waits, goal policies, seeds, metadata,
   matrix-wide overrides) is copied from the parent cell and the 0.2.0 matrix.

Run ``python -m robot_sf.benchmark.scenario.norm_width_cells`` to rewrite the files.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from loguru import logger

from robot_sf.nav.spawn_clearance import SPAWN_CLEARANCE_MARGIN_M

REPO_ROOT = Path(__file__).resolve().parents[3]
MAP_DIR = REPO_ROOT / "maps" / "successor_svg_maps"
PARENT_MATRIX = (
    REPO_ROOT / "configs" / "scenarios" / "classic_interactions_francis2023_release_v0_2_0.yaml"
)
NORM_MATRIX = (
    REPO_ROOT
    / "configs"
    / "scenarios"
    / "classic_interactions_francis2023_release_v0_2_0_norm_width.yaml"
)
PARENT_HORIZONS = (
    REPO_ROOT / "configs" / "benchmarks" / "horizon_schedules" / "release_v0_2_0_authored_v1.yaml"
)
NORM_HORIZONS = (
    REPO_ROOT / "configs" / "benchmarks" / "horizon_schedules" / "release_v0_2_0_norm_width_v1.yaml"
)

ROBOT_RADIUS_M = 0.35
PED_RADIUS_M = 0.28
LATERAL_MARGIN_M = SPAWN_CLEARANCE_MARGIN_M


@dataclass(frozen=True)
class NormWidth:
    """One registered clear width and its published source."""

    tag: str
    width_m: float
    source: str


NORM_WIDTHS: tuple[NormWidth, ...] = (
    NormWidth("norm180", 1.80, "EFA clear footway width"),
    NormWidth("norm122", 1.22, "PROWAG minimum footway width"),
)


@dataclass(frozen=True)
class PassageMap:
    """A parent map with its passage: lateral axis and the parent opening edges."""

    parent_svg: str
    stem: str
    axis: str  # "x" or "y": the coordinate that runs across the passage
    lo: float
    hi: float

    @property
    def centre(self) -> float:
        """Return the parent passage centreline."""
        return (self.lo + self.hi) / 2.0


PASSAGE_MAPS: dict[str, PassageMap] = {
    "classic_doorway_low_scaled_v1.svg": PassageMap(
        "classic_doorway_low_scaled_v1.svg", "classic_doorway_low", "y", 12.91, 14.87
    ),
    "classic_doorway_medium_scaled_v1.svg": PassageMap(
        "classic_doorway_medium_scaled_v1.svg", "classic_doorway_medium", "y", 12.91, 14.87
    ),
    "classic_doorway_high_scaled_v1.svg": PassageMap(
        "classic_doorway_high_scaled_v1.svg", "classic_doorway_high", "y", 12.91, 14.87
    ),
    "classic_bottleneck_single_scaled_v1.svg": PassageMap(
        "classic_bottleneck_single_scaled_v1.svg",
        "classic_bottleneck_single",
        "x",
        18.455,
        21.425,
    ),
    "classic_bottleneck_high_scaled_v1.svg": PassageMap(
        "classic_bottleneck_high_scaled_v1.svg", "classic_bottleneck_high", "x", 18.455, 21.425
    ),
    "francis2023_narrow_hallway_scaled_v1.svg": PassageMap(
        "francis2023_narrow_hallway_scaled_v1.svg", "francis2023_narrow_hallway", "y", 1.67, 4.33
    ),
}

PARENT_CELLS: tuple[str, ...] = (
    "classic_doorway_low_scaled_v1",
    "classic_doorway_medium_scaled_v1",
    "classic_doorway_high_scaled_v1",
    "classic_bottleneck_low_scaled_v1",
    "classic_bottleneck_medium_scaled_v1",
    "classic_bottleneck_high_scaled_v1",
    "francis2023_narrow_hallway_scaled_v1",
)


def norm_cell_name(parent_cell: str, norm: NormWidth) -> str:
    """Return the registered name of the norm-width variant of a scaled cell."""
    if not parent_cell.endswith("_scaled_v1"):
        raise ValueError(f"not a width-scaled cell: {parent_cell}")
    return f"{parent_cell[: -len('_scaled_v1')]}_{norm.tag}_v1"


def norm_cell_names() -> list[str]:
    """Return the 14 norm-width cell names in matrix order (1.80 m block, then 1.22 m)."""
    return [norm_cell_name(cell, norm) for norm in NORM_WIDTHS for cell in PARENT_CELLS]


def norm_map_name(passage: PassageMap, norm: NormWidth) -> str:
    """Return the file name of a derived map."""
    return f"{passage.stem}_{norm.tag}_v1.svg"


def _fmt(value: float) -> str:
    text = f"{round(value, 6):.6f}".rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def _band(passage: PassageMap, width: float, body_radius: float) -> tuple[float, float]:
    half = width / 2.0
    need = body_radius + LATERAL_MARGIN_M
    return round(passage.centre - half + need, 6), round(passage.centre + half - need, 6)


def _clamp(value: float, band: tuple[float, float]) -> float:
    return round(min(max(value, band[0]), band[1]), 6)


def robot_lateral_offset(passage: PassageMap, width: float, route_lateral: float) -> float:
    """Return how far the robot route moves across the passage (0 when it still fits)."""
    return round(_clamp(route_lateral, _band(passage, width, ROBOT_RADIUS_M)) - route_lateral, 6)


def ped_lateral(passage: PassageMap, width: float, value: float) -> float:
    """Return the lateral coordinate of a pedestrian point in the narrowed passage."""
    if not passage.lo - 1e-9 <= value <= passage.hi + 1e-9:
        return value
    return _clamp(value, _band(passage, width, PED_RADIUS_M))


_ATTR = re.compile(r'(\b[\w:]+)="([^"]*)"')


def _attrs(line: str) -> dict[str, str]:
    return dict(_ATTR.findall(line))


def _set_attr(line: str, key: str, value: float) -> str:
    pattern = re.compile(rf'(\s{re.escape(key)}=")([^"]*)(")')
    if not pattern.search(line):
        raise ValueError(f"attribute {key} missing in {line.strip()}")
    return pattern.sub(lambda m: f"{m.group(1)}{_fmt(value)}{m.group(3)}", line, count=1)


def _route_lateral(svg_text: str, axis: str) -> float:
    for line in svg_text.splitlines():
        if 'inkscape:label="robot_route_0_0"' in line:
            nums = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", _attrs(line)["d"])]
            values = nums[1::2] if axis == "y" else nums[0::2]
            if len(set(values)) != 1:
                raise ValueError("robot route is not straight along the passage")
            return values[0]
    raise ValueError("robot_route_0_0 missing")


def _move_wall(line: str, attrs: dict[str, str], passage: PassageMap, width: float) -> str | None:
    """Return the line with a passage wall moved, or ``None`` when it is not a passage wall."""
    pos_key = passage.axis
    size_key = "height" if passage.axis == "y" else "width"
    start = float(attrs[pos_key])
    size = float(attrs[size_key])
    if abs(start + size - passage.lo) < 1e-6:
        return _set_attr(line, size_key, round(passage.centre - width / 2.0, 6) - start)
    if abs(start - passage.hi) < 1e-6:
        new_hi = round(passage.centre + width / 2.0, 6)
        return _set_attr(_set_attr(line, pos_key, new_hi), size_key, start + size - new_hi)
    return None


def _shift_route(line: str, attrs: dict[str, str], axis: str, offset: float) -> str:
    vals = [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", attrs["d"])]
    idx = 1 if axis == "y" else 0
    vals = [v + offset if i % 2 == idx else v for i, v in enumerate(vals)]
    d = f"M {_fmt(vals[0])} {_fmt(vals[1])} L {_fmt(vals[2])} {_fmt(vals[3])}"
    return line.replace(f'd="{attrs["d"]}"', f'd="{d}"')


def render_map(passage: PassageMap, norm: NormWidth) -> str:
    """Return the derived SVG text for one passage map and one clear width.

    Raises:
        ValueError: If the parent map does not have exactly two passage walls.
    """
    parent_text = (MAP_DIR / passage.parent_svg).read_text(encoding="utf-8")
    width = norm.width_m
    offset = robot_lateral_offset(passage, width, _route_lateral(parent_text, passage.axis))
    ped_key = "cy" if passage.axis == "y" else "cx"
    walls_moved = 0
    out_lines: list[str] = []
    for line in parent_text.splitlines():
        attrs = _attrs(line)
        label = attrs.get("inkscape:label", "")
        if line.lstrip().startswith("<!-- #10722"):
            line = (
                f"<!-- NORM-WIDTH arm: generated by robot_sf/benchmark/scenario/"
                f"norm_width_cells.py from {passage.parent_svg}; clear width "
                f"{width:.2f} m ({norm.source}). Do not edit by hand. -->"
            )
        elif label == "obstacle" and line.lstrip().startswith("<rect"):
            moved = _move_wall(line, attrs, passage, width)
            if moved is not None:
                line, walls_moved = moved, walls_moved + 1
        elif label in {"robot_spawn_zone", "robot_goal_zone"} and offset:
            line = _set_attr(line, passage.axis, float(attrs[passage.axis]) + offset)
        elif label == "robot_route_0_0" and offset:
            line = _shift_route(line, attrs, passage.axis, offset)
        elif label.startswith("single_ped_") and ped_key in attrs:
            value = float(attrs[ped_key])
            if ped_lateral(passage, width, value) != value:
                line = _set_attr(line, ped_key, ped_lateral(passage, width, value))
        out_lines.append(line)
    if walls_moved != 2:
        raise ValueError(f"{passage.parent_svg}: expected 2 passage walls, moved {walls_moved}")
    return "\n".join(out_lines) + "\n"


def _parent_matrix() -> dict[str, Any]:
    return yaml.safe_load(PARENT_MATRIX.read_text(encoding="utf-8"))


def _passage_for(parent_entry: dict[str, Any]) -> PassageMap:
    return PASSAGE_MAPS[Path(parent_entry["map_file"]).name]


def render_cell(parent_entry: dict[str, Any], norm: NormWidth) -> dict[str, Any]:
    """Return the derived scenario entry for one parent cell and one clear width."""
    passage = _passage_for(parent_entry)
    entry = copy.deepcopy(parent_entry)
    entry["name"] = norm_cell_name(parent_entry["name"], norm)
    entry["map_file"] = f"../../maps/successor_svg_maps/{norm_map_name(passage, norm)}"
    lateral_index = 1 if passage.axis == "y" else 0
    for ped in entry.get("single_pedestrians", []):
        for key in ("start", "goal"):
            point = ped.get(key)
            if isinstance(point, list):
                point[lateral_index] = ped_lateral(passage, norm.width_m, point[lateral_index])
        for point in ped.get("trajectory") or []:
            point[lateral_index] = ped_lateral(passage, norm.width_m, point[lateral_index])
    metadata = entry.setdefault("metadata", {})
    metadata["norm_width"] = {
        "parent_scenario": parent_entry["name"],
        "clear_width_m": norm.width_m,
        "clearance_ratio": round(norm.width_m / (2 * ROBOT_RADIUS_M), 4),
        "source": norm.source,
    }
    return entry


_MATRIX_HEADER = """\
# NORM-WIDTH comparison arm of the 0.2.0 release (maintainer approval 2026-12-11).
# Generated by robot_sf/benchmark/scenario/norm_width_cells.py; do not edit by hand.
# Each cell is a width-scaled cell (*_scaled_v1, #10722) whose passage is narrowed to a
# published clear width: 1.80 m (EFA clear footway) or 1.22 m (PROWAG minimum). Robot
# route and pedestrian lanes move only where the body no longer fits (rule in the module
# docstring). scenario_overrides is the 0.2.0 matrix's block, copied unchanged.
"""


def render_matrix() -> str:
    """Return the YAML text of the norm-width scenario matrix."""
    parent = _parent_matrix()
    by_name = {entry["name"]: entry for entry in parent["scenarios"]}
    scenarios = [render_cell(by_name[cell], norm) for norm in NORM_WIDTHS for cell in PARENT_CELLS]
    payload = {
        "map_search_paths": parent["map_search_paths"],
        "authored_pose_check": parent["authored_pose_check"],
        "scenarios": scenarios,
        "scenario_overrides": parent["scenario_overrides"],
    }
    body = yaml.safe_dump(payload, sort_keys=False, default_flow_style=None, width=100)
    return _MATRIX_HEADER + body


def render_horizons() -> str:
    """Return the horizon schedule of the 14 cells (each equals its parent's horizon)."""
    parent = yaml.safe_load(PARENT_HORIZONS.read_text(encoding="utf-8"))["scenarios"]
    scenarios = {
        norm_cell_name(cell, norm): copy.deepcopy(parent[cell])
        for norm in NORM_WIDTHS
        for cell in PARENT_CELLS
    }
    header = (
        "# NORM-WIDTH arm horizons, generated by robot_sf/benchmark/scenario/norm_width_cells.py.\n"
        "# Each cell keeps the authored horizon of its *_scaled_v1 parent\n"
        "# (release_v0_2_0_authored_v1.yaml). Do not edit by hand.\n"
    )
    body = yaml.safe_dump(
        {"schema_version": 1, "scenarios": dict(sorted(scenarios.items()))}, sort_keys=False
    )
    return header + body


def render_all() -> dict[Path, str]:
    """Return every generated file keyed by its repository path."""
    files: dict[Path, str] = {}
    for passage in PASSAGE_MAPS.values():
        for norm in NORM_WIDTHS:
            files[MAP_DIR / norm_map_name(passage, norm)] = render_map(passage, norm)
    files[NORM_MATRIX] = render_matrix()
    files[NORM_HORIZONS] = render_horizons()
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
