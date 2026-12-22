"""Matplotlib visualizer for MapDefinition objects.

This module renders map elements (obstacles, spawn/goal zones, routes, crowded zones,
POIs) using shared scene colors so JSON- and SVG-based
maps can be compared side-by-side.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
from loguru import logger
from matplotlib.patches import PathPatch, Polygon
from matplotlib.path import Path as MplPath

from robot_sf.render import colors as scene

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from matplotlib.axes import Axes

    from robot_sf.nav.global_route import GlobalRoute
    from robot_sf.nav.map_config import MapDefinition

_DEFAULT_FIG_MAX_SIDE_IN = 20.0
_DEFAULT_FIG_MIN_SIDE_IN = 4.0
_DEFAULT_FIG_INCHES_PER_UNIT = 0.15


def _compute_figsize(map_width: float, map_height: float) -> tuple[float, float]:
    """Compute a Matplotlib figure size scaled to map dimensions.

    Returns:
        Tuple of ``(width_in, height_in)`` for ``plt.subplots(figsize=...)``.
    """
    if map_width <= 0 or map_height <= 0:
        return (10, 8)
    fig_w = map_width * _DEFAULT_FIG_INCHES_PER_UNIT
    fig_h = map_height * _DEFAULT_FIG_INCHES_PER_UNIT
    fig_w = max(_DEFAULT_FIG_MIN_SIDE_IN, min(_DEFAULT_FIG_MAX_SIDE_IN, fig_w))
    fig_h = max(_DEFAULT_FIG_MIN_SIDE_IN, min(_DEFAULT_FIG_MAX_SIDE_IN, fig_h))
    return (fig_w, fig_h)


OBSTACLE_COLOR = scene.WALL_HEX
ROBOT_SPAWN_COLOR = ROBOT_GOAL_COLOR = ROBOT_ROUTE_COLOR = scene.ROBOT_HEX
PED_SPAWN_COLOR = PED_GOAL_COLOR = PED_ROUTE_COLOR = scene.PEDESTRIAN_HEX
PED_CROWDED_COLOR = scene.LIGHT_GRAY_HEX
BOUNDARY_COLOR = POI_COLOR = scene.GRAY_HEX


def _zone_to_polygon(zone: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    """Normalize a 3-point rectangle encoding to a 4-corner polygon for plotting.

    Returns:
        List of polygon vertices suitable for Matplotlib's ``Polygon`` patch.
    """
    points = list(zone)
    if len(points) == 3:
        a, b, c = points
        d = (a[0] + c[0] - b[0], a[1] + c[1] - b[1])
        return [a, b, c, d]
    return points


def _plot_zones(
    ax,
    zones: Iterable[Sequence[tuple[float, float]]],
    color: str,
    label: str,
    alpha: float = 0.5,
    *,
    label_zones: bool = True,
) -> None:
    """Plot polygonal map zones and optional center labels onto an axis."""
    for idx, zone in enumerate(zones):
        polygon = _zone_to_polygon(zone)
        if len(polygon) < 3:
            continue
        fill = {"RS ": scene.ROBOT_FILL_HEX, "PS ": scene.PEDESTRIAN_FILL_HEX, "CZ ": color}.get(
            label, "none"
        )
        patch = Polygon(
            polygon,
            closed=True,
            facecolor=fill,
            edgecolor=color,
            alpha=alpha if label == "CZ " else 1,
        )
        ax.add_patch(patch)
        center_x = sum(pt[0] for pt in polygon) / len(polygon)
        center_y = sum(pt[1] for pt in polygon) / len(polygon)
        if label != "CZ ":
            ax.scatter(
                center_x,
                center_y,
                marker="s",
                edgecolors=color,
                facecolors=fill,
                zorder=4,
            )
        if label_zones:
            ax.annotate(
                f"{label}{idx}",
                (center_x, center_y),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
            )


def _plot_routes(ax, routes: Iterable[GlobalRoute], color: str, prefix: str) -> None:
    """Plot global route waypoint polylines with spawn-goal labels."""
    for route in routes:
        if not route.waypoints:
            continue
        xs, ys = zip(*route.waypoints, strict=False)
        ax.plot(
            xs,
            ys,
            color=color,
            linestyle=(0, scene.ROBOT_DASH if prefix == "R " else scene.PEDESTRIAN_DASH),
            linewidth=1.5,
            label=f"{prefix}{route.spawn_id}->{route.goal_id}",
        )


def _plot_pois(ax, map_def) -> None:
    """Plot point-of-interest markers when a map definition provides them."""
    if not getattr(map_def, "poi_positions", None):
        return
    poi_labels = list(getattr(map_def, "poi_labels", {}).values())
    for idx, poi in enumerate(map_def.poi_positions):
        ax.scatter([poi[0]], [poi[1]], color=POI_COLOR, marker="x", s=50, linewidths=2)
        if idx < len(poi_labels):
            ax.text(poi[0], poi[1], poi_labels[idx], color=POI_COLOR, fontsize=8)


def _deduplicate_legend(ax) -> None:
    """Create a legend without duplicate labels."""
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return
    by_label = dict(zip(labels, handles, strict=False))
    ax.legend(by_label.values(), by_label.keys(), loc="upper right")


def create_map_figure(map_def: MapDefinition) -> tuple[plt.Figure, Axes]:
    """Create a Matplotlib figure sized to a map definition.

    Returns:
        tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]: Figure and axes pair.
    """
    map_width = float(getattr(map_def, "width", 0.0) or 0.0)
    map_height = float(getattr(map_def, "height", 0.0) or 0.0)
    figsize = _compute_figsize(map_width, map_height)
    return plt.subplots(figsize=figsize)


def _plot_obstacle_patches(ax: Axes, map_def: MapDefinition) -> None:
    """Add compound PathPatch for each obstacle polygon (including holes).

    Each polygon is rendered as a single PathPatch so interior rings are subtracted
    via the non-zero winding rule rather than overpainted on the canvas.
    """
    for obstacle in map_def.obstacles:
        for polygon in obstacle.iter_polygons():
            verts: list = []
            codes: list = []
            # Exterior ring
            ext_coords = list(polygon.exterior.coords)
            verts.extend(ext_coords)
            codes.extend(
                [MplPath.MOVETO] + [MplPath.LINETO] * (len(ext_coords) - 2) + [MplPath.CLOSEPOLY]
            )
            # Interior rings (holes) — opposite winding subtracts via non-zero rule
            for interior in polygon.interiors:
                int_coords = list(interior.coords)
                verts.extend(int_coords)
                codes.extend(
                    [MplPath.MOVETO]
                    + [MplPath.LINETO] * (len(int_coords) - 2)
                    + [MplPath.CLOSEPOLY]
                )
            path = MplPath(verts, codes)
            ax.add_patch(PathPatch(path, facecolor=OBSTACLE_COLOR, edgecolor=OBSTACLE_COLOR))


def render_map_definition(  # noqa: PLR0913
    map_def: MapDefinition,
    ax: Axes,
    *,
    title: str | None = None,
    equal_aspect: bool = True,
    invert_y: bool = True,
    show_legend: bool = True,
    show_zone_labels: bool = True,
    show_routes: bool = True,
    show_pois: bool = True,
) -> None:
    """Render map geometry into an existing Matplotlib axes."""
    _plot_obstacle_patches(ax, map_def)

    # Boundaries
    for x1, x2, y1, y2 in map_def.bounds:
        ax.plot([x1, x2], [y1, y2], color=BOUNDARY_COLOR, linestyle="--", linewidth=1)

    # Zones
    _plot_zones(
        ax,
        map_def.robot_spawn_zones,
        ROBOT_SPAWN_COLOR,
        "RS ",
        label_zones=show_zone_labels,
    )
    _plot_zones(
        ax,
        map_def.robot_goal_zones,
        ROBOT_GOAL_COLOR,
        "RG ",
        label_zones=show_zone_labels,
    )
    _plot_zones(
        ax,
        map_def.ped_spawn_zones,
        PED_SPAWN_COLOR,
        "PS ",
        label_zones=show_zone_labels,
    )
    _plot_zones(
        ax,
        map_def.ped_goal_zones,
        PED_GOAL_COLOR,
        "PG ",
        label_zones=show_zone_labels,
    )
    _plot_zones(
        ax,
        map_def.ped_crowded_zones,
        PED_CROWDED_COLOR,
        "CZ ",
        alpha=0.3,
        label_zones=show_zone_labels,
    )

    # Routes
    if show_routes:
        _plot_routes(ax, map_def.robot_routes, ROBOT_ROUTE_COLOR, "R ")
        _plot_routes(ax, map_def.ped_routes, PED_ROUTE_COLOR, "P ")

    # POIs
    if show_pois:
        _plot_pois(ax, map_def)

    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    if equal_aspect:
        ax.set_aspect("equal", adjustable="box")

    ax.set_xlim(0, map_def.width)
    if invert_y:
        ax.set_ylim(map_def.height, 0)
    else:
        ax.set_ylim(0, map_def.height)

    if title:
        ax.set_title(title)

    if show_legend:
        _deduplicate_legend(ax)


def visualize_map_definition(
    map_def: MapDefinition,
    output_path: str | Path | None = None,
    *,
    title: str | None = None,
    equal_aspect: bool = True,
    invert_y: bool = True,
    show: bool = False,
) -> None:
    """Render a MapDefinition with consistent colors for quick inspection.

    Args:
        map_def: Parsed map definition (from SVG or JSON).
        output_path: Optional path to save the figure (PNG). When None, only shows
            if ``show`` is True.
        title: Optional plot title.
        equal_aspect: Whether to enforce equal axis scaling.
        invert_y: If True, invert Y to match SVG/screen coordinates (y increases downward).
        show: Whether to display the plot interactively.
    """
    fig, ax = create_map_figure(map_def)
    render_map_definition(
        map_def,
        ax,
        title=title,
        equal_aspect=equal_aspect,
        invert_y=invert_y,
        show_legend=True,
    )

    if output_path:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
        logger.info(f"Saved map visualization to {out_path}")

    if show and not output_path:
        plt.show()
    else:
        plt.close(fig)


__all__ = ["create_map_figure", "render_map_definition", "visualize_map_definition"]
