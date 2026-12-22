"""Paint labeled map elements without serializing the rest of the SVG."""

from __future__ import annotations

import re
from xml.parsers import expat

from robot_sf.render import colors

_LABEL = "http://www.inkscape.org/namespaces/inkscape}label"
# Match complete quoted values, including '>' inside attributes.
_TAG = re.compile(rb"""(?:[^>"']|"[^"]*"|'[^']*')*>""")
_ATTRIBUTE = re.compile(r"""(\s+([^\s=]+)\s*=\s*)(["'])(.*?)\3""", re.DOTALL)


def _paint(label: str, attributes: dict[str, str], scale: float) -> dict[str, str]:
    """Return paint for a label or an empty mapping for unrelated elements."""
    if label == "obstacle":
        return {"fill": colors.WALL_HEX, "stroke": "none"}
    if label in {"canvas_bg", "hall_bg"}:
        return {"fill": colors.WHITE_HEX, "stroke": "none"}
    if label in {"ped_crowded_zone", "crowded_zone"}:
        return {"fill": colors.LIGHT_GRAY_HEX, "stroke": colors.GRAY_HEX, "stroke-width": "0.1"}
    if "poi" in attributes.get("class", "").split() or label.startswith("semantic_boundary_"):
        return {"fill": "none", "stroke": colors.GRAY_HEX, "stroke-width": "0.1"}
    robot = label.startswith("robot_")
    base = colors.ROBOT_HEX if robot else colors.PEDESTRIAN_HEX
    if label == "route" or label.startswith(("robot_route", "ped_route")):
        dash = colors.ROBOT_DASH if robot else colors.PEDESTRIAN_DASH
        width = round(0.2 * scale, 4)
        return {
            "fill": "none",
            "stroke": base,
            "stroke-width": f"{width:g}",
            "stroke-dasharray": " ".join(f"{n * width:g}" for n in dash),
            "stroke-linecap": "butt",
        }
    if re.fullmatch(r"(robot|ped)_(spawn|goal)(_zone)?(_\d+)?|single_ped_.+_(start|goal)", label):
        start = label.startswith(("robot_spawn", "ped_spawn")) or label.endswith("_start")
        fill = colors.ROBOT_FILL_HEX if robot else colors.PEDESTRIAN_FILL_HEX
        # A thick outline can completely cover a small zone.
        size = min(float(attributes.get(k, "1000")) for k in ("width", "height", "r"))
        width = min(0.15 * scale, size * 0.2)
        return {"fill": fill if start else "none", "stroke": base, "stroke-width": f"{width:g}"}
    return {}


def _repaint(tag: str, paint: dict[str, str]) -> str:
    """Return the tag with presentation attributes and inline paint updated."""
    missing = paint.copy()

    def replace(match: re.Match[str]) -> str:
        prefix, key, quote, value = match.groups()
        if key == "style":
            rules = value.split(";")
            for i, rule in enumerate(rules):
                name = rule.partition(":")[0].strip()
                if name in paint:
                    rules[i] = f"{name}:{paint[name]}"
                    missing.pop(name, None)
            value = ";".join(rules)
        elif key in paint:
            value = paint[key]
            missing.pop(key, None)
        return f"{prefix}{quote}{value}{quote}"

    tag = _ATTRIBUTE.sub(replace, tag)
    extra = "".join(f' {key}="{value}"' for key, value in missing.items())
    return re.sub(r"(\s*/?>)$", lambda m: extra + m[1], tag)


def style_svg(source: bytes) -> bytes:
    """Return UTF-8 SVG with map paint applied. Keep all other bytes intact."""
    parser = expat.ParserCreate(namespace_separator="}")
    output = bytearray()
    cursor = 0
    scale = 1.0

    def element(name: str, attributes: dict[str, str]) -> None:
        nonlocal cursor, scale
        kind = name.rsplit("}", 1)[-1]
        if kind == "svg" and "viewBox" in attributes:
            dimensions = attributes["viewBox"].replace(",", " ").split()[2:]
            scale = max(1.0, max(map(float, dimensions)) / 100)
        if kind not in {"path", "rect", "circle"}:
            return
        label = attributes.get(_LABEL) or attributes.get("id", "")
        paint = _paint(label, attributes, scale)
        if not paint:
            return
        start = parser.CurrentByteIndex
        match = _TAG.match(source, start)
        if match is None:
            raise ValueError(f"Cannot locate SVG tag at byte {start}")
        for key in ("fill-opacity", "stroke-opacity", "opacity"):
            if key in attributes or re.search(rf"(?:^|;)\s*{key}\s*:", attributes.get("style", "")):
                paint[key] = "1"
        output.extend(source[cursor:start])
        output.extend(_repaint(match.group().decode(), paint).encode())
        cursor = match.end()

    parser.StartElementHandler = element
    parser.Parse(source, True)
    output.extend(source[cursor:])
    return bytes(output)
