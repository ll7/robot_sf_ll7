"""Check the paint seen by SVG viewers, including inline CSS and ID-only maps."""

from pathlib import Path
from xml.etree import ElementTree as ET

from robot_sf.render import colors
from robot_sf.render.svg_style import style_svg
from scripts.tools.style_svg_maps import map_outputs

MAPS = Path(__file__).resolve().parents[2] / "maps"
LABEL = "{http://www.inkscape.org/namespaces/inkscape}label"


def test_map_colors():
    for source, path in map_outputs(MAPS).items():
        assert path.read_bytes() == style_svg(source.read_bytes()), path
        assert path.read_bytes() == style_svg(path.read_bytes()), path
        for node in ET.parse(path).iter():
            if node.tag.rsplit("}", 1)[-1] not in {"path", "rect", "circle"}:
                continue
            label = node.get(LABEL) or node.get("id", "")
            paint = dict(node.attrib)
            for declaration in node.get("style", "").split(";"):
                key, _, value = declaration.partition(":")
                paint[key.strip()] = value.strip()
            where = (path, label)
            if label == "obstacle":
                assert paint.get("fill") == colors.WALL_HEX, where
            elif label in {"ped_crowded_zone", "crowded_zone"}:
                assert paint.get("fill") == colors.LIGHT_GRAY_HEX, where
            elif "poi" in node.get("class", "").split() or label.startswith("semantic_boundary_"):
                assert paint.get("stroke") == colors.GRAY_HEX, where
            elif label == "route" or label.startswith(("robot_", "ped_", "single_ped_")):
                robot = label.startswith("robot_")
                assert paint.get("stroke") == (
                    colors.ROBOT_HEX if robot else colors.PEDESTRIAN_HEX
                ), where
                assert float(paint.get("stroke-width", "1")) > 0, where
                start = label.startswith(("robot_spawn", "ped_spawn")) or label.endswith("_start")
                fill = colors.ROBOT_FILL_HEX if robot else colors.PEDESTRIAN_FILL_HEX
                assert paint.get("fill") == (fill if start else "none"), where
                if label == "route" or "_route" in label:
                    dashes = [float(v) for v in paint["stroke-dasharray"].split()]
                    width = float(paint["stroke-width"])
                    assert dashes == [
                        round(width * n, 6) for n in ((5, 2) if robot else (2, 1.5))
                    ], where


def test_style_preserves_non_paint_bytes():
    original = b"""<svg xmlns:i="http://www.inkscape.org/namespaces/inkscape">
<!-- <path id="robot_route" stroke="red"/> -->
<rect id='keep' data-title="a > b" i:label='robot_goal_zone_4'
  style="display:inline;fill:red;stroke-width:0;stroke:black" fill='pink' x='1' />
<circle id='single_ped_j_start' r='0.5' transform='translate(0,1)'/>
</svg>"""
    result = style_svg(original)
    expected = original.replace(
        b"fill:red;stroke-width:0;stroke:black", b"fill:none;stroke-width:0.15;stroke:#1f5fa8"
    )
    expected = expected.replace(b"fill='pink'", b"fill='none'").replace(
        b"translate(0,1)'/>",
        b"""translate(0,1)' fill="#f1cca8" stroke="#d9781a" stroke-width="0.1"/>""",
    )
    assert result == expected
    assert style_svg(result) == result
