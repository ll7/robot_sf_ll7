"""Per-process map parse caches hand every caller a private map definition.

Two caches parse SVG maps once per process: the default map pool that every
``RobotSimulationConfig`` builds, and the scenario map loader. Both are keyed by
file path and content digest, and both must return an object that a caller may
change without the change reaching the next episode.
"""

from __future__ import annotations

import pickle
import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from robot_sf.nav import map_config, svg_map_parser
from robot_sf.nav.map_config import MapDefinitionPool
from robot_sf.training import scenario_loader

if TYPE_CHECKING:
    from collections.abc import Iterator

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CORRIDOR_SVG = _REPO_ROOT / "maps" / "svg_maps" / "atomic_corridor_test.svg"
_CIRCLE_SVG = _REPO_ROOT / "maps" / "svg_maps" / "atomic_single_circle_obstacle.svg"


@pytest.fixture
def parse_counter(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Count real SVG parses, with both caches empty before and after the test.

    Yields:
        The list of parsed file paths, appended on every parser call.
    """
    calls: list[str] = []
    real_convert_map = svg_map_parser.convert_map

    def counting_convert_map(svg_file: str, **kwargs):
        calls.append(str(svg_file))
        return real_convert_map(svg_file, **kwargs)

    monkeypatch.setattr(svg_map_parser, "convert_map", counting_convert_map)
    map_config.clear_map_pool_parse_cache()
    scenario_loader._load_map_definition_cached.cache_clear()
    yield calls
    map_config.clear_map_pool_parse_cache()
    scenario_loader._load_map_definition_cached.cache_clear()


def _folder_with(tmp_path: Path, source: Path) -> Path:
    folder = tmp_path / "maps"
    folder.mkdir()
    shutil.copyfile(source, folder / "only_map.svg")
    return folder


def test_default_pool_parses_each_map_file_once(tmp_path: Path, parse_counter) -> None:
    """A second pool over the same files reuses the parse and yields an equal map."""
    folder = _folder_with(tmp_path, _CORRIDOR_SVG)

    first = MapDefinitionPool(maps_folder=str(folder)).map_defs["only_map"]
    second = MapDefinitionPool(maps_folder=str(folder)).map_defs["only_map"]

    assert len(parse_counter) == 1
    assert first is not second
    assert pickle.dumps(first) == pickle.dumps(second)
    assert len(first.obstacles) > 0
    assert len(first.robot_routes) > 0


def test_default_pool_copy_equals_uncached_parse(tmp_path: Path, parse_counter) -> None:
    """A cached copy carries the same content as a pool that parsed the file itself."""
    folder = _folder_with(tmp_path, _CORRIDOR_SVG)
    MapDefinitionPool(maps_folder=str(folder))
    cached = MapDefinitionPool(maps_folder=str(folder)).map_defs["only_map"]

    map_config.clear_map_pool_parse_cache()
    uncached = MapDefinitionPool(maps_folder=str(folder)).map_defs["only_map"]

    assert len(parse_counter) == 2
    assert pickle.dumps(cached) == pickle.dumps(uncached)


def test_default_pool_mutation_never_reaches_next_pool(tmp_path: Path, parse_counter) -> None:
    """Changing one episode's map leaves the map that the next episode receives intact."""
    folder = _folder_with(tmp_path, _CORRIDOR_SVG)
    first = MapDefinitionPool(maps_folder=str(folder)).map_defs["only_map"]
    original = pickle.dumps(first)
    obstacle_count = len(first.obstacles)

    first.obstacles.clear()
    first.robot_routes.clear()
    first.width = -1.0

    second = MapDefinitionPool(maps_folder=str(folder)).map_defs["only_map"]
    assert len(second.obstacles) == obstacle_count
    assert len(second.robot_routes) > 0
    assert second.width > 0
    assert pickle.dumps(second) == original


def test_default_pool_reparses_when_file_content_changes(tmp_path: Path, parse_counter) -> None:
    """The content digest is part of the key, so an edited file is parsed again."""
    folder = _folder_with(tmp_path, _CORRIDOR_SVG)
    before = MapDefinitionPool(maps_folder=str(folder)).map_defs["only_map"]

    shutil.copyfile(_CIRCLE_SVG, folder / "only_map.svg")
    after = MapDefinitionPool(maps_folder=str(folder)).map_defs["only_map"]

    assert len(parse_counter) == 2
    assert pickle.dumps(before) != pickle.dumps(after)


def test_scenario_map_mutation_never_reaches_next_load(parse_counter) -> None:
    """The scenario map cache parses once and hands out independent copies."""
    first = scenario_loader._load_map_definition(str(_CORRIDOR_SVG))
    assert first is not None
    original = pickle.dumps(first)
    obstacle_count = len(first.obstacles)

    first.obstacles.clear()
    first.robot_routes.clear()

    second = scenario_loader._load_map_definition(str(_CORRIDOR_SVG))
    assert second is not None
    assert second is not first
    assert len(second.obstacles) == obstacle_count
    assert pickle.dumps(second) == original
    assert len(parse_counter) == 1
    assert scenario_loader.map_cache_info()["hits"] == 1
