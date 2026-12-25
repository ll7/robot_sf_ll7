"""The 0.2.0 assumption register agrees with the configuration it describes.

Each register row names a modelling assumption, its value and the places that set it.
For every place, the value read from the YAML key or Python constant must equal the
register value, so a configuration change without a register update fails here. A row
whose implementation waits on an open pull request also accepts the value before that
pull request. Rows marked ``source_only`` have no configuration key and skip the value check.
"""

from __future__ import annotations

import ast
import math
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
REGISTER_PATH = ROOT / "configs/benchmarks/assumptions_register_v0_2_0.yaml"
FOUNDATION_REGISTER_PATH = ROOT / "configs/benchmarks/releases/foundation_register_v0_2_0.yaml"
CAMPAIGN_PREFIX = "paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_"

SOURCE_KINDS = {"standard", "paper", "measurement", "convention"}
STATUSES = {"decided", "provisional", "open"}
ARM_STATUSES = {"configured", "pending", "planned"}
ROW_KEYS = {
    "id",
    "group",
    "assumption",
    "value",
    "unit",
    "set_in",
    "source_only",
    "source",
    "status",
    "varied_by",
    "pending",
    "foundation_register",
    "sensitivity_values",
    "note",
}
REQUIRED_ROW_KEYS = {"id", "group", "assumption", "value", "unit", "source", "status", "varied_by"}
_ID = re.compile(r"^A-\d{2}$")
_REF = re.compile(r"^#\d+$")
_SEGMENT = re.compile(r"^(?P<name>[A-Za-z_][\w-]*)(?P<selectors>(\[[^\]]+\])*)$")
_SELECTOR = re.compile(r"\[([^\]]+)\]")


class _Missing(LookupError):
    """A key path that does not resolve in its file."""


def _split_path(key: str) -> list[tuple[str, list[str]]]:
    segments = []
    for part in key.split("."):
        match = _SEGMENT.match(part)
        if match is None:
            raise _Missing(f"malformed key segment {part!r} in {key!r}")
        segments.append((match["name"], _SELECTOR.findall(match["selectors"])))
    return segments


def _select(node: Any, selector: str) -> Any:
    if "=" in selector:
        field, wanted = selector.split("=", 1)
        if not isinstance(node, list):
            raise _Missing(f"selector [{selector}] needs a list")
        hits = [item for item in node if isinstance(item, dict) and str(item.get(field)) == wanted]
        if len(hits) != 1:
            raise _Missing(f"selector [{selector}] matched {len(hits)} entries")
        return hits[0]
    if isinstance(node, (list, tuple)):
        return node[int(selector)]
    if isinstance(node, dict) and selector in node:
        return node[selector]
    raise _Missing(f"selector [{selector}] does not resolve")


def _walk(node: Any, segments: list[tuple[str, list[str]]]) -> Any:
    for name, selectors in segments:
        if not isinstance(node, dict) or name not in node:
            raise _Missing(f"key {name!r} not found")
        node = node[name]
        for selector in selectors:
            node = _select(node, selector)
    return node


def _python_value(node: ast.expr, env: dict[str, Any]) -> Any:
    """Evaluate a literal assignment, allowing names of earlier constants and ``field(default=...)``.

    Returns:
        The Python value of the expression.
    """
    if isinstance(node, ast.Name) and node.id in env:
        return env[node.id]
    if isinstance(node, ast.Tuple):
        return tuple(_python_value(item, env) for item in node.elts)
    if isinstance(node, ast.List):
        return [_python_value(item, env) for item in node.elts]
    if isinstance(node, ast.Dict):
        return {
            _python_value(key, env): _python_value(value, env)
            for key, value in zip(node.keys, node.values, strict=True)
            if key is not None
        }
    if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "field":
        for keyword in node.keywords:
            if keyword.arg == "default":
                return _python_value(keyword.value, env)
    return ast.literal_eval(node)


def _python_bindings(body: list[ast.stmt], env: dict[str, Any]) -> dict[str, Any]:
    bindings: dict[str, Any] = {}
    for statement in body:
        if isinstance(statement, ast.ClassDef):
            bindings[statement.name] = _python_bindings(statement.body, env)
            continue
        if isinstance(statement, ast.Assign) and len(statement.targets) == 1:
            target, value = statement.targets[0], statement.value
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            target, value = statement.target, statement.value
        else:
            continue
        if not isinstance(target, ast.Name):
            continue
        try:
            bindings[target.id] = _python_value(value, {**env, **bindings})
        except (ValueError, TypeError, SyntaxError):
            continue
    return bindings


def resolve(root: Path, file: str, key: str) -> Any:
    """Read the value at ``key`` in a YAML file or among a Python file's literal assignments.

    Returns:
        The configured value.

    Raises:
        _Missing: The file or key path does not exist.
    """
    path = root / file
    if not path.is_file():
        raise _Missing(f"{file} does not exist")
    if path.suffix == ".py":
        tree = ast.parse(path.read_text(encoding="utf-8"))
        document = _python_bindings(tree.body, {})
    else:
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
    return _walk(document, _split_path(key))


def same_value(expected: Any, actual: Any) -> bool:
    """Compare register and configured values; numbers within 1e-9, booleans exactly.

    Returns:
        Whether the two values agree.
    """
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return math.isclose(expected, actual, rel_tol=0.0, abs_tol=1e-9)
    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        return len(expected) == len(actual) and all(
            same_value(e, a) for e, a in zip(expected, actual, strict=True)
        )
    return expected == actual


def value_mismatches(register: dict[str, Any], root: Path) -> list[str]:
    """List every place whose configured value differs from the register.

    A row with ``pending`` also accepts ``pending.current_value``, the value before the
    named pull request.

    Returns:
        One message per mismatch or unresolved key; empty when the register agrees.
    """
    problems = []
    for row in register["rows"]:
        if row.get("source_only"):
            continue
        accepted = [row["value"]]
        if "pending" in row:
            accepted.append(row["pending"]["current_value"])
        for place in row["set_in"]:
            try:
                actual = resolve(root, place["file"], place["key"])
            except (_Missing, IndexError, ValueError) as exc:
                problems.append(f"{row['id']}: {place['file']} {place['key']}: {exc}")
                continue
            if not any(same_value(value, actual) for value in accepted):
                problems.append(
                    f"{row['id']}: {place['file']} {place['key']} = {actual!r}, "
                    f"register says {row['value']!r}"
                )
    return problems


@pytest.fixture(scope="module")
def register() -> dict[str, Any]:
    """Load the checked-in register.

    Returns:
        The parsed register document.
    """
    return yaml.safe_load(REGISTER_PATH.read_text(encoding="utf-8"))


def test_register_header(register) -> None:
    """The register names its schema and release."""
    assert register["schema"] == "assumptions-register.v1"
    assert register["release"] == "0.2.0"
    assert isinstance(register["arms"], dict) and register["arms"]
    assert isinstance(register["rows"], list) and register["rows"]


def _content_problems(rid: str, row: dict[str, Any]) -> list[str]:
    problems = []
    if not isinstance(row["assumption"], str) or not row["assumption"].strip():
        problems.append(f"{rid}: empty assumption")
    if not isinstance(row["unit"], str) or not row["unit"]:
        problems.append(f"{rid}: unit must be a non-empty string")
    if row["status"] not in STATUSES:
        problems.append(f"{rid}: status {row['status']!r}")
    source = row["source"]
    if not isinstance(source, dict) or source.get("kind") not in SOURCE_KINDS:
        problems.append(f"{rid}: source kind must be one of {sorted(SOURCE_KINDS)}")
    elif not str(source.get("citation", "")).strip():
        problems.append(f"{rid}: source needs a citation")
    if not isinstance(row["varied_by"], list):
        problems.append(f"{rid}: varied_by must be a list")
    return problems


def _placement_problems(rid: str, row: dict[str, Any]) -> list[str]:
    problems = []
    if row.get("source_only"):
        if "set_in" in row:
            problems.append(f"{rid}: a source_only row has no set_in")
    elif not row.get("set_in"):
        problems.append(f"{rid}: give set_in or mark source_only: true")
    for place in row.get("set_in", []):
        if set(place) != {"file", "key"}:
            problems.append(f"{rid}: set_in entries carry exactly file and key")
        elif re.search(r":\d+$", str(place["file"])):
            problems.append(f"{rid}: name a key path, not a line number")
    if "pending" in row:
        pending = row["pending"]
        if not _REF.match(str(pending.get("pr"))) or "current_value" not in pending:
            problems.append(f"{rid}: pending needs pr and current_value")
        elif same_value(row["value"], pending["current_value"]):
            problems.append(f"{rid}: pending current_value equals the register value")
    return problems


def test_row_schema(register) -> None:
    """Every row carries the required fields with allowed values."""
    problems = []
    for row in register["rows"]:
        rid = row.get("id", "<no id>")
        missing = REQUIRED_ROW_KEYS - row.keys()
        unknown = row.keys() - ROW_KEYS
        if missing or unknown:
            problems.append(f"{rid}: missing {sorted(missing)}, unknown {sorted(unknown)}")
            continue
        problems += _content_problems(rid, row) + _placement_problems(rid, row)
    assert not problems, "\n".join(problems)


def test_ids_are_unique_and_well_formed(register) -> None:
    """Row ids follow A-NN and appear once."""
    ids = [row["id"] for row in register["rows"]]
    assert all(_ID.match(rid) for rid in ids), [rid for rid in ids if not _ID.match(rid)]
    assert len(ids) == len(set(ids)), sorted({rid for rid in ids if ids.count(rid) > 1})


def test_configured_values_match_the_register(register) -> None:
    """Each referenced YAML key or Python constant holds the register value."""
    problems = value_mismatches(register, ROOT)
    assert not problems, "\n".join(problems)


ARRIVAL_RADIUS_TIER_RULING = (
    "https://github.com/ll7/robot_sf_ll7/pull/10785#issuecomment-7633760171"
)


@pytest.mark.parametrize("rid", ["A-52", "A-53"])
def test_arrival_radius_rows_describe_the_value_in_force(register, rid) -> None:
    """The 0.20 m arrival radius is configured, so its rows no longer wait on #10785.

    The value check accepts a pending row's earlier value too, so a stale pending block
    would let the register say the base completes within 0.25 m. The rows stay
    provisional under the TIER ruling until the author confirms 0.20 m on the final
    dev-to-main pull request.
    """
    row = next(row for row in register["rows"] if row["id"] == rid)
    assert "pending" not in row
    assert row["status"] == "provisional"
    assert same_value(row["value"], 0.20)
    text = f"{row['source']['citation']} {row.get('note', '')}"
    assert "0.25" not in text
    assert ARRIVAL_RADIUS_TIER_RULING in text


def test_varied_arms_are_declared(register) -> None:
    """Every arm a row names is declared; configured arms point at an existing campaign."""
    arms = register["arms"]
    problems = []
    for name, arm in arms.items():
        if arm.get("status") not in ARM_STATUSES:
            problems.append(f"arm {name}: status {arm.get('status')!r}")
        elif arm["status"] == "configured" and not (ROOT / str(arm.get("config"))).is_file():
            problems.append(f"arm {name}: config {arm.get('config')!r} does not exist")
        elif arm["status"] == "pending" and not _REF.match(str(arm.get("pr"))):
            problems.append(f"arm {name}: a pending arm names its pull request")
        elif arm["status"] == "planned" and not _REF.match(str(arm.get("issue"))):
            problems.append(f"arm {name}: a planned arm names its issue")
    for row in register["rows"]:
        for arm in row["varied_by"]:
            if arm not in arms:
                problems.append(f"{row['id']}: arm {arm!r} is not declared")
    assert not problems, "\n".join(problems)


def test_every_campaign_config_is_a_declared_arm(register) -> None:
    """A new 0.2.0 campaign configuration must be added to the register's arms.

    A pending arm stands for the file its pull request adds, named after the arm, so the
    merge order of this register and that pull request does not matter. Worker variants
    share the declaration of their original campaign.
    """
    configured = {
        arm["config"] for arm in register["arms"].values() if arm["status"] == "configured"
    }
    configured |= {
        f"configs/benchmarks/{CAMPAIGN_PREFIX}{name}.yaml"
        for name, arm in register["arms"].items()
        if arm["status"] == "pending"
    }
    campaigns = {
        str(path.with_stem(path.stem.removesuffix("_w28")).relative_to(ROOT))
        for path in (ROOT / "configs/benchmarks").glob(f"{CAMPAIGN_PREFIX}*.yaml")
    }
    assert campaigns <= configured, sorted(campaigns - configured)


def test_foundation_register_links_exist(register) -> None:
    """A row's foundation_register id names an entry of the frozen foundation register."""
    entries = yaml.safe_load(FOUNDATION_REGISTER_PATH.read_text(encoding="utf-8"))["entries"]
    known = {entry["id"] for entry in entries}
    linked = {row["id"]: row.get("foundation_register") for row in register["rows"]}
    missing = {rid: ref for rid, ref in linked.items() if ref is not None and ref not in known}
    assert not missing, missing


@pytest.fixture
def drift_root(tmp_path: Path) -> Path:
    """Write one YAML and one Python file for the drift checks.

    Returns:
        The temporary repository root.
    """
    (tmp_path / "campaign.yaml").write_text(
        yaml.safe_dump(
            {
                "robot_config": {"radius": 0.45},
                "walkers": [{"id": "h1", "speed_m_s": 0.39}, {"id": "h2", "speed_m_s": 1.3}],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "defaults.py").write_text(
        "from dataclasses import field\n"
        "NAME = 'law_v1'\n"
        "PAIRS = {NAME: (3.0, 0.0)}\n"
        "class Settings:\n"
        "    latency_steps: int = 0\n"
        "    heading: bool = field(default=False, kw_only=True)\n",
        encoding="utf-8",
    )
    return tmp_path


def _row(value: Any, file: str, key: str, **extra: Any) -> dict[str, Any]:
    return {"id": "A-01", "value": value, "set_in": [{"file": file, "key": key}], **extra}


@pytest.mark.parametrize(
    ("value", "file", "key"),
    [
        (0.45, "campaign.yaml", "robot_config.radius"),
        (0.39, "campaign.yaml", "walkers[id=h1].speed_m_s"),
        (1.3, "campaign.yaml", "walkers[1].speed_m_s"),
        (3.0, "defaults.py", "PAIRS[law_v1][0]"),
        (0, "defaults.py", "Settings.latency_steps"),
        (False, "defaults.py", "Settings.heading"),
    ],
)
def test_resolver_reads_yaml_and_python(drift_root, value, file, key) -> None:
    """Key paths reach nested keys, list entries by field or index, and Python literals."""
    assert value_mismatches({"rows": [_row(value, file, key)]}, drift_root) == []


def test_drift_fails(drift_root) -> None:
    """A configuration that moved away from the register value is reported."""
    problems = value_mismatches(
        {"rows": [_row(0.35, "campaign.yaml", "robot_config.radius")]}, drift_root
    )
    assert problems == ["A-01: campaign.yaml robot_config.radius = 0.45, register says 0.35"]


def test_pending_row_accepts_the_value_before_its_pull_request(drift_root) -> None:
    """A pending row passes with either value, and still fails on a third one."""
    pending = {"pr": "#1", "current_value": 0.45}
    row = _row(0.35, "campaign.yaml", "robot_config.radius", pending=pending)
    assert value_mismatches({"rows": [row]}, drift_root) == []
    row["pending"] = {"pr": "#1", "current_value": 0.40}
    assert len(value_mismatches({"rows": [row]}, drift_root)) == 1


def test_missing_key_and_bool_number_confusion_fail(drift_root) -> None:
    """An unresolved key and a boolean compared with a number are reported."""
    missing = _row(0.45, "campaign.yaml", "robot_config.diameter")
    boolean = _row(0, "defaults.py", "Settings.heading")
    assert len(value_mismatches({"rows": [missing, boolean]}, drift_root)) == 2


def test_source_only_rows_skip_the_value_check(drift_root) -> None:
    """Rows without a configuration key are not resolved."""
    row = {"id": "A-01", "value": 1.0, "source_only": True}
    assert value_mismatches({"rows": [row]}, drift_root) == []


def test_historical_rq3_exceptions(register):
    """The controller and geometry choices in the RQ3 binding predate the main revisions."""
    variants = {row["id"]: set(row["varied_by"]) for row in register["rows"]}
    assert "rq3_P1" in variants["A-43"]
    assert {"rq3_P0", "rq3_P1"} <= variants["A-75"]
    assert "rq3_P1" in variants["A-82"]
    assert "norm_set" not in variants["A-43"]


def test_doorway_opening_follows_the_resolved_declaration(register) -> None:
    """A-82 is settled since #10782 and checked against the main-grid doorway declaration."""
    [row] = [r for r in register["rows"] if r["id"] == "A-82"]
    declaration = {
        "file": "configs/scenarios/classic_interactions_francis2023_foundation_v1.yaml",
        "key": "scenario_overrides_by_name.francis2023_narrow_doorway"
        ".infeasibility_probe.opening_width_m",
    }
    assert row["status"] == "decided"
    assert not row.get("source_only")
    assert row["set_in"] == [declaration]
    assert "provisional" not in row["note"].lower()
    assert value_mismatches({"rows": [row]}, ROOT) == []
    assert value_mismatches({"rows": [{**row, "value": 0.80}]}, ROOT)
