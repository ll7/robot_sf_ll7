"""Write campaign files for the counter-experiments, split into parts of about equal length.

``configs/benchmarks/counter_experiments_v0_2_0.yaml`` names the conditions. Each part is a
campaign file for ``run_camera_ready_benchmark.py`` with one planner, a group of scenes and a
group of starts::

    uv run python scripts/tools/build_counter_experiment_parts.py --round a --out ROUND --hosts one,two

ROUND then holds ``cfg/<part>.yaml`` with the starts beside it, ``want_r<round>.json`` with the
number of trips of each part and one ``queue_r<round>_<host>.txt`` per host, longest part first.
Starts are the development starts from 1001 on, or the first ones of ``--starts-file``, a YAML
list in draw order. Conditions with ``draw: new`` take theirs from ``--new-starts-file``. The tool
never prints starts.

Conditions with ``use: later`` are built only when ``--only`` names them: the rest of
``people_neither`` after a difference, and the doorway without the pause for the start of one drawn
trip::

    uv run python scripts/tools/build_counter_experiment_parts.py --round b --out ROUND \\
        --only doorway_no_pause --starts-file ONE_START
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from robot_sf.benchmark.analysis_trace import normalize_telemetry_profile  # noqa: E402
from robot_sf.training.scenario_loader import load_scenarios  # noqa: E402

TABLE = REPO / "configs/benchmarks/counter_experiments_v0_2_0.yaml"
CAMPAIGN = "configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_{}.yaml"
HYBRID = "hybrid_rule_v4_fast_progress_static_escape"
SHORT = {
    "goal": "goal",
    "social_force": "sf",
    "orca": "orca",
    "socnav_sampling": "samp",
    "sacadrl": "ga3c",
    "risk_dwa": "rdwa",
    "prediction_planner": "pred",
    "predictive_cem": "cem",
    HYBRID: "hyb",
    f"{HYBRID}_continuous": "hybc",
}
#: Share of the time limit that a trip uses on average, and seconds of computing per step.
USED_SHARE = 0.6
SECONDS_PER_STEP = {
    "cem": 0.37,
    "pred": 0.11,
    "hybc": 0.11,
    "hyb": 0.09,
    "samp": 0.07,
    "rdwa": 0.07,
}
OTHER_SECONDS_PER_STEP = 0.025
FIELDS = {
    "section",
    "campaign",
    "scenario_matrix",
    "scenario_horizons",
    "scenarios",
    "planners",
    "simulation_config",
    "robot_config",
    "observation_visibility",
    "dt",
    "telemetry",
    "side_test",
    "scenes_per_campaign",
    "starts",
    "skip_starts",
    "draw",
    "repeat_of",
    "use",
}
USES = {"study", "check", "development", "later"}
#: Where a condition's starts come from. ``development`` is a fixed list and never the draw.
DRAWS = {"campaigns", "new", "development"}


def conditions(path: Path = TABLE) -> dict[str, dict[str, Any]]:
    """Return the checked table of conditions."""
    table = yaml.safe_load(path.read_text(encoding="utf-8"))["conditions"]
    for name in [n for n, c in table.items() if "campaigns" in c]:
        shared = table.pop(name)
        for campaign in shared.pop("campaigns"):
            table[f"{name}_{campaign}"] = {**shared, "campaign": campaign}
    for name in [n for n, c in table.items() if "conditions_from" in c]:
        shared = table.pop(name)
        prefix = shared.pop("conditions_from")
        for first in [n for n in table if n.startswith(prefix)]:
            rest = first.removeprefix(prefix).strip("_")
            table[f"{name}_{rest}" if rest else name] = {
                **table[first],
                **shared,
                "repeat_of": first,
            }
    for name, condition in table.items():
        unknown = set(condition) - FIELDS
        missing = {"section", "campaign", "starts", "use"} - set(condition)
        if unknown or missing:
            raise ValueError(f"{name}: unknown {sorted(unknown)}, missing {sorted(missing)}")
        if condition["use"] not in USES or condition.get("draw", "campaigns") not in DRAWS:
            raise ValueError(f"{name}: unknown use or draw")
        if condition.get("repeat_of", name) not in table:
            raise ValueError(f"{name}: repeats an unknown condition")
        normalize_telemetry_profile(condition.get("telemetry"))  # refuses an unknown recording
    return table


def _pools(starts_file: Path | None, new_starts_file: Path | None) -> dict[str, list[int] | None]:
    """Return the starts of each draw in the order of the draw, or None where a file is missing."""
    fixed = list(range(1001, 1201))
    if starts_file is None and new_starts_file is None:
        return {"campaigns": fixed[:30], "new": fixed[:30], "development": fixed}
    pools: dict[str, list[int] | None] = {"development": fixed}
    for draw, path in (("campaigns", starts_file), ("new", new_starts_file)):
        pool = yaml.safe_load(path.read_text(encoding="utf-8")) if path else None
        if pool is not None and (not isinstance(pool, list) or len(set(pool)) != len(pool)):
            raise ValueError("a starts file must hold a list without repeats")
        pools[draw] = pool
    return pools


def starts_of(
    name: str, condition: dict[str, Any], pools: dict[str, list[int] | None], most: int | None
) -> list[int]:
    """Return the condition's starts: the first ones in draw order after the skipped ones."""
    draw = condition.get("draw", "campaigns")
    pool = pools[draw]
    if pool is None:
        raise ValueError(f"{name}: no file with the starts of the draw {draw!r}")
    first = condition.get("skip_starts", 0)
    count = min(condition["starts"], most or condition["starts"])
    if len(pool) < first + count:
        raise ValueError("the starts file is too short")
    return pool[first : first + count]


def _only(name: str, wanted: str, there: list[str]) -> list[str]:
    """Return the entries that a comma-separated option names, or all without it."""
    if not wanted:
        return there
    names = wanted.split(",")
    if not set(names) <= set(there):
        raise ValueError(f"{name}: does not have {sorted(set(names) - set(there))}")
    return [entry for entry in there if entry in names]


def _scenes(name: str, condition: dict[str, Any], matrix: str) -> list[str]:
    """Return the condition's scenes in file order."""
    names = [str(s.get("name") or s["id"]) for s in load_scenarios(REPO / matrix)]
    wanted = condition.get("scenarios", names)
    if "scenes_per_campaign" in condition:
        count = condition["scenes_per_campaign"]
        among = [scene for scene in names if scene in set(wanted)]
        wanted = [among[(2 * i + 1) * len(among) // (2 * count)] for i in range(count)]
    if len(set(wanted)) != len(wanted) or not set(wanted) <= set(names):
        raise ValueError(f"{name}: scenes that the scenario file does not have once")
    return [scene for scene in names if scene in set(wanted)]


def _planners(
    name: str, profiles: dict[str, str | None], planners: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return the condition's planners, with another profile where it names one."""
    entries = {entry["key"]: entry for entry in planners}
    for key, profile in profiles.items():
        if profile is not None:
            if entries[key]["algo_config"].strip() == profile:
                raise ValueError(f"{name}: {key} already has this profile")
            entries[key]["algo_config"] = profile
    return [entry for entry in planners if entry["key"] in profiles]


def campaign_for(name: str, condition: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """Return the campaign of a condition, with every scene and planner, and the time limits."""
    source = REPO / CAMPAIGN.format(condition["campaign"])
    campaign = yaml.safe_load(source.read_text(encoding="utf-8"))
    campaign.pop("episode_inventory", None)
    campaign["name"] = name
    for key in ("scenario_matrix", "scenario_horizons", "dt", "telemetry"):
        if key in condition:
            campaign[key] = condition[key]
    schedule = (REPO / campaign["scenario_horizons"]).read_bytes()
    campaign["scenario_horizons_sha256"] = hashlib.sha256(schedule).hexdigest()
    rows = yaml.safe_load(schedule)["scenarios"]
    campaign["scenario_candidates"] = _scenes(name, condition, campaign["scenario_matrix"])
    overrides = campaign.setdefault("scenario_overrides", {})
    for section in ("simulation_config", "robot_config", "observation_visibility", "side_test"):
        for key, value in condition.get(section, {}).items():
            section_values = overrides.setdefault(section, {})
            if section_values.get(key) == value:
                raise ValueError(f"{name}: {key} already has this value in the campaign")
            section_values[key] = value
    if "planners" in condition:
        campaign["planners"] = _planners(name, condition["planners"], campaign["planners"])
    limits = {n: int(rows[n]["recommended_horizon_steps"]) for n in campaign["scenario_candidates"]}
    return campaign, limits


def _seconds(short: str, steps: int) -> float:
    return USED_SHARE * steps * SECONDS_PER_STEP.get(short, OTHER_SECONDS_PER_STEP)


def parts_of(
    prefix: str, campaign: dict[str, Any], limits: dict[str, int], starts: list[int], hours: float
) -> list[tuple[float, str, dict[str, Any], list[int]]]:
    """Split a campaign. Starts are split first, then scenes, every n-th into the same part."""
    parts = []
    narrow = campaign["name"] == "narrow_courses"
    if narrow:
        from robot_sf.benchmark.scenario import narrow_courses

        assignments = narrow_courses.cells()
        if len(set(starts)) != len(starts):
            raise ValueError("Repeated narrow course trial")
    for entry in campaign["planners"]:
        scenes = campaign["scenario_candidates"]
        if narrow:
            selected = {narrow_courses.name(*cell) for cell in assignments[entry["key"]]}
            scenes = [s for s in scenes if s in selected]
            if not scenes:
                continue
        short = SHORT[entry["key"]]
        total = len(starts) * sum(_seconds(short, limits[n]) for n in scenes) / 3600
        wanted = max(1, round(total / hours))
        by_start = len(starts) if narrow else min(len(starts), wanted)
        by_scene = min(len(scenes), max(1, -(-wanted // by_start)))
        for i in range(by_start):
            for g in range(by_scene):
                chosen, mine = scenes[g::by_scene], starts[i::by_start]
                name = f"{prefix}_{short}_{i}_{g}"
                part = {**campaign, "name": name, "scenario_candidates": chosen}
                part |= {"planners": [dict(entry)], "workers": 1, "resume": True}
                if narrow:
                    # Each part has one panel member, at the same displacement on every map.
                    overrides = deepcopy(campaign["scenario_overrides"])
                    overrides["simulation_config"]["narrow_course_offset_m"] = (
                        narrow_courses.displacement(i, by_start)
                    )
                    part["scenario_overrides"] = overrides
                part["stop_on_failure"] = False
                length = len(mine) * sum(_seconds(short, limits[n]) for n in chosen) / 3600
                parts.append((length, name, part, mine))
    return parts


def main(argv: list[str] | None = None) -> int:
    """Write the parts.

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--round", required=True, help="short name in every file name")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--only", default="", help="conditions, separated by commas")
    parser.add_argument("--use", default="study,check,development")
    parser.add_argument("--starts", type=int, help="at most this many starts per scene")
    parser.add_argument("--every", type=int, default=1, help="only every n-th scene, for a trial")
    parser.add_argument("--starts-file", type=Path, help="YAML list instead of 1001, 1002, ...")
    parser.add_argument("--new-starts-file", type=Path, help="the same for new scenes and doors")
    parser.add_argument("--planners", default="", help="only these planners, by campaign key")
    parser.add_argument("--scenes", default="", help="only these scenes")
    parser.add_argument("--at", default="", help="folder of the round on the computer that runs it")
    parser.add_argument("--hosts", default="here")
    parser.add_argument("--hours", type=float, default=0.8)
    args = parser.parse_args(argv)
    table = conditions()
    chosen = args.only.split(",") if args.only else list(table)
    at = args.at or str(args.out.resolve())
    pools = _pools(args.starts_file, args.new_starts_file)
    parts = []
    for name in chosen:
        condition = table[name]
        named_later = args.only and condition["use"] == "later"
        if condition["use"] not in args.use.split(",") and not named_later:
            continue
        starts = starts_of(name, condition, pools, args.starts)
        campaign, limits = campaign_for(name, condition)
        scenes = _only(name, args.scenes, campaign["scenario_candidates"])
        campaign["scenario_candidates"] = scenes[:: args.every]
        keys = _only(name, args.planners, [entry["key"] for entry in campaign["planners"]])
        campaign["planners"] = [e for e in campaign["planners"] if e["key"] in keys]
        parts += parts_of(f"r{args.round}_{name}", campaign, limits, starts, args.hours)
    wanted, load = write_parts(parts, out=args.out, at=at, label=args.round, hosts=args.hosts)
    hours = ", ".join(f"{host} {value:.1f}" for host, value in load.items())
    print(f"{len(wanted)} parts, {sum(wanted.values())} trips, estimated core hours: {hours}")
    return 0


def write_parts(parts, *, out: Path, at: str, label: str, hosts: str, empty_queue: str = "\n"):
    """Write the queues and return the inventory and hours without announcing their sizes."""
    parts.sort(key=lambda part: part[0], reverse=True)
    (out / "cfg").mkdir(parents=True, exist_ok=True)
    queues: dict[str, list[str]] = {host: [] for host in hosts.split(",")}
    load = dict.fromkeys(queues, 0.0)
    wanted = {}
    for length, name, part, starts in parts:
        for key in ("scenario_matrix", "scenario_horizons", "backward_driving"):
            part[key] = f"{at}/tree/{part[key]}"
        (entry,) = part["planners"]
        if entry.get("algo_config"):
            entry["algo_config"] = f"{at}/tree/{entry['algo_config'].strip()}"
        seeds = out / "cfg" / f"starts_{name}.yaml"
        seeds.write_text(yaml.safe_dump({"starts": starts}), encoding="utf-8")
        part["seed_policy"] = {
            "mode": "seed-set",
            "seed_set": "starts",
            "seed_sets_path": f"{at}/cfg/{seeds.name}",
        }
        text = yaml.safe_dump(part, sort_keys=False)
        (out / "cfg" / f"{name}.yaml").write_text(text, encoding="utf-8")
        wanted[name] = len(part["scenario_candidates"]) * len(starts)
        host = min(load, key=load.__getitem__)
        queues[host].append(name)
        load[host] += length
    for host, names in queues.items():
        path = out / f"queue_r{label}_{host}.txt"
        # Keep the original blank line on idle hosts unless the caller needs a zero-byte queue.
        path.write_text("\n".join(names) + "\n" if names else empty_queue, encoding="utf-8")
    text = json.dumps(wanted, indent=0)
    (out / f"want_r{label}.json").write_text(text, encoding="utf-8")
    return wanted, load


if __name__ == "__main__":
    raise SystemExit(main())
