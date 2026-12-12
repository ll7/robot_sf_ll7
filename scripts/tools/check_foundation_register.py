#!/usr/bin/env python3
"""Stage a foundation register or require agreement with raw episode records."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import yaml

from robot_sf.benchmark.identity.foundation_register import (
    FOUNDATION_REGISTER_OUTPUT,
    FOUNDATION_REGISTER_SOURCE,
    compare_episode,
    comparison_entries,
    frozen_register_json,
    load_register,
)
from robot_sf.common.atomic_io import atomic_write_text


def _check_episodes(paths: list[Path], entries: list[dict]) -> int:
    """Check all JSONL rows, refusing empty evidence and unresolved entries.

    Returns:
        The number of episodes checked.
    """
    episodes = 0
    for path in paths:
        count = 0
        with path.open(encoding="utf-8") as stream:
            for lineno, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    compare_episode(entries, json.loads(line))
                except ValueError as exc:
                    raise ValueError(f"{path}:{lineno}: {exc}") from exc
                count += 1
        if not count:
            raise ValueError(f"{path}: no episode rows")
        episodes += count
    pending = [f"{entry['id']} ({entry['pending']})" for entry in entries if entry.get("pending")]
    if pending:
        raise ValueError("pending register checks: " + ", ".join(pending))
    return episodes


def main(argv: list[str] | None = None) -> int:
    """Stage input bytes or emit the checked SHA-256 on success.

    Returns:
        Zero on success, or two if the inputs or episode values disagree.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", type=Path, default=Path(FOUNDATION_REGISTER_SOURCE))
    commands = parser.add_subparsers(dest="command", required=True)
    materialize = commands.add_parser("materialize", help="Stage the campaign's canonical input.")
    materialize.add_argument("--output", type=Path, default=Path(FOUNDATION_REGISTER_OUTPUT))
    check = commands.add_parser("check", help="Compare the register with all supplied JSONL rows.")
    check.add_argument(
        "--arm",
        default="main",
        help="Registered comparison suffix, without the leading underscore.",
    )
    check.add_argument("episodes", type=Path, nargs="+")
    args = parser.parse_args(argv)
    try:
        entries = load_register(args.register)
        canonical = frozen_register_json(entries)
        if args.command == "materialize":
            if args.output.resolve() == args.register.resolve():
                raise ValueError("staged output must differ from the register source")
            atomic_write_text(args.output, canonical)
        else:
            treatment = {}
            if args.arm != "main":
                entries, changes = comparison_entries(entries, args.arm)
                treatment = {"arm": args.arm, "changes": changes}
            episodes = _check_episodes(args.episodes, entries)
            print(
                json.dumps(
                    {
                        "register_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
                        **treatment,
                        "episodes": episodes,
                        "mismatches": 0,
                    }
                )
            )
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
