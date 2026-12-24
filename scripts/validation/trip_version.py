"""Check campaign rows against the simulator commit specified for the run."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import argparse


class TripInputError(ValueError):
    """A fixed diagnostic safe to print without revealing private trip data."""


def add_expected_version(parser: argparse.ArgumentParser) -> None:
    """Require the planned revision independently of the input files and checkout."""
    parser.add_argument(
        "--expected-version",
        required=True,
        help="Full simulator commit used for the recorded trips",
    )


def check_version(row: dict, expected_version: str) -> None:
    """Reject missing, malformed, stale or contradictory simulator revisions."""
    if not isinstance(expected_version, str) or not re.fullmatch(r"[0-9a-f]{40}", expected_version):
        raise TripInputError("Expected a full simulator version")
    if row.get("git_hash") != expected_version:
        raise TripInputError("Unexpected simulator version")
    provenance = row.get("provenance")
    if "provenance" in row and (
        not isinstance(provenance, dict) or provenance.get("git_hash") != expected_version
    ):
        raise TripInputError("Inconsistent simulator version in provenance")
