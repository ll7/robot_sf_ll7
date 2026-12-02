"""Compare diagnostics from matched episodes, excluding runtime and provenance."""

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def compare_payload(a: Any, b: Any, *, atol: float, rtol: float) -> dict:
    """Compare canonical bytes first and then numeric leaves within tolerance."""
    if _bytes(a) == _bytes(b):
        return {
            "equivalence": "byte-identical",
            "mismatched_fields": 0,
            "max_absolute_numeric_difference": 0.0,
        }
    different = 0
    max_error = 0.0

    def visit(left, right) -> None:
        nonlocal different, max_error
        if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
            for key, value in left.items():
                visit(value, right[key])
        elif isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
            for l_item, r_item in zip(left, right, strict=True):
                visit(l_item, r_item)
        elif type(left) in {int, float} and type(right) in {int, float}:
            error, equal = _numeric_difference(left, right, atol=atol, rtol=rtol)
            max_error = max(max_error, error)
            different += int(not equal)
        elif type(left) is not type(right) or left != right:
            different += 1

    visit(a, b)
    return {
        "equivalence": "different" if different else "within-tolerance",
        "mismatched_fields": different,
        "max_absolute_numeric_difference": max_error,
    }


def _numeric_difference(left, right, *, atol: float, rtol: float) -> tuple[float, bool]:
    error = abs(left - right) if math.isfinite(left) and math.isfinite(right) else 0.0
    equal = math.isclose(left, right, abs_tol=atol, rel_tol=rtol) or (
        math.isnan(left) and math.isnan(right)
    )
    return error, equal


def _row(path: Path) -> dict:
    with path.open() as stream:
        return json.loads(stream.readline())


def compare_pair(baseline: Path, candidate: Path, *, atol: float, rtol: float) -> dict:
    """Compare one matched pair and independently classify changes in outcome."""
    a, b = _row(baseline), _row(candidate)
    match_keys = ("scenario_id", "seed", "algo", "horizon")
    if any(a.get(key) != b.get(key) for key in match_keys):
        raise ValueError("Both inputs must identify the same scenario, algorithm and episode")
    outcome_keys = ("outcome", "status", "termination_reason")
    fields = ("steps", "metrics", "metric_values")
    am, bm = a["algorithm_metadata"], b["algorithm_metadata"]
    evidence = {}
    if any("simulation_step_trace" not in metadata for metadata in (am, bm)):
        raise ValueError("Both episodes must capture the simulation step trace")
    for key in ("simulation_step_trace", "planner_decision_trace", "robot_force_samples"):
        if key in am or key in bm:
            evidence[key] = compare_payload(am.get(key), bm.get(key), atol=atol, rtol=rtol)
    a_outcome = {key: a[key] for key in outcome_keys}
    b_outcome = {key: b[key] for key in outcome_keys}
    return {
        "scenario": a["scenario_id"],
        "algorithm": a["algo"],
        "atol": atol,
        "rtol": rtol,
        "outcome_changed": a_outcome != b_outcome,
        "baseline_outcome": a_outcome,
        "candidate_outcome": b_outcome,
        "metrics": compare_payload(
            {key: a[key] for key in fields}, {key: b[key] for key in fields}, atol=atol, rtol=rtol
        ),
        "traces": evidence,
    }


def main() -> None:
    """Emit one paired diagnostic comparison as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--atol", type=float, default=1e-7)
    parser.add_argument("--rtol", type=float, default=1e-9)
    args = parser.parse_args()
    result = compare_pair(args.baseline, args.candidate, atol=args.atol, rtol=args.rtol)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
