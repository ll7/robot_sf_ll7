#!/usr/bin/env python3
"""Draw the matched 0.2.0 RQ3 trajectory sets that the RQ3 analyzer selects (issue #10762).

Spec: docs/benchmark/release_0_2_0_rq3_controls_amendment.md (four-arm sets, first guard and
escape activation, termination) and docs/benchmark/release_0_2_0_rq3_amendment_2.md (eight-arm
sets across plants). Logic and tests: robot_sf/benchmark/rq3_v0_2_0_trajectories.py,
tests/benchmark/test_rq3_v0_2_0_trajectories.py.

Run it after scripts/benchmark/analyze_rq3_v0_2_0.py, on the same arms manifest. Each episode
row of a selected slot must reference its gzip trajectory sidecar (episode_trajectory). The
figures and trajectory_figures.json label seeds by index only. The seed value of each pick is
only in the private selection file that the analyzer wrote beside its output
(rq3_trajectory_ids.private.json); pass it with --private-ids. It is read, never copied into the
output.

Example:
    uv run python scripts/benchmark/render_rq3_v0_2_0_trajectories.py \
        --analysis output/benchmarks/<rq3 campaign>/reports/rq3_analysis/rq3_analysis.json \
        --arms-manifest output/benchmarks/<rq3 campaign>/rq3_arms.yaml \
        --private-ids output/benchmarks/<rq3 campaign>/reports/rq3_analysis_private/rq3_trajectory_ids.private.json \
        --output-dir output/benchmarks/<rq3 campaign>/reports/rq3_trajectories

Exit codes: 0 figures and trajectory_figures.json written, 2 refused (refusal.json).
"""

from __future__ import annotations

from robot_sf.benchmark.rq3_v0_2_0_trajectories import main

if __name__ == "__main__":
    raise SystemExit(main())
