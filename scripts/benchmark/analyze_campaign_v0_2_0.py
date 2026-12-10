#!/usr/bin/env python3
"""Compute the pre-declared 0.2.0 campaign analysis from a finished campaign directory.

Plan: configs/benchmarks/campaign_v0_2_0_analysis.md. Logic and tests:
robot_sf/benchmark/campaign_v0_2_0_analysis.py, tests/benchmark/test_campaign_v0_2_0_analysis.py.

Example:
    uv run python scripts/benchmark/analyze_campaign_v0_2_0.py \
        --campaign-root output/benchmarks/camera_ready/<campaign_id> \
        --expected-commit <frozen commit> --expected-episodes 23940 \
        --output-dir output/benchmarks/camera_ready/<campaign_id>/reports/v0_2_0_analysis

Exit codes: 0 analysis written, 2 refused (see refusal.json in the output directory).
"""

from __future__ import annotations

from robot_sf.benchmark.campaign_v0_2_0_analysis import main

if __name__ == "__main__":
    raise SystemExit(main())
