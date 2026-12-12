#!/usr/bin/env python3
"""Compute the paired wave 2 footway analysis from a finished wave 2 campaign directory.

Plan: configs/benchmarks/campaign_v0_2_0_analysis.md, amendment of 2026-12-12 for wave 2.
Logic and tests: robot_sf/benchmark/wave_2_analysis.py, tests/benchmark/test_wave_2_analysis.py.

Example:
    uv run python scripts/validation/check_step_zero_seed_pairing.py \
        --config configs/benchmarks/paper_experiment_matrix_v2_h600_s30_benchmark_data_v0_2_0_wave_2.yaml \
        --seed-set-file <evaluation seed file> --seed-set release_eval_0_2_0 \
        --out <run>/reports/wave_2_pairing.json
    uv run python scripts/benchmark/analyze_wave_2_v0_2_0.py \
        --campaign-root output/benchmarks/camera_ready/<campaign_id> \
        --expected-commit <frozen commit> \
        --pairing-report <run>/reports/wave_2_pairing.json \
        --seed-set-file <evaluation seed file> \
        --approved-seed-sha256 <approved ordered seed digest> \
        --output-dir output/benchmarks/camera_ready/<campaign_id>/reports/wave_2_analysis

The default ``--mode release`` reads only the registered package (12 planners, the approved
ordered seed list, 24,480 episode keys). ``--mode diagnostic`` reads a subset, such as a
development smoke run, and labels every output as not release evidence.

Exit codes: 0 analysis written, 2 refused (see refusal.json in the output directory).
"""

from __future__ import annotations

from robot_sf.benchmark.wave_2_analysis import main

if __name__ == "__main__":
    raise SystemExit(main())
