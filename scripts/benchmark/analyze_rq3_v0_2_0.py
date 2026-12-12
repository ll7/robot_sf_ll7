#!/usr/bin/env python3
"""Compute the pre-declared 0.2.0 RQ3 guard x escape x plant analysis (issue #10761).

Spec: docs/benchmark/release_0_2_0_rq3_controls_amendment.md,
docs/benchmark/release_0_2_0_rq3_amendment_2.md,
docs/benchmark/release_0_2_0_rq3_amendment_3.md and
configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_ablation_bindings.yaml.
Logic and tests: robot_sf/benchmark/rq3_v0_2_0_analysis.py,
tests/benchmark/test_rq3_v0_2_0_analysis.py.

The arms manifest (JSON or YAML) lists one episode JSONL per controller, plant (P0, P1) and
arm (G0E0, G0E1, G1E0, G1E1); paths are relative to the manifest. P0 arms hold no rows for
the seven cells that amendment 3 excludes (plant.P0.excluded_scenarios in the bindings):

    seeds: [<declared seed list, in its order>]   # optional; default: sorted row seeds
    arms:
      - {controller: hybrid_rule_v4_fast_progress_static_escape, plant: P1, arm: G1E1,
         episodes: runs/<arm dir>/episodes.jsonl}

The public outputs name a seed only by its index in that list. The seed values and episode ids
of the trajectory picks go to rq3_trajectory_ids.private.json in --private-dir (default: the
sibling <output-dir>_private); never publish that directory.

The analysis also needs the registered 0.0.8 reference
(configs/benchmarks/releases/benchmark_data_release_0_2_0_rq3_0_0_8_reference.yaml) and the
three packets it names; a missing or altered packet refuses the run (exit 2).

Example:
    uv run python scripts/benchmark/analyze_rq3_v0_2_0.py \
        --arms-manifest output/benchmarks/<rq3 campaign>/rq3_arms.yaml \
        --seed-set-file <private seed-set file> --expected-commit <frozen commit> \
        --output-dir output/benchmarks/<rq3 campaign>/reports/rq3_analysis

The bootstrap seed is the first entry of the named list release_eval_0_2_0 (--seed-set) in the
seed-set file (RQ3 amendment 4, #10773). The analyzer reads it there, so the value is not on
the command line; rq3_analysis.json records the label first_declared_evaluation_seed and the
list's SHA-256, and only the private file keeps the value. --bootstrap-seed passes a development
seed instead (its value is published); giving both refuses the run.

Exit codes: 0 rq3_analysis.json, rq3_summary.md and the private file written, 2 refused
(refusal.json).
"""

from __future__ import annotations

from robot_sf.benchmark.rq3_v0_2_0_analysis import main

if __name__ == "__main__":
    raise SystemExit(main())
