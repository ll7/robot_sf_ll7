"""Central constants for the Social Navigation Benchmark.

This module consolidates version identifiers and physical / geometric
thresholds so they are defined once and imported everywhere else. All
public constants are part of the *contract* between episode JSONL
records, aggregation, and downstream tooling (figures, SNQI, tables).

Rules:
- Never change a value silently; bump version or add a new constant.
- Expose stable names; avoid re-exporting from other modules to keep import graph simple.
- Document rationale briefly next to each value (source: design spec / research.md).
"""

from __future__ import annotations

# --- Schema / artifact versions ---
# Episode JSON lines schema version (frozen once published). Bump ONLY when
# backward-incompatible structural changes are introduced.
EPISODE_SCHEMA_VERSION: str = "v1"

# --- Distance thresholds (meters) ---
# Current implementation: aligned with existing tests and historical behavior.
# - Pedestrian collision / near-miss benchmark safety metrics use surface
#   clearance; see robot_sf.benchmark.thresholds.default_threshold_profile().
# - COLLISION_DIST remains the center-distance threshold for wall/agent
#   collision predicates and legacy geometric diagnostics.
# - NEAR_MISS_DIST is the upper threshold for clearance-based pedestrian
#   near-misses and legacy center-distance diagnostics.
#
# NOTE: Research.md suggested 0.35m collision / 0.60m near-miss thresholds
# but reverting to 0.25/0.50 for test compatibility. Consider gradual migration
# with new test fixtures for research-aligned values.
COLLISION_DIST: float = 0.25
NEAR_MISS_DIST: float = 0.50

# D-055 geometric standstill and short-path curvature normalization (meters).
CURVATURE_MIN_DISPLACEMENT_M: float = 1e-3
CURVATURE_LENGTH_FLOOR_M: float = 1.0
# Issue #10675: signed plant speed below -REVERSE_SPEED_EPS_M_S counts as driving
# backwards. A numerical zero, not a behavioural threshold: the plant clips the
# speed floor exactly, so a forward-only plant never records a negative value.
REVERSE_SPEED_EPS_M_S: float = 1e-6

# --- Force thresholds ---
# Comfort force threshold: social-force magnitude above which interaction is
# considered discomfort / high-exposure. Chosen empirically; see research.md.
COMFORT_FORCE_THRESHOLD: float = 2.0

__all__ = [
    "COLLISION_DIST",
    "COMFORT_FORCE_THRESHOLD",
    "CURVATURE_LENGTH_FLOOR_M",
    "CURVATURE_MIN_DISPLACEMENT_M",
    "EPISODE_SCHEMA_VERSION",
    "NEAR_MISS_DIST",
    "REVERSE_SPEED_EPS_M_S",
]
