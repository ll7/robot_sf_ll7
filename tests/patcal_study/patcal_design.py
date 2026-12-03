"""PATCAL settings and stable harness provenance."""

DEVELOPMENT_BASE = "3db9299afadd314b732a23fb126080bd91455f24"
HARNESS_COMMIT = "b5f454ea6f59eebf17c5b66c57d6ea14b57803b8"

SWEEPS = {
    "baseline": [{}],
    "speed": [{"mean": value} for value in (0.90, 1.15, 1.34, 1.55)],
    "spread": [{"std": value} for value in (0.13, 0.26)],
    "relaxation": [{"tau": value} for value in (0.25, 0.75, 1.0)],
    "strength": [{"social_factor": value} for value in (2.55, 7.65, 10.2)],
    "range": [{"gamma": value} for value in (0.20, 0.50, 0.70)],
    "radius": [{"radius": value} for value in (0.20, 0.25, 0.30)],
    "anisotropy": [
        {"kernel": "wrapped_v2"},
        {"angular_n": 1},
        {"angular_n": 4},
        {"relative_velocity_weight": 1.0},
    ],
    "wall": [
        {"wall_factor": 5.0},
        {"wall_factor": 20.0},
        {"wall_law": "surface_distance_unit_normal_v2"},
        {"wall_law": "body_edge_exponential_v3"},
    ],
    "integration": [{"dt": 0.05}, {"dt": 0.025}],
    "cap": [{"cap_multiplier": 1.3}, {"cap_multiplier": 1.6}],
}
