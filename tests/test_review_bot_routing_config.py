"""Regression checks for the external review-bot configuration."""

from pathlib import Path

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
HIGH_RISK_PATH_FILTERS = [
    "robot_sf/**",
    "fast-pysf/**",
    "scripts/**",
    "tests/**",
    ".github/workflows/**",
]


def test_coderabbit_reviews_only_on_request_and_only_high_risk_paths() -> None:
    """Keep CodeRabbit's filters and label gate fail-closed."""
    config = yaml.safe_load((REPOSITORY_ROOT / ".coderabbit.yaml").read_text())

    assert config["reviews"]["path_filters"] == HIGH_RISK_PATH_FILTERS
    assert config["reviews"]["auto_review"] == {
        "enabled": False,
        "labels": ["review-bot"],
    }
