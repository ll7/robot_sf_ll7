"""Opt-in brake request after the planner exhausts its admissible commands."""

from __future__ import annotations

from dataclasses import dataclass, field

LEAST_SHORTFALL = "least_shortfall"


def validate_emergency_choice(choice: str) -> None:
    """Reject misspellings instead of silently running the reference condition."""
    if choice not in (LEAST_SHORTFALL, "brake"):
        raise ValueError("emergency_choice must be least_shortfall or brake")


@dataclass
class EmergencyBrake:
    """Record one-based command steps, including ordinary decisions in the numbering."""

    step: int = 0
    acted_steps: list[int] = field(default_factory=list)
    changed_steps: list[int] = field(default_factory=list)

    def apply(self, ordinary: tuple[float, float]) -> tuple[float, float]:
        """Return a zero request and compare it with the original same-state winner."""
        self.acted_steps.append(self.step)
        if ordinary != (0.0, 0.0):
            self.changed_steps.append(self.step)
        return 0.0, 0.0

    def snapshot(self) -> dict[str, object]:
        """Return a detached episode record for planner_runtime."""
        return {
            "choice": "brake",
            "acted_steps": self.acted_steps.copy(),
            "changed_steps": self.changed_steps.copy(),
        }
