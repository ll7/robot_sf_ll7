"""Record training layout seed use inside the worker that resets the robot."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import gymnasium as gym

from robot_sf.training.layout_seed_journal import (
    refuse_explicit_layout_seed,
    require_training_layout_seed,
)

if TYPE_CHECKING:
    from robot_sf.training.layout_seed_journal import LayoutDraw, WorkerLayoutJournal


class EpisodeSeedReceiptEnv(gym.Wrapper):
    """Apply one reserved layout seed per episode and record successful resets."""

    def __init__(
        self,
        env: gym.Env,
        journal: WorkerLayoutJournal,
        scenario: str,
        first: LayoutDraw,
    ) -> None:
        """Keep the construction reservation for the first reset of this environment."""
        super().__init__(env)
        self._journal = journal
        self._scenario = scenario
        self._first: LayoutDraw | None = first

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        """Reset the robot with the worker's next reservation and record the receipt.

        Returns:
            The simulator's reset observation and info.
        """
        refuse_explicit_layout_seed(seed)
        draw = self._first or self._journal.reserve(self._scenario)
        self._first = None
        result = self.env.reset(seed=require_training_layout_seed(draw.seed), options=options)
        self._journal.record_reset(draw)
        return result
