"""Timed phases of a search that tunes one block of parameters at a time.

A phase tunes one block for a given time. Its time is the sum of the durations of its rounds, which
every record stores, so that a resumed search continues in the right phase with the time left.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class Phase:
    """One phase of the search.

    Attributes:
        block: Name of the tuned block, see `SearchSpace.blocks`.
        seconds: Time of the phase in seconds.
    """

    block: str
    seconds: float


def alternating_phases(
    blocks: Sequence[str], minutes: Sequence[float], cycles: int
) -> tuple[Phase, ...]:
    """Phases that go through the blocks in turn, cycles times.

    Args:
        blocks: Names of the blocks in the order of one cycle.
        minutes: Time of each block's phase in minutes, in the order of blocks.
        cycles: Number of cycles.

    Returns:
        The phases in order.

    Raises:
        ValueError: If blocks and minutes differ in length.
    """
    if len(blocks) != len(minutes):
        raise ValueError(f"{len(blocks)} blocks but {len(minutes)} phase times")
    cycle = tuple(Phase(block, 60.0 * m) for block, m in zip(blocks, minutes, strict=True))
    return cycle * cycles


def next_phase(done: Sequence[tuple[int, float]], phases: Sequence[Phase]) -> int:
    """Index of the phase that the next round belongs to.

    Args:
        done: Phase index and duration in seconds of every evaluated candidate, in order. A round's
            duration is split over its candidates.
        phases: The phases of the search.

    Returns:
        The phase index, len(phases) if the search is done.
    """
    if not done:
        return 0
    phase = done[-1][0]
    elapsed = sum(seconds for index, seconds in done if index == phase)
    return phase + 1 if elapsed >= phases[phase].seconds else phase
