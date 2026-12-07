import numpy as np
import pytest

from lsy_drone_racing.tuning.episode import outside_limits

LOW = [-2.5, -1.75, -0.001]
HIGH = [2.5, 1.75, 2.0]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pos", "outside"),
    [
        ([0.0, 0.0, 1.0], False),
        ([2.6, 0.0, 1.0], True),
        ([0.0, -1.8, 1.0], True),
        ([0.0, 0.0, 2.1], True),
        ([0.0, 0.0, -0.002], False),  # On the floor at the start
        ([-1.0, -1.0, -1.0], False),  # A disabled drone, which ended the episode already
    ],
)
def test_outside_limits(pos: list[float], outside: bool):
    assert outside_limits(np.array(pos), LOW, HIGH) == outside
