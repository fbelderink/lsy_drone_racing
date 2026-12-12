import pytest

from lsy_drone_racing.tuning.schedule import Phase, alternating_phases, next_phase

PHASES = alternating_phases(("cost", "sampling"), (60, 30), cycles=2)


@pytest.mark.unit
def test_alternating_phases_go_through_the_blocks_in_turn():
    assert PHASES == (
        Phase("cost", 3600.0),
        Phase("sampling", 1800.0),
        Phase("cost", 3600.0),
        Phase("sampling", 1800.0),
    )
    with pytest.raises(ValueError, match="phase times"):
        alternating_phases(("cost", "sampling"), (60,), cycles=1)


@pytest.mark.unit
def test_next_phase_follows_the_time_spent_in_the_current_phase():
    assert next_phase([], PHASES) == 0
    assert next_phase([(0, 1000.0), (0, 1000.0)], PHASES) == 0
    assert next_phase([(0, 2000.0), (0, 1600.0)], PHASES) == 1
    # Time of earlier phases does not count for the current one
    assert next_phase([(0, 3600.0), (1, 1000.0)], PHASES) == 1
    assert next_phase([(0, 3600.0), (1, 1000.0), (1, 800.0)], PHASES) == 2


@pytest.mark.unit
def test_next_phase_is_past_the_end_after_the_last_phase():
    done = [(0, 3600.0), (1, 1800.0), (2, 3600.0), (3, 1800.0)]
    assert next_phase(done, PHASES) == len(PHASES)
