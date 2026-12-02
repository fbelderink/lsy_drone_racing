"""MPPI controller of `attitude_mppi.py` with a prismatic corridor around the path, as in MPCC++.

The corridor narrows to the gate opening at every gate and widens between them, see
`mppi/corridor.py`. Its parameters can be overridden in the race config's `[controller.corridor]`
section, see `CorridorParams`.
"""

from __future__ import annotations

from lsy_drone_racing.control.attitude_mppi import AttitudeMPPI


class AttitudeMPPICorridor(AttitudeMPPI):
    """`AttitudeMPPI` with the corridor cost."""

    use_corridor = True
