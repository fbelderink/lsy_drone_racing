"""Interface between path planners and the MPPI contouring controller that follows their paths.

Planners return their path as a `ProgressReference` together with whether it changed, as
`SplinePlanner` does. References are immutable, so a changed path is always a new reference.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    import numpy as np
    from numpy.typing import NDArray

    from lsy_drone_racing.control.planner.reference import ProgressReference


class PathPlanner(Protocol):
    """Plans a path through the gates and updates it when new gate or obstacle poses are sensed."""

    # Whether every new path starts at the drone's current position, so a controller can restart
    # its progress at zero instead of projecting the old progress onto the new path
    starts_at_drone: bool

    def plan(self, obs: dict[str, NDArray[np.floating]]) -> tuple[ProgressReference, bool]:
        """Return the path to follow, re-planned if the observation revealed new poses.

        Args:
            obs: The current observation of the environment.

        Returns:
            The current path and whether it differs from the path of the previous call.
        """
        ...


class GatePathPlanner(PathPlanner, Protocol):
    """A `PathPlanner` whose paths pass through the gate centers, e.g. for MPCC++'s tunnel."""

    # Progress in meters of every gate crossing on the path of the last `plan` call, in the order
    # of the gate sequence, shape (n_gates,)
    gate_progress: NDArray[np.floating]
