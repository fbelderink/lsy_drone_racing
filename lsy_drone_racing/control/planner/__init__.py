"""High level planner: the geometric reference path through the gates.

The planner fits a smooth path through the gates and keeps it clear of the obstacles and gate
frames. It updates the path whenever the observation reveals the exact pose of a gate or obstacle.
The path has no timing: the mid level controllers decide how fast to fly along it.

- `high_level_planner`: `SplinePlanner` builds the path and updates it with the observations.
- `reference`: `ProgressReference`, the immutable path, parameterized by arc length s.
- `splines`: the quintic Hermite splines it consists of, and their derivatives in arc length.
- `strategies`: collision avoidance, which pushes colliding stretches of the path away from
  obstacles and gate frames.
"""
