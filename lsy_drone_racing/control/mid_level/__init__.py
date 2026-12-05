"""Mid level controllers: between the high level planner and the low level controllers.

The high level planner gives a geometric reference path through the gates. The modules here track
the drone's progress on it and decide how fast to fly along it:

- `path_tracker`: `PathTracker` follows the progress on the path and provides the window of the
  path around it. It is all a contouring controller such as MPPI needs, which chooses the speed
  itself.
- `mlc`: `MidLevelController`, the interface for low level controllers that track a timed reference
  trajectory. Subclasses define the speed profile along the path.
- `curvature_mlc`: `CurvatureMidLevelController`, a speed profile from curvature and acceleration
  limits applied separately.
- `toppra_mlc`: `TOPPRAMidLevelController`, the time-optimal speed profile under thrust and tilt
  limits, computed with TOPP-RA.
"""
