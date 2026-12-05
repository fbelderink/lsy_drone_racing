"""Shared building blocks of the planners and controllers.

- `types`: types used across the controllers: the observation, trajectories, commands, and the
  protocols of the MPPI's sample, cost and rollout functions.
- `utils`: helpers such as the gate poses in the order they are passed, and the collision sizes of
  the drone, the obstacles and the gate frames, read from the MuJoCo models.
"""
