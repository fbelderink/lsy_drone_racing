"""RL policy as prior of MPPI's feedback sampling: a path-conditioned racer trained with PPO in JAX.

In feedback sampling, every MPPI rollout runs a tracking controller at every sub-step and MPPI
samples offsets around it. This package trains a policy for that slot: given the drone state and
the path ahead, it outputs an attitude command, flying the path as fast as the dynamics allow.

The policy is trained on the paths of our planner on randomized instances of the race track. They
are generated once, outside the training loop, as a pool that the training environment draws an
episode's path from at reset:

- `generate_paths`: runs the race env's track randomization and our `SplinePlanner`, and stores the
  paths, sampled by arc length, as the pool.
- `paths`: loads the pool onto the device and draws paths, start points and path windows from it,
  inside jitted code.
"""
