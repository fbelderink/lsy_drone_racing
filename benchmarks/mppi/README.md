# MPPI benchmark

`scripts/bench_mppi.py` runs the MPPI controller (`lsy_drone_racing/control/attitude_mppi.py`)
over many seeds in parallel processes. It records the outcome of every episode (success, gate,
obstacle, ground, out of bounds, timeout, missed gate), the gates passed, the lap time and the
speed.

```bash
# 300 episodes: seeds 1-100 of level2 x 3 seeds of the sampling noise, ~7 min with 6 workers
python scripts/bench_mppi.py --variants=default --n_seeds=100 --rngs=0,1,2
# compare variants seed by seed with stored results
python scripts/bench_mppi.py --variants=no_discount --n_seeds=100 --rngs=0,1,2 --compare=default
python scripts/bench_mppi.py --show --variants=default,no_discount --compare=default
# any controller config file is a variant too, named after the file
python scripts/bench_mppi.py --variants=config/controllers/attitude_mppi_lab.toml --compare=default
```

A variant is a TOML file of MPPI parameters in [variants/](variants/), applied as overrides on top
of `config/controllers/attitude_mppi.toml`, like the `[controller.mppi]` section of a race config.
`default.toml` is empty: the controller's parameters as they are. To add a variant, add a file with
only the parameters that differ, e.g. `variants/no_discount.toml`:

```toml
[costs]
discount_tau = 0.0
```

Results are written to `benchmarks/mppi/results/<config>/<variant>.json`, with the commit they
were run on. `--config` also takes the scenarios in `config/scenarios/` (the race track with other
randomization), e.g. `--config=scenarios/ci/rand_2x.toml`; CI evaluates every scenario in
`config/scenarios/ci/`.

## Central evaluations in W&B

All evaluations, from CI and local ones, can go to one W&B project (`eval_project` in
`config/data/wandb.toml`), one run per evaluation:

```bash
# upload right after the run
python scripts/bench_mppi.py --variants=default --n_seeds=100 --upload
# upload stored results; results of older versions record no commit, give it explicitly
python scripts/upload_eval.py benchmarks/mppi/results/real_track_shorter/default.json
python scripts/upload_eval.py <results.json> --commit=abc1234 --branch=dev
```

Each run holds the race config, variant, params, seeds and rngs, the branch and commit, whether
the code had uncommitted changes (`dirty`) and where it ran (`source`: `ci` or `local`), the success
count, rate and lap times, and the full results as `results.json`. The same evaluation (commit,
config, variant, params, episodes) always gets the same run, so evaluating it again overwrites it:
the runs table holds the latest result of every evaluation. Runs with uncommitted changes are
always new runs. Filter the table by `config` and `n_seeds` to compare evaluations on the same
episodes, and by `branch` for the state of a branch.

Uploading needs `wandb login` or `WANDB_API_KEY` (in CI, the repository secret). Run it in a
committed state to make the result reproducible.

**Noise floor:** about ±2 successes per 100 episodes. Compare variants on the same seeds; the
paired comparison (`--compare`) reports the time difference on episodes that both variants finish,
and which episodes were gained or lost.

**Machine:** use at most 6 workers. Each worker holds a jitted controller, and the harness waits
before an episode while less than 4 GB of memory are free. Stop a run by killing its process group,
not only the parent.

## Defaults and their effect (300 episodes, level2)

| | success | mean lap time |
|---|---|---|
| before | 281/300 (93.7 %) | 6.16 s |
| now | 285/300 (95.0 %) | 5.63 s |

What the defaults consist of:
- **Faster speed profile:** lateral acceleration 7 m/s² instead of 5, acceleration and braking
  10 m/s² instead of 8 and 7. This gives most of the lap-time gain. Above a lateral limit of ~9
  the drone misses gates: the profile then asks for faster changes of the thrust direction
  (~1,500 °/s) than the drone can make (~500 °/s).
- **Exact discretization of the model:** attitude and thrust are solved exactly over each step;
  the old Euler steps were inaccurate for the springy attitude response. +6 successes.
- **Disturbance estimate on z:** corrects the height offset of drones lighter or heavier than the
  model. +4 successes. On x and y it only adds noise.
- **Discounted running costs** (`discount_tau` 0.3 s): costs further ahead in the horizon weigh
  less, so the spread of far rollouts does not drown the near-term costs.
- **Nominal and hover samples** are always among the samples (neutral to +2).
