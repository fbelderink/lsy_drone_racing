"""Actor-Critic MPC (Romero et al., T-RO 2025): PPO with a differentiable MPC in the actor.

The actor maps an observation to the cost of a short-horizon MPC (`networks.CostMap`), and the MPC
(`ilqr.solve`) turns the cost into the action. The MPC is differentiated by backpropagating
through its single iLQR iteration, so the cost map is trained end to end with PPO (`ppo.PPO`).
With `--mode mlp`, a plain MLP replaces cost map and MPC (the paper's AC-MLP baseline).

Modules:
    model: `so_rpy` dynamics of the MPC, action scaling.
    ilqr: One differentiable iLQR iteration from a hover rollout.
    networks: Cost map, MLP actor and critic.
    observation: Policy observation (velocity, attitude, next two gates, nearby obstacles).
    reward: Racing reward with gate-pass, miss, crash, takeoff and climb terms.
    env: Vectorized training env on `RaceCoreEnv`'s pure JAX functions (mid-track starts,
        safety limits as crashes, idle timeout at the start, several drones per world).
    opponents: Drones flown by a fixed JAX policy or any multi-drone controller file.
    hover: Hovering opponent in the trained drone's way (placement and PD controller).
    opponent_obs: What the recurrent policy sees of the other drone, and when it is out.
    ppo: PPO in one jitted rollout-and-update function.
    ppo_recurrent: PPO on whole sequences for the policy with an opponent LSTM.
    evaluation: Lap attempts from the track's start without exploration noise.
    checkpoint: Saving and loading of trained policies.

Training and use:
    XLA_PYTHON_CLIENT_PREALLOCATE=false pixi run -e gpu python scripts/train_ac_mpc.py \
        --mode mpc --out <dir> --seed 0 --hours 5
    AC_MPC_CHECKPOINT=<dir>/best python scripts/sim.py --config real_track.toml \
        --controller attitude_ac_mpc.py

`<dir>/best` holds the policy with the best evaluation from the track's start, `<dir>` the latest
one. Results vary strongly between training seeds, so train several.

Deviations from the paper's settings: half the episodes start mid-track before a random gate, the
exploration noise has a lower bound that decreases over the budget, gradient steps that move the
policy too far are halved, and rewards are scaled by the running standard deviation of the return.
"""
