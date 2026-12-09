"""Actor-Critic MPC (Romero et al., T-RO 2025): PPO with a differentiable MPC in the actor.

The actor maps an observation to the cost of a short-horizon MPC (`networks.CostMap`), and the MPC
(`ilqr.solve`) turns the cost into the action. The MPC is differentiated by backpropagating
through its single iLQR iteration, so the cost map is trained end to end with PPO (`ppo.PPO`).
"""
