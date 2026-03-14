from typing import Optional

from gymnasium.envs.classic_control.cartpole import CartPoleEnv


class CartPoleEurekaEnv(CartPoleEnv):
    def __init__(self, render_mode: Optional[str] = None):
        super().__init__(render_mode=render_mode)

    def step(self, action):
        state, _, terminated, truncated, _ = super().step(action)
        reward, reward_components = self.compute_reward(state, action, terminated or truncated)
        if not isinstance(reward_components, dict):
            reward_components = {}

        reward_components["fitness_score"] = self.compute_fitness_score(state, action, terminated, truncated)
        return state, reward, terminated, truncated, reward_components

    def compute_fitness_score(self, state, action, terminated, truncated):
        return 1.0

    def compute_reward(self, state, action, terminated):
        return 1.0, {"survival": 1.0}