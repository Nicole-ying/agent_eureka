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

# ============================================================
# LLM Generated compute_reward Method
# ============================================================

    def compute_reward(self, state, action, terminated):
        # Extract state components
        pos = state[0]
        vel = state[1]
        angle = state[2]
        ang_vel = state[3]

        # Define component weights
        w_pos = 0.5
        w_angle = 2.0
        w_ang_vel = 1.0

        # Compute individual rewards
        pos_reward = -abs(pos) * w_pos
        angle_reward = -abs(angle) * w_angle
        ang_vel_reward = -abs(ang_vel) * w_ang_vel
        survival = 1.0 if not terminated else 0.0

        # Total reward is linear combination
        total_reward = pos_reward + angle_reward + ang_vel_reward + survival

        # Return reward and component dictionary
        components_dict = {
            'pos': pos_reward,
            'angle': angle_reward,
            'ang_vel': ang_vel_reward,
            'survival': survival
        }
        return total_reward, components_dict