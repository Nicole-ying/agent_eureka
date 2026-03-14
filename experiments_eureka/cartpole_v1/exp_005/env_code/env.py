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
        # Unpack state
        pos, vel, angle, ang_vel = state
        # Define max ranges for normalization
        max_pos = 2.4
        max_angle = 0.418

        # Positive reward for being close to center
        pos_reward = 1.0 - abs(pos) / max_pos
        if pos_reward < 0:
            pos_reward = 0.0

        # Positive reward for being close to upright
        angle_reward = 1.0 - abs(angle) / max_angle
        if angle_reward < 0:
            angle_reward = 0.0

        # Stronger penalty for high angular velocity
        ang_vel_reward = -0.5 * abs(ang_vel)

        # Survival reward (slightly boosted)
        survival = 1.0 if not terminated else 0.0

        # Penalty if the episode terminates
        term_penalty = -5.0 if terminated else 0.0

        # Total reward
        total_reward = pos_reward + angle_reward + ang_vel_reward + survival + term_penalty

        # Component dict for diagnostics
        components_dict = {
            'pos': pos_reward,
            'angle': angle_reward,
            'ang_vel': ang_vel_reward,
            'survival': survival,
            'term_penalty': term_penalty
        }
        return total_reward, components_dict