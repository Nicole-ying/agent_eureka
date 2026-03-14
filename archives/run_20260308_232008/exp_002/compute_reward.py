def compute_reward(self, pos, action, state, terminated):
    # Component 1: Forward velocity (linear)
    forward_vel = state[2]
    w_forward = 12.0
    forward_reward = w_forward * forward_vel

    # Component 2: Forward velocity (quadratic) – encourages higher speed
    w_forward_sq = 0.5
    forward_sq_reward = w_forward_sq * (forward_vel ** 2)

    # Component 3: Energy penalty – sum of squared torques
    energy_penalty = sum(a * a for a in action)
    w_energy = 0.05
    energy_reward = -w_energy * energy_penalty

    # Component 4: Stability penalty – absolute hull angle
    hull_angle = abs(state[0])
    w_stability = 3.0
    stability_reward = -w_stability * hull_angle

    # Component 5: Small reward for staying upright
    w_standing = 1.0
    standing_reward = w_standing if hull_angle < 0.1 else 0.0

    # Total reward
    total_reward = (
        forward_reward +
        forward_sq_reward +
        energy_reward +
        stability_reward +
        standing_reward
    )

    components_dict = {
        'forward': forward_reward,
        'forward_sq': forward_sq_reward,
        'energy': energy_reward,
        'stability': stability_reward,
        'standing': standing_reward
    }
    return total_reward, components_dict