def compute_reward(self, pos, action, state, terminated):
    # Components
    # 1. Forward progress reward (state[2] is normalized horizontal velocity)
    forward_reward = state[2]  # value in [-5,5]

    # 2. Energy penalty: sum of absolute action torques (scaled to [0,1])
    energy_penalty = 0.1 * sum(abs(a) for a in action)  # 0.1 weight

    # 3. Stability penalty: deviation from upright hull angle (state[0])
    hull_angle = state[0]
    stability_penalty = 0.5 * abs(hull_angle)  # 0.5 weight

    # 4. Ground contact bonus: encourage legs on ground (state[8], state[13])
    ground_bonus = 0.05 * (state[8] + state[13])

    # Combine
    total_reward = forward_reward - energy_penalty - stability_penalty + ground_bonus

    # Components dict for analysis
    components_dict = {
        'forward': forward_reward,
        'energy': -energy_penalty,
        'stability': -stability_penalty,
        'ground': ground_bonus
    }
    return total_reward, components_dict