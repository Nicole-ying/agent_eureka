def compute_reward(self, pos, action, state, terminated):
    # Forward speed component (state[2] is horizontal velocity)
    forward_reward = state[2] * 100.0

    # Hull angle penalty: larger coefficient to discourage tilting
    hull_penalty = -20.0 * abs(state[0])

    # Fixed termination penalty
    termination_penalty = -100.0 if terminated else 0.0

    # Total reward is the sum of components
    total_reward = forward_reward + hull_penalty + termination_penalty

    components_dict = {
        'forward_reward': forward_reward,
        'hull_penalty': hull_penalty,
        'termination_penalty': termination_penalty
    }

    return total_reward, components_dict