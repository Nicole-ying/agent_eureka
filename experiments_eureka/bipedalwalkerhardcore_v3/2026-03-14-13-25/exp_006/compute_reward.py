def compute_reward(self, pos, action, state, terminated):
    # Forward reward based on horizontal velocity (state[2])
    forward_reward = state[2] * 200.0
    # Hull angle penalty: less severe than before
    hull_penalty = -10.0 * abs(state[0])
    # Termination penalty: reduced from -300 to -100
    termination_penalty = -100.0 if terminated else 0.0
    # Combine components
    reward = forward_reward + hull_penalty + termination_penalty
    components_dict = {
        'forward_reward': forward_reward,
        'hull_penalty': hull_penalty,
        'termination_penalty': termination_penalty
    }
    return reward, components_dict