def compute_reward(self, pos, action, state, terminated):
    # Forward speed reward
    forward_reward = 200.0 * state[2] * 0.8  # reduce weight from 100 to 80 effectively

    # Hull tilt penalty: stronger to discourage large tilts
    hull_angle = abs(state[0])
    hull_penalty = -50.0 * (hull_angle / (math.pi / 2))  # -50 at max tilt

    # Termination penalty (fixed)
    termination_penalty = -100.0 if terminated else 0.0

    # Total reward
    total_reward = forward_reward + hull_penalty + termination_penalty

    # Components dict for analysis
    components = {
        'forward_reward': forward_reward,
        'hull_penalty': hull_penalty,
        'termination_penalty': termination_penalty
    }
    return total_reward, components