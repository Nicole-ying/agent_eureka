def compute_reward(self, pos, action, state, terminated):
    # Component 1: Forward progress reward based on horizontal velocity
    forward_reward = 200.0 * state[2]

    # Component 2: Hull angle penalty (absolute value of hull angle)
    hull_penalty = -10.0 * abs(state[0])

    # Component 3: Termination penalty to discourage falling
    termination_penalty = -100.0 if terminated else 0.0

    # Component 4: Small action penalty to discourage excessive torque
    action_penalty = -0.5 * np.sum(np.square(action))

    # Total reward is linear combination of components
    total_reward = forward_reward + hull_penalty + termination_penalty + action_penalty

    # Dictionary of weighted component values for analysis
    components = {
        'forward': forward_reward,
        'hull': hull_penalty,
        'termination': termination_penalty,
        'action': action_penalty
    }

    return total_reward, components