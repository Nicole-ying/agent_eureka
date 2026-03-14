def compute_reward(self, pos, action, state, terminated):
    import numpy as np
    # 1. Forward reward based on horizontal velocity (state[2])
    forward_reward = 200.0 * state[2]
    # 2. Hull angle penalty – stronger than before
    hull_penalty = -30.0 * abs(state[0])
    # 3. Action penalty – reduced to avoid discouraging motion
    action_penalty = -0.1 * np.sum(np.square(action))
    # 4. Termination penalty – increased to strongly discourage falling
    termination_penalty = -300.0 if terminated else 0.0
    # Total reward is the sum of components
    total_reward = forward_reward + hull_penalty + action_penalty + termination_penalty
    # Individual component dict for analysis
    components = {
        "forward_reward": forward_reward,
        "hull_penalty": hull_penalty,
        "action_penalty": action_penalty,
        "termination_penalty": termination_penalty
    }
    return total_reward, components