def compute_reward(self, pos, action, state, terminated):
    # Component 1: forward progress (state[2] is normalized horizontal velocity)
    forward_reward = 100.0 * state[2]
    # Component 2: hull angle penalty to keep upright
    hull_penalty = -50.0 * abs(state[0])
    # Component 3: vertical velocity penalty to discourage jumps/rolls
    vert_penalty = -10.0 * abs(state[3])
    # Component 4: leg contact penalty – both legs off ground
    if state[8] == 0 and state[13] == 0:
        contact_penalty = -5.0
    else:
        contact_penalty = 0.0
    # Component 5: action cost to discourage excessive torque
    action_penalty = -0.01 * sum(abs(a) for a in action)
    # Component 6: termination penalty for falling before reaching far enough
    if terminated and pos[0] < 10:
        term_penalty = -20.0
    else:
        term_penalty = 0.0
    # Total reward
    total_reward = (forward_reward + hull_penalty + vert_penalty +
                    contact_penalty + action_penalty + term_penalty)
    # Return total and a dictionary of weighted components
    components = {
        'forward': forward_reward,
        'hull_penalty': hull_penalty,
        'vert_penalty': vert_penalty,
        'contact_penalty': contact_penalty,
        'action_penalty': action_penalty,
        'term_penalty': term_penalty
    }
    return total_reward, components