def compute_reward(self, pos, action, state, terminated):
    # Component 1: Forward velocity (state[2])
    forward_vel = state[2]
    # Scale to give ~50 reward per step at max velocity
    w_forward = 10.0
    forward_reward = w_forward * forward_vel

    # Component 2: Energy penalty – sum of squared torques
    # This keeps actions moderate
    energy_penalty = sum(a * a for a in action)
    w_energy = 0.1
    energy_reward = -w_energy * energy_penalty

    # Component 3: Stability penalty – absolute hull angle
    hull_angle = abs(state[0])
    w_stability = 5.0
    stability_reward = -w_stability * hull_angle

    # Total reward is the sum of weighted components
    total_reward = forward_reward + energy_reward + stability_reward

    # Return reward and component dictionary for analysis
    components_dict = {
        'forward': forward_reward,
        'energy': energy_reward,
        'stability': stability_reward
    }
    return total_reward, components_dict