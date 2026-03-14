def compute_reward(self, pos, action, state, terminated):
    # Component 1: Forward velocity (state[2])
    forward_vel = state[2]
    w_forward = 15.0
    forward_reward = w_forward * forward_vel

    # Component 2: Energy penalty – sum of squared torques
    energy_penalty = sum(a * a for a in action)
    w_energy = 0.1
    energy_reward = -w_energy * energy_penalty

    # Component 3: Stability penalty – absolute hull angle
    hull_angle = abs(state[0])
    w_stability = 5.0
    stability_reward = -w_stability * hull_angle

    # Component 4: Hull angular velocity penalty
    hull_ang_vel = abs(state[1])
    w_hull_vel = 2.0
    hull_vel_reward = -w_hull_vel * hull_ang_vel

    # Total reward is the sum of weighted components
    total_reward = forward_reward + energy_reward + stability_reward + hull_vel_reward

    # Return reward and component dictionary for analysis
    components_dict = {
        'forward': forward_reward,
        'energy': energy_reward,
        'stability': stability_reward,
        'hull_vel': hull_vel_reward
    }
    return total_reward, components_dict