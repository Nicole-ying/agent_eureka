def compute_reward(self, pos, action, state, terminated):
    # 1. Forward velocity reward
    forward_vel = state[2]
    w_forward = 15.0
    forward_reward = w_forward * forward_vel

    # 2. Energy penalty (sum of squared torques)
    energy_penalty = sum(a * a for a in action)
    w_energy = 0.02
    energy_reward = -w_energy * energy_penalty

    # 3. Stability penalty – absolute hull angle
    hull_angle = abs(state[0])
    w_stability = 1.5
    stability_reward = -w_stability * hull_angle

    # 4. Hull angular velocity penalty
    hull_ang_vel = abs(state[1])
    w_hull_vel = 0.8
    hull_vel_reward = -w_hull_vel * hull_ang_vel

    # 5. Ground contact bonus (each leg touching gives 0.3)
    ground_contact = state[8] + state[13]  # 0,1,2
    w_ground = 0.3
    ground_reward = w_ground * ground_contact

    # 6. Fall penalty
    fall_penalty = -20.0 if terminated else 0.0

    # Total reward
    total_reward = (forward_reward + energy_reward + stability_reward +
                    hull_vel_reward + ground_reward + fall_penalty)

    components_dict = {
        'forward': forward_reward,
        'energy': energy_reward,
        'stability': stability_reward,
        'hull_vel': hull_vel_reward,
        'ground': ground_reward,
        'fall': fall_penalty
    }
    return total_reward, components_dict