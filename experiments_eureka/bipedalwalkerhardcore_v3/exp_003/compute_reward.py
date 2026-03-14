def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward (velocity scaled)
    forward_reward = 10.0 * state[2]

    # 2. Survival bonus (encourage staying alive)
    survival_bonus = 1.0 if not terminated else 0.0

    # 3. Hull angle penalty (prevent tipping)
    hull_angle_penalty = -5.0 * abs(state[0])

    # 4. Joint velocity penalty (smooth motion)
    hip_vel_right = abs(state[5])
    knee_vel_right = abs(state[7])
    hip_vel_left = abs(state[10])
    knee_vel_left = abs(state[12])
    joint_vel_penalty = -0.05 * (hip_vel_right + knee_vel_right + hip_vel_left + knee_vel_left)

    # 5. Lidar penalty (avoid obstacles)
    lidar_values = state[14:24]
    lidar_penalty = -2.0 * sum([1.0 - lv for lv in lidar_values])

    # 6. Fall penalty
    fall_penalty = -100.0 if terminated else 0.0

    # Total reward
    total_reward = (forward_reward + survival_bonus + hull_angle_penalty +
                    joint_vel_penalty + lidar_penalty + fall_penalty)

    # Components dictionary for analysis
    components_dict = {
        'forward': forward_reward,
        'survival': survival_bonus,
        'hull_angle': hull_angle_penalty,
        'joint_velocity': joint_vel_penalty,
        'lidar': lidar_penalty,
        'fall': fall_penalty
    }
    return total_reward, components_dict