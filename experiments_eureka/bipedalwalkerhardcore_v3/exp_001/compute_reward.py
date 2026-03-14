def compute_reward(self, pos, action, state, terminated):
    # Component 1: forward progress (horizontal velocity)
    forward_reward = state[2]

    # Component 2: hull angle penalty (prevent tipping)
    hull_angle_penalty = -5.0 * abs(state[0])

    # Component 3: joint velocity penalty (smooth motion)
    hip_vel_right = abs(state[5])
    knee_vel_right = abs(state[7])
    hip_vel_left = abs(state[10])
    knee_vel_left = abs(state[12])
    joint_vel_penalty = -0.1 * (hip_vel_right + knee_vel_right + hip_vel_left + knee_vel_left)

    # Component 4: lidar penalty (avoid obstacles)
    lidar_values = state[14:24]
    # penalize low lidar readings (obstacle ahead)
    lidar_penalty = -3.0 * sum([1.0 - lv for lv in lidar_values])

    # Component 5: fall penalty
    fall_penalty = -100.0 if terminated else 0.0

    # Total reward
    total_reward = (forward_reward + hull_angle_penalty + joint_vel_penalty +
                    lidar_penalty + fall_penalty)

    # Components dictionary for analysis
    components_dict = {
        'forward': forward_reward,
        'hull_angle': hull_angle_penalty,
        'joint_velocity': joint_vel_penalty,
        'lidar': lidar_penalty,
        'fall': fall_penalty
    }
    return total_reward, components_dict