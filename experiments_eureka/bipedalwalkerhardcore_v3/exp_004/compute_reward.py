def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward (velocity scaled)
    forward_reward = 20.0 * state[2]
    # 2. Survival bonus
    survival_bonus = 1.0 if not terminated else 0.0
    # 3. Hull angle penalty (less harsh)
    hull_angle_penalty = -2.0 * abs(state[0])
    # 4. Joint velocity penalty (smaller)
    hip_vel_right = abs(state[5])
    knee_vel_right = abs(state[7])
    hip_vel_left = abs(state[10])
    knee_vel_left = abs(state[12])
    joint_vel_penalty = -0.01 * (hip_vel_right + knee_vel_right + hip_vel_left + knee_vel_left)
    # 5. Lidar reward: encourage high readings
    lidar_values = state[14:24]
    lidar_avg = sum(lidar_values) / len(lidar_values)
    lidar_reward = 5.0 * lidar_avg
    # 6. Step-over incentive: if obstacle ahead (avg lidar < 0.5), reward high knee angles
    step_over_reward = 0.0
    if lidar_avg < 0.5:
        knee_angles = [abs(state[6]), abs(state[11])]
        max_knee = max(knee_angles)
        step_over_reward = 3.0 * max_knee
    # 7. Fall penalty
    fall_penalty = -50.0 if terminated else 0.0
    # Total reward
    total_reward = (forward_reward + survival_bonus + hull_angle_penalty +
                    joint_vel_penalty + lidar_reward + step_over_reward + fall_penalty)
    components_dict = {
        'forward': forward_reward,
        'survival': survival_bonus,
        'hull_angle': hull_angle_penalty,
        'joint_velocity': joint_vel_penalty,
        'lidar': lidar_reward,
        'step_over': step_over_reward,
        'fall': fall_penalty
    }
    return total_reward, components_dict