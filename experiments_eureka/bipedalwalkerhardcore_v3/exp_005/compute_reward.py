def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward (strongly scaled)
    forward_reward = 50.0 * state[2]
    # 2. Survival bonus (reduced to emphasize forward motion)
    survival_bonus = 0.5 if not terminated else 0.0
    # 3. Hull angle penalty (moderate)
    hull_angle_penalty = -5.0 * abs(state[0])
    # 4. Joint velocity penalty (small)
    joint_vel_penalty = -0.02 * (abs(state[5]) + abs(state[7]) + abs(state[10]) + abs(state[12]))
    # 5. Lidar reward (light encouragement to stay clear of immediate obstacles)
    lidar_values = state[14:24]
    lidar_avg = sum(lidar_values) / len(lidar_values)
    lidar_reward = 2.0 * lidar_avg
    # 6. Step‑over incentive when obstacle detected
    step_over_reward = 0.0
    if lidar_avg < 0.5:
        knee_angles = [abs(state[6]), abs(state[11])]
        max_knee = max(knee_angles)
        step_over_reward = 5.0 * max_knee
    # 7. Fall penalty (large to discourage falling)
    fall_penalty = -100.0 if terminated else 0.0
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