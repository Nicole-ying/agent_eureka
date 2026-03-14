def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward (velocity based)
    forward_reward = 20.0 * state[2]

    # 2. Survival bonus per step
    survival_bonus = 1.0

    # 3. Hull angle reward / penalty
    hull_angle = abs(state[0])
    if hull_angle < 0.1:
        hull_angle_reward = 5.0  # small reward for staying upright
    else:
        hull_angle_reward = -5.0 * hull_angle

    # 4. Joint velocity penalty
    joint_vel_penalty = -0.01 * (abs(state[5]) + abs(state[7]) + abs(state[10]) + abs(state[12]))

    # 5. Action (torque) energy penalty
    action_penalty = -0.01 * sum(abs(a) for a in action)

    # 6. Lidar penalty for too close obstacles
    lidar_values = state[14:24]
    lidar_penalty = -2.0 if min(lidar_values) < 0.3 else 0.0

    # 7. Step‑over incentive when obstacle detected
    step_over_reward = 0.0
    if min(lidar_values) < 0.5:
        knee_angles = [abs(state[6]), abs(state[11])]
        max_knee = max(knee_angles)
        if max_knee > 0.3:
            step_over_reward = 5.0 * max_knee

    # 8. Fall penalty
    fall_penalty = -200.0 if terminated else 0.0

    # Total reward
    total_reward = (
        forward_reward + survival_bonus + hull_angle_reward +
        joint_vel_penalty + action_penalty + lidar_penalty +
        step_over_reward + fall_penalty
    )

    components_dict = {
        'forward': forward_reward,
        'survival': survival_bonus,
        'hull_angle': hull_angle_reward,
        'joint_velocity': joint_vel_penalty,
        'action': action_penalty,
        'lidar': lidar_penalty,
        'step_over': step_over_reward,
        'fall': fall_penalty
    }

    return total_reward, components_dict