def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward (velocity based)
    forward_reward = 50.0 * state[2]  # state[2] is horizontal velocity

    # 2. Survival bonus per step
    survival_bonus = 1.0

    # 3. Low‑velocity penalty to avoid standing still
    if state[2] < 0.05:
        velocity_penalty = -1.0
    else:
        velocity_penalty = 0.0

    # 4. Hull angle reward / penalty (mild)
    hull_angle = abs(state[0])
    if hull_angle < 0.1:
        hull_reward = 1.0  # small reward for upright
    else:
        hull_reward = -5.0 * hull_angle  # moderate penalty for tilt

    # 5. Joint velocity penalty (small)
    joint_vel_penalty = -0.001 * (abs(state[5]) + abs(state[7]) + abs(state[10]) + abs(state[12]))

    # 6. Action (torque) energy penalty (small)
    action_penalty = -0.001 * sum(abs(a) for a in action)

    # 7. Lidar penalty for very close obstacles
    lidar_values = state[14:24]
    lidar_penalty = -2.0 if min(lidar_values) < 0.3 else 0.0

    # 8. Step‑over incentive when obstacle detected
    step_over_reward = 0.0
    if min(lidar_values) < 0.5:
        knee_angles = [abs(state[6]), abs(state[11])]
        max_knee = max(knee_angles)
        if max_knee > 0.2:
            step_over_reward = 10.0 * max_knee

    # 9. Fall penalty (reduced from 200)
    fall_penalty = -50.0 if terminated else 0.0

    # Total reward
    total_reward = (
        forward_reward + survival_bonus + velocity_penalty + hull_reward +
        joint_vel_penalty + action_penalty + lidar_penalty + step_over_reward +
        fall_penalty
    )

    components_dict = {
        'forward': forward_reward,
        'survival': survival_bonus,
        'velocity_penalty': velocity_penalty,
        'hull': hull_reward,
        'joint_velocity': joint_vel_penalty,
        'action': action_penalty,
        'lidar': lidar_penalty,
        'step_over': step_over_reward,
        'fall': fall_penalty
    }
    return total_reward, components_dict