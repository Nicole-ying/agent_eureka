def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward – heavily weighted to encourage speed
    forward_reward = 100.0 * state[2]  # state[2] is horizontal velocity (normalized -5 to 5)

    # 2. Survival bonus – small to keep the agent alive
    survival_bonus = 1.0

    # 3. Small penalty for very low velocity to discourage standing still
    velocity_penalty = -1.0 if state[2] < 0.05 else 0.0

    # 4. Hull tilt penalty – keep robot upright
    hull_angle = abs(state[0])
    hull_penalty = -10.0 * hull_angle

    # 5. Step‑over incentive when an obstacle is near
    lidar_values = state[14:24]
    step_over_reward = 0.0
    if min(lidar_values) < 0.5:
        # use knee angles to reward lifting
        knee_angles = [abs(state[6]), abs(state[11])]
        max_knee = max(knee_angles)
        if max_knee > 0.2:
            step_over_reward = 20.0 * max_knee

    # 6. Action (torque) energy penalty – very small
    action_penalty = -0.001 * sum(abs(a) for a in action)

    # 7. Fall penalty – large to strongly discourage crashes
    fall_penalty = -200.0 if terminated else 0.0

    # Total reward is a linear combination of the components
    total_reward = (
        forward_reward + survival_bonus + velocity_penalty + hull_penalty +
        step_over_reward + action_penalty + fall_penalty
    )

    components_dict = {
        'forward': forward_reward,
        'survival': survival_bonus,
        'velocity_penalty': velocity_penalty,
        'hull': hull_penalty,
        'step_over': step_over_reward,
        'action': action_penalty,
        'fall': fall_penalty
    }
    return total_reward, components_dict