def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward – weighted to encourage speed but not too high
    forward_reward = 20.0 * state[2]  # state[2] is horizontal velocity (normalized -5 to 5)

    # 2. Survival bonus – keep agent alive
    survival_bonus = 1.0

    # 3. Hull tilt penalty – moderate to allow normal gait
    hull_angle = abs(state[0])
    hull_penalty = -2.0 * hull_angle

    # 4. Step‑over incentive when an obstacle is near
    lidar_values = state[14:24]
    step_over_reward = 0.0
    if min(lidar_values) < 0.3:
        # reward lifting via knee angles
        knee_angles = [abs(state[6]), abs(state[11])]
        max_knee = max(knee_angles)
        step_over_reward = 15.0 * max_knee

    # 5. Action (torque) energy penalty – small
    action_penalty = -0.001 * sum(abs(a) for a in action)

    # 6. Fall penalty – still large but less extreme
    fall_penalty = -100.0 if terminated else 0.0

    # Total reward is a linear combination of the components
    total_reward = (
        forward_reward + survival_bonus + hull_penalty +
        step_over_reward + action_penalty + fall_penalty
    )

    components_dict = {
        'forward': forward_reward,
        'survival': survival_bonus,
        'hull': hull_penalty,
        'step_over': step_over_reward,
        'action': action_penalty,
        'fall': fall_penalty
    }
    return total_reward, components_dict