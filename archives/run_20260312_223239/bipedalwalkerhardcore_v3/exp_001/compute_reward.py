def compute_reward(self, pos, action, state, terminated):
    # Extract state components
    hull_angle = state[0]
    horiz_vel = state[2]
    right_knee = state[6]
    left_knee = state[11]
    right_contact = state[8]
    left_contact = state[13]
    lidar_values = state[14:24]

    # Component weights
    w_forward = 10.0
    w_hull = 5.0
    w_contact = 0.5
    w_lift = 0.2
    w_lidar = 0.1

    # Forward reward (positive if moving right)
    forward_reward = w_forward * horiz_vel

    # Hull angle penalty (absolute value)
    hull_reward = -w_hull * abs(hull_angle)

    # Ground contact reward
    contact_reward = w_contact * (right_contact + left_contact)

    # Leg lift reward – encourage positive knee angles (i.e., lifted)
    lift_reward = w_lift * (max(0.0, right_knee) + max(0.0, left_knee))

    # Lidar reward – higher values mean no obstacle ahead
    lidar_reward = w_lidar * sum(lidar_values)

    # Sum components
    total_reward = forward_reward + hull_reward + contact_reward + lift_reward + lidar_reward

    # Apply termination penalty
    if terminated:
        total_reward -= 100.0

    # Component dictionary for diagnostics
    components = {
        "forward": forward_reward,
        "hull": hull_reward,
        "contact": contact_reward,
        "lift": lift_reward,
        "lidar": lidar_reward
    }

    return total_reward, components