def compute_reward(self, pos, action, state, terminated):
    import numpy as np
    # State indices
    hull_angle = state[0]          # hull pitch
    right_contact = state[8]       # 0/1
    left_contact = state[13]       # 0/1
    lidar_values = state[14:24]    # 10 values [0,1]

    # 1. Forward progress reward (velocity scaled)
    forward_reward = 10.0 * state[2]  # state[2] is normalized velocity [-5,5]

    # 2. Pose stability penalty (allow slight lean)
    hull_penalty = -5.0 * abs(hull_angle)

    # 3. Energy penalty (light)
    energy_penalty = -0.002 * np.sum(np.square(action))

    # 4. Ground contact reward (encourage stepping)
    contact_reward = 0.3 * (right_contact + left_contact)

    # 5. Lidar clearance bonus/penalty
    lidar_mean = np.mean(lidar_values)
    # Bonus if path is clear, penalty if any low reading indicates obstacle
    lidar_bonus = 0.5 * lidar_mean
    lidar_penalty = -2.0 * np.sum(lidar_values < 0.3)

    # 6. Survival bonus per step
    survival_reward = 0.1

    # 7. Base total before termination
    total_reward = (
        forward_reward + hull_penalty + energy_penalty +
        contact_reward + lidar_bonus + lidar_penalty + survival_reward
    )

    # 8. Termination penalty
    if terminated:
        total_reward -= 20.0

    components = {
        "forward": forward_reward,
        "hull": hull_penalty,
        "energy": energy_penalty,
        "contact": contact_reward,
        "lidar_bonus": lidar_bonus,
        "lidar_penalty": lidar_penalty,
        "survival": survival_reward,
    }

    return total_reward, components