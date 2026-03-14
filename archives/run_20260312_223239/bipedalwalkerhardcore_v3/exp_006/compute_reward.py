def compute_reward(self, pos, action, state, terminated):
    import numpy as np
    # Extract state components
    hull_angle = state[0]
    right_contact = state[8]
    left_contact = state[13]
    lidar_values = state[14:24]
    # Forward velocity reward (state[2] is normalized [-5,5])
    forward_reward = 30.0 * state[2]
    # Survival bonus per step
    survival_reward = 0.5
    # Hull angle penalty (allow slight lean)
    hull_penalty = -2.0 * abs(hull_angle)
    # Energy penalty for high torques
    energy_penalty = -0.005 * np.sum(np.square(action))
    # Ground contact reward (positive for each leg touching ground)
    contact_reward = 0.2 * (right_contact + left_contact)
    # Lidar reward: encourage clear path ahead
    lidar_reward = 0.1 * np.sum(lidar_values)
    # Total reward before termination penalty
    total_reward = (
        forward_reward + survival_reward + hull_penalty +
        energy_penalty + contact_reward + lidar_reward
    )
    # Apply termination penalty
    if terminated:
        total_reward -= 10.0
    # Components dictionary for analysis
    components = {
        "forward": forward_reward,
        "survival": survival_reward,
        "hull": hull_penalty,
        "energy": energy_penalty,
        "contact": contact_reward,
        "lidar": lidar_reward
    }
    return total_reward, components