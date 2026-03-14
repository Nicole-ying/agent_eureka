def compute_reward(self, pos, action, state, terminated):
    import numpy as np
    # Extract relevant state components
    hull_angle = state[0]
    right_contact = state[8]
    left_contact = state[13]
    lidar_values = state[14:24]

    # Forward distance reward using change in x position
    if not hasattr(self, "_prev_x"):
        self._prev_x = pos[0]
        delta_x = 0.0
    else:
        delta_x = pos[0] - self._prev_x
        self._prev_x = pos[0]
    forward_reward = 100.0 * delta_x

    # Hull angle penalty
    hull_penalty = -5.0 * abs(hull_angle)

    # Ground contact reward (small)
    contact_reward = 0.1 * (right_contact + left_contact)

    # Energy penalty for high torques (small)
    energy_penalty = -0.001 * np.sum(np.square(action))

    # Lidar reward: encourage clear path but keep small
    lidar_reward = 0.01 * np.sum(lidar_values)

    # Total reward
    total_reward = (forward_reward + hull_penalty + contact_reward +
                    energy_penalty + lidar_reward)

    # Apply termination penalty
    if terminated:
        total_reward -= 50.0

    components = {
        "forward": forward_reward,
        "hull": hull_penalty,
        "contact": contact_reward,
        "energy": energy_penalty,
        "lidar": lidar_reward
    }
    return total_reward, components