def compute_reward(self, pos, action, state, terminated):
    import numpy as np
    # 1. Extract relevant state components
    hull_angle = state[0]
    right_contact = state[8]
    left_contact = state[13]
    lidar_values = state[14:24]
    # 2. Forward reward based on horizontal velocity (state[2])
    forward_reward = 10.0 * state[2]  # velocity already normalized [-5,5]
    # 3. Survival reward per step
    survival_reward = 0.1
    # 4. Hull angle penalty (steeper to discourage tipping)
    hull_penalty = -5.0 * abs(hull_angle)
    # 5. Energy penalty for high torques
    energy_penalty = -0.01 * np.sum(np.square(action))
    # 6. Ground contact reward
    contact_reward = 0.1 * (right_contact + left_contact)
    # 7. Lidar reward: encourage clear path; penalize low values
    lidar_reward = 0.05 * np.sum(lidar_values)
    # 8. Total reward before termination penalty
    total_reward = (forward_reward + survival_reward + hull_penalty +
                    energy_penalty + contact_reward + lidar_reward)
    # 9. Apply termination penalty and reset state tracking
    if terminated:
        total_reward -= 50.0
        # Reset previous position tracker for next episode
        self._prev_x = None
    else:
        # Ensure _prev_x is initialized (used if we switch back to delta_x in future)
        if not hasattr(self, "_prev_x"):
            self._prev_x = pos[0]
    # 10. Components dictionary for analysis
    components = {
        "forward": forward_reward,
        "survival": survival_reward,
        "hull": hull_penalty,
        "energy": energy_penalty,
        "contact": contact_reward,
        "lidar": lidar_reward
    }
    return total_reward, components