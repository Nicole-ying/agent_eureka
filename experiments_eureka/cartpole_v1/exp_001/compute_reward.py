def compute_reward(self, state, action, terminated):
    # Extract state components
    pos = state[0]
    vel = state[1]
    angle = state[2]
    ang_vel = state[3]

    # Define component weights
    w_pos = 0.5
    w_angle = 2.0
    w_ang_vel = 1.0

    # Compute individual rewards
    pos_reward = -abs(pos) * w_pos
    angle_reward = -abs(angle) * w_angle
    ang_vel_reward = -abs(ang_vel) * w_ang_vel
    survival = 1.0 if not terminated else 0.0

    # Total reward is linear combination
    total_reward = pos_reward + angle_reward + ang_vel_reward + survival

    # Return reward and component dictionary
    components_dict = {
        'pos': pos_reward,
        'angle': angle_reward,
        'ang_vel': ang_vel_reward,
        'survival': survival
    }
    return total_reward, components_dict