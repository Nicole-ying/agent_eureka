def compute_reward(self, pos, action, state, terminated):
    # Forward speed reward (state[2] is normalized forward velocity)
    forward = state[2]
    forward_reward = forward * 10.0

    # Pitch penalty (state[0] is hull angle)
    pitch = state[0]
    pitch_penalty = -abs(pitch) * 5.0

    # Ground contact penalty (state[8] right, state[13] left)
    right_ground = state[8]
    left_ground = state[13]
    ground_penalty = -(1 - right_ground) * 2.0 - (1 - left_ground) * 2.0

    # Leg lifting bonus triggered when any lidar reading is low
    obstacle = any(l < 0.5 for l in state[14:24])
    lift_reward = 0.0
    if obstacle:
        # Encourage high knee angles when obstacle detected
        lift_reward = (abs(state[6]) + abs(state[11])) * 0.5

    # Small torque penalty to discourage excessive motor use
    torque_penalty = -0.01 * (abs(action[0]) + abs(action[1]) + abs(action[2]) + abs(action[3]))

    total = forward_reward + pitch_penalty + ground_penalty + lift_reward + torque_penalty

    components = {
        'forward': forward_reward,
        'pitch_penalty': pitch_penalty,
        'ground_penalty': ground_penalty,
        'lift_reward': lift_reward,
        'torque_penalty': torque_penalty
    }

    return total, components