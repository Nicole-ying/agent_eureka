def compute_reward(self, pos, action, state, terminated):
    # 1. Forward speed reward (state[2] is normalized forward velocity)
    forward_reward = state[2] * 30.0

    # 2. Pitch penalty (state[0] is hull angle)
    pitch_penalty = -abs(state[0]) * 2.0

    # 3. Ground contact penalty (state[8] right, state[13] left)
    right_ground = state[8]
    left_ground = state[13]
    ground_penalty = -(1 - right_ground) * 1.0 - (1 - left_ground) * 1.0

    # 4. Alive bonus to encourage staying on the ground
    alive_bonus = 0.5

    # 5. Leg lifting bonus triggered when any lidar reading is very low
    obstacle = any(l < 0.2 for l in state[14:24])
    lift_reward = 0.0
    if obstacle:
        lift_reward = (abs(state[6]) + abs(state[11])) * 2.0

    # 6. Small torque penalty to discourage excessive motor use
    torque_penalty = -0.01 * (abs(action[0]) + abs(action[1]) + abs(action[2]) + abs(action[3]))

    total_reward = (
        forward_reward + pitch_penalty + ground_penalty + lift_reward + torque_penalty + alive_bonus
    )

    components = {
        'forward': forward_reward,
        'pitch_penalty': pitch_penalty,
        'ground_penalty': ground_penalty,
        'lift_reward': lift_reward,
        'torque_penalty': torque_penalty,
        'alive_bonus': alive_bonus
    }

    return total_reward, components