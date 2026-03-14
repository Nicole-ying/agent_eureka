def compute_reward(self, pos, action, state, terminated):
    # 1. Forward speed reward – encourage forward progress
    forward_reward = state[2] * 50.0

    # 2. Pitch penalty – keep hull level
    pitch_penalty = -abs(state[0]) * 20.0

    # 3. Ground contact penalty – feet should be on ground
    right_ground = state[8]
    left_ground = state[13]
    ground_penalty = -(1 - right_ground) * 2.0 - (1 - left_ground) * 2.0

    # 4. Lift reward – when an obstacle is detected, lift legs high
    obstacle = any(l < 0.2 for l in state[14:24])
    lift_reward = 0.0
    if obstacle:
        lift_reward = (abs(state[6]) + abs(state[11])) * 5.0

    # 5. Alive bonus – encourage staying alive
    alive_bonus = 1.0

    # 6. Torque penalty – discourage excessive motor use
    torque_penalty = -0.02 * sum(abs(a) for a in action)

    total_reward = (
        forward_reward
        + pitch_penalty
        + ground_penalty
        + lift_reward
        + alive_bonus
        + torque_penalty
    )

    components = {
        'forward': forward_reward,
        'pitch_penalty': pitch_penalty,
        'ground_penalty': ground_penalty,
        'lift_reward': lift_reward,
        'alive_bonus': alive_bonus,
        'torque_penalty': torque_penalty
    }
    return total_reward, components