def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward: use horizontal velocity (state[2])
    forward_reward = state[2]

    # 2. Energy penalty: sum of absolute action magnitudes
    energy_penalty = sum(abs(a) for a in action)

    # 3. Correct hull angle calculation: state[0] = cos(theta), state[1] = sin(theta)
    import math
    hull_angle = math.atan2(state[1], state[0])  # theta in [-π, π]
    fall_penalty = 1.0 if abs(hull_angle) > 0.5 else 0.0

    # 4. Optional upright bonus: reward being close to upright
    upright_bonus = 0.1 * (1.0 - min(abs(hull_angle) / 0.5, 1.0))

    # 5. Weights
    w_forward = 1.0
    w_energy  = -0.01   # small penalty for energy use
    w_fall    = -1.0    # moderate penalty for falling
    w_upright = 1.0     # small positive bonus for staying upright

    # 6. Total reward
    total_reward = (w_forward * forward_reward) +\
                   (w_energy * energy_penalty) +\
                   (w_fall * fall_penalty) +\
                   (w_upright * upright_bonus)

    # 7. Components dictionary for analysis
    components_dict = {
        'forward': w_forward * forward_reward,
        'energy': w_energy * energy_penalty,
        'fall': w_fall * fall_penalty,
        'upright': w_upright * upright_bonus
    }

    return total_reward, components_dict