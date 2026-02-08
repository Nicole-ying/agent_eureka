def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward: horizontal velocity
    forward_reward = state[2]

    # 2. Energy penalty: sum of absolute action magnitudes
    energy_penalty = sum(abs(a) for a in action)

    # 3. Correct hull angle calculation from cos/sin
    import math
    hull_angle = math.atan2(state[1], state[0])  # radians in [-π, π]

    # 4. Fall penalty: large hull angle indicates falling
    fall_penalty = 1.0 if abs(hull_angle) > 0.5 else 0.0

    # 5. Upright bonus: reward being close to upright
    upright_bonus = 0.2 * (1.0 - min(abs(hull_angle) / 0.5, 1.0))

    # 6. Survival bonus: small reward each step to encourage staying alive
    survival_bonus = 0.05

    # 7. Weights
    w_forward = 1.0
    w_energy  = -0.01   # small penalty for energy use
    w_fall    = -2.0    # moderate penalty for falling
    w_upright = 3.0     # stronger reward for staying upright
    w_survival = 1.0    # small positive for survival

    # 8. Total reward
    total_reward = (
        w_forward * forward_reward +
        w_energy * energy_penalty +
        w_fall * fall_penalty +
        w_upright * upright_bonus +
        w_survival * survival_bonus
    )

    # 9. Components dictionary for analysis
    components_dict = {
        'forward': w_forward * forward_reward,
        'energy': w_energy * energy_penalty,
        'fall': w_fall * fall_penalty,
        'upright': w_upright * upright_bonus,
        'survival': w_survival * survival_bonus
    }

    return total_reward, components_dict