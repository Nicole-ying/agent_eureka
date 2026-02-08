def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress reward: use horizontal velocity (state[2]) but reduce its weight
    forward_reward = state[2]
    w_forward = 0.5

    # 2. Energy penalty: sum of absolute action magnitudes (scaled down)
    energy_penalty = sum(abs(a) for a in action)
    w_energy = -0.001

    # 3. Hull angle (state[0] is cos(theta), state[1] is sin(theta))
    import math
    hull_angle = math.atan2(state[1], state[0])  # theta in [-π, π]

    # 4. Fall penalty: large penalty if body tilts too much
    fall_penalty = 10.0 if abs(hull_angle) > 0.7 else 0.0
    w_fall = -5.0

    # 5. Upright bonus: reward being close to upright (scaled up)
    upright_bonus = 1.0 * (1.0 - min(abs(hull_angle) / 0.5, 1.0))
    w_upright = 5.0

    # 6. Survival bonus: small reward each step to encourage staying alive
    survival_bonus = 0.1
    w_survival = 1.0

    # 7. Total reward
    total_reward = (
        w_forward * forward_reward +
        w_energy * energy_penalty +
        w_fall * fall_penalty +
        w_upright * upright_bonus +
        w_survival * survival_bonus
    )

    # 8. Components dictionary for analysis
    components_dict = {
        'forward': w_forward * forward_reward,
        'energy': w_energy * energy_penalty,
        'fall': w_fall * fall_penalty,
        'upright': w_upright * upright_bonus,
        'survival': w_survival * survival_bonus
    }

    return total_reward, components_dict