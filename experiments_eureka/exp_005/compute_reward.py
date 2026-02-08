def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress: cumulative distance increment
    if not hasattr(self, "prev_x"):
        self.prev_x = pos[0]
    forward_reward = pos[0] - self.prev_x
    self.prev_x = pos[0]
    # 2. Energy penalty: small penalty per absolute torque
    energy_penalty = sum(abs(a) for a in action)
    # 3. Hull angle (state[0] is the hull angle in radians)
    hull_angle = state[0]
    # 4. Fall penalty: linear with angle beyond 0.7 rad
    fall_penalty = -1.0 * abs(hull_angle) if abs(hull_angle) > 0.7 else 0.0
    # 5. Upright bonus: reward closeness to upright within 0.5 rad
    upright_bonus = 1.0 * (1.0 - min(abs(hull_angle) / 0.5, 1.0))
    # 6. Survival bonus: small per-step reward
    survival_bonus = 0.05
    # 7. Weights
    w_forward = 2.0
    w_energy  = -0.0005
    w_fall    = -1.0
    w_upright = 1.0
    w_survival = 0.05
    # 8. Total reward
    total_reward = (
        w_forward * forward_reward +
        w_energy * energy_penalty +
        w_fall * fall_penalty +
        w_upright * upright_bonus +
        w_survival * survival_bonus
    )
    # 9. Component dictionary for analysis
    components_dict = {
        'forward': w_forward * forward_reward,
        'energy': w_energy * energy_penalty,
        'fall': w_fall * fall_penalty,
        'upright': w_upright * upright_bonus,
        'survival': w_survival * survival_bonus
    }
    return total_reward, components_dict