def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress: incremental distance
    if not hasattr(self, "prev_x"):
        self.prev_x = pos[0]
    forward_reward = pos[0] - self.prev_x
    self.prev_x = pos[0]

    # 2. No‑progress penalty (encourage actual movement)
    no_progress_penalty = -0.1 if forward_reward < 0.01 else 0.0

    # 3. Energy penalty: small cost per absolute torque
    energy_penalty = sum(abs(a) for a in action)

    # 4. Hull angle (state[0] is hull angle in radians)
    hull_angle = state[0]

    # 5. Fall penalty: linear with tilt beyond 0.5 rad
    fall_penalty = -abs(hull_angle) if abs(hull_angle) > 0.5 else 0.0

    # 6. Upright bonus: encourage staying roughly vertical
    upright_bonus = (1.0 - min(abs(hull_angle) / 0.5, 1.0)) * 0.2

    # 7. Survival bonus: small per‑step reward
    survival_bonus = 0.02

    # 8. Weights
    w_forward = 5.0
    w_energy  = -0.001
    w_fall    = -1.0
    w_upright = 0.2
    w_survival = 0.02
    w_no_progress = -0.1

    # 9. Total reward
    total_reward = (
        w_forward * forward_reward
        + w_no_progress * no_progress_penalty
        + w_energy * energy_penalty
        + w_fall * fall_penalty
        + w_upright * upright_bonus
        + w_survival * survival_bonus
    )

    # 10. Component dictionary for analysis
    components_dict = {
        'forward': w_forward * forward_reward,
        'no_progress': w_no_progress * no_progress_penalty,
        'energy': w_energy * energy_penalty,
        'fall': w_fall * fall_penalty,
        'upright': w_upright * upright_bonus,
        'survival': w_survival * survival_bonus
    }
    return total_reward, components_dict