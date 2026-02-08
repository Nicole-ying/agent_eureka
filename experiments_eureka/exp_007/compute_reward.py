def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress: incremental distance
    if not hasattr(self, "prev_x"):
        self.prev_x = pos[0]
    forward_reward = pos[0] - self.prev_x
    self.prev_x = pos[0]

    # 2. Velocity bonus (use horizontal velocity from state[2])
    vel_bonus = state[2] * 0.5

    # 3. No‑progress penalty (small penalty for almost no movement)
    no_progress_penalty = -0.02 if forward_reward < 0.005 else 0.0

    # 4. Energy penalty: average absolute torque, scaled
    energy_penalty = sum(abs(a) for a in action) / 4.0

    # 5. Hull angle
    hull_angle = state[0]

    # 6. Fall penalty: penalize tilt beyond 0.5 rad
    fall_penalty = -abs(hull_angle) if abs(hull_angle) > 0.5 else 0.0

    # 7. Upright bonus: encourage staying roughly vertical
    upright_bonus = (1.0 - min(abs(hull_angle) / 0.5, 1.0)) * 0.2

    # 8. Survival bonus: small per‑step reward
    survival_bonus = 0.01

    # 9. Optional distance bonus for reaching a threshold
    distance_bonus = 5.0 if pos[0] > 200.0 else 0.0

    # 10. Weights
    w_forward = 10.0
    w_velocity = 2.0
    w_no_progress = -0.02
    w_energy = -0.001
    w_fall = -1.0
    w_upright = 0.2
    w_survival = 0.01
    w_distance = 1.0

    # 11. Total reward
    total_reward = (
        w_forward * forward_reward
        + w_velocity * vel_bonus
        + w_no_progress * no_progress_penalty
        + w_energy * energy_penalty
        + w_fall * fall_penalty
        + w_upright * upright_bonus
        + w_survival * survival_bonus
        + w_distance * distance_bonus
    )

    # 12. Component dictionary for analysis
    components_dict = {
        'forward': w_forward * forward_reward,
        'velocity': w_velocity * vel_bonus,
        'no_progress': w_no_progress * no_progress_penalty,
        'energy': w_energy * energy_penalty,
        'fall': w_fall * fall_penalty,
        'upright': w_upright * upright_bonus,
        'survival': w_survival * survival_bonus,
        'distance': w_distance * distance_bonus
    }
    return total_reward, components_dict