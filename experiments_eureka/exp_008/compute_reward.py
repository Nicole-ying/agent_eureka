def compute_reward(self, pos, action, state, terminated):
    # 1. Forward progress (incremental distance)
    if not hasattr(self, "prev_x"):
        self.prev_x = pos[0]
    forward_reward = pos[0] - self.prev_x
    self.prev_x = pos[0]

    # 2. Velocity bonus (encourage a modest speed)
    vel_bonus = state[2] * 0.5

    # 3. No‑progress penalty (correct sign – penalise very small moves)
    no_progress_penalty = 0.02 if forward_reward < 0.005 else 0.0

    # 4. Energy penalty (average absolute torque)
    energy_penalty = sum(abs(a) for a in action) / 4.0

    # 5. Hull angle (state[0] is hull angle in radians)
    hull_angle = state[0]

    # 6. Fall penalty (positive value = penalty)
    fall_penalty = abs(hull_angle) if abs(hull_angle) > 0.5 else 0.0

    # 7. Upright bonus (scaled to give ~0.5 reward for perfect upright)
    upright_bonus = (1.0 - min(abs(hull_angle) / 0.5, 1.0)) * 0.5

    # 8. Survival bonus (per‑step reward)
    survival_bonus = 0.1

    # 9. Distance bonus (trigger earlier to aid learning)
    distance_bonus = 5.0 if pos[0] > 100.0 else 0.0

    # 10. Weights – tuned to balance components and drive forward motion
    w_forward = 20.0
    w_velocity = 2.0
    w_no_progress = -1.0
    w_energy = -0.001
    w_fall = -1.0
    w_upright = 1.0
    w_survival = 0.1
    w_distance = 1.0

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