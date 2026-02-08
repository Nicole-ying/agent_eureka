def compute_reward(self, pos, action, state, terminated):
    # Step 1: define reward components
    # 1. Forward progress: use horizontal velocity (state[2])
    forward_reward = state[2]

    # 2. Energy penalty: sum of absolute action magnitudes
    energy_penalty = sum(abs(a) for a in action)

    # 3. Fall penalty: large hull angle indicates falling
    hull_angle = state[0]
    fall_penalty = 1.0 if abs(hull_angle) > 0.5 else 0.0

    # Step 2: define per-component weights
    w_forward = 1.0
    w_energy = -0.1   # small penalty to encourage efficiency
    w_fall = -5.0     # strong penalty for falling

    # Step 3: linear combination
    total_reward = (w_forward * forward_reward) +\
                   (w_energy * energy_penalty) +\
                   (w_fall * fall_penalty)

    # Return total reward and component dict
    components_dict = {
        'forward': w_forward * forward_reward,
        'energy': w_energy * energy_penalty,
        'fall': w_fall * fall_penalty
    }
    return total_reward, components_dict