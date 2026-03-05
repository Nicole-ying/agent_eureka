# Experiment Failure + Adoption Report

Total experiments found: 9

## exp_001
- metrics: fitness=-78.96, reward=8094.98, avg_len=124.6, timesteps=500000
- reward code features: forward_k=None, stability_k=10.0, energy_k=0.1, uses_terminated=False, has_survival=False, has_contact=False, clips_neg_speed=False, uses_prev_x=False
- analysis (head):
  - Root Causes:
  - - 前进速度奖励 (forward_reward = state[2] * 200): 200 倍速度，远大于其他项
  - - 稳定性惩罚 (stability_penalty = -abs(state[0]) * 10): 权重 10 与 200 前进奖励相差 20 倍
  - - 能量惩罚 (energy_penalty = -0.1 * sum(abs(a))): 权重 0.1，几乎可忽略
  - - 终止判定: 未使用 (terminated 参数被忽略)
  - Suggestions:
- adopted in next (exp_002): termination, survival
- NOT adopted in next (exp_002): stability_down, energy_down

## exp_002
- metrics: fitness=-67.27, reward=5931.36, avg_len=183.6, timesteps=500000
- reward code features: forward_k=None, stability_k=20.0, energy_k=0.5, uses_terminated=True, has_survival=True, has_contact=False, clips_neg_speed=False, uses_prev_x=False
- analysis (head):
  - Root Causes:
  - - 前进奖励过大：forward_reward = state[2] * 100 使得即使动作导致失衡，只要速度稍快就能得到很高的奖励，导致智能体“冲向前方”而忽视保持直立。
  - - 生存/稳定性惩罚不足：
  - - stability_penalty = -abs(state[0]) * 20 对于 0.5 rad 的倾斜只给 -10，远低于前进奖励。
  - - survival_penalty = -100 只在终止时一次性扣分，无法在训练过程中强迫模型保持站稳。
  - Suggestions:
- adopted in next (exp_003): energy_down
- NOT adopted in next (exp_003): termination, survival, stability_down

## exp_003
- metrics: fitness=-130.37, reward=13610.02, avg_len=1600.0, timesteps=500000
- reward code features: forward_k=None, stability_k=40.0, energy_k=0.3, uses_terminated=True, has_survival=True, has_contact=True, clips_neg_speed=False, uses_prev_x=False
- analysis (head):
  - Root Causes:
  - - 奖励与评估目标不一致：fitness 主要关注 *前进距离*、*生存时间*、*能量消耗*等，而你给出的 reward 主要是 *前进速度*、*“稳定性”*（错误使用了 state[0]）、*地面接触*、*能量消耗*、以及 “终止” 罚分。
  - - “稳定性”惩罚错误：在 BipedalWalker‑v3 的观测向量中 state[0] 是 x 位置（前进距离），而不是身体倾斜角度。将其作为稳定性惩罚导致了“前进距离越大，reward 越小”，从而阻碍了学习向前行走。
  - - 权重失衡：
  - - forward_reward = state[2] * 30.0（速度奖励）对前进距离的激励太弱。
  - Suggestions:
- NOT adopted in next (exp_004): termination, survival

## exp_004
- metrics: fitness=-100.97, reward=5069.28, avg_len=101.6, timesteps=500000
- reward code features: forward_k=None, stability_k=20.0, energy_k=0.2, uses_terminated=True, has_survival=True, has_contact=True, clips_neg_speed=False, uses_prev_x=False
- analysis (head):
  - Root Causes:
  - - 关键因素: 对 Fitness Score 的影响
  - - 生存惩罚（survival_penalty）: 训练过程中大多数 episode 只跑 ~100 步，导致大多数 episode 结束时都被扣 200 分，直接把 Fitness 逼到负数。
  - - 稳定性惩罚（stability_penalty）: 对小幅度的摆动（常见于 BipedalWalker）就会产生几乎 2‑5 分的负奖励，和前进奖励相抵消，降低了正向信号。
  - - 前进奖励（forward_reward）: 10 的系数与生存惩罚 200 相比太小，难以弥补终止时的负扣分。
  - Problems:
- adopted in next (exp_005): stability_down, energy_down
- NOT adopted in next (exp_005): termination, survival

## exp_005
- metrics: fitness=-103.86, reward=3971.93, avg_len=1600.0, timesteps=500000
- reward code features: forward_k=None, stability_k=5.0, energy_k=0.05, uses_terminated=True, has_survival=True, has_contact=True, clips_neg_speed=False, uses_prev_x=False
- analysis (head):
  - Root Causes:
  - - 组件: 可能导致的影响
  - - forward_reward（state[2]*10）: 速度往往比位移小，且在 BipedalWalker‑v3 中速度常常为 0 或极小，导致前进奖励不足。
  - - stability_penalty（-abs(state[0])*5）: 角度惩罚系数过大，任何轻微倾斜都会产生比前进奖励更大的负面效应。
  - - ground_contact（state[8]+state[13]）: 权重仅为 2，且两只脚同时触地才有 4 的最大奖励，远低于前进奖励。
  - Problems:
- adopted in next (exp_006): contact, stability_down, energy_down
- NOT adopted in next (exp_006): termination, survival, prev_x

## exp_006
- metrics: fitness=-156.26, reward=9511.14, avg_len=1600.0, timesteps=500000
- reward code features: forward_k=None, stability_k=2.0, energy_k=0.01, uses_terminated=True, has_survival=True, has_contact=True, clips_neg_speed=False, uses_prev_x=False
- analysis (head):
  - Root Causes:
  - - 关键点: 说明
  - - 奖励与评估不匹配: Fitness Score 主要由总前进距离决定，而奖励函数几乎完全奖励“脚落地”这一行为。前进奖励仅为 state[2]*5，与“脚落地”奖励 ground_contact*3 相比极小。
  - - 前进奖励被压制: 在每一步中，ground_contact 通常为 2（两只脚都着地），于是 contact_reward 达到 6。相反，若小步前进，forward_reward 最高也只有 2*5=10，前进奖励只占整体奖励的 10% 左右。
  - - 缺少“停滞”惩罚: 仅有一个“终止”惩罚（-10），但在实验中几乎从未终止。没有任何惩罚让代理保持静止或慢速移动。
  - Suggestions:
- adopted in next (exp_007): contact
- NOT adopted in next (exp_007): termination

## exp_007
- metrics: fitness=232.80, reward=7742.56, avg_len=1263.6, timesteps=500000
- reward code features: forward_k=None, stability_k=2.0, energy_k=0.01, uses_terminated=True, has_survival=True, has_contact=True, clips_neg_speed=False, uses_prev_x=False
- analysis (head):
  - Root Causes:
  - - forward_reward: state[2]*15.0（x 位置）
  - - stability_penalty: -abs(state[0])*2.0
  - - ground_contact: state[8]+state[13] 乘以 1.0
  - - energy_penalty: -0.01 * Σ
  - Suggestions:
- adopted in next (exp_008): contact, stability_down
- NOT adopted in next (exp_008): survival, energy_down

## exp_008
- metrics: fitness=-60.30, reward=2886.31, avg_len=243.4, timesteps=500000
- reward code features: forward_k=None, stability_k=0.5, energy_k=0.01, uses_terminated=True, has_survival=True, has_contact=True, clips_neg_speed=False, uses_prev_x=False
- analysis (head):
  - Root Causes:
  - - 维度: 影响
  - - 奖励与评估目标不一致: 训练出来的策略往往在每一步都能得到小幅正奖励（尤其是 forward_reward 与 contact_reward 的组合），但并不一定能跑得更远。
  - - 生存惩罚错误: 这导致所有 episode 都被打上负分，甚至在 agent 还在跑的时候也会被扣分，降低了对“持续跑”的鼓励。
  - - 接触奖励负向: 这在训练早期容易让 agent 认为“离开地面”更好，导致更快跌落。
  - Problems:
- adopted in next (exp_009): contact, energy_down
- NOT adopted in next (exp_009): termination, survival

## exp_009
- metrics: fitness=-59.77, reward=3655.76, avg_len=215.8, timesteps=500000
- reward code features: forward_k=None, stability_k=1.0, energy_k=0.005, uses_terminated=False, has_survival=True, has_contact=True, clips_neg_speed=False, uses_prev_x=False
- analysis: (missing)

---
## High-level diagnosis (why no positive fitness)
1) Many rewards are dominated by per-step shaping (e.g., survival) or instantaneous velocity, which can inflate avg_reward without increasing distance-based fitness.
2) Frequent suggestion drift / inconsistency: different analyses push conflicting directions (speed vs distance, contact indexing, etc.), so reward changes are not a stable hill-climb.
3) Termination handling is often missing or too weak, enabling "sprint then fall" local optima.
4) Even when suggestions are adopted, training dynamics may need longer/higher-quality signal for fitness to cross 0: improving from -120 to -50 is progress, but still negative.

