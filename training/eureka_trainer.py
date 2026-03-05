"""
Eureka Trainer - 完全对齐原始 Eureka 框架的训练器

机制（与原始 Eureka 一致）：
1. 复制环境模板到实验目录
2. 将 LLM 生成的 compute_reward 代码追加到 env.py
3. 动态注册修改后的环境
4. 使用 gymnasium.make() 创建环境

这样做的好处：
- 与原始 Eureka 完全对齐
- 使用真正的自定义环境（包含 compute_fitness_score）
- fitness_score 会正常工作
"""

import os
import json
import shutil
import sys

# 添加项目根目录到 Python 路径（必须在导入其他模块之前）
current_file_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_file_dir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 添加 fqy_mvp 目录到路径
fqy_mvp_dir = os.path.dirname(current_file_dir)
if fqy_mvp_dir not in sys.path:
    sys.path.insert(0, fqy_mvp_dir)

import numpy as np
import gymnasium as gym
from gymnasium.envs.registration import register
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

import config


class EpisodeRecorderCallback(BaseCallback):
    """
    记录训练过程中的 episode 信息
    """
    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_fitness_scores = []
        self.episode_lengths = []
    
    def _on_step(self):
        # 检查是否有 episode 结束
        if len(self.model.ep_info_buffer) > 0 and len(self.model.ep_info_buffer) > len(self.episode_rewards):
            info = self.model.ep_info_buffer[-1]
            
            # 记录 episode 信息
            if 'r' in info:
                self.episode_rewards.append(info['r'])
            if 'l' in info:
                self.episode_lengths.append(info['l'])
        
        return True


def _indent_code(code: str, indent_level: int = 1) -> str:
    """
    给代码添加缩进（用于将函数添加到类中）
    
    Args:
        code: 原始代码
        indent_level: 缩进级别（1 = 4空格）
    
    Returns:
        缩进后的代码
    """
    indent = "    " * indent_level
    lines = code.split('\n')
    indented_lines = [indent + line if line.strip() else line for line in lines]
    return '\n'.join(indented_lines)


def train_and_evaluate(
    env_id,
    compute_reward_code,
    exp_path,
    timesteps,
    seed=None,
    record_gif=False,
    device='auto',
    ppo_hyperparams=None,
):
    """
    训练并评估模型（Eureka 风格 - 与原始 Eureka 对齐）
    
    机制：
    1. 复制环境模板到实验目录
    2. 将 LLM 生成的 compute_reward 追加到 env.py
    3. 动态注册环境
    4. 训练和评估
    
    Args:
        env_id: 环境 ID（如 "BipedalWalker-v3"）
        compute_reward_code: compute_reward 方法代码（Python字符串）
        exp_path: 实验路径
        timesteps: 训练步数
        seed: 随机种子（None 表示不设置）
        record_gif: 是否录制 GIF
        device: 设备（'auto', 'cuda', 'cpu'）
    
    Returns:
        结果字典
    """
    
    print(f"\n{'='*60}")
    print(f"🚀 开始训练（Eureka 风格）")
    print(f"{'='*60}")
    print(f"   🎯 环境: {env_id}")
    print(f"   🌱 随机种子: {seed if seed is not None else 'Random'}")
    print(f"   📊 训练步数: {timesteps}")
    print(f"   💾 保存路径: {exp_path}")
    
    # ==================== 步骤 1: 复制环境模板 ====================
    print(f"\n   📋 步骤 1/4: 复制环境模板...")
    
    # 获取当前文件所在目录
    current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env_template_path = os.path.join(current_dir, 'envs', 'bipedal_walker_eureka', 'env.py')
    
    # 创建实验目录的 env_code 子目录
    env_code_dir = os.path.join(exp_path, 'env_code')
    os.makedirs(env_code_dir, exist_ok=True)
    
    # 复制环境文件
    env_file_path = os.path.join(env_code_dir, 'env.py')
    shutil.copy(env_template_path, env_file_path)
    print(f"      ✅ 环境模板已复制到: {env_file_path}")
    
    # ==================== 步骤 2: 追加 compute_reward 代码 ====================
    print(f"\n   💉 步骤 2/4: 追加 LLM 生成的 compute_reward 方法...")
    
    # 添加缩进（因为要作为类的方法）
    indented_code = _indent_code(compute_reward_code, indent_level=1)
    
    # 添加注释头
    code_with_header = f"\n\n# ============================================================\n"
    code_with_header += f"# LLM Generated compute_reward Method\n"
    code_with_header += f"# ============================================================\n\n"
    code_with_header += indented_code
    
    # 追加到 env.py
    with open(env_file_path, 'a', encoding='utf-8') as f:
        f.write(code_with_header)
    
    print(f"      ✅ compute_reward 已追加到 env.py")
    
    # 同时保存一份纯代码（方便查看）
    reward_code_file = os.path.join(exp_path, 'compute_reward.py')
    with open(reward_code_file, 'w', encoding='utf-8') as f:
        f.write(compute_reward_code)
    print(f"      ✅ 纯代码已保存到: {reward_code_file}")
    
    # ==================== 步骤 3: 动态注册环境 ====================
    print(f"\n   🔧 步骤 3/4: 动态注册环境...")
    
    # 构建模块路径（类似原始 Eureka）
    # 例如：fqy_mvp.experiments_eureka.exp_001.env_code.env:BipedalWalker
    
    # 获取实验目录的相对路径（相对于项目根目录）
    exp_name = os.path.basename(exp_path)  # 例如 "exp_001"
    exp_parent = os.path.basename(os.path.dirname(exp_path))  # 例如 "experiments_eureka"
    
    module_path = f"fqy_mvp.{exp_parent}.{exp_name}.env_code.env"
    env_class_name = "BipedalWalker"
    
    # 生成唯一的环境 ID
    env_unique_id = f"{exp_name}_BipedalWalker-v0"
    
    print(f"      📦 模块路径: {module_path}")
    print(f"      🏷️  环境 ID: {env_unique_id}")
    
    try:
        register(
            id=env_unique_id,
            entry_point=f"{module_path}:{env_class_name}",
            max_episode_steps=config.MAX_EVAL_STEPS,
        )
        print(f"      ✅ 环境已注册: {env_unique_id}")
    except Exception as e:
        print(f"      ⚠️  注册失败（可能已存在）: {e}")
        # 如果环境已注册，继续使用
    
    # ==================== 步骤 4: 创建环境并训练 ====================
    print(f"\n   🏋️  步骤 4/4: 训练模型...")
    
    # 设置随机种子
    if seed is not None:
        np.random.seed(seed)
    
    # 创建环境
    print(f"      🎮 创建环境: {env_unique_id}")
    try:
        env = gym.make(env_unique_id, render_mode=None)
        print(f"      ✅ 环境创建成功")
    except Exception as e:
        print(f"      ❌ 环境创建失败: {e}")
        raise
    
    # 检查环境是否有 compute_fitness_score 方法
    if hasattr(env.unwrapped, 'compute_fitness_score'):
        print(f"      ✅ 环境包含 compute_fitness_score 方法")
    else:
        print(f"      ⚠️  警告：环境没有 compute_fitness_score 方法")
    
    # 创建 PPO 模型
    print(f"      🤖 创建 PPO 模型...")
    hyper = ppo_hyperparams or {}
    model = PPO(
        "MlpPolicy",
        env,
        verbose=0,
        learning_rate=hyper.get("learning_rate", 3e-4),
        n_steps=int(hyper.get("n_steps", 2048)),
        batch_size=int(hyper.get("batch_size", 64)),
        n_epochs=int(hyper.get("n_epochs", 10)),
        gamma=hyper.get("gamma", 0.99),
        ent_coef=hyper.get("ent_coef", 0.0),
        clip_range=hyper.get("clip_range", 0.2),
        seed=seed,
        device=device
    )
    
    # 创建回调
    episode_callback = EpisodeRecorderCallback()
    
    # 训练
    print(f"      🏃 开始训练 ({timesteps} steps)...")
    model.learn(total_timesteps=timesteps, callback=episode_callback)
    print(f"      ✅ 训练完成")
    
    # 保存模型
    model_path = os.path.join(exp_path, "model.zip")
    model.save(model_path)
    print(f"      💾 模型已保存: {model_path}")
    
    # 评估
    print(f"\n   📊 评估模型...")
    eval_results = evaluate_model(
        model,
        env,
        eval_episodes=getattr(config, 'EVAL_EPISODES', 5),
        max_steps=getattr(config, 'MAX_EVAL_STEPS', 1600),
        record_gif=record_gif,
        gif_path=os.path.join(exp_path, "eval.gif") if record_gif else None
    )

    # 评估方差诊断（用于快速判断是否存在“偶发翻车”）
    fitness_scores = eval_results.get('fitness_scores', []) or []
    rewards = eval_results.get('rewards', []) or []
    episode_lengths = eval_results.get('episode_lengths', []) or []

    worst_idx = None
    best_idx = None
    if len(fitness_scores) > 0:
        worst_idx = int(np.argmin(np.asarray(fitness_scores)))
        best_idx = int(np.argmax(np.asarray(fitness_scores)))

    min_fitness = float(np.min(fitness_scores)) if len(fitness_scores) > 0 else None
    max_fitness = float(np.max(fitness_scores)) if len(fitness_scores) > 0 else None
    min_reward = float(np.min(rewards)) if len(rewards) > 0 else None
    max_reward = float(np.max(rewards)) if len(rewards) > 0 else None
    worst_episode_length = int(episode_lengths[worst_idx]) if worst_idx is not None and worst_idx < len(episode_lengths) else None
    best_episode_length = int(episode_lengths[best_idx]) if best_idx is not None and best_idx < len(episode_lengths) else None

    # 控制台打印：均值/方差 + min/max（更好定位“掉队 episode”）
    try:
        print(
            "   📈 Eval fitness: "
            f"{eval_results['avg_fitness']:.2f}±{eval_results['std_fitness']:.2f} "
            f"(min={min_fitness:.2f}, max={max_fitness:.2f})"
        )
        if worst_idx is not None and best_idx is not None:
            print(
                "      worst_ep: "
                f"idx={worst_idx}, fitness={fitness_scores[worst_idx]:.2f}, len={worst_episode_length}; "
                "best_ep: "
                f"idx={best_idx}, fitness={fitness_scores[best_idx]:.2f}, len={best_episode_length}"
            )
    except Exception:
        pass
    
    # 关闭环境
    env.close()
    
    # 保存结果
    result = {
        "avg_reward": eval_results['avg_reward'],
        "std_reward": eval_results['std_reward'],
        "avg_fitness": eval_results['avg_fitness'],
        "std_fitness": eval_results['std_fitness'],
        "rewards": eval_results['rewards'],
        "fitness_scores": eval_results['fitness_scores'],
        "episode_lengths": eval_results['episode_lengths'],
        "eval_episodes": eval_results['eval_episodes'],
        "training_timesteps": timesteps,
        "seed": seed,
        "env_id": env_unique_id,
    }

    # 🔎 评估方差附加指标（便于 summary.csv & trend 分析工具使用）
    result.update(
        {
            "min_reward": min_reward,
            "max_reward": max_reward,
            "min_fitness": min_fitness,
            "max_fitness": max_fitness,
            "worst_eval_index": worst_idx,
            "best_eval_index": best_idx,
            "worst_episode_length": worst_episode_length,
            "best_episode_length": best_episode_length,
        }
    )
    
    # 🔑 添加奖励组件统计（如果存在）
    if 'reward_components' in eval_results:
        result['reward_components'] = eval_results['reward_components']
    
    result_path = os.path.join(exp_path, "result.json")
    with open(result_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"   💾 结果已保存: {result_path}")
    print(f"\n{'='*60}")
    print(f"✅ 训练和评估完成")
    print(f"{'='*60}\n")
    
    return result


def evaluate_model(model, env, eval_episodes=5, max_steps=1600, record_gif=False, gif_path=None):
    """
    评估模型（收集奖励组件数据）
    
    Returns:
        结果字典（包含各个奖励组件的统计信息）
    """
    rewards = []
    fitness_scores = []
    episode_lengths = []
    
    # 🔑 新增：收集奖励组件数据
    reward_components = {}  # {component_name: [ep1_total, ep2_total, ...]}
    
    frames = [] if record_gif else None
    
    for episode in range(eval_episodes):
        obs, info = env.reset()
        done = False
        ep_reward = 0
        ep_fitness = 0
        steps = 0
        
        # 当前 episode 的组件累积值
        ep_components = {}
        
        while not done and steps < max_steps:
            # 预测动作
            action, _ = model.predict(obs, deterministic=True)
            
            # 执行动作
            obs, reward, terminated, truncated, info = env.step(action)
            
            # 累积奖励
            ep_reward += reward
            
            # 累积 fitness score（如果可用）
            if 'fitness_score' in info:
                ep_fitness += info['fitness_score']
            
            # 🔑 收集奖励组件（除了 fitness_score）
            for key, value in info.items():
                if key != 'fitness_score' and isinstance(value, (int, float)):
                    if key not in ep_components:
                        ep_components[key] = 0
                    ep_components[key] += value
            
            # 录制 GIF（仅第一个 episode）
            if record_gif and episode == 0 and frames is not None:
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
            
            done = terminated or truncated
            steps += 1
        
        rewards.append(ep_reward)
        fitness_scores.append(ep_fitness)
        episode_lengths.append(steps)
        
        # 保存当前 episode 的组件数据
        for comp_name, comp_value in ep_components.items():
            if comp_name not in reward_components:
                reward_components[comp_name] = []
            reward_components[comp_name].append(comp_value)
        
        print(f"      Episode {episode+1}/{eval_episodes}: Reward={ep_reward:.2f}, Fitness={ep_fitness:.2f}, Steps={steps}")
    
    # 保存 GIF
    if record_gif and frames and gif_path:
        try:
            from PIL import Image
            images = [Image.fromarray(frame) for frame in frames]
            images[0].save(
                gif_path,
                save_all=True,
                append_images=images[1:],
                duration=50,  # 50ms per frame (20 FPS)
                loop=0
            )
            print(f"   🎬 GIF 已保存: {gif_path}")
        except ImportError:
            print(f"   ⚠️  无法保存 GIF：需要安装 Pillow (pip install Pillow)")
        except Exception as e:
            print(f"   ⚠️  保存 GIF 失败: {e}")
    
    # 计算统计信息
    result = {
        "avg_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "avg_fitness": float(np.mean(fitness_scores)),
        "std_fitness": float(np.std(fitness_scores)),
        "rewards": rewards,
        "fitness_scores": fitness_scores,
        "episode_lengths": episode_lengths,
        "eval_episodes": eval_episodes
    }
    
    # 🔑 新增：添加奖励组件统计（类似 Eureka）
    if reward_components:
        components_stats = {}
        for comp_name, comp_values in reward_components.items():
            if comp_values:  # 确保有数据
                components_stats[comp_name] = {
                    "values": [round(v, 2) for v in comp_values],
                    "max": round(float(np.max(comp_values)), 2),
                    "mean": round(float(np.mean(comp_values)), 2),
                    "min": round(float(np.min(comp_values)), 2)
                }
        
        result["reward_components"] = components_stats
        
        # 打印组件统计（方便调试）
        if components_stats:
            print("\n      📊 奖励组件统计:")
            for comp_name, stats in components_stats.items():
                print(f"         {comp_name}: Max={stats['max']:.2f}, Mean={stats['mean']:.2f}, Min={stats['min']:.2f}")
    
    return result


if __name__ == "__main__":
    # 测试代码
    print("Eureka Trainer 模块已加载")
