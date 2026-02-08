"""
FQY MVP 环境注册
引用原始 Eureka 的自定义环境（不修改原文件）
"""

import sys
import os
from gymnasium.envs.registration import register

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# 注册自定义 BipedalWalker 环境（复制自原 Eureka 框架）
register(
    id='BipedalWalker-Eureka-v3',
    entry_point='envs.bipedal_walker_env.env:BipedalWalker',
    max_episode_steps=1600,
    reward_threshold=300,
)

register(
    id='BipedalWalkerHardcore-Eureka-v3',
    entry_point='envs.bipedal_walker_env.env:BipedalWalker',
    kwargs={'hardcore': True},
    max_episode_steps=2000,
    reward_threshold=300,
)

print("✅ 已注册自定义 Eureka 环境: BipedalWalker-Eureka-v3")
