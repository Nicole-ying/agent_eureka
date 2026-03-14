"""
Environment Configuration Loader

加载环境配置并渲染 prompt 模板
"""
import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field


@dataclass
class EnvironmentConfig:
    """环境配置数据类"""
    
    # 必需字段
    env_id: str
    observation_space_desc: str
    action_space_desc: str
    fitness_threshold: float
    success_criteria: str
    
    # 可选字段（带默认值）
    max_eval_steps: int = 1600
    eval_episodes: int = 5
    initial_timesteps: int = 500000
    num_envs: int = 1
    num_evals: int = 15
    eval_seed: Optional[int] = 5
    final_eval_seed: Optional[int] = 10
    ppo_hyperparams: Dict[str, Any] = field(default_factory=dict)
    
    # 自定义提示段（可选）
    reward_design_tips: Optional[str] = None
    common_pitfalls: Optional[str] = None
    success_patterns: Optional[str] = None
    
    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'EnvironmentConfig':
        """从 YAML 文件加载配置"""
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        return cls(**data)
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'EnvironmentConfig':
        """从字典创建配置"""
        return cls(**data)
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            'env_id': self.env_id,
            'observation_space_desc': self.observation_space_desc,
            'action_space_desc': self.action_space_desc,
            'fitness_threshold': self.fitness_threshold,
            'success_criteria': self.success_criteria,
            'max_eval_steps': self.max_eval_steps,
            'eval_episodes': self.eval_episodes,
            'initial_timesteps': self.initial_timesteps,
            'num_envs': self.num_envs,
            'num_evals': self.num_evals,
            'eval_seed': self.eval_seed,
            'final_eval_seed': self.final_eval_seed,
            'ppo_hyperparams': self.ppo_hyperparams,
            'reward_design_tips': self.reward_design_tips,
            'common_pitfalls': self.common_pitfalls,
            'success_patterns': self.success_patterns,
        }


class EnvironmentConfigLoader:
    """环境配置加载器"""
    
    def __init__(self, config_dir: str = "env_configs"):
        """
        初始化配置加载器
        
        Args:
            config_dir: 配置文件目录（相对于 fqy_mvp/）
        """
        self.config_dir = Path(__file__).parent / config_dir
        self.configs: Dict[str, EnvironmentConfig] = {}
        self.default_env_id = "BipedalWalker-v3"
    
    def load_all(self) -> None:
        """加载所有环境配置"""
        if not self.config_dir.exists():
            print(f"⚠️  配置目录不存在: {self.config_dir}")
            return
        
        for yaml_file in self.config_dir.glob("*.yaml"):
            try:
                env_config = EnvironmentConfig.from_yaml(str(yaml_file))
                self.configs[env_config.env_id] = env_config
                print(f"✅ 加载环境配置: {env_config.env_id}")
            except Exception as e:
                print(f"❌ 加载配置失败 {yaml_file.name}: {e}")
    
    def get(self, env_id: Optional[str] = None) -> EnvironmentConfig:
        """
        获取环境配置
        
        Args:
            env_id: 环境 ID，如果为 None 则使用默认环境
        
        Returns:
            环境配置对象
        """
        if env_id is None:
            env_id = self.default_env_id
        
        if env_id not in self.configs:
            available = ", ".join(self.configs.keys())
            raise ValueError(
                f"环境 '{env_id}' 未找到。\n"
                f"可用环境: {available}\n"
                f"请在 {self.config_dir}/ 目录添加对应的 YAML 配置文件"
            )
        
        return self.configs[env_id]
    
    def list_environments(self) -> list:
        """列出所有可用环境"""
        return list(self.configs.keys())


class PromptRenderer:
    """Prompt 模板渲染器（简化版，不依赖 Jinja2）"""
    
    @staticmethod
    def render(template: str, env_config: EnvironmentConfig) -> str:
        """
        渲染 prompt 模板
        
        Args:
            template: 模板字符串
            env_config: 环境配置
        
        Returns:
            渲染后的 prompt
        """
        # 准备替换变量
        replacements = {
            '{{env_id}}': env_config.env_id,
            '{{observation_space_desc}}': env_config.observation_space_desc,
            '{{action_space_desc}}': env_config.action_space_desc,
            '{{fitness_threshold}}': str(env_config.fitness_threshold),
            '{{success_criteria}}': env_config.success_criteria,
            '{{max_eval_steps}}': str(env_config.max_eval_steps),
            '{{eval_episodes}}': str(env_config.eval_episodes),
        }
        
        # 替换所有变量
        result = template
        for key, value in replacements.items():
            result = result.replace(key, value)
        
        # 处理条件块（简化版）
        # {% if reward_design_tips %}...{% endif %}
        if env_config.reward_design_tips:
            result = result.replace('{% if reward_design_tips %}', '')
            result = result.replace('{% endif %}', '')
            result = result.replace('{{reward_design_tips}}', env_config.reward_design_tips)
        else:
            # 移除整个条件块
            import re
            result = re.sub(
                r'{%\s*if\s+reward_design_tips\s*%}.*?{%\s*endif\s*%}',
                '',
                result,
                flags=re.DOTALL
            )
        
        # 处理 common_pitfalls
        if env_config.common_pitfalls:
            result = result.replace('{% if common_pitfalls %}', '')
            result = result.replace('{{common_pitfalls}}', env_config.common_pitfalls)
        else:
            result = re.sub(
                r'{%\s*if\s+common_pitfalls\s*%}.*?{%\s*endif\s*%}',
                '',
                result,
                flags=re.DOTALL
            )
        
        return result


# 全局配置加载器实例
_config_loader: Optional[EnvironmentConfigLoader] = None


def get_config_loader() -> EnvironmentConfigLoader:
    """获取全局配置加载器实例"""
    global _config_loader
    if _config_loader is None:
        _config_loader = EnvironmentConfigLoader()
        _config_loader.load_all()
    return _config_loader


def get_env_config(env_id: Optional[str] = None) -> EnvironmentConfig:
    """
    获取环境配置（便捷函数）
    
    Args:
        env_id: 环境 ID，如果为 None 则使用默认环境
    
    Returns:
        环境配置对象
    """
    loader = get_config_loader()
    return loader.get(env_id)
