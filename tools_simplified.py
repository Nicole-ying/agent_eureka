"""
简化版工具集 - 仅保留6个核心工具

工具列表：
1. train_model - 训练模型并评估（5次实验）
2. analyze_result - 读取result.json并用LLM分析成功/失败因素
3. get_best_experiments - 获取历史最佳实验记录
4. get_global_info - 获取全局信息（迭代历史、任务描述等）
5. stop - 停止实验
"""

import os
import json
import re
import ast
from typing import Dict, Any, List, Tuple
from pathlib import Path

import config
from core.base_tool import BaseTool
from utils.file_utils import list_experiments, create_experiment_folder, save_file, update_summary
from llm_utils import query_llm


# ============================================================================
# 1. 训练模型工具
# ============================================================================

class TrainModelTool(BaseTool):
    """
    训练模型工具
    
    输入：compute_reward 代码字符串
    输出：实验结果（自动进行5次评估）
    """
    
    def __init__(self):
        super().__init__(
            name="train_model",
            description="Train RL model with custom reward function and evaluate with 5 episodes",
            input_schema={
                "type": "object",
                "properties": {
                    "compute_reward": {
                        "type": "string",
                        "description": "Python code defining compute_reward method"
                    }
                },
                "required": ["compute_reward"]
            }
        )
    
    def _execute(self, compute_reward: str, **kwargs) -> Dict[str, Any]:
        from training.eureka_trainer import train_and_evaluate
        
        # 验证并修复代码
        compute_reward = self._validate_code(compute_reward)

        # 设置可见 GPU（若在 config 中指定）
        if getattr(config, "CUDA_VISIBLE_DEVICES", None):
            os.environ["CUDA_VISIBLE_DEVICES"] = str(config.CUDA_VISIBLE_DEVICES)
        
        # 创建实验文件夹
        exp_path = create_experiment_folder(config.EXPERIMENT_ROOT)
        exp_folder = os.path.basename(exp_path)
        
        # 保存代码
        code_path = os.path.join(exp_path, "compute_reward.py")
        save_file(code_path, compute_reward)
        
        print(f"   📁 实验: {exp_folder}")
        print(f"   🏃 训练中... (timesteps={config.INITIAL_TIMESTEPS})")
        
        # 训练并评估
        result = train_and_evaluate(
            config.ENV_ID,
            compute_reward,
            exp_path,
            config.INITIAL_TIMESTEPS,
            seed=config.RANDOM_SEED,
            record_gif=config.RECORD_GIF,
            device=getattr(config, "TRAIN_DEVICE", "auto"),
        )
        
        avg_reward = result['avg_reward']
        avg_fitness = result.get('avg_fitness', 0.0)
        std_fitness = result.get('std_fitness', None)
        min_fitness = result.get('min_fitness', None)
        max_fitness = result.get('max_fitness', None)
        worst_episode_length = result.get('worst_episode_length', None)
        best_episode_length = result.get('best_episode_length', None)
        eval_episodes = result.get('eval_episodes', getattr(config, 'EVAL_EPISODES', 5))
        
        print(f"   ✅ 完成")
        print(f"      Avg Reward: {avg_reward:.2f}")
        print(f"      Avg Fitness: {avg_fitness:.2f}")
        if std_fitness is not None and min_fitness is not None and max_fitness is not None:
            print(
                f"      Fitness Std: {float(std_fitness):.2f} (min={float(min_fitness):.2f}, max={float(max_fitness):.2f}, n={eval_episodes})"
            )
        if worst_episode_length is not None and best_episode_length is not None:
            print(f"      EpLen worst/best: {worst_episode_length}/{best_episode_length}")
        
        # 更新摘要
        update_summary(config.SUMMARY_CSV, {
            "exp_folder": exp_folder,
            "avg_reward": avg_reward,
            "std_reward": result.get("std_reward", ""),
            "min_reward": result.get("min_reward", ""),
            "max_reward": result.get("max_reward", ""),
            "avg_fitness": avg_fitness,
            "std_fitness": std_fitness if std_fitness is not None else "",
            "min_fitness": min_fitness if min_fitness is not None else "",
            "max_fitness": max_fitness if max_fitness is not None else "",
            "worst_episode_length": worst_episode_length if worst_episode_length is not None else "",
            "best_episode_length": best_episode_length if best_episode_length is not None else "",
            "timesteps": config.INITIAL_TIMESTEPS,
            "eval_episodes": eval_episodes,
            "seed": config.RANDOM_SEED
        })
        
        return {
            "exp_folder": exp_folder,
            "avg_reward": avg_reward,
            "avg_fitness": avg_fitness,
            "status": "success"
        }
    
    def _validate_code(self, code: str) -> str:
        """验证奖励函数代码"""
        code = code.strip()
        # 移除markdown代码块标记
        code = re.sub(r'^```(?:python)?\s*\n', '', code, flags=re.MULTILINE)
        code = re.sub(r'\n```\s*$', '', code, flags=re.MULTILINE)
        code = code.strip()
        
        if 'def ' not in code:
            raise ValueError("Code must contain a function definition")
        
        if "def compute_reward" not in code:
            raise ValueError("Code must define compute_reward function")
        
        return code


# ============================================================================
# 2. 分析结果工具（使用LLM）
# ============================================================================

class AnalyzeResultTool(BaseTool):
    """
    分析实验结果工具
    
    读取实验的result.json，调用LLM进行深入分析，
    给出成功/失败的原因以及改进建议
    """
    
    def __init__(self):
        super().__init__(
            name="analyze_result",
            description=(
                "Analyze experiment result using LLM. "
                "Provides in-depth analysis of success/failure factors and improvement suggestions."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "exp_folder": {
                        "type": "string",
                        "description": "Experiment folder name (e.g., 'exp_001')"
                    }
                },
                "required": ["exp_folder"]
            }
        )
    
    def _execute(self, exp_folder: str, **kwargs) -> Dict[str, Any]:
        # 读取result.json
        result_path = os.path.join(config.EXPERIMENT_ROOT, exp_folder, "result.json")
        if not os.path.exists(result_path):
            raise FileNotFoundError(f"Result file not found: {result_path}")
        
        with open(result_path, "r") as f:
            result = json.load(f)
        
        # 读取reward代码
        code_path = os.path.join(config.EXPERIMENT_ROOT, exp_folder, "compute_reward.py")
        reward_code = ""
        if os.path.exists(code_path):
            with open(code_path, "r") as f:
                reward_code = f.read()
        
        # 构建分析prompt
        analysis_prompt = self._build_analysis_prompt(result, reward_code, exp_folder)
        
        print(f"   🤔 正在调用LLM分析实验结果...")
        
        # 调用LLM
        llm_response = query_llm(analysis_prompt)

        # 生成结构化摘要（用于人类快速阅读 & 后续 prompt 注入）
        llm_summary = ""
        try:
            from agentic_llm_simplified import _summarize_llm_analysis

            llm_summary = _summarize_llm_analysis(llm_response, max_each=4)
        except Exception:
            llm_summary = ""
        
        # 保存分析结果
        analysis = {
            "exp_folder": exp_folder,
            "llm_analysis": llm_response,
            "llm_analysis_summary": llm_summary,
            "metrics": {
                "avg_fitness": result.get("avg_fitness", 0),
                "avg_reward": result.get("avg_reward", 0),
                "avg_episode_length": self._avg(result.get("episode_lengths", []))
            }
        }
        
        analysis_path = os.path.join(config.EXPERIMENT_ROOT, exp_folder, "llm_analysis.json")
        with open(analysis_path, "w") as f:
            json.dump(analysis, f, indent=2, ensure_ascii=False)
        
        print(f"   ✅ 分析完成")
        
        return analysis
    
    def _build_analysis_prompt(self, result: Dict, reward_code: str, exp_folder: str) -> str:
        """构建分析prompt"""
        fitness = result.get("avg_fitness", 0)
        reward = result.get("avg_reward", 0)
        ep_lengths = result.get("episode_lengths", [])
        avg_ep_len = self._avg(ep_lengths) if ep_lengths else 0
        
        prompt = f"""你是一个强化学习专家。请分析以下实验结果，并给出详细的诊断和改进建议。

**实验信息：**
- 实验编号：{exp_folder}
- 环境：{config.ENV_ID}

**性能指标：**
- Avg Fitness Score: {fitness:.2f}  (目标：>= 300)
- Avg Reward: {reward:.2f}
- Avg Episode Length: {avg_ep_len:.1f} / {config.MAX_EVAL_STEPS}
- Episode Lengths: {ep_lengths}

**奖励函数代码：**
```python
{reward_code}
```

**重要说明：**
- **Fitness Score** 是评判标准（evaluation metric），用于衡量训练效果的好坏
  - 计算方式：基于前进距离、生存时间等因素的综合评分
  - 目标：>= 300 视为成功
- **Reward** 是你设计的奖励函数在训练过程中产生的奖励值
- **你的任务**：分析为什么当前的奖励函数设计导致 Fitness Score 低/高，以及如何改进

**请聚焦分析：**
1. **根本原因**：为什么这个实验的 Fitness Score 是 {fitness:.2f}？
   - 奖励函数的哪些组件设计得好/不好？
   - 权重设置是否合理？
   - 是否缺少关键组件？

2. **具体问题**：指出奖励函数代码中的问题
   - 逻辑错误（如条件判断错误）
   - 权重不合理（过大/过小）
   - 组件冲突（多个组件相互抵消）
   - 缺失激励（应该奖励但没奖励的行为）

3. **改进建议**：给出 3-5 条可直接执行的改进方案
   - 具体到代码层面（如"将 w_energy 从 0.01 降到 0.001"）
   - 聚焦于改进你自己设计的奖励函数，而不是模仿其他设计
   - 优先考虑简单有效的改进

**禁止事项**：
- ❌ 不要提及或对比任何"官方奖励函数"
- ❌ 不要建议完全改用某种"标准奖励"
- ✅ 专注于诊断和改进当前的奖励函数设计

请用简洁的中文回答，直接指出问题和解决方案。"""

        return prompt
    
    def _avg(self, values):
        if not values:
            return 0
        return sum(values) / len(values)


# ============================================================================
# 3. 获取最佳实验工具
# ============================================================================

class GetBestExperimentsTool(BaseTool):
    """
    获取历史最佳实验
    
    返回fitness score最高的N个实验，帮助LLM从成功案例中学习
    """
    
    def __init__(self):
        super().__init__(
            name="get_best_experiments",
            description="Get top N experiments with highest fitness scores",
            input_schema={
                "type": "object",
                "properties": {
                    "top_n": {
                        "type": "integer",
                        "description": "Number of top experiments to return",
                        "default": 3
                    }
                }
            }
        )
    
    def _execute(self, top_n: int = 3, **kwargs) -> Dict[str, Any]:
        experiments = list_experiments(config.EXPERIMENT_ROOT)
        
        if not experiments:
            return {"best_experiments": [], "message": "No experiments found"}
        
        # 收集所有实验的fitness
        exp_data = []
        for exp in experiments:
            result_path = os.path.join(config.EXPERIMENT_ROOT, exp, "result.json")
            if os.path.exists(result_path):
                with open(result_path, "r") as f:
                    result = json.load(f)
                exp_data.append({
                    "exp_folder": exp,
                    "avg_fitness": result.get("avg_fitness", float('-inf')),
                    "avg_reward": result.get("avg_reward", 0)
                })
        
        # 按fitness排序
        exp_data.sort(key=lambda x: x["avg_fitness"], reverse=True)
        
        # 返回top N
        best = exp_data[:top_n]
        
        # 读取最佳实验的代码
        for item in best:
            code_path = os.path.join(
                config.EXPERIMENT_ROOT, 
                item["exp_folder"], 
                "compute_reward.py"
            )
            if os.path.exists(code_path):
                with open(code_path, "r") as f:
                    item["reward_code"] = f.read()
        
        return {
            "best_experiments": best,
            "total_experiments": len(experiments),
            "message": f"Found {len(best)} best experiments"
        }


# ============================================================================
# 4. 获取全局信息工具
# ============================================================================

class GetGlobalInfoTool(BaseTool):
    """
    获取全局信息
    
    提供：
    - 所有实验的迭代历史
    - 任务描述
    - 环境代码（step函数）
    - 当前进度
    """
    
    def __init__(self):
        super().__init__(
            name="get_global_info",
            description="Get global information including iteration history, task description, and environment code",
            input_schema={
                "type": "object",
                "properties": {}
            }
        )
    
    def _execute(self, **kwargs) -> Dict[str, Any]:
        # 读取实验历史
        experiments = list_experiments(config.EXPERIMENT_ROOT)
        
        history = []
        best_fitness = float('-inf')
        best_exp = None
        
        for exp in experiments:
            result_path = os.path.join(config.EXPERIMENT_ROOT, exp, "result.json")
            if os.path.exists(result_path):
                with open(result_path, "r") as f:
                    result = json.load(f)
                
                fitness = result.get("avg_fitness", 0)
                history.append({
                    "exp_folder": exp,
                    "avg_fitness": fitness,
                    "avg_reward": result.get("avg_reward", 0)
                })
                
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_exp = exp
        
        # 读取任务描述（如果存在）
        task_desc_path = Path(__file__).parent / "prompts" / "task_description.txt"
        task_description = ""
        if task_desc_path.exists():
            task_description = task_desc_path.read_text(encoding="utf-8")
        
        # 读取环境代码
        env_code_info = self._get_env_code_info()
        
        return {
            "total_experiments": len(experiments),
            "experiment_history": history,
            "best_fitness": best_fitness,
            "best_exp_folder": best_exp,
            "task_description": task_description,
            "env_code_info": env_code_info,
            "target_fitness": config.SUCCESS_FITNESS_THRESHOLD
        }
    
    def _get_env_code_info(self) -> str:
        """获取环境代码信息（step函数等）"""
        # 读取环境代码文件
        env_code_path = Path(__file__).parent / "prompts" / "env_code.txt"
        if env_code_path.exists():
            return env_code_path.read_text(encoding="utf-8")
        
        # 如果文件不存在，返回简要说明
        return """
BipedalWalker-v3 环境关键信息：

**State Space (24维观测向量):**
- state[0]: hull angle
- state[1]: hull angular velocity  
- state[2]: x velocity (forward) - 关键指标
- state[3]: y velocity (vertical)
- state[4-13]: joint angles and velocities
- state[14-23]: leg contact sensors

**Action Space:**
- 4个连续动作，控制髋关节和膝关节的力矩

**官方Fitness函数（标准评估）:**
- 每一步：+forward_distance - 每帧消耗的能量
- 成功标准：fitness >= 300

**关键任务：**
让机器人向前行走，保持平衡，避免摔倒
"""


# ============================================================================
# 5. 停止工具
# ============================================================================

class StopTool(BaseTool):
    """停止实验工具"""
    
    def __init__(self):
        super().__init__(
            name="stop",
            description="Stop the experiment when goal is reached or manual intervention needed",
            input_schema={
                "type": "object",
                "properties": {
                    "reason": {
                        "type": "string",
                        "description": "Reason for stopping"
                    }
                },
                "required": ["reason"]
            }
        )
    
    def _execute(self, reason: str = "", **kwargs) -> Dict[str, Any]:
        return {
            "action": "stop",
            "reason": reason
        }
