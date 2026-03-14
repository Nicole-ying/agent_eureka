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
from env_config_loader import get_env_config
from env_template_registry import resolve_env_template_path
from utils.file_utils import list_experiments, create_experiment_folder, save_file, update_summary
from llm_utils import query_llm, safe_parse_json


def _resolve_env_template_path(env_id: str) -> Path:
    try:
        return resolve_env_template_path(env_id, Path(__file__).resolve().parent)
    except Exception:
        return Path()


def _extract_code_excerpt(source: str, keyword: str, radius: int = 18) -> str:
    if not source:
        return ""

    lines = source.splitlines()
    hit_index = None
    for index, line in enumerate(lines):
        if keyword in line:
            hit_index = index
            break

    if hit_index is None:
        return "\n".join(lines[: min(len(lines), radius * 2)]).strip()

    start = max(0, hit_index - radius)
    end = min(len(lines), hit_index + radius + 1)
    return "\n".join(lines[start:end]).strip()


def _build_task_description(env_id: str) -> str:
    env_config = get_env_config(env_id)

    sections = [
        f"# {env_config.env_id} Research Brief",
        "",
        "Design a training reward that generalizes to a held-out evaluator.",
        "The evaluator formula is intentionally hidden. Use experimental evidence rather than trying to infer the exact scoring rule.",
        "",
        env_config.observation_space_desc.strip(),
        "",
        env_config.action_space_desc.strip(),
        "",
        "# Held-out Evaluation Protocol",
        f"- Target fitness threshold: {env_config.fitness_threshold}",
        f"- Evaluation episodes: {env_config.eval_episodes}",
        f"- Max evaluation steps: {env_config.max_eval_steps}",
        "- Judge reward quality from observed training outcomes, not from evaluator internals.",
    ]

    if env_config.reward_design_tips:
        sections.extend(["", "# Reward Design Tips", env_config.reward_design_tips.strip()])

    if env_config.common_pitfalls:
        sections.extend(["", "# Common Pitfalls", env_config.common_pitfalls.strip()])

    return "\n".join(section for section in sections if section is not None).strip()


def _build_env_code_info(env_id: str) -> str:
    template_path = _resolve_env_template_path(env_id)
    if template_path and template_path.exists():
        source = template_path.read_text(encoding="utf-8")
        step_excerpt = _extract_code_excerpt(source, "def step", radius=18)
        reward_call_excerpt = _extract_code_excerpt(source, "compute_reward(", radius=8)

        def _strip_hidden_evaluator_lines(block: str) -> str:
            if not block:
                return ""
            filtered = []
            for line in block.splitlines():
                lower = line.lower()
                if "compute_fitness_score" in lower or "fitness_score" in lower:
                    continue
                filtered.append(line)
            return "\n".join(filtered).strip()

        step_excerpt = _strip_hidden_evaluator_lines(step_excerpt)
        reward_call_excerpt = _strip_hidden_evaluator_lines(reward_call_excerpt)

        sections = []
        sections.append("# environment interface summary")
        sections.append("Held-out evaluator internals are intentionally omitted in research-strict mode.")
        if step_excerpt:
            sections.append("# step() excerpt")
            sections.append(step_excerpt)
        if reward_call_excerpt:
            sections.append("# compute_reward call-site excerpt")
            sections.append(reward_call_excerpt)
        return "\n\n".join(sections).strip()

    return (
        "No environment template source file is registered for the current env_id. "
        "Use env_configs data as the primary source of environment semantics."
    )


def _detect_reward_misalignment(result: Dict[str, Any]) -> Dict[str, Any]:
    avg_reward = float(result.get("avg_reward", 0.0))
    avg_fitness = float(result.get("avg_fitness", 0.0))
    best_episode_length = result.get("best_episode_length")
    reward_components = result.get("reward_components") or {}
    max_eval_steps = getattr(config, "MAX_EVAL_STEPS", None)

    signals = []

    if avg_reward > 1000 and avg_fitness < 0:
        signals.append("avg_reward is very high while avg_fitness is still negative")

    if max_eval_steps and best_episode_length is not None and best_episode_length >= max_eval_steps and avg_fitness < 0:
        signals.append("some episodes survive to max_eval_steps but fitness remains negative")

    forward_mean = reward_components.get("forward", {}).get("mean")
    if isinstance(forward_mean, (int, float)):
        dominant_components = []
        for name, stats in reward_components.items():
            if name == "forward":
                continue
            mean_value = stats.get("mean") if isinstance(stats, dict) else None
            if isinstance(mean_value, (int, float)) and abs(mean_value) > max(50.0, 2.5 * abs(forward_mean)):
                dominant_components.append(name)
        if dominant_components and avg_fitness < 0:
            signals.append(
                "non-forward components dominate reward scale: " + ", ".join(dominant_components[:4])
            )

    return {
        "reward_hacking_risk": bool(signals),
        "signals": signals,
    }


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
            ppo_hyperparams=getattr(config, "PPO_HYPERPARAMS", {}),
        )
        
        avg_reward = result['avg_reward']
        avg_fitness = result.get('avg_fitness', 0.0)
        std_fitness = result.get('std_fitness', None)
        min_fitness = result.get('min_fitness', None)
        max_fitness = result.get('max_fitness', None)
        worst_episode_length = result.get('worst_episode_length', None)
        best_episode_length = result.get('best_episode_length', None)
        eval_episodes = result.get('eval_episodes', getattr(config, 'EVAL_EPISODES', 5))
        diagnostics = _detect_reward_misalignment(result)
        
        print(f"   ✅ 完成")
        print(f"      Avg Reward: {avg_reward:.2f}")
        print(f"      Avg Fitness: {avg_fitness:.2f}")
        if std_fitness is not None and min_fitness is not None and max_fitness is not None:
            print(
                f"      Fitness Std: {float(std_fitness):.2f} (min={float(min_fitness):.2f}, max={float(max_fitness):.2f}, n={eval_episodes})"
            )
        if worst_episode_length is not None and best_episode_length is not None:
            print(f"      EpLen worst/best: {worst_episode_length}/{best_episode_length}")
        if diagnostics['reward_hacking_risk']:
            print("      ⚠️  Reward/Fitness mismatch signals detected:")
            for signal in diagnostics['signals']:
                print(f"         - {signal}")
        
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
            "std_reward": result.get("std_reward"),
            "std_fitness": std_fitness,
            "min_reward": result.get("min_reward"),
            "max_reward": result.get("max_reward"),
            "min_fitness": min_fitness,
            "max_fitness": max_fitness,
            "worst_episode_length": worst_episode_length,
            "best_episode_length": best_episode_length,
            "eval_episodes": eval_episodes,
            "training_timesteps": config.INITIAL_TIMESTEPS,
            "seed": config.RANDOM_SEED,
            "reward_components": result.get("reward_components", {}),
            "diagnostics": diagnostics,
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
        
        llm_response = query_llm(analysis_prompt)
        structured_analysis = self._normalize_analysis_response(llm_response)
        llm_summary = self._build_analysis_summary(structured_analysis)
        
        # 保存分析结果
        analysis = {
            "exp_folder": exp_folder,
            "analysis_method": "evidence-hypothesis-action",
            "llm_analysis": structured_analysis,
            "llm_analysis_raw": llm_response,
            "llm_analysis_summary": llm_summary,
            "reflection_summary": llm_summary,
            "metrics": {
                "avg_fitness": result.get("avg_fitness", 0),
                "avg_reward": result.get("avg_reward", 0),
                "avg_episode_length": self._avg(result.get("episode_lengths", [])),
                "diagnostics": result.get("diagnostics", {}),
                "reward_components": result.get("reward_components", {}),
            },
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
        reward_components = result.get("reward_components", {})
        diagnostics = result.get("diagnostics", {})
        
        prompt = f"""你是一个强化学习研究助手。请在不接触 evaluator 公式的前提下，对这次实验做结构化反思。

请只基于以下证据：训练结果、episode 长度、reward components 统计、当前 reward 代码。
不要猜测 hidden fitness evaluator 的具体实现，不要建议“模仿官方答案”。

实验编号: {exp_folder}
环境: {config.ENV_ID}
目标 fitness: >= {config.SUCCESS_FITNESS_THRESHOLD}
avg_fitness: {fitness:.2f}
avg_reward: {reward:.2f}
avg_episode_length: {avg_ep_len:.1f} / {config.MAX_EVAL_STEPS}
episode_lengths: {ep_lengths}
reward_components: {json.dumps(reward_components, ensure_ascii=False)}
diagnostics: {json.dumps(diagnostics, ensure_ascii=False)}

当前奖励函数代码:
```python
{reward_code}
```

请输出 JSON ONLY，结构严格如下：
{{
  "evidence": [
    "直接由当前指标或代码支持的观察"
  ],
  "hypotheses": [
    "对失败机制的可检验假设"
  ],
  "action_plan": [
    {{
      "change": "下一轮只做的一个局部改动",
      "rationale": "为什么这个改动针对上面的证据/假设",
      "expected_signal": "如果假设正确，下一轮哪个指标应该如何变化"
    }}
  ],
  "guardrails": [
    "下一轮明确不要做的事"
  ],
  "confidence": "low|medium|high"
}}

约束：
- evidence 必须是可观察证据，不能假装知道 hidden evaluator。
- hypotheses 必须和 evidence 对应，不能空泛。
- action_plan 最多 3 条，并且必须是最小改动，不允许整段重写。
- guardrails 要防止 reward hacking、重复失败模式、尺度爆炸。
- 不要输出 markdown，不要输出额外解释。"""

        return prompt

    def _normalize_analysis_response(self, llm_response: str) -> Dict[str, Any]:
        parsed = safe_parse_json(llm_response)
        if not isinstance(parsed, dict):
            parsed = {}

        def _as_str_list(value):
            if isinstance(value, list):
                return [str(item).strip() for item in value if str(item).strip()]
            if isinstance(value, str) and value.strip():
                return [value.strip()]
            return []

        raw_actions = parsed.get("action_plan")
        action_plan = []
        if isinstance(raw_actions, list):
            for item in raw_actions[:3]:
                if isinstance(item, dict):
                    change = str(item.get("change", "")).strip()
                    rationale = str(item.get("rationale", "")).strip()
                    expected_signal = str(item.get("expected_signal", "")).strip()
                    if change:
                        action_plan.append(
                            {
                                "change": change,
                                "rationale": rationale,
                                "expected_signal": expected_signal,
                            }
                        )
                elif isinstance(item, str) and item.strip():
                    action_plan.append({"change": item.strip(), "rationale": "", "expected_signal": ""})

        confidence = str(parsed.get("confidence", "low")).strip().lower()
        if confidence not in {"low", "medium", "high"}:
            confidence = "low"

        return {
            "evidence": _as_str_list(parsed.get("evidence"))[:4],
            "hypotheses": _as_str_list(parsed.get("hypotheses"))[:4],
            "action_plan": action_plan[:3],
            "guardrails": _as_str_list(parsed.get("guardrails"))[:4],
            "confidence": confidence,
        }

    def _build_analysis_summary(self, analysis: Dict[str, Any]) -> str:
        lines = []
        evidence = analysis.get("evidence") or []
        hypotheses = analysis.get("hypotheses") or []
        action_plan = analysis.get("action_plan") or []
        guardrails = analysis.get("guardrails") or []

        if evidence:
            lines.append("Evidence:")
            lines.extend([f"- {item}" for item in evidence[:3]])
        if hypotheses:
            lines.append("Hypotheses:")
            lines.extend([f"- {item}" for item in hypotheses[:3]])
        if action_plan:
            lines.append("Action Plan:")
            for item in action_plan[:2]:
                change = item.get("change", "")
                rationale = item.get("rationale", "")
                expected = item.get("expected_signal", "")
                parts = [change]
                if rationale:
                    parts.append(f"理由: {rationale}")
                if expected:
                    parts.append(f"预期信号: {expected}")
                lines.append(f"- {' | '.join(parts)}")
        if guardrails:
            lines.append("Guardrails:")
            lines.extend([f"- {item}" for item in guardrails[:3]])
        lines.append(f"Confidence: {analysis.get('confidence', 'low')}")
        return "\n".join(lines).strip()
    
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
    
    返回 fitness score 最高的N个实验，作为搜索历史的显式参考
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
                    "avg_reward": result.get("avg_reward", 0),
                    "diagnostics": _detect_reward_misalignment(result),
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
            analysis_path = os.path.join(config.EXPERIMENT_ROOT, item["exp_folder"], "llm_analysis.json")
            if os.path.exists(analysis_path):
                with open(analysis_path, "r", encoding="utf-8") as f:
                    analysis = json.load(f)
                item["analysis_summary"] = analysis.get("llm_analysis_summary", "")
        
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
    
    提供研究严格模式下允许暴露的上下文：
    - 所有实验的迭代历史
    - 任务描述
    - 环境接口摘要（不含 evaluator 公式）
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
        env_config = get_env_config(config.ENV_ID)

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
                    "avg_reward": result.get("avg_reward", 0),
                    "diagnostics": _detect_reward_misalignment(result),
                })
                
                if fitness > best_fitness:
                    best_fitness = fitness
                    best_exp = exp
        
        task_description = _build_task_description(config.ENV_ID)
        env_code_info = self._get_env_code_info(config.ENV_ID)

        history.sort(key=lambda item: item["avg_fitness"], reverse=True)
        
        return {
            "env_id": env_config.env_id,
            "total_experiments": len(experiments),
            "experiment_history": history,
            "best_fitness": best_fitness,
            "best_exp_folder": best_exp,
            "task_description": task_description,
            "env_code_info": env_code_info,
            "target_fitness": config.SUCCESS_FITNESS_THRESHOLD,
            "env_profile": env_config.to_dict(),
        }
    
    def _get_env_code_info(self, env_id: str) -> str:
        """获取环境代码信息（step函数等）"""
        return _build_env_code_info(env_id)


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
