"""
简化版 Agent 逻辑

极简设计：
- 移除所有复杂的phase管理
- 任务描述和环境代码直接在system prompt中
- 专注于奖励函数的迭代改进
"""
import json
from typing import Dict, Any, List, Optional
import os
from pathlib import Path
from datetime import datetime

import config
from llm_utils import query_llm, safe_parse_json
from utils.file_utils import list_experiments

# 为本次 main 运行创建独立的 prompt 保存子目录
_PROMPT_RUN_DIR: Optional[str] = None


def _get_prompt_run_dir() -> str:
    """返回本次运行的 prompt 保存目录，按时间戳分组，避免不同 run 混在一起。"""
    global _PROMPT_RUN_DIR
    if _PROMPT_RUN_DIR is None:
        base_dir = getattr(config, 'LLM_PROMPTS_DIR', 'debug_llm_prompts')
        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        _PROMPT_RUN_DIR = os.path.join(base_dir, f"run_{run_ts}")
        os.makedirs(_PROMPT_RUN_DIR, exist_ok=True)
    return _PROMPT_RUN_DIR


def get_context() -> Dict[str, Any]:
    """获取当前上下文信息"""
    experiments = list_experiments(config.EXPERIMENT_ROOT)
    
    best_fitness = float('-inf')
    latest_exp = None
    
    # 统计实验信息
    for exp in experiments:
        result_path = os.path.join(config.EXPERIMENT_ROOT, exp, "result.json")
        if os.path.exists(result_path):
            try:
                with open(result_path, "r") as f:
                    result = json.load(f)
                fitness = result.get("avg_fitness", float('-inf'))
                if fitness > best_fitness:
                    best_fitness = fitness
                latest_exp = exp
            except:
                pass
    
    return {
        "total_experiments": len(experiments),
        "best_fitness": best_fitness,
        "latest_exp": latest_exp,
        "target_fitness": config.SUCCESS_FITNESS_THRESHOLD
    }


def load_system_prompt(env_id: Optional[str] = None) -> str:
    """
    Load and render system prompt with environment configuration.
    
    Args:
        env_id: Environment ID (uses default if None)
    
    Returns:
        Rendered system prompt
    """
    from env_config_loader import get_env_config, PromptRenderer
    
    # 加载模板
    template_path = Path(__file__).parent / "prompts" / "system_prompt_template.txt"
    if not template_path.exists():
        # 回退到旧的硬编码 prompt
        old_prompt_path = Path(__file__).parent / "prompts" / "system_prompt_simplified.txt"
        if old_prompt_path.exists():
            print("⚠️  使用旧的硬编码 prompt（未找到模板）")
            return old_prompt_path.read_text(encoding="utf-8")
        return get_default_system_prompt()
    
    # 加载环境配置
    try:
        env_config = get_env_config(env_id)
        template = template_path.read_text(encoding="utf-8")
        
        # 渲染模板
        rendered = PromptRenderer.render(template, env_config)
        return rendered
    except Exception as e:
        print(f"⚠️  渲染 prompt 失败: {e}")
        print("⚠️  回退到默认 prompt")
        return get_default_system_prompt()


def get_default_system_prompt() -> str:
    """
    Fallback system prompt (English). Used only if prompt file is missing.
    """
    return f"""You are an autonomous reward-design expert.

# Task
Design a reward function for {config.ENV_ID} to reach fitness >= {config.SUCCESS_FITNESS_THRESHOLD}.

# Tools
- train_model(compute_reward): train the model
- get_global_info(): get task details
- analyze_result(exp_folder): analyze results
- get_best_experiments(top_n): view best experiments
- stop(reason): stop

# Output format
Return JSON: {{"tool": "<tool_name>", "args": {{}}, "reason": "<why>"}}

Note: Using fallback prompt because prompts/system_prompt_simplified.txt is missing.
"""


def _validate_and_fix_decision(decision: Dict[str, Any]) -> Dict[str, Any]:
    """
    Validate and fix LLM decisions.
    
    Common issues:
    1) LLM uses 'compute_reward' as tool name (should be 'train_model')
    2) args is not a dict
    3) Tool name not in the valid set
    4) LLM hallucinates tools like 'design_reward'
    """
    valid_tools = {
        'train_model', 'analyze_trend', 'smart_reflection', 
        'analyze_result', 'get_best_experiments', 'get_global_info', 'stop'
    }
    
    tool = decision.get('tool', '')
    args = decision.get('args', {})
    
    # 修复: design_reward 类的幻觉工具，直接提示使用 train_model
    if tool in {"design_reward", "design_reward_function", "reward_design"}:
        print(f"🔧 Fix: invalid hallucinated tool '{tool}' → fallback to get_global_info with guidance")
        return {
            "tool": "get_global_info",
            "args": {},
            "reason": (
                f"Invalid tool '{tool}'. Use train_model with a compute_reward "
                "implementation to design rewards."
            )
        }
    
    # 修复1: compute_reward → train_model
    if tool == 'compute_reward':
        print(f"🔧 自动修复: 工具名 'compute_reward' → 'train_model'")
        decision['tool'] = 'train_model'
        # 如果args是字符串，说明LLM把代码直接放在args里了
        if isinstance(args, str):
            decision['args'] = {'compute_reward': args}
            print(f"🔧 自动修复: 将字符串参数包装为 {{'compute_reward': ...}}")
    
    # 修复2: 工具名不在有效列表中
    if decision.get('tool') not in valid_tools:
        print(f"⚠️  无效工具名: {decision.get('tool')}, 使用fallback")
        return {
            "tool": "get_global_info",
            "args": {},
            "reason": f"Invalid tool '{decision.get('tool')}', falling back"
        }
    
    # 修复3: args不是dict
    if not isinstance(decision.get('args'), dict):
        print(f"🔧 自动修复: args类型错误，重置为空dict")
        decision['args'] = {}
    
    return decision


def _save_llm_prompt(
    iteration: int,
    system_prompt: str,
    user_prompt: str,
    full_prompt: str,
    response: str,
    decision: Dict[str, Any],
    stage: str = "after",
    run_dir: Optional[str] = None,
):
    """
    保存 LLM prompt 和响应到文件（用于调试）
    
    Args:
        iteration: 当前迭代次数
        system_prompt: 系统提示词
        user_prompt: 用户提示词
        full_prompt: 完整提示词
        response: LLM 响应
    decision: 解析后的决策（before 阶段可传占位）
    stage: "before"（调用前保存）或 "after"（收到响应后保存）
    run_dir: 本次运行的目录；为空则使用全局 run 目录
    """
    if not getattr(config, 'SAVE_LLM_PROMPTS', False):
        return
    
    # 创建保存目录（按 run 分组）
    prompts_dir = run_dir or _get_prompt_run_dir()
    os.makedirs(prompts_dir, exist_ok=True)
    
    # 生成文件名：iteration_XX_timestamp.md
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"iteration_{iteration:03d}_{stage}_{timestamp}.md"
    filepath = os.path.join(prompts_dir, filename)
    
    # 构建 Markdown 内容
    content = f"""# LLM Prompt - Iteration {iteration}

**时间**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**迭代次数**: {iteration}
**阶段**: {stage}
**决策工具**: {decision.get('tool', 'N/A')}

---

## 📊 决策结果

```json
{json.dumps(decision, indent=2, ensure_ascii=False)}
```

---

## 📝 完整 Prompt

### System Prompt

```
{system_prompt}
```

### User Prompt

```
{user_prompt}
```

---

## 🤖 LLM 原始响应

```
{response}
```

---

## 📏 统计信息

- **System Prompt 长度**: {len(system_prompt)} 字符
- **User Prompt 长度**: {len(user_prompt)} 字符
- **完整 Prompt 长度**: {len(full_prompt)} 字符
- **LLM 响应长度**: {len(response)} 字符
- **估计 Token 数** (按 1 token ≈ 1.5 字符):
  - System Prompt: ~{len(system_prompt) // 1.5:.0f} tokens
  - User Prompt: ~{len(user_prompt) // 1.5:.0f} tokens
  - 完整 Prompt: ~{len(full_prompt) // 1.5:.0f} tokens
  - LLM 响应: ~{len(response) // 1.5:.0f} tokens

---

## 🔍 调试检查清单

### ✅ Prompt 质量检查

- [ ] System Prompt 是否包含所有工具说明？
- [ ] User Prompt 是否包含当前状态信息？
- [ ] 是否包含历史实验的分析结果？
- [ ] 动态提醒是否合理？
- [ ] 是否有误导性说法（如"官方奖励"）？

### ✅ 响应质量检查

- [ ] LLM 是否正确解析 JSON？
- [ ] 工具名是否有效？
- [ ] 参数是否完整？
- [ ] 是否需要自动修复？

### 💡 改进建议

（在此记录你的观察和改进想法）

"""
    
    # 写入文件
    try:
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"💾 Prompt 已保存: {filepath}")
    except Exception as e:
        print(f"⚠️  保存 Prompt 失败: {e}")


def decide_action(perception: Dict[str, Any]) -> Dict[str, Any]:
    """
    决策下一步动作
    
    Args:
        perception: 当前感知到的信息
        
    Returns:
        决策字典 (tool, args, reason)
    """
    external_context = perception.get("external_context", {})
    
    # 从 config 获取环境 ID（如果有的话）
    env_id = getattr(config, 'ENV_ID', None)
    
    # 构建prompt（使用环境配置）
    system_prompt = load_system_prompt(env_id)
    
    # 构建用户prompt，传递完整的perception（包含历史记录）
    user_prompt = build_user_prompt(external_context, perception)
    
    # 组合完整prompt
    full_prompt = f"""{system_prompt}

# 当前状态
{user_prompt}

请根据当前状态，决定下一步调用哪个工具。直接输出JSON，不要有任何其他文字。
"""
    
    # 获取当前迭代次数
    current_iteration = perception.get('iteration', 0)
    run_dir = _get_prompt_run_dir()

    # 调用前先保存一次（即便后续报错，也能看到 prompt）
    _save_llm_prompt(
        iteration=current_iteration,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        full_prompt=full_prompt,
        response="",
        decision={"tool": "pending", "args": {}, "reason": "before_llm"},
        stage="before",
        run_dir=run_dir,
    )

    # 查询LLM
    response = query_llm(full_prompt)
    
    # 显示LLM原始输出（前100字符）
    print(f"📄 LLM原始输出 (前100字符): {response[:100]}")
    
    # 解析JSON
    decision = safe_parse_json(response)
    
    if not isinstance(decision, dict) or "tool" not in decision:
        # 解析失败，尝试智能推断
        print(f"\n{'='*60}")
        print(f"⚠️  解析结果无效: decision={decision}")
        print(f"{'='*60}")
        print(f"📄 LLM完整响应 (前800字符):")
        print(f"{response[:800]}")
        print(f"{'='*60}\n")
        
        # 检查是否明显想调用train_model
        if '"tool"' in response and ('compute_reward' in response or 'train_model' in response):
            # 检测是否包含Python函数定义
            if 'def compute_reward' in response:
                print(f"🤔 检测到compute_reward函数定义，尝试智能推断...")
                # 尝试提取函数代码
                import re
                # 查找def compute_reward开始到函数结束
                match = re.search(r'def compute_reward\(.*?\):(.*?)(?=\n(?:def |class |```|$))', 
                                response, re.DOTALL)
                if match:
                    func_body = "def compute_reward" + match.group(0)[len("def compute_reward"):]
                    print(f"✅ 智能推断成功：提取到函数代码 ({len(func_body)} 字符)")
                    return {
                        "tool": "train_model",
                        "args": {"compute_reward": func_body.strip()},
                        "reason": "从格式错误的响应中智能提取compute_reward"
                    }
        
        print(f"❌ 无法推断意图，使用默认动作: get_global_info")
        return {
            "tool": "get_global_info",
            "args": {},
            "reason": "LLM response parsing failed, getting context"
        }
    
    # 验证和修复决策
    decision = _validate_and_fix_decision(decision)
    
    # 保存 prompt 和响应到文件（用于调试）
    _save_llm_prompt(
        iteration=current_iteration,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        full_prompt=full_prompt,
        response=response,
        decision=decision,
        stage="after",
        run_dir=run_dir,
    )
    
    # 额外检查：如果是train_model，检查compute_reward内容
    if decision.get("tool") == "train_model" and "compute_reward" in decision.get("args", {}):
        code = decision["args"]["compute_reward"]
        print(f"🔍 检查compute_reward代码 (长度: {len(code)} 字符)")
        print(f"📝 代码开头 (前100字符): {code[:100]}")
        print(f"📝 代码结尾 (后100字符): {code[-100:]}")
        
        # 检查是否包含JSON字段（说明包含了过多内容）
        if '"env":' in code or '"steps_per_epoch":' in code or '"""}' in code:
            print(f"⚠️  警告：compute_reward代码中包含JSON字段！尝试清理...")
            # 尝试只保留到return语句
            if 'return ' in code:
                # 找到最后一个return语句的位置
                lines = code.split('\n')
                last_return_idx = -1
                for i, line in enumerate(lines):
                    if 'return ' in line:
                        last_return_idx = i
                if last_return_idx >= 0:
                    code = '\n'.join(lines[:last_return_idx+1])
                    decision["args"]["compute_reward"] = code
                    print(f"✅ 已清理，新长度: {len(code)} 字符")
    
    return decision


def _load_reward_code(exp_folder: str) -> Optional[str]:
    """读取实验的奖励函数代码"""
    import os
    
    reward_file = os.path.join(config.EXPERIMENT_ROOT, exp_folder, "compute_reward.py")
    if os.path.exists(reward_file):
        try:
            with open(reward_file, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return None
    return None


def _summarize_reward_code(code: str) -> str:
    """
    提取奖励函数的关键组件信息
    
    Args:
        code: 奖励函数代码
    
    Returns:
        简要描述，如 "3组件(forward, tilt, energy)"
    """
    import re
    
    # 尝试从components_dict中提取组件名称
    components = []
    
    # 匹配 components_dict 中的键名
    pattern = r"['\"](\w+)['\"]:\s*"
    matches = re.findall(pattern, code)
    if matches:
        # 过滤掉一些常见的非组件键
        components = [m for m in matches if m not in ['self', 'pos', 'action', 'state', 'terminated']]
    
    if components:
        return f"{len(components)}组件({', '.join(components[:5])})"  # 最多显示5个
    else:
        # 如果找不到，返回简单信息
        return "未识别组件结构"


def _load_recent_analyses(max_count: int = 2) -> List[Dict[str, Any]]:
    """
    读取最近N次实验的llm_analysis.json文件
    
    Args:
        max_count: 最多读取几个分析结果
    
    Returns:
        分析结果列表，按时间倒序
    """
    import os
    import glob
    
    analyses = []
    
    # 获取所有实验文件夹
    exp_folders = glob.glob(os.path.join(config.EXPERIMENT_ROOT, "exp_*"))
    
    # 按修改时间排序，最新的在前
    exp_folders.sort(key=lambda x: os.path.getmtime(x), reverse=True)
    
    # 读取最近的max_count个分析文件
    for exp_folder in exp_folders[:max_count]:
        analysis_path = os.path.join(exp_folder, "llm_analysis.json")
        if os.path.exists(analysis_path):
            try:
                with open(analysis_path, 'r', encoding='utf-8') as f:
                    analysis_data = json.load(f)
                    analyses.append(analysis_data)
            except Exception as e:
                print(f"⚠️  读取 {analysis_path} 失败: {e}")
                continue
    
    return analyses


def build_user_prompt(context: Dict[str, Any], perception: Optional[Dict[str, Any]] = None) -> str:
    """构建用户prompt"""
    total_exp = context.get("total_experiments", 0)
    best_fitness = context.get("best_fitness", float('-inf'))
    latest_exp = context.get("latest_exp", None)
    target = context.get("target_fitness", config.SUCCESS_FITNESS_THRESHOLD)
    
    lines = []
    lines.append(f"Experiments completed: {total_exp}")
    lines.append(f"Best fitness: {best_fitness:.2f}")
    lines.append(f"Target fitness: {target:.2f}")
    
    if latest_exp:
        lines.append(f"Latest experiment: {latest_exp}")
    
    # 添加已获取的全局信息摘要（如果存在）
    if perception:
        memory = perception.get("memory")
        if memory and memory.has_context("global_info"):
            global_info = memory.get_context("global_info")
            lines.append("\n" + "="*50)
            lines.append("📚 Environment info summary:")
            lines.append("="*50)
            
            task_desc = global_info.get("task_description", "")
            if task_desc:
                lines.append(f"Task description:\n{task_desc}")
            
            env_code = global_info.get("env_code_info", "")
            if env_code:
                lines.append(f"\nEnvironment code:\n{env_code}")
            
            lines.append("="*50)
            lines.append("💡 You already have the environment info; design the reward based on it.")
    
    # 🎯 核心功能：注入最近的分析结果（滑动窗口）
    if perception and total_exp > 0:
        memory = perception.get("memory")
        if memory:
            # 读取最近2次实验的分析结果
            recent_analyses = _load_recent_analyses(max_count=2)
            if recent_analyses:
                lines.append("\n" + "="*60)
                lines.append("📋 Recent experiment diagnostics (reference):")
                lines.append("="*60)
                
                for analysis_data in recent_analyses:
                    exp_folder = analysis_data.get("exp_folder", "unknown")
                    llm_analysis = analysis_data.get("llm_analysis", {})
                    metrics = analysis_data.get("metrics", {})
                    
                    lines.append(f"\n📊 {exp_folder}:")
                    lines.append(f"   fitness: {metrics.get('avg_fitness', 0):.2f}")
                    
                    reward_code = _load_reward_code(exp_folder)
                    if reward_code:
                        lines.append(f"   📝 Reward code:")
                        lines.append("   ```python")
                        for code_line in reward_code.split('\n'):
                            lines.append(f"   {code_line}")
                        lines.append("   ```")
                    
                    # 添加LLM的诊断内容
                    if isinstance(llm_analysis, dict):
                        if "identified_issues" in llm_analysis:
                            issues = llm_analysis["identified_issues"]
                            if issues:
                                lines.append("   🐛 Issues found:")
                                for issue in issues[:3]:
                                    lines.append(f"      - {issue}")
                        
                        if "suggested_improvements" in llm_analysis:
                            improvements = llm_analysis["suggested_improvements"]
                            if improvements:
                                lines.append("   💡 Suggested improvements:")
                                for imp in improvements[:3]:
                                    lines.append(f"      - {imp}")
                    elif isinstance(llm_analysis, str):
                        lines.append(f"   Analysis: {llm_analysis}")
                
                lines.append("="*60)
                lines.append("💡 Design improvements based on the above diagnostics!")
    
    # 显示最近的工具调用历史
    if perception:
        recent_actions = perception.get("recent_actions", [])
        if recent_actions:
            # 过滤掉None和空字符串，获取最近5次有效的工具调用
            valid_actions = [a for a in recent_actions if a]
            if valid_actions:
                actions_str = " → ".join(valid_actions[-5:])
                lines.append(f"\nRecent tools: {actions_str}")
                
                # 获取最后一个工具
                last_tool = valid_actions[-1] if valid_actions else None
                
                # 🎯 核心：训练后自然提醒分析
                if last_tool == "train_model":
                    lines.append("\n" + "="*60)
                    lines.append("🔬 Training just finished — this is the critical moment for diagnosis!")
                    lines.append("="*60)
                    lines.append("⭐ Strongly recommend calling analyze_result now to deeply analyze the latest experiment!")
                    lines.append("")
                    lines.append("analyze_result can help you:")
                    lines.append("  🐛 Find concrete bugs in the reward code (e.g., logic errors)")
                    lines.append("  ⚖️ Diagnose weighting issues (e.g., an overly large penalty)")
                    lines.append("  🎯 Identify missing reward components (e.g., should add a velocity bonus)")
                    lines.append("  💡 Provide actionable improvement suggestions (specific code tips)")
                    lines.append("")
                    if latest_exp:
                        lines.append(f"Example: analyze_result(\"{latest_exp}\")")
                    else:
                        lines.append("Example: analyze_result(\"exp_XXX\")  # replace with the latest experiment folder")
                    lines.append("")
                    lines.append("Remember: analyze_result finds ~90% of bugs and yields ~75% improvement success!")
                    lines.append("It is more specific than analyze_trend and provides actionable plans!")
                    lines.append("="*60)
                
                # 检测重复调用模式，提供明确建议（不强制）
                if len(valid_actions) >= 3:
                    last_3 = valid_actions[-3:]
                    if len(set(last_3)) == 1:  # 最近3次都是同一个工具
                        repeated_tool = last_3[0]
                        lines.append(f"\n⚠️ Detected pattern: last 3 calls were {repeated_tool}.")
                        if repeated_tool == "get_global_info" and total_exp == 0:
                            lines.append("💡 Suggestion: you've fetched global info multiple times; design a reward and run train_model.")
                        elif repeated_tool == "train_model":
                            lines.append("⚠️ Warning: 3x train_model without analysis is a failure pattern.")
                            lines.append("💡 Strongly suggest running analyze_result on the latest experiment before more training.")
                        elif repeated_tool == "analyze_trend":
                            lines.append("💡 Note: analyze_trend is high-level; analyze_result is more actionable.")
                            lines.append("   Suggest switching to analyze_result for concrete fixes.")
    
    # 添加状态提示（不要用"第一次迭代"这种误导性词汇）
    if best_fitness >= target:
        lines.append(f"\n✅ Target achieved!")
    elif total_exp == 0:
        lines.append(f"\n📊 Progress: no training runs yet.")
    else:
        lines.append(f"\n📊 Progress: {total_exp} training runs completed.")
    
    return "\n".join(lines)
