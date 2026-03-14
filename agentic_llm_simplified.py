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


def _normalize_decision(raw: Any, response_text: str = "") -> Dict[str, Any]:
    """Normalize common LLM response schemas into {tool, args, reason}.

    The project prompt asks for:
      {"tool": "...", "args": {...}, "reason": "..."}

    In practice, models often output variants such as:
      - {"name": "train", "arguments": {...}}
      - {"tool_name": "analyze_result", "experiment_name": "exp_001"}
      - {"tool": "train_model"}  (missing args)

    This helper makes the executor more robust and reduces "missing required positional argument" failures.
    """
    if not isinstance(raw, dict):
        return {"tool": "get_global_info", "args": {}, "reason": "Invalid LLM decision type"}

    tool = (
        raw.get("tool")
        or raw.get("tool_name")
        or raw.get("name")
        or raw.get("action")
        or ""
    )
    tool = str(tool).strip()

    # Common aliasing / hallucinations
    if tool in {"train", "training", "run_train"}:
        tool = "train_model"
    if tool in {"analyze", "analyze_experiment"}:
        tool = "analyze_result"

    args = raw.get("args")
    if args is None:
        args = raw.get("arguments")
    if args is None:
        args = raw.get("parameters")
    if args is None:
        args = {}

    # Some models put parameters at top-level
    if not isinstance(args, dict):
        # Common pattern: args: ["exp_008"]
        if isinstance(args, list) and args:
            if tool in {"analyze_result", "smart_reflection"}:
                args = {"exp_folder": str(args[0])}
            else:
                args = {}
        else:
            args = {}

    reason = (
        raw.get("reason")
        or raw.get("rationale")
        or raw.get("why")
        or ""
    )
    if reason is None:
        reason = ""
    reason = str(reason)

    # Tool-specific arg normalization
    # Capture planning fields if model emits them at top-level
    plan_payload = None
    if "plan" in raw:
        plan_payload = raw.get("plan")
    else:
        # common alternatives
        for k in ("hypothesis", "change", "changes", "expected", "expected_effect"):
            if k in raw:
                plan_payload = {k: raw.get(k)}
                break

    if plan_payload is not None and isinstance(args, dict):
        meta = args.get("_plan")
        if not isinstance(meta, dict):
            meta = {}
        if isinstance(plan_payload, dict):
            meta.update(plan_payload)
        else:
            meta["plan"] = str(plan_payload)
        args["_plan"] = meta

    if tool == "train_model":
        # Various key names for the reward code
        if "compute_reward" not in args:
            for key in ("reward_code", "reward", "reward_function", "reward_func", "code", "compute_reward_code"):
                if key in args and isinstance(args.get(key), str) and args[key].strip():
                    args["compute_reward"] = args[key]
                    break

        # If still missing, try to extract from raw response text
        if "compute_reward" not in args or not isinstance(args.get("compute_reward"), str) or not args["compute_reward"].strip():
            if isinstance(response_text, str) and "def compute_reward" in response_text:
                start = response_text.find("def compute_reward")
                candidate = response_text[start:]

                # If the code is embedded as an escaped JSON string, unescape common sequences.
                if "\\n" in candidate and "\n" not in candidate[:200]:
                    candidate = (
                        candidate.replace("\\r", "")
                        .replace("\\n", "\n")
                        .replace("\\t", "\t")
                        .replace('\\"', '"')
                    )

                # Trim obvious JSON tail if present
                for tail in ('"}', '"},', '"\n}', '"\n},'):
                    if tail in candidate:
                        candidate = candidate.split(tail, 1)[0]
                        break

                args["compute_reward"] = candidate.strip()

    if tool in {"analyze_result", "smart_reflection"}:
        if "exp_folder" not in args:
            for key in ("experiment", "experiment_name", "exp", "folder"):
                if key in raw:
                    args["exp_folder"] = str(raw[key])
                    break
        if "exp_folder" not in args and isinstance(response_text, str):
            import re

            m = re.search(r"exp_\d{3}", response_text)
            if m:
                args["exp_folder"] = m.group(0)

    if tool == "get_best_experiments":
        if "top_n" not in args:
            for key in ("n", "k", "top"):
                if key in args:
                    try:
                        args["top_n"] = int(args[key])
                    except Exception:
                        pass
                    break

    if tool == "analyze_trend":
        if "window_size" in raw and "window_size" not in args:
            args["window_size"] = raw["window_size"]

    return {"tool": tool, "args": args, "reason": reason}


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


def _needs_global_info_refresh(memory) -> bool:
    if memory is None or not hasattr(memory, "has_context"):
        return True
    if not memory.has_context("global_info"):
        return True

    global_info = memory.get_context("global_info", {})
    if not isinstance(global_info, dict):
        return True

    return global_info.get("env_id") != getattr(config, "ENV_ID", None)


def _get_latest_successful_experiment(memory) -> Optional[Dict[str, Any]]:
    if memory is None or not hasattr(memory, "get_recent_experiments"):
        return None
    recent = memory.get_recent_experiments(limit=1)
    return recent[-1] if recent else None


def _build_planner_guidance(perception: Dict[str, Any], external_context: Dict[str, Any]) -> Dict[str, Any]:
    memory = perception.get("memory")
    recent_actions = [item for item in perception.get("recent_actions", []) if item]
    total_experiments = perception.get("total_experiments", 0)
    best_fitness = perception.get("best_fitness", float("-inf"))
    latest_exp = external_context.get("latest_exp")
    progress = perception.get("progress", {}) or {}
    latest_train = memory.get_context("latest_train_result", {}) if memory and hasattr(memory, "get_context") else {}
    diagnostics = latest_train.get("diagnostics", {}) if isinstance(latest_train, dict) else {}

    recommendations = []
    primary_tool = None
    primary_reason = None

    if _needs_global_info_refresh(memory):
        primary_tool = "get_global_info"
        primary_reason = "Environment context is missing or stale for the current ENV_ID."
        recommendations.append("Refresh environment context before designing or revising rewards.")
    elif recent_actions and recent_actions[-1] == "train_model" and latest_exp:
        primary_tool = "analyze_result"
        primary_reason = "A training run just finished; diagnose the latest experiment before proposing another reward."
        recommendations.append(f"Analyze {latest_exp} immediately to extract concrete bugs and weight issues.")
    elif diagnostics.get("reward_hacking_risk"):
        primary_tool = "smart_reflection"
        primary_reason = "Latest training shows reward/fitness mismatch signals; use comprehensive reflection before more training."
        recommendations.extend(diagnostics.get("signals", []))
    elif total_experiments >= 3 and best_fitness < 0:
        primary_tool = "analyze_trend"
        primary_reason = "Several experiments remain below zero fitness; inspect the trend before continuing blind exploration."
        recommendations.append("Look for stagnation or reward hacking across recent experiments.")
    elif total_experiments == 0:
        primary_tool = "train_model"
        primary_reason = "Environment context is available and no experiments have been run yet."
        recommendations.append("Start with a small, structured reward aligned with fitness rather than high-scale shaping.")
    else:
        primary_tool = "train_model"
        primary_reason = "Recent context and diagnostics are available; train a carefully revised reward with only 1-2 changes."
        recommendations.append("Prefer small, attributable edits over full rewrites.")

    recent_reflections = []
    if memory and hasattr(memory, "get_recent_reflections"):
        recent_reflections = memory.get_recent_reflections(limit=2)

    return {
        "primary_tool": primary_tool,
        "primary_reason": primary_reason,
        "recommendations": recommendations,
        "recent_reflections": recent_reflections,
        "latest_experiment": latest_exp,
        "progress": progress,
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

# Hard rules
- If tool is "train_model", args.compute_reward is REQUIRED (non-empty Python code string). Returning only {"tool":"train_model"} is INVALID.
- If tool is "analyze_result", args.exp_folder is REQUIRED.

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
    memory = perception.get("memory")

    # Bootstrap perception: force get_global_info once when not cached.
    try:
        if _needs_global_info_refresh(memory) and perception.get("iteration", 1) <= 2:
            return {
                "tool": "get_global_info",
                "args": {},
                "reason": "Bootstrap perception: global_info missing or stale for current environment",
            }
    except Exception:
        pass

    latest_exp = external_context.get("latest_exp")
    recent_actions = [item for item in perception.get("recent_actions", []) if item]
    if recent_actions and recent_actions[-1] == "train_model" and latest_exp:
        return {
            "tool": "analyze_result",
            "args": {"exp_folder": latest_exp},
            "reason": "Workflow guardrail: always analyze the latest experiment immediately after training.",
        }

    planner_guidance = _build_planner_guidance(perception, external_context)
    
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

    # Normalize common variants early to reduce format-related failures
    decision = _normalize_decision(decision if isinstance(decision, dict) else {}, response_text=response)
    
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

    # 避免常见“缺参导致工具执行失败”：不自动复用旧 reward，改为一次性 re-prompt 强制补齐
    tool_name = decision.get("tool")
    args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
    ctx = None

    def _ensure_context_loaded():
        nonlocal ctx
        if ctx is None:
            ctx = get_context()
        return ctx

    if tool_name == "train_model":
        compute_reward = args.get("compute_reward")
        if not isinstance(compute_reward, str) or not compute_reward.strip():
            latest_exp = _ensure_context_loaded().get("latest_exp")
            latest_code = _load_reward_code(latest_exp) if latest_exp else None
            analysis_excerpt = ""
            if latest_exp:
                try:
                    analysis_path = os.path.join(config.EXPERIMENT_ROOT, latest_exp, "llm_analysis.json")
                    if os.path.exists(analysis_path):
                        with open(analysis_path, "r", encoding="utf-8") as f:
                            analysis_data = json.load(f)
                        llm_analysis = analysis_data.get("llm_analysis", "")
                        if isinstance(llm_analysis, str):
                            analysis_excerpt = llm_analysis[:1200]
                except Exception:
                    analysis_excerpt = ""

            # One-shot repair: ask LLM to output the missing compute_reward in correct JSON format.
            repair_prompt = (
                "Your previous response chose tool=train_model but is missing args.compute_reward.\n"
                "Return JSON ONLY in the exact schema below (no extra text):\n\n"
                "{\n"
                '  \"tool\": \"train_model\",\n'
                '  \"args\": {\"compute_reward\": \"def compute_reward(self, ...):\\n    ...\\n    return total_reward, components_dict\"},\n'
                '  \"reason\": \"why this new reward should improve fitness\"\n'
                "}\n\n"
                "Constraints:\n"
                "- compute_reward must be valid Python (no markdown fences).\n"
                "- Must keep the structured components_dict with weighted values.\n"
                "- Change only 1-2 aspects vs the baseline to stay attributable.\n\n"
                + (f"Baseline reward code (reference):\n{latest_code}\n\n" if isinstance(latest_code, str) and latest_code.strip() else "")
                + (f"Latest analysis excerpt (apply suggestions):\n{analysis_excerpt}\n\n" if analysis_excerpt else "")
            )

            repaired_raw = query_llm(repair_prompt)
            repaired = safe_parse_json(repaired_raw)
            repaired = _normalize_decision(repaired if isinstance(repaired, dict) else {}, response_text=repaired_raw)
            repaired = _validate_and_fix_decision(repaired)

            repaired_args = repaired.get("args") if isinstance(repaired.get("args"), dict) else {}
            repaired_code = repaired_args.get("compute_reward")
            if repaired.get("tool") == "train_model" and isinstance(repaired_code, str) and repaired_code.strip():
                decision = repaired
                decision["reason"] = (decision.get("reason") or "") + " | missing-arg repair"
            else:
                total_exps = _ensure_context_loaded().get("total_experiments", 0)
                if isinstance(total_exps, int) and total_exps > 0:
                    decision = {
                        "tool": "get_best_experiments",
                        "args": {"top_n": 3},
                        "reason": "train_model缺少compute_reward；格式修复失败，先拉取最佳实验作为可写 reward 的材料",
                    }
                else:
                    decision = {
                        "tool": "get_global_info",
                        "args": {},
                        "reason": "train_model缺少compute_reward；格式修复失败且无历史实验，先获取上下文",
                    }

    if tool_name == "analyze_result":
        exp_folder = args.get("exp_folder")
        if not isinstance(exp_folder, str) or not exp_folder.strip():
            latest_exp = _ensure_context_loaded().get("latest_exp")
            repair_prompt = (
                "Your previous response chose tool=analyze_result but is missing args.exp_folder.\n"
                "Return JSON ONLY in the exact schema below (no extra text):\n\n"
                "{\n"
                '  \"tool\": \"analyze_result\",\n'
                '  \"args\": {\"exp_folder\": \"exp_XXX\"},\n'
                '  \"reason\": \"why analyze this experiment\"\n'
                "}\n\n"
                + (f"Hint: latest experiment is {latest_exp}.\n" if latest_exp else "")
            )
            repaired_raw = query_llm(repair_prompt)
            repaired = safe_parse_json(repaired_raw)
            repaired = _normalize_decision(repaired if isinstance(repaired, dict) else {}, response_text=repaired_raw)
            repaired = _validate_and_fix_decision(repaired)
            repaired_args = repaired.get("args") if isinstance(repaired.get("args"), dict) else {}
            repaired_exp = repaired_args.get("exp_folder")
            if repaired.get("tool") == "analyze_result" and isinstance(repaired_exp, str) and repaired_exp.strip():
                decision = repaired
                decision["reason"] = (decision.get("reason") or "") + " | missing-arg repair"
            else:
                total_exps = _ensure_context_loaded().get("total_experiments", 0)
                if isinstance(total_exps, int) and total_exps > 0:
                    decision = {
                        "tool": "get_best_experiments",
                        "args": {"top_n": 3},
                        "reason": "analyze_result缺少exp_folder；格式修复失败，先拉取最佳实验用于选择分析对象",
                    }
                else:
                    decision = {
                        "tool": "get_global_info",
                        "args": {},
                        "reason": "analyze_result缺少exp_folder；格式修复失败且无历史实验，先获取上下文",
                    }
    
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


def _clean_md_line(line: str) -> str:
    line = line.strip()
    if not line:
        return ""
    # very light markdown cleanup
    line = line.replace("**", "")
    line = line.replace("`", "")
    # common HTML artifacts from model output (keep '<' / '>' comparisons)
    import re

    line = re.sub(r"<\s*br\s*/?>", " ; ", line, flags=re.IGNORECASE)
    # handle malformed '<br' without closing '>'
    line = line.replace("<br", " ; ")
    # strip other HTML-like tags
    line = re.sub(r"<[^>]*>", " ", line)
    # normalize whitespace
    line = " ".join(line.split())
    return line.strip()


def _extract_table_bullets(text: str, max_items: int) -> List[str]:
    """Extract compact bullets from markdown tables (common in llm_analysis)."""
    bullets: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not (line.startswith("|") and "|" in line[1:]):
            continue
        if set(line.replace("|", "").strip()) <= {"-", ":"}:
            continue
        if "组件" in line and "现状" in line:
            continue
        cols = [c.strip() for c in line.strip("|").split("|")]
        cols = [c for c in cols if c]
        if len(cols) < 2:
            continue
        comp = _clean_md_line(cols[0])
        impact = _clean_md_line(cols[2] if len(cols) >= 3 else cols[1])
        if comp in {"#", "No.", "序号"} or comp.startswith("#"):
            continue
        if impact in {"代码示例", "示例", "example"}:
            continue
        if comp and impact and comp != impact:
            bullets.append(f"{comp}: {impact}")
        if len(bullets) >= max_items:
            break
    # de-dup while preserving order
    seen = set()
    out = []
    for b in bullets:
        if b in seen:
            continue
        seen.add(b)
        out.append(b)
    return out[:max_items]


def _extract_list_bullets(text: str, max_items: int) -> List[str]:
    bullets: List[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(("- ", "• ")):
            bullets.append(_clean_md_line(line[2:]))
        else:
            import re

            m = re.match(r"^\d+\.?\s+(.*)$", line)
            if m:
                bullets.append(_clean_md_line(m.group(1)))
        if len(bullets) >= max_items:
            break
    # filter empties / junk
    cleaned: List[str] = []
    junk = {"#", "代码示例", "建议", "改进建议"}
    for b in bullets:
        b = _clean_md_line(b)
        if not b:
            continue
        if b in junk:
            continue
        if b.startswith("#:") or b.startswith("# "):
            continue
        cleaned.append(b)
    bullets = cleaned
    return bullets[:max_items]


def _summarize_llm_analysis(llm_analysis: Any, max_each: int = 4) -> str:
    """Summarize analysis into structured, bullet-style reasons/problems/suggestions.

    Goal: keep it short, actionable, and stable-length for prompt injection.
    """
    if isinstance(llm_analysis, dict):
        if any(key in llm_analysis for key in ("evidence", "hypotheses", "action_plan", "guardrails")):
            parts: List[str] = []
            evidence = llm_analysis.get("evidence") or []
            hypotheses = llm_analysis.get("hypotheses") or []
            action_plan = llm_analysis.get("action_plan") or []
            guardrails = llm_analysis.get("guardrails") or []

            if evidence:
                parts.append("Evidence:")
                for item in evidence[:max_each]:
                    parts.append(f"- {_clean_md_line(str(item))}")
            if hypotheses:
                parts.append("Hypotheses:")
                for item in hypotheses[:max_each]:
                    parts.append(f"- {_clean_md_line(str(item))}")
            if action_plan:
                parts.append("Action Plan:")
                for item in action_plan[:max_each]:
                    if isinstance(item, dict):
                        parts.append(f"- {_clean_md_line(str(item.get('change', '')))}")
                    else:
                        parts.append(f"- {_clean_md_line(str(item))}")
            if guardrails:
                parts.append("Guardrails:")
                for item in guardrails[:max_each]:
                    parts.append(f"- {_clean_md_line(str(item))}")
            if llm_analysis.get("confidence"):
                parts.append(f"Confidence: {_clean_md_line(str(llm_analysis.get('confidence')))}")
            return "\n".join([p for p in parts if p]).strip()

        issues = llm_analysis.get("identified_issues") or llm_analysis.get("issues") or []
        improvements = llm_analysis.get("suggested_improvements") or llm_analysis.get("improvements") or []
        parts: List[str] = []
        if issues:
            parts.append("Root Causes / Problems:")
            for it in (issues[:max_each] if isinstance(issues, list) else [str(issues)]):
                parts.append(f"- {_clean_md_line(str(it))}")
        if improvements:
            parts.append("Suggestions:")
            for it in (improvements[:max_each] if isinstance(improvements, list) else [str(improvements)]):
                parts.append(f"- {_clean_md_line(str(it))}")
        return "\n".join([p for p in parts if p]).strip()

    if not isinstance(llm_analysis, str):
        llm_analysis = str(llm_analysis)

    text = llm_analysis
    lower = text.lower()

    def slice_between(start_keys: List[str], end_keys: List[str]) -> str:
        start = None
        for k in start_keys:
            idx = lower.find(k.lower())
            if idx != -1:
                start = idx
                break
        if start is None:
            return ""
        end = None
        for k in end_keys:
            idx = lower.find(k.lower(), start + 1)
            if idx != -1:
                end = idx
                break
        return text[start:end].strip() if end else text[start:].strip()

    causes_block = slice_between(["根本原因", "1."], ["具体问题", "2.", "改进建议", "3."])
    problems_block = slice_between(["具体问题", "2."], ["改进建议", "3.", "代码片段", "4."])
    suggest_block = slice_between(["改进建议", "3."], ["代码片段", "4."])

    causes = _extract_table_bullets(causes_block, max_each)
    if not causes:
        causes = _extract_list_bullets(causes_block, max_each)

    problems = _extract_list_bullets(problems_block, max_each)

    suggestions = _extract_list_bullets(suggest_block, max_each + 1)
    if not suggestions:
        suggestions = _extract_table_bullets(suggest_block, max_each + 1)

    parts: List[str] = []
    if causes:
        parts.append("Root Causes:")
        parts.extend([f"- {c}" for c in causes])
    if problems:
        parts.append("Problems:")
        parts.extend([f"- {p}" for p in problems])
    if suggestions:
        parts.append("Suggestions:")
        parts.extend([f"- {s}" for s in suggestions])

    # If parsing failed, keep a minimal excerpt (still bounded by lines)
    if not parts:
        excerpt_lines = [_clean_md_line(l) for l in text.splitlines() if _clean_md_line(l)]
        excerpt_lines = excerpt_lines[:12]
        return "\n".join(excerpt_lines)

    return "\n".join(parts).strip()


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

    def _truncate_text_block(text: str, *, max_chars: int = 1400, max_lines: int = 28) -> str:
        if not isinstance(text, str):
            return ""
        cleaned_lines = [l.rstrip() for l in text.splitlines()]
        cleaned_lines = [l for l in cleaned_lines if l.strip()]
        if not cleaned_lines:
            return ""
        cleaned_lines = cleaned_lines[:max_lines]
        out = "\n".join(cleaned_lines)
        if len(out) > max_chars:
            out = out[:max_chars].rstrip()
        return out

    def _excerpt_around_keyword(text: str, keyword: str, *, radius_lines: int = 10, max_chars: int = 1400) -> str:
        if not isinstance(text, str) or not text.strip() or not keyword:
            return ""
        lines_local = text.splitlines()
        hit_idx = None
        for i, l in enumerate(lines_local):
            if keyword in l:
                hit_idx = i
                break
        if hit_idx is None:
            return ""
        start = max(0, hit_idx - radius_lines)
        end = min(len(lines_local), hit_idx + radius_lines + 1)
        block = "\n".join(lines_local[start:end]).strip()
        if len(block) > max_chars:
            block = block[:max_chars].rstrip()
        return block
    
    # 添加已获取的全局信息摘要（如果存在）
    if perception:
        memory = perception.get("memory")
        planner_guidance = _build_planner_guidance(perception, context)

        lines.append("\n" + "="*50)
        lines.append("🧭 Planner guidance:")
        lines.append("="*50)
        lines.append(f"Recommended next tool: {planner_guidance['primary_tool']}")
        lines.append(f"Reason: {planner_guidance['primary_reason']}")
        if planner_guidance.get("recommendations"):
            lines.append("Planning notes:")
            for rec in planner_guidance["recommendations"][:4]:
                lines.append(f"- {rec}")
        lines.append("Follow this guidance unless you can clearly justify a better alternative.")

        if memory and memory.has_context("global_info"):
            global_info = memory.get_context("global_info")
            lines.append("\n" + "="*50)
            lines.append("📚 Environment info summary:")
            lines.append("="*50)

            env_profile = global_info.get("env_profile", {})
            env_id = global_info.get("env_id")
            if env_id:
                lines.append(f"Environment ID: {env_id}")
            if env_profile:
                lines.append(f"Eval episodes: {env_profile.get('eval_episodes')}")
                lines.append(f"Max eval steps: {env_profile.get('max_eval_steps')}")
                lines.append(f"Fitness threshold: {env_profile.get('fitness_threshold')}")
            
            task_desc = global_info.get("task_description", "")
            if task_desc:
                excerpt = _truncate_text_block(task_desc, max_chars=1200, max_lines=24)
                lines.append("Task description (excerpt):")
                lines.append(excerpt)
                lines.append("... (full cached in memory.global_info.task_description)")
            
            env_code = global_info.get("env_code_info", "")
            if env_code:
                excerpt = (
                    _excerpt_around_keyword(env_code, "compute_reward", radius_lines=12, max_chars=1200)
                    or _truncate_text_block(env_code, max_chars=1200, max_lines=24)
                )
                lines.append("\nEnvironment code (excerpt):")
                lines.append(excerpt)
                lines.append("... (full cached in memory.global_info.env_code_info)")
            
            lines.append("="*50)
            lines.append("💡 You already have the environment info; design the reward based on it.")

        if memory and hasattr(memory, "get_recent_reflections"):
            reflections = memory.get_recent_reflections(limit=3)
            if reflections:
                lines.append("\n" + "="*60)
                lines.append("🧠 Reflection memory:")
                lines.append("="*60)
                for item in reflections[-3:]:
                    source_tool = item.get("source_tool", "reflection")
                    exp_folder = item.get("exp_folder") or "n/a"
                    summary = item.get("summary")
                    lines.append(f"- {source_tool} ({exp_folder})")
                    if isinstance(summary, list):
                        for entry in summary[:3]:
                            lines.append(f"  • {entry}")
                    elif isinstance(summary, str) and summary.strip():
                        lines.append(f"  {summary[:500]}")
    
    # 🎯 核心功能：注入最近的分析结果（摘要版，防止 prompt 失控变长）
    if perception and total_exp > 0:
        memory = perception.get("memory")
        if memory:
            # 只注入最近1次实验，且对代码/分析做截断
            recent_analyses = _load_recent_analyses(max_count=1)
            if recent_analyses:
                lines.append("\n" + "="*60)
                lines.append("📋 Recent experiment diagnostics (summary reference):")
                lines.append("="*60)
                
                for analysis_data in recent_analyses:
                    exp_folder = analysis_data.get("exp_folder", "unknown")
                    # Prefer precomputed short summary if available
                    llm_analysis_summary = analysis_data.get("llm_analysis_summary")
                    llm_analysis = llm_analysis_summary if llm_analysis_summary else analysis_data.get("llm_analysis", {})
                    metrics = analysis_data.get("metrics", {})
                    
                    lines.append(f"\n📊 {exp_folder}:")
                    lines.append(f"   fitness: {metrics.get('avg_fitness', 0):.2f}")
                    
                    # 添加LLM诊断摘要（结构化、条目化、限条数）
                    summary = llm_analysis if llm_analysis_summary else _summarize_llm_analysis(llm_analysis, max_each=4)
                    if summary:
                        lines.append("   🧠 Analysis summary:")
                        for l in summary.split('\n'):
                            lines.append(f"   {l}")
                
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
                    lines.append("Use analysis to derive evidence, hypotheses, and a minimal-change plan before the next mutation.")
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

    # ✅ 增强感知：注入最近几次 action 的执行结果（短摘要，不让 prompt 失控）
    if perception:
        history = perception.get("history") or []
        if isinstance(history, list) and history:
            tail = history[-3:]
            lines.append("\n" + "="*60)
            lines.append("🧾 Recent action outcomes (for planning):")
            lines.append("="*60)
            for h in tail:
                if not isinstance(h, dict):
                    continue
                tool = h.get("tool")
                it = h.get("iteration")
                result = h.get("result") or {}
                success = result.get("success")
                out = result.get("output") or {}
                err = result.get("error")

                status = "OK" if success else "FAIL"
                summary = ""
                if isinstance(out, dict):
                    if tool == "train_model":
                        exp = out.get("exp_folder")
                        fit = out.get("avg_fitness")
                        if exp is not None or fit is not None:
                            summary = f" exp={exp} fitness={fit}"
                    if tool == "analyze_result":
                        exp = out.get("exp_folder") if isinstance(out, dict) else None
                        if exp:
                            summary = f" exp={exp}"
                if not success and isinstance(err, str) and err:
                    summary = f" error={err[:120]}" + ("..." if len(err) > 120 else "")

                lines.append(f"- iter {it}: {tool} => {status}{summary}")
    

    # ---------------- 注入：Stuck Detection（不自动泄漏最佳代码） ---------------- #
    if perception and perception.get("memory"):
        mem = perception.get("memory")
        if hasattr(mem, 'get_all_experiments'):
            exps = mem.get_all_experiments()
            best_exp = mem.get_best_experiment()
            
            if len(exps) >= 3 and best_exp:
                recent_3 = exps[-3:]
                best_fit_val = best_exp.get('fitness', 0)
                
                is_stuck = True
                for rx in recent_3:
                    r_fit = rx.get('fitness', -1000)
                    if best_fit_val - r_fit < 50 and r_fit > 0:
                        is_stuck = False
                        break
                        
                if is_stuck and best_fit_val > 0:
                    lines.append("\n" + "🔥"*20)
                    lines.append("【SYSTEM CRITICAL WARNING】: YOU ARE SEVERELY STUCK OR DEGRADING!")
                    lines.append("Your last 3 experiments performed extremely poorly compared to your best record (" + str(round(best_fit_val, 2)) + ").")
                    lines.append("You are in a reward-hacking or parameter-overfitting loop.")
                    lines.append("Do not respond by rewriting everything. Use structured reflection or explicit historical comparison first.")
                    lines.append("🔥"*20)
    # ---------------- 注入完毕 ---------------- #

    # 添加状态提示（不要用"第一次迭代"这种误导性词汇）
    if best_fitness >= target:
        lines.append(f"\n✅ Target achieved!")
    elif total_exp == 0:
        lines.append(f"\n📊 Progress: no training runs yet.")
    else:
        lines.append(f"\n📊 Progress: {total_exp} training runs completed.")
    
    return "\n".join(lines)
