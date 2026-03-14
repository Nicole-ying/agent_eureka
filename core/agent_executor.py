"""
AgentExecutor - Agent 决策与执行循环

这是 Agentic Eureka 框架的核心组件，实现了 Agent 的自主决策循环。

与 LangChain 的 AgentExecutor 的区别：
- 这是我们自己设计的循环逻辑，不依赖 LangChain
- 专门为 RL reward design 任务优化
- 支持可配置的工作流策略
- 集成了实验历史和反思机制

核心流程：
1. Perceive: 感知当前状态（实验历史、性能指标）
2. Decide: LLM 决策下一步动作（选择工具 + 参数）
3. Execute: 执行工具
4. Reflect: 记录结果，更新内存
5. 循环直到目标达成或达到最大迭代次数
"""

from typing import Dict, Any, List, Optional, Callable
from dataclasses import dataclass
import json
import time
from pathlib import Path

import config

from .base_tool import BaseTool, ToolRegistry, ToolResult
from .memory_store import MemoryStore


@dataclass
class AgentState:
    """
    Agent 当前状态
    
    包含 Agent 需要的所有上下文信息
    """
    iteration: int
    total_experiments: int
    best_fitness: float
    recent_actions: List[str]
    current_goal: str
    metadata: Dict[str, Any]


class AgentExecutor:
    """
    Agent 执行器
    
    负责管理 Agent 的完整生命周期：
    - 初始化工具和内存
    - 运行决策循环
    - 记录执行历史
    - 处理异常和重试
    
    使用示例：
    ```python
    executor = AgentExecutor(
        tool_registry=registry,
        memory_store=memory,
        llm_query_fn=query_llm,
        max_iterations=20
    )
    
    result = executor.run(goal="Design reward function for BipedalWalker")
    ```
    """
    
    def __init__(
        self,
        tool_registry: 'ToolRegistry',
        memory_store: 'MemoryStore',
        decision_provider: Callable,
        context_provider: Optional[Callable] = None,
        max_iterations: int = 50,
        success_threshold: float = 300.0,
        verbose: bool = True
    ):
        """
        初始化 AgentExecutor
        
        Args:
            tool_registry: 工具注册表
            memory_store: 记忆存储
            decision_provider: 决策提供者（必需）
            context_provider: 外部上下文提供者（可选）
            max_iterations: 最大迭代次数
            success_threshold: 成功阈值
            verbose: 是否打印详细信息
        """
        self.tool_registry = tool_registry
        self.memory = memory_store
        self.decision_provider = decision_provider
        self.context_provider = context_provider
        self.max_iterations = max_iterations
        self.success_threshold = success_threshold
        self.verbose = verbose
        self.state = AgentState(
            iteration=0,
            total_experiments=0,
            best_fitness=-float('inf'),
            recent_actions=[],
            current_goal="",
            metadata={}
        )
        self.state.metadata["stop_reason"] = None
    
    def run(self, goal: str, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        运行 Agent 主循环
        
        Args:
            goal: 任务目标描述
            context: 额外的上下文信息
        
        Returns:
            执行结果字典
        """
        self.state.current_goal = goal
        context = context or {}
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"🚀 Agent 启动")
            print(f"📋 目标: {goal}")
            print(f"🔧 可用工具: {', '.join(self.tool_registry.list_tools())}")
            print(f"🎯 成功阈值: fitness >= {self.success_threshold}")
            print(f"🔄 最大迭代: {self.max_iterations}")
            print(f"{'='*60}\n")
        
        for iteration in range(1, self.max_iterations + 1):
            self.state.iteration = iteration
            
            if self.verbose:
                print(f"\n{'─'*60}")
                print(f"📍 迭代 {iteration}/{self.max_iterations}")
                print(f"{'─'*60}")
            
            # 1. Perceive: 感知当前状态
            external_context = self._get_external_context(context)
            perception = self._perceive(external_context)
            
            # 2. Decide: LLM 决策
            decision = self._decide(perception)

            if not isinstance(decision, dict) or "tool" not in decision:
                if self.verbose:
                    print(f"❌ 无效决策: {decision}")
                    print("   ⚠️  跳过本次迭代")
                continue
            
            # 检查是否停止
            if decision.get("tool") == "stop":
                if self.verbose:
                    print(f"\n✅ Agent 主动停止")
                    print(f"   原因: {decision.get('reason', 'N/A')}")
                break
            
            # 3. Execute: 执行工具
            result = self._execute(decision)
            
            # 4. Reflect: 记录结果
            self._reflect(decision, result)
            
            # 5. 检查是否达到目标
            if self._check_success():
                if self.verbose:
                    print(f"\n🎉 目标达成！")
                    print(f"   最佳 fitness: {self.state.best_fitness:.2f}")
                self.state.metadata["stop_reason"] = "success_threshold_reached"
                break

            stop_reason = self._check_plateau_stop()
            if stop_reason:
                self.state.metadata["stop_reason"] = stop_reason
                if self.verbose:
                    print(f"\n🛑 提前停止当前搜索")
                    print(f"   原因: {stop_reason}")
                break
        
        # 返回最终结果
        return self._get_final_result()

    def _get_external_context(self, static_context: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """
        获取额外的上下文（如实验列表、摘要等）
        """
        if self.context_provider:
            try:
                return self.context_provider()
            except Exception as exc:
                if self.verbose:
                    print(f"⚠️  获取上下文失败: {exc}")
                return static_context or {}
        return static_context or {}
    
    def _perceive(self, external_context: Dict[str, Any]) -> Dict[str, Any]:
        """
        感知当前状态
        
        收集 Agent 需要的所有信息：
        - 实验历史
        - 性能指标
        - 最近的动作
        - 可用工具列表
        
        Returns:
            感知结果字典
        """
        history = self.memory.get_recent_history(limit=10)
        experiments = self.memory.get_all_experiments()
        best_exp = self.memory.get_best_experiment()
        if best_exp is not None:
            self.state.best_fitness = max(self.state.best_fitness, best_exp.get("fitness", -float('inf')))
        
        perception = {
            "iteration": self.state.iteration,
            "total_experiments": len(experiments),
            "best_fitness": self.state.best_fitness,
            "recent_actions": self.state.recent_actions[-5:],
            "available_tools": self.tool_registry.list_tools(),
            "history": history,
            "experiments": experiments[-5:] if experiments else [],
            "progress": self.memory.get_progress_snapshot(),
            "context": external_context,
            "external_context": external_context,
            "memory": self.memory  # 传递memory对象，以便访问cached_context
        }
        
        if self.verbose:
            print(f"👁️  感知状态:")
            print(f"   - 已完成实验: {perception['total_experiments']}")
            print(f"   - 最佳 fitness: {perception['best_fitness']:.2f}")
            safe_recent = [str(action) for action in perception['recent_actions'] if action]
            recent_display = ' → '.join(safe_recent[-3:]) if safe_recent else '无'
            print(f"   - 最近动作: {recent_display}")
        
        return perception
    
    def _decide(self, perception: Dict[str, Any]) -> Dict[str, Any]:
        """
        决策下一步动作
        
        Args:
            perception: 感知结果
        
        Returns:
            决策字典 {"tool": str, "args": dict, "reason": str}
        """
        decision = self.decision_provider(perception)
        
        if self.verbose:
            print(f"💡 决策: {decision.get('tool', 'UNKNOWN')}")
            print(f"   理由: {decision.get('reason', 'N/A')}")
            args = decision.get('args')
            if args:
                if isinstance(args, dict):
                    print(f"   参数: {list(args.keys())}")
                else:
                    print(f"   参数类型错误: {type(args).__name__} (应该是dict)")
        
        return decision
    
    def _execute(self, decision: Dict[str, Any]) -> ToolResult:
        """
        执行工具
        
        Args:
            decision: 决策字典
        
        Returns:
            工具执行结果
        """
        tool_name = decision.get("tool")
        args = decision.get("args", {})
        
        # --- Heuristic Stop / Circuit Breaker 拦截 ---
        if tool_name == "train_model" and hasattr(self.memory, 'get_all_experiments'):
            exps = self.memory.get_all_experiments()
            best_exp = self.memory.get_best_experiment()
            if len(exps) >= 3 and best_exp:
                recent_3 = exps[-3:]
                best_fit_val = best_exp.get('fitness', 0)
                is_stuck = True
                for rx in recent_3:
                    r_fit = rx.get('fitness', -1000)
                    if best_fit_val - r_fit < 50 and r_fit > 0:
                        is_stuck = False
                        break
                
                # 如果连续3次极差或者陷入死循环
                if is_stuck and best_fit_val > 0:
                    if self.verbose:
                        print(f"🛑 [HEURISTIC STOP] 熔断机制触发！禁止继续盲目调用 train_model！")
                    return ToolResult(
                        success=False,
                        output=None,
                        error="[SYSTEM CRITICAL WARNING] You are blocked from using `train_model`! Your last 3 experiments failed strictly against the best score. YOU MUST CALL `analyze_result` OR `analyze_trend` NOW to debug the fundamental issue, otherwise you will be trapped in a reward hacking loop."
                    )
        # --- 拦截结束 ---

        # 获取工具
        tool = self.tool_registry.get(tool_name)
        if tool is None:
            if self.verbose:
                print(f"❌ 工具不存在: {tool_name}")
            result = ToolResult(
                success=False,
                output=None,
                error=f"Tool not found: {tool_name}"
            )
            return result
        
        # 执行工具
        if self.verbose:
            print(f"\n⚙️  执行工具: {tool_name}")
        
        clean_args = {k: v for k, v in args.items() if k != "reason"}
        result = tool.call(**clean_args)
        
        if self.verbose:
            if result.success:
                print(f"✅ 执行成功 (耗时 {result.execution_time:.2f}s)")
            else:
                print(f"❌ 执行失败: {result.error}")

        if result.success:
            # 特殊处理：将某些工具的输出存储到上下文中，供后续prompt使用
            if tool_name == "get_global_info" and isinstance(result.output, dict):
                previous = self.memory.get_context("global_info") if self.memory.has_context("global_info") else None
                previous_env = previous.get("env_id") if isinstance(previous, dict) else None
                current_env = result.output.get("env_id") if isinstance(result.output, dict) else None
                if previous != result.output or previous_env != current_env:
                    self.memory.set_context("global_info", result.output)
                    if self.verbose:
                        print(f"📝 已刷新 global_info 上下文")
        
        return result
    
    def _reflect(self, decision: Dict[str, Any], result: ToolResult):
        """
        反思并记录结果
        
        Args:
            decision: 决策
            result: 执行结果
        """
        # 记录到内存
        self.memory.add_action(
            tool=decision.get("tool"),
            args=decision.get("args"),
            result=result.to_dict(),
            reason=decision.get("reason")
        )
        
        # 更新状态
        self.state.recent_actions.append(decision.get("tool"))
        
        # 如果是训练工具，更新实验计数和最佳 fitness
        if decision.get("tool") == "train_model" and result.success:
            self.state.total_experiments += 1
            
            output = result.output
            if isinstance(output, dict):
                fitness = output.get("avg_fitness", -float('inf'))
                if fitness > self.state.best_fitness:
                    self.state.best_fitness = fitness
                    if self.verbose:
                        print(f"🌟 新的最佳 fitness: {fitness:.2f}")
                
                exp_name = output.get("exp_folder", f"exp_{self.state.total_experiments:03d}")
                self.memory.add_experiment(
                    name=exp_name,
                    fitness=output.get("avg_fitness", 0.0),
                    reward=output.get("avg_reward", 0.0),
                    metadata={
                        "timesteps": output.get("training_timesteps"),
                        "seed": output.get("seed"),
                        "diagnostics": output.get("diagnostics", {}),
                        "std_fitness": output.get("std_fitness"),
                        "best_episode_length": output.get("best_episode_length"),
                        "worst_episode_length": output.get("worst_episode_length"),
                    }
                )
                self.memory.set_context("latest_train_result", output)
        
        if decision.get("tool") in {"analyze_result", "smart_reflection", "analyze_trend"} and result.success:
            reflection_payload = result.output if isinstance(result.output, dict) else {"raw": result.output}
            reflection_payload = {
                "source_tool": decision.get("tool"),
                "exp_folder": decision.get("args", {}).get("exp_folder"),
                "summary": reflection_payload.get("reflection_summary")
                    or reflection_payload.get("llm_analysis_summary")
                    or reflection_payload.get("recommendations")
                    or reflection_payload.get("message"),
                "payload": reflection_payload,
            }
            self.memory.add_reflection(reflection_payload)
            self.memory.set_context("latest_reflection", reflection_payload)
    
    def _check_success(self) -> bool:
        """检查是否达到成功条件"""
        return self.state.best_fitness >= self.success_threshold

    def _check_plateau_stop(self) -> Optional[str]:
        """基于当前运行的实验历史判断是否应提前停止。"""
        experiments = self.memory.get_all_experiments()
        min_experiments = getattr(config, "STOP_MIN_EXPERIMENTS", 6)
        patience = getattr(config, "STOP_PATIENCE", 4)
        min_delta = getattr(config, "STOP_MIN_DELTA", 5.0)

        if len(experiments) < max(min_experiments, patience + 1):
            return None

        best_fitness = -float("inf")
        last_improve_index = -1
        for index, experiment in enumerate(experiments):
            fitness = experiment.get("fitness", -float("inf"))
            if index == 0 or fitness > best_fitness + min_delta:
                best_fitness = fitness
                last_improve_index = index

        no_improve_count = len(experiments) - 1 - last_improve_index
        if no_improve_count >= patience:
            return (
                f"no_fitness_improvement_ge_{min_delta:.1f}_for_{no_improve_count}_experiments"
            )

        return None
    
    def _get_final_result(self) -> Dict[str, Any]:
        """获取最终结果"""
        return {
            "success": self._check_success(),
            "iterations": self.state.iteration,
            "total_experiments": self.state.total_experiments,
            "best_fitness": self.state.best_fitness,
            "stop_reason": self.state.metadata.get("stop_reason"),
            "history": self.memory.get_all_history()
        }
