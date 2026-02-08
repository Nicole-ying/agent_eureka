"""
简化版 Agentic Eureka - 最小可行验证方案

极简设计：
- 只有5个核心工具
- 任务描述和环境代码直接嵌入prompt
- 移除所有复杂的phase管理和信息收集逻辑
- 专注于奖励函数的迭代改进

用法:
    python main_simplified.py
"""

import config
from core import AgentExecutor, MemoryStore
from core.base_tool import ToolRegistry
from tools_simplified import (
    TrainModelTool,
    AnalyzeResultTool,
    GetBestExperimentsTool,
    GetGlobalInfoTool,
    StopTool
)
from tools_trend_analysis import (
    AnalyzeTrendTool,
    SmartReflectionTool
)
from agentic_llm_simplified import decide_action, get_context
from utils.file_utils import ensure_dirs


def build_tool_registry() -> ToolRegistry:
    """注册所有工具"""
    registry = ToolRegistry()
    
    # 核心训练工具
    registry.register(TrainModelTool())
    
    # 反思分析工具（新增）
    registry.register(AnalyzeTrendTool())
    registry.register(SmartReflectionTool())
    registry.register(AnalyzeResultTool())
    
    # 辅助工具
    registry.register(GetBestExperimentsTool())
    registry.register(GetGlobalInfoTool())
    registry.register(StopTool())
    
    return registry


def main():
    """主函数"""
    print("=" * 70)
    print("🤖 Agentic Eureka - Simplified MVP")
    print("=" * 70)
    print(f"  - Environment: {config.ENV_ID}")
    print(f"  - Target Fitness: >= {config.SUCCESS_FITNESS_THRESHOLD}")
    print(f"  - Max Iterations: {config.MAX_ITERATIONS}")
    print("  - Tools: 7 tools available")
    print("  - 🧠 Full LLM autonomy enabled")
    print("=" * 70)
    
    ensure_dirs()
    
    tool_registry = build_tool_registry()
    memory_store = MemoryStore(storage_path=config.EXPERIMENT_ROOT)
    
    executor = AgentExecutor(
        tool_registry=tool_registry,
        memory_store=memory_store,
        decision_provider=decide_action,
        context_provider=get_context,
        max_iterations=config.MAX_ITERATIONS,
        success_threshold=config.SUCCESS_FITNESS_THRESHOLD,
        verbose=True
    )
    
    goal = (
        f"Design an effective reward function for {config.ENV_ID} that achieves "
        f"fitness score >= {config.SUCCESS_FITNESS_THRESHOLD}."
    )
    
    try:
        result = executor.run(goal=goal)
        
        print("\n" + "=" * 70)
        print("📊 最终结果")
        print("=" * 70)
        print(f"✅ 成功: {result['success']}")
        print(f"🔄 迭代次数: {result['iterations']}")
        print(f"🧪 实验总数: {result['total_experiments']}")
        print(f"🌟 最佳 fitness: {result['best_fitness']:.2f}")
        print("=" * 70)
        
        if result["success"]:
            print("\n🎉 目标达成！")
        else:
            print("\n⚠️  未达到目标")
            
    except KeyboardInterrupt:
        print("\n\n⚠️  用户中断")
    except Exception as exc:
        print(f"\n\n❌ 运行失败: {exc}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
