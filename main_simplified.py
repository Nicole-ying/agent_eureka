"""main_simplified

简化版 Agentic Eureka - 最小可行验证方案

用法:
    python main_simplified.py

快速自检（不想跑很久训练时建议）：
    python main_simplified.py --smoke

说明：CLI 参数只在本次进程内覆盖 config 中的默认值，不会修改任何文件。
"""

import argparse
import os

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
    parser = argparse.ArgumentParser(description="Agentic Eureka - Simplified MVP")
    parser.add_argument("--experiment-root", type=str, default=None, help="Override config.EXPERIMENT_ROOT")
    parser.add_argument("--summary-csv", type=str, default=None, help="Override config.SUMMARY_CSV")
    parser.add_argument("--env-id", type=str, default=None, help="Override config.ENV_ID")
    parser.add_argument("--max-iterations", type=int, default=None, help="Override config.MAX_ITERATIONS")
    parser.add_argument("--timesteps", type=int, default=None, help="Override config.INITIAL_TIMESTEPS")
    parser.add_argument("--no-gif", action="store_true", help="Disable GIF recording")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast sanity run: fewer timesteps, fewer eval episodes, no GIF, fewer iterations",
    )
    args = parser.parse_args()

    if args.experiment_root:
        config.EXPERIMENT_ROOT = args.experiment_root
    if args.summary_csv:
        config.SUMMARY_CSV = args.summary_csv
    if args.env_id:
        config.ENV_ID = args.env_id
    if args.max_iterations is not None:
        config.MAX_ITERATIONS = int(args.max_iterations)
    if args.timesteps is not None:
        config.INITIAL_TIMESTEPS = int(args.timesteps)
    if args.no_gif:
        config.RECORD_GIF = False

    if args.smoke:
        # Keep this conservative: fast enough to validate the agent loop + logging.
        config.MAX_ITERATIONS = min(getattr(config, "MAX_ITERATIONS", 20), 3)
        config.INITIAL_TIMESTEPS = min(getattr(config, "INITIAL_TIMESTEPS", 500000), 5000)
        config.EVAL_EPISODES = min(getattr(config, "EVAL_EPISODES", 5), 1)
        config.MAX_EVAL_STEPS = min(getattr(config, "MAX_EVAL_STEPS", 1600), 400)
        config.RECORD_GIF = False

        # Avoid polluting the main summary during smoke runs unless user explicitly overrides.
        if not args.summary_csv:
            base = os.path.basename(getattr(config, "EXPERIMENT_ROOT", "experiments_eureka").rstrip("/"))
            config.SUMMARY_CSV = f"data_index/summary_{base}.csv"

    print("=" * 70)
    print("🤖 Agentic Eureka - Simplified MVP")
    print("=" * 70)
    print(f"  - Environment: {config.ENV_ID}")
    print(f"  - Target Fitness: >= {config.SUCCESS_FITNESS_THRESHOLD}")
    print(f"  - Max Iterations: {config.MAX_ITERATIONS}")
    print(f"  - Timesteps/Iter: {config.INITIAL_TIMESTEPS}")
    print(f"  - Eval Episodes: {getattr(config, 'EVAL_EPISODES', 5)}")
    print(f"  - Record GIF: {getattr(config, 'RECORD_GIF', True)}")
    print(f"  - Experiment Root: {config.EXPERIMENT_ROOT}")
    print(f"  - Summary CSV: {config.SUMMARY_CSV}")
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
