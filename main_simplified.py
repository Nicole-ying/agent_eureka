"""main_simplified

简化版 Agentic Eureka - 最小可行验证方案

用法:
    python main_simplified.py

快速自检（不想跑很久训练时建议）：
    python main_simplified.py --smoke

说明：CLI 参数只在本次进程内覆盖 config 中的默认值，不会修改任何文件。
"""

import argparse
import json
import os
import time

import config
from env_config_loader import get_env_config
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
from utils.file_utils import ensure_dirs, create_search_run, write_run_manifest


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


def apply_environment_runtime_config(env_id: str) -> None:
    """根据 env_configs 中的配置同步运行时参数。"""
    env_config = get_env_config(env_id)
    env_slug = env_config.env_id.lower().replace("-", "_")
    env_home = os.path.join(config.EXPERIMENT_BASE_ROOT, env_slug)

    config.ENV_ID = env_config.env_id
    config.SUCCESS_FITNESS_THRESHOLD = env_config.fitness_threshold
    config.MAX_EVAL_STEPS = env_config.max_eval_steps
    config.EVAL_EPISODES = env_config.eval_episodes
    config.INITIAL_TIMESTEPS = env_config.initial_timesteps
    config.TRAIN_NUM_ENVS = getattr(env_config, "num_envs", 1)
    config.TRAIN_NUM_EVALS = getattr(env_config, "num_evals", 15)
    config.TRAIN_EVAL_SEED = getattr(env_config, "eval_seed", 5)
    config.FINAL_EVAL_SEED = getattr(env_config, "final_eval_seed", 10)
    config.PPO_HYPERPARAMS = dict(getattr(env_config, "ppo_hyperparams", {}) or {})
    config.EXPERIMENT_ROOT = env_home
    config.SUMMARY_CSV = os.path.join(env_home, "summary.csv")


def initialize_search_run() -> str:
    """初始化一次独立搜索运行。"""
    env_root = config.EXPERIMENT_ROOT
    run_id, run_root = create_search_run(env_root)
    config.RUN_ID = run_id
    config.EXPERIMENT_ROOT = run_root
    config.SUMMARY_CSV = os.path.join(run_root, "summary.csv")
    config.LLM_PROMPTS_DIR = os.path.join(run_root, "debug_llm_prompts")
    return run_root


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

    selected_env_id = args.env_id or config.ENV_ID
    apply_environment_runtime_config(selected_env_id)

    if args.experiment_root:
        config.EXPERIMENT_ROOT = args.experiment_root
    if args.summary_csv:
        config.SUMMARY_CSV = args.summary_csv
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

        pass

    if not args.experiment_root:
        run_root = initialize_search_run()
    else:
        run_root = config.EXPERIMENT_ROOT
        if not getattr(config, "RUN_ID", None):
            config.RUN_ID = os.path.basename(os.path.abspath(run_root.rstrip("/")))

    print("=" * 70)
    print("🤖 Agentic Eureka - Simplified MVP")
    print("=" * 70)
    print(f"  - Environment: {config.ENV_ID}")
    print(f"  - Target Fitness: >= {config.SUCCESS_FITNESS_THRESHOLD}")
    print(f"  - Max Iterations: {config.MAX_ITERATIONS}")
    print(f"  - Timesteps/Iter: {config.INITIAL_TIMESTEPS}")
    print(f"  - Train Envs: {getattr(config, 'TRAIN_NUM_ENVS', 1)}")
    print(f"  - Train Evals: {getattr(config, 'TRAIN_NUM_EVALS', 15)}")
    print(f"  - Eval Episodes: {getattr(config, 'EVAL_EPISODES', 5)}")
    print(f"  - Record GIF: {getattr(config, 'RECORD_GIF', True)}")
    print(f"  - Run ID: {config.RUN_ID}")
    print(f"  - Experiment Root: {config.EXPERIMENT_ROOT}")
    print(f"  - Summary CSV: {config.SUMMARY_CSV}")
    print("  - Tools: 7 tools available")
    print("  - 🧠 Full LLM autonomy enabled")
    print("=" * 70)
    
    ensure_dirs()

    manifest_path = write_run_manifest(
        run_root,
        {
            "run_id": config.RUN_ID,
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "env_id": config.ENV_ID,
            "success_threshold": config.SUCCESS_FITNESS_THRESHOLD,
            "max_iterations": config.MAX_ITERATIONS,
            "timesteps": config.INITIAL_TIMESTEPS,
            "num_envs": getattr(config, "TRAIN_NUM_ENVS", 1),
            "num_evals": getattr(config, "TRAIN_NUM_EVALS", 15),
            "eval_seed": getattr(config, "TRAIN_EVAL_SEED", 5),
            "final_eval_seed": getattr(config, "FINAL_EVAL_SEED", 10),
            "eval_episodes": config.EVAL_EPISODES,
            "max_eval_steps": config.MAX_EVAL_STEPS,
            "ppo_hyperparams": getattr(config, "PPO_HYPERPARAMS", {}),
            "search_protocol": {
                "mode": "research_strict",
                "use_only_current_run_history": True,
                "stop_patience": config.STOP_PATIENCE,
                "stop_min_delta": config.STOP_MIN_DELTA,
                "stop_min_experiments": config.STOP_MIN_EXPERIMENTS,
            },
        },
    )
    print(f"  - Run Manifest: {manifest_path}")
    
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
        if result.get("stop_reason"):
            print(f"🛑 停止原因: {result['stop_reason']}")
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
