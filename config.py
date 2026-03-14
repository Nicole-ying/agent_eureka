"""
Agentic Eureka MVP - Configuration
配置文件：定义所有关键参数
"""

# ==================== 环境配置 ====================
ENV_ID = "BipedalWalker-v3"
MAX_ITERATIONS = 20  # 简化后减少最大迭代次数
INITIAL_TIMESTEPS = 500000  # 训练步数（BipedalWalker 需要足够步数才能收敛）
TRAIN_NUM_ENVS = 1
TRAIN_NUM_EVALS = 15
TRAIN_EVAL_SEED = 5
FINAL_EVAL_SEED = 10
PPO_HYPERPARAMS = {}

# 随机种子（用于可重复性）
# 设置为 None 表示不固定种子
RANDOM_SEED = 42

# 设备配置
# 如果只想用特定 GPU，可设置 CUDA_VISIBLE_DEVICES，例如 "1"
CUDA_VISIBLE_DEVICES = "1"  # 设置为 None 则不修改环境变量
# 训练设备：在 CUDA_VISIBLE_DEVICES 生效后，cuda:0 指向列表中的第一个 GPU
TRAIN_DEVICE = "cuda:0"  # 可设为 "auto" 让 SB3 自动选择

# 评估配置
EVAL_EPISODES = 5  # 评估时玩几局游戏（用于计算 avg_reward 和 avg_fitness）
MAX_EVAL_STEPS = 1600  # 每局游戏最多多少步

# GIF 录制
RECORD_GIF = True  # 是否录制评估过程的 GIF

# 成功停止条件
SUCCESS_FITNESS_THRESHOLD = 300.0  # fitness score 达到此值则停止
STOP_PATIENCE = 4  # 连续多少次训练没有实质提升则停止当前搜索
STOP_MIN_DELTA = 5.0  # 视为“实质提升”的最小 fitness 增量
STOP_MIN_EXPERIMENTS = 6  # 至少做多少次训练后再启用 plateau early stop

# ==================== 文件路径配置 ====================
EXPERIMENT_BASE_ROOT = "experiments_eureka"
RUNS_DIRNAME = "runs"
RUN_ID = None
EXPERIMENT_ROOT = "experiments_eureka"
SUMMARY_CSV = "data_index/summary_eureka.csv"
LLM_PROMPTS_DIR = "debug_llm_prompts"  # 保存每次 LLM 调用的 prompt 和响应

# ==================== LLM 配置 ====================
LLM_PROVIDER = "ollama"  # 使用本地 Ollama

# Ollama 配置
OLLAMA_BASE_URL = "http://localhost:11434"  # Ollama 服务地址
OLLAMA_MODEL = "gpt-oss:20b"  # 推荐: 7B模型，速度快且效果好
# 其他可选: qwen2.5:latest, llama3.1:8b, mistral:7b
# 不推荐: gpt-oss:20b (20B太大，响应超时)

# Ollama GPU 设置（仅对由当前进程启动的 ollama serve 有效；若使用 systemd，请在服务层设置）
OLLAMA_CUDA_VISIBLE_DEVICES = "1"  # 例如 "1" 仅用 GPU1；设为 None 则不修改
OLLAMA_LLM_LIBRARY = "cuda"        # 明确使用 CUDA 后端；如无 GPU 可留空

# LLM 参数
LLM_TEMPERATURE = 0.8
LLM_MAX_TOKENS = 4096  # 生成的最大 token 数（增加以支持更复杂的分析）

# LLM Prompt 调试配置
SAVE_LLM_PROMPTS = True  # 是否保存每次 LLM 调用的 prompt 和响应（用于调试）
SAVE_PROMPT_DETAILS = True  # 是否保存详细信息（包括 system prompt 和 user prompt）
