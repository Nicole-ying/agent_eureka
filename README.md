# fqy_mvp - Agentic Reward Designer (Simplified)

极简版自主奖励函数设计系统，用于强化学习环境。

## 📁 项目结构

```
fqy_mvp/
├── core/                      # 核心框架
│   ├── agent_executor.py      # Agent 执行器
│   ├── base_tool.py           # 工具基类
│   └── memory_store.py        # 记忆存储
│
├── prompts/                   # Prompt 模板
│   ├── system_prompt_template.txt    # 通用模板（新）
│   ├── system_prompt_simplified.txt  # 旧版（保留）
│   ├── task_description.txt          # 旧版（保留）
│   └── env_code.txt                  # 环境代码片段
│
├── env_configs/               # 环境配置（新）
│   ├── bipedal_walker.yaml    # BipedalWalker 配置
│   ├── lunar_lander.yaml      # LunarLander 配置
│   └── cartpole.yaml          # CartPole 配置
│
├── training/                  # 训练模块
│   └── eureka_trainer.py      # Eureka 训练器
│
├── utils/                     # 工具函数
│   └── file_utils.py          # 文件操作工具
│
├── envs/                      # 环境定义
│   └── bipedal_walker_eureka/ # BipedalWalker 环境
│
├── experiments_eureka/        # 实验记录（保留）
│   ├── exp_001/               # 实验 1
│   ├── exp_002/               # 实验 2
│   └── ...
│
├── data_index/                # 数据索引
│   └── summary_eureka.csv     # 实验摘要
│
├── main_simplified.py         # 主程序入口
├── agentic_llm_simplified.py  # LLM Agent 逻辑
├── env_config_loader.py       # 环境配置加载器（新）
├── tools_simplified.py        # 核心工具集
├── tools_trend_analysis.py    # 趋势分析工具
├── llm_utils.py               # LLM 调用工具
├── config.py                  # 配置文件
└── requirements.txt           # 依赖列表
```

## 🚀 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行主程序
python main_simplified.py
```

## 🔧 配置

编辑 `config.py` 修改：
- 环境 ID
- LLM 配置（Ollama）
- 训练参数
- GPU 设置

## 📊 实验记录

所有实验记录保存在 `experiments_eureka/` 目录：
- `compute_reward.py` - 奖励函数代码
- `result.json` - 训练结果
- `llm_analysis.json` - LLM 分析
- `model.zip` - 训练好的模型

## ✅ 通用 Prompt 系统

**已实现环境无关的 prompt 系统**：
- ✅ 使用模板化 prompt（`prompts/system_prompt_template.txt`）
- ✅ 环境配置文件（`env_configs/*.yaml`）
- ✅ 自动渲染环境特定的 prompt
- ✅ 支持多环境切换

### 支持的环境

- **BipedalWalker-v3** - 双足行走机器人
- **LunarLander-v2** - 月球着陆器
- **CartPole-v1** - 倒立摆

### 切换环境

编辑 `config.py`：
```python
ENV_ID = "LunarLander-v2"  # 或 "CartPole-v1"
```

### 添加新环境

1. 在 `env_configs/` 创建 YAML 配置文件
2. 定义观测空间、动作空间、成功标准
3. 添加环境特定的提示（可选）
4. 系统自动加载并渲染 prompt

## 📝 清理说明

已删除的冗余内容：
- ✅ 所有 `__pycache__` 目录
- ✅ `backup_experiments/` - 旧备份（8个备份，100+ 实验）
- ✅ `debug_llm_prompts/` - 调试 prompts（25+ 运行记录）
- ✅ `gif_replays/` - GIF 回放文件
- ✅ `docs/` - 旧文档
- ✅ 分析脚本（analysis_*.py）
- ✅ 临时文件（*.gif, *.csv, *.sh）

保留的核心内容：
- ✅ 核心代码（core/, training/, utils/）
- ✅ Prompt 模板（prompts/）
- ✅ 当前实验记录（experiments_eureka/）
- ✅ 配置和依赖（config.py, requirements.txt）
