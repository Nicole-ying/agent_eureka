#!/bin/bash
# 自动打包并清理现有实验进度，准备进行新一轮的独立测试

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BACKUP_DIR="archives/run_$TIMESTAMP"

echo "📦 正在将当前的实验记录归档至: $BACKUP_DIR"
mkdir -p "$BACKUP_DIR"

# 移动实验文件、模型预测 Prompt 记录、以及运行结果表格
if [ -d "experiments_eureka/exp_001" ]; then
    mv experiments_eureka/* "$BACKUP_DIR/" 2>/dev/null
    mv debug_llm_prompts/* "$BACKUP_DIR/" 2>/dev/null
    mv data_index/summary_eureka.csv "$BACKUP_DIR/" 2>/dev/null
    
    # 因为上面把夹子里的东西移走了，重新建一个空白的供后续写入
    mkdir -p data_index
    mkdir -p debug_llm_prompts
    
    echo "✅ 归档完成！所有 AI 的上下文记忆均已清空。"
else
    echo "⚠️ 未检测到可归档的 exp_ 实验，可能是一个空白的工作区。"
fi

echo "----------------------------------------"
echo "🚀 随时可以输入以下命令重新发车 (100万步长版本)："
echo "python main_simplified.py --timesteps 1000000 --max-iterations 20 --no-gif"
