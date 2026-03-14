#!/bin/bash
# 自动打包并清理现有实验进度，准备进行新一轮的独立测试

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
BACKUP_DIR="archives/run_$TIMESTAMP"

has_archivable_experiments=false

if [ -d "experiments_eureka" ]; then
    while IFS= read -r entry; do
        name=$(basename "$entry")
        if [ "$name" != "__init__.py" ] && [ "$name" != "__pycache__" ]; then
            has_archivable_experiments=true
            break
        fi
    done < <(find experiments_eureka -mindepth 1 -maxdepth 1)
fi

echo "📦 正在将当前的实验记录归档至: $BACKUP_DIR"
mkdir -p "$BACKUP_DIR"

# 移动实验文件、模型预测 Prompt 记录、以及运行结果表格
if [ "$has_archivable_experiments" = true ]; then
    find experiments_eureka -mindepth 1 -maxdepth 1 \
        ! -name "__init__.py" \
        ! -name "__pycache__" \
        -exec mv {} "$BACKUP_DIR/" \; 2>/dev/null

    if [ -d "debug_llm_prompts" ]; then
        find debug_llm_prompts -mindepth 1 -maxdepth 1 -exec mv {} "$BACKUP_DIR/" \; 2>/dev/null
    fi

    if [ -d "data_index" ]; then
        find data_index -mindepth 1 -maxdepth 1 -name "summary*.csv" -exec mv {} "$BACKUP_DIR/" \; 2>/dev/null
    fi

    mkdir -p experiments_eureka
    touch experiments_eureka/__init__.py
    mkdir -p data_index
    mkdir -p debug_llm_prompts

    echo "✅ 归档完成！当前实验目录、LLM 调试记录和 summary CSV 已打包。"
else
    echo "⚠️ 未检测到可归档的 exp_ 实验，可能是一个空白的工作区。"
fi

echo "----------------------------------------"
echo "🚀 随时可以输入以下命令重新发车 (100万步长版本)："
echo "python main_simplified.py --timesteps 1000000 --max-iterations 20 --no-gif"
