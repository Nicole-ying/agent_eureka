"""
File Utils - 文件工具
文件和目录操作的辅助函数
"""

import os
import csv
import json
import time
import config


def ensure_dirs():
    """
    确保所有必要的目录存在
    """
    # 创建实验根目录
    os.makedirs(config.EXPERIMENT_ROOT, exist_ok=True)
    
    # 创建 data_index 目录
    os.makedirs(os.path.dirname(config.SUMMARY_CSV), exist_ok=True)
    
    # 如果 summary.csv 不存在，创建并写入表头
    # 说明：字段可扩展；新增的评估方差诊断字段用于快速识别“偶发翻车”
    summary_fieldnames = [
        "exp_folder",
        "avg_reward",
        "std_reward",
        "min_reward",
        "max_reward",
        "avg_fitness",
        "std_fitness",
        "min_fitness",
        "max_fitness",
        "worst_episode_length",
        "best_episode_length",
        "timesteps",
        "eval_episodes",
        "seed",
        "timestamp",
    ]
    summary_path = config.SUMMARY_CSV
    
    if not os.path.exists(summary_path) or os.path.getsize(summary_path) == 0:
        with open(summary_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
            writer.writeheader()
    else:
        with open(summary_path, newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            current_header = next(reader, [])
        
        if current_header != summary_fieldnames:
            # 读取现有数据并按照新字段顺序回写
            with open(summary_path, newline="", encoding="utf-8") as f:
                data_reader = csv.DictReader(f)
                existing_rows = list(data_reader)
            
            with open(summary_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=summary_fieldnames)
                writer.writeheader()
                for row in existing_rows:
                    upgraded = {key: row.get(key, "") for key in summary_fieldnames}
                    writer.writerow(upgraded)


def create_search_run(env_root, run_id=None):
    """为一次独立搜索创建运行目录，按启动时间分组，接近 stable-eureka。"""
    os.makedirs(env_root, exist_ok=True)

    if not run_id:
        run_id = time.strftime("%Y-%m-%d-%H-%M")

    run_root = os.path.join(env_root, run_id)

    if os.path.exists(run_root):
        suffix = time.strftime("%S")
        run_id = f"{run_id}-{suffix}"
        run_root = os.path.join(env_root, run_id)

    os.makedirs(run_root, exist_ok=True)
    return run_id, run_root


def write_run_manifest(run_root, manifest):
    """写入本次搜索的运行元信息。"""
    path = os.path.join(run_root, "run_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return path


def list_experiments(root):
    """
    列出所有实验文件夹
    
    Args:
        root: 实验根目录
    
    Returns:
        实验文件夹列表（已排序）
    """
    if not os.path.exists(root):
        return []
    
    experiments = [
        d for d in os.listdir(root)
        if os.path.isdir(os.path.join(root, d))
    ]
    
    return sorted(experiments)


def create_experiment_folder(root):
    """
    创建新的实验文件夹
    
    Args:
        root: 实验根目录
    
    Returns:
        新实验文件夹的完整路径
    """
    experiments = list_experiments(root)
    idx = len(experiments) + 1
    folder_name = f"exp_{idx:03d}"
    path = os.path.join(root, folder_name)
    os.makedirs(path, exist_ok=True)
    return path


def save_file(path, content):
    """
    保存文件
    
    Args:
        path: 文件路径
        content: 文件内容（字符串）
    """
    # 确保目录存在
    directory = os.path.dirname(path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
    
    # 写入文件
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def read_file(path):
    """
    读取文件
    
    Args:
        path: 文件路径
    
    Returns:
        文件内容（字符串）
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")
    
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def read_summary(csv_path):
    """
    读取摘要CSV
    
    Args:
        csv_path: CSV文件路径
    
    Returns:
        记录列表（字典列表）
    """
    if not os.path.exists(csv_path):
        return []
    
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def update_summary(csv_path, record):
    """
    更新摘要CSV（追加记录）
    
    Args:
        csv_path: CSV文件路径
        record: 记录字典
    """
    # 添加时间戳
    if "timestamp" not in record:
        record["timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    
    # 确保目录存在
    directory = os.path.dirname(csv_path)
    if directory and not os.path.exists(directory):
        os.makedirs(directory, exist_ok=True)
    
    # 🔧 固定字段顺序，确保 header 和数据一致
    fieldnames = [
        "exp_folder",
        "avg_reward",
        "std_reward",
        "min_reward",
        "max_reward",
        "avg_fitness",
        "std_fitness",
        "min_fitness",
        "max_fitness",
        "worst_episode_length",
        "best_episode_length",
        "timesteps",
        "eval_episodes",
        "seed",
        "timestamp",
    ]
    
    # 检查文件是否存在或为空
    file_exists = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    
    # 追加记录
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        
        # 如果文件不存在或为空，先写入表头
        if not file_exists:
            writer.writeheader()
        
        writer.writerow(record)
