"""
趋势分析与智能回退工具

根据实验历史自动判断：
1. 最近N次实验的趋势（进步/退步）
2. 如果持续退步，建议回退到历史最佳实验
3. 提供数据驱动的改进建议
"""

import os
import json
import pandas as pd
from typing import Dict, Any, List, Tuple, Optional
from pathlib import Path

import config
from core.base_tool import BaseTool


class AnalyzeTrendTool(BaseTool):
    """
    实验趋势分析工具
    
    功能：
    - 读取 summary_eureka.csv 分析最近N次实验趋势
    - 判断是进步还是退步
    - 如果连续退步，建议回退到历史最佳
    - 给出具体的改进方向
    """
    
    def __init__(self):
        super().__init__(
            name="analyze_trend",
            description=(
                "Analyze recent experiment trend to determine if performance is improving or declining. "
                "Suggests rollback to best experiment if continuous degradation detected."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "window_size": {
                        "type": "integer",
                        "description": "Number of recent experiments to analyze",
                        "default": 5
                    }
                }
            }
        )
    
    def _execute(self, window_size: int = 5, **kwargs) -> Dict[str, Any]:
        csv_path = config.SUMMARY_CSV
        
        if not os.path.exists(csv_path):
            return {
                "error": "Summary CSV not found",
                "suggestion": "No experiments recorded yet"
            }
        
        # 读取实验记录
        df = pd.read_csv(csv_path)
        
        if len(df) < 2:
            return {
                "total_experiments": len(df),
                "message": "Not enough experiments for trend analysis (need at least 2)"
            }
        
        # 分析趋势
        recent_df = df.tail(window_size)
        all_time_best = df.loc[df['avg_fitness'].idxmax()]
        
        # 计算趋势指标
        recent_fitness = recent_df['avg_fitness'].tolist()
        trend_direction = self._calculate_trend(recent_fitness)
        
        # 判断是否需要回退
        should_rollback = self._should_rollback(recent_df, all_time_best)
        
        # 构建分析报告
        analysis = {
            "total_experiments": len(df),
            "recent_window": window_size,
            "recent_experiments": recent_df[['exp_folder', 'avg_fitness']].to_dict('records'),
            "trend": {
                "direction": trend_direction,  # "improving", "declining", "unstable"
                "recent_best": float(recent_df['avg_fitness'].max()),
                "recent_worst": float(recent_df['avg_fitness'].min()),
                "recent_mean": float(recent_df['avg_fitness'].mean()),
            },
            "all_time_best": {
                "exp_folder": all_time_best['exp_folder'],
                "avg_fitness": float(all_time_best['avg_fitness']),
                "avg_reward": float(all_time_best['avg_reward'])
            },
            "rollback_recommendation": should_rollback
        }
        
        # 读取最佳实验的代码
        if should_rollback['should_rollback']:
            best_exp_folder = all_time_best['exp_folder']
            code_path = os.path.join(
                config.EXPERIMENT_ROOT,
                best_exp_folder,
                "compute_reward.py"
            )
            if os.path.exists(code_path):
                with open(code_path, 'r') as f:
                    should_rollback['best_reward_code'] = f.read()
        
        print(f"\n{'='*60}")
        print(f"📊 实验趋势分析")
        print(f"{'='*60}")
        print(f"总实验数: {len(df)}")
        print(f"分析窗口: 最近 {window_size} 次实验")
        print(f"\n趋势方向: {trend_direction}")
        print(f"  最近最好: {analysis['trend']['recent_best']:.2f}")
        print(f"  最近最差: {analysis['trend']['recent_worst']:.2f}")
        print(f"  最近平均: {analysis['trend']['recent_mean']:.2f}")
        print(f"\n历史最佳: {analysis['all_time_best']['exp_folder']}")
        print(f"  Fitness: {analysis['all_time_best']['avg_fitness']:.2f}")
        
        if should_rollback['should_rollback']:
            print(f"\n⚠️  建议回退!")
            print(f"  原因: {should_rollback['reason']}")
            print(f"  回退到: {should_rollback['rollback_to']}")
        else:
            print(f"\n✅ 继续探索")
            print(f"  {should_rollback['reason']}")
        
        print(f"{'='*60}\n")
        
        return analysis
    
    def _calculate_trend(self, fitness_scores: List[float]) -> str:
        """
        计算趋势方向
        
        Returns:
            "improving": 整体上升
            "declining": 整体下降
            "unstable": 波动较大
        """
        if len(fitness_scores) < 2:
            return "unknown"
        
        # 计算连续差值
        diffs = [fitness_scores[i] - fitness_scores[i-1] for i in range(1, len(fitness_scores))]
        
        positive_count = sum(1 for d in diffs if d > 0)
        negative_count = sum(1 for d in diffs if d < 0)
        
        if positive_count > len(diffs) * 0.6:
            return "improving"
        elif negative_count > len(diffs) * 0.6:
            return "declining"
        else:
            return "unstable"
    
    def _should_rollback(
        self, 
        recent_df: pd.DataFrame, 
        all_time_best: pd.Series
    ) -> Dict[str, Any]:
        """
        判断是否应该回退
        
        回退条件：
        1. 最近5次实验的最好结果 < 历史最佳 - 阈值
        2. 最近3次实验都在下降
        """
        recent_best_fitness = recent_df['avg_fitness'].max()
        all_time_best_fitness = all_time_best['avg_fitness']
        
        # 条件1: 最近表现远低于历史最佳
        gap = all_time_best_fitness - recent_best_fitness
        threshold = 50.0  # fitness差距阈值
        
        if gap > threshold:
            # 条件2: 检查最近3次是否都在下降
            if len(recent_df) >= 3:
                last_3 = recent_df.tail(3)['avg_fitness'].tolist()
                is_declining = all(
                    last_3[i] <= last_3[i-1] 
                    for i in range(1, len(last_3))
                )
                
                if is_declining:
                    return {
                        "should_rollback": True,
                        "reason": f"最近性能持续下降，与历史最佳差距 {gap:.1f}",
                        "rollback_to": all_time_best['exp_folder'],
                        "gap": float(gap)
                    }
        
        return {
            "should_rollback": False,
            "reason": "最近实验表现正常，继续探索新方向",
            "gap": float(gap) if gap > 0 else 0.0
        }


class SmartReflectionTool(BaseTool):
    """
    智能反思工具
    
    结合 analyze_result + analyze_trend，提供全面的诊断
    """
    
    def __init__(self):
        super().__init__(
            name="smart_reflection",
            description=(
                "Comprehensive reflection combining single experiment analysis and trend analysis. "
                "Provides actionable improvement suggestions."
            ),
            input_schema={
                "type": "object",
                "properties": {
                    "exp_folder": {
                        "type": "string",
                        "description": "Experiment folder to analyze (e.g., 'exp_084')"
                    }
                },
                "required": ["exp_folder"]
            }
        )
    
    def _execute(self, exp_folder: str, **kwargs) -> Dict[str, Any]:
        from tools_simplified import AnalyzeResultTool
        
        # 1. 分析单个实验
        analyzer = AnalyzeResultTool()
        single_analysis = analyzer._execute(exp_folder=exp_folder)
        
        # 2. 分析整体趋势
        trend_tool = AnalyzeTrendTool()
        trend_analysis = trend_tool._execute(window_size=5)
        
        # 3. 综合建议
        recommendations = self._generate_recommendations(
            single_analysis,
            trend_analysis
        )
        
        result = {
            "exp_folder": exp_folder,
            "single_experiment_analysis": single_analysis,
            "trend_analysis": trend_analysis,
            "recommendations": recommendations
        }
        
        # 保存综合分析
        analysis_path = os.path.join(
            config.EXPERIMENT_ROOT,
            exp_folder,
            "smart_reflection.json"
        )
        with open(analysis_path, 'w') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        
        print(f"\n💡 综合反思建议:")
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec}")
        
        return result
    
    def _generate_recommendations(
        self,
        single: Dict[str, Any],
        trend: Dict[str, Any]
    ) -> List[str]:
        """生成综合改进建议"""
        recommendations = []
        
        # 基于趋势的建议
        if trend.get('rollback_recommendation', {}).get('should_rollback'):
            recommendations.append(
                f"⚠️ 性能持续下降，建议回退到 {trend['rollback_recommendation']['rollback_to']} 并在此基础上微调"
            )
        
        # 基于单个实验的建议
        fitness = single.get('metrics', {}).get('avg_fitness', 0)
        
        if fitness < -50:
            recommendations.append(
                "奖励函数可能与任务目标不一致，建议重新审视组件设计"
            )
        elif fitness < 100:
            recommendations.append(
                "奖励函数方向基本正确，建议调整权重参数"
            )
        else:
            recommendations.append(
                "性能良好，可以进行细微优化或添加新的奖励组件"
            )
        
        # 趋势相关建议
        if trend.get('trend', {}).get('direction') == 'unstable':
            recommendations.append(
                "实验结果波动较大，建议减小权重调整幅度，采用更保守的迭代策略"
            )
        
        return recommendations
