"""研究严格版趋势分析与结构化反思工具。"""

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
        
        reflection_plan = self._build_reflection_plan(analysis, recent_df)
        analysis["reflection_plan"] = reflection_plan
        analysis["reflection_summary"] = self._build_reflection_summary(reflection_plan)
        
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

    def _build_reflection_plan(self, analysis: Dict[str, Any], recent_df: pd.DataFrame) -> Dict[str, Any]:
        trend = analysis.get("trend", {})
        rollback = analysis.get("rollback_recommendation", {})

        evidence = [
            f"recent_mean_fitness={trend.get('recent_mean', 0.0):.2f}",
            f"recent_best_fitness={trend.get('recent_best', 0.0):.2f}",
            f"trend_direction={trend.get('direction', 'unknown')}",
        ]

        hypotheses = []
        if trend.get("direction") == "declining":
            hypotheses.append("Recent mutations are degrading reward quality faster than they explore useful variants.")
        elif trend.get("direction") == "unstable":
            hypotheses.append("Mutation step size is too large; search lacks local attribution.")
        else:
            hypotheses.append("Current search direction may still be useful, but changes should remain local and attributable.")

        action_plan = []
        if rollback.get("should_rollback"):
            action_plan.append({
                "change": f"Use {rollback.get('rollback_to')} as an explicit comparison baseline before another mutation.",
                "rationale": rollback.get("reason", ""),
                "expected_signal": "The next proposal should reduce variance and recover recent fitness.",
            })
        action_plan.append({
            "change": "Limit the next reward revision to 1-2 local changes.",
            "rationale": "Small mutations preserve attribution across experiments.",
            "expected_signal": "If the hypothesis is correct, fitness direction becomes easier to interpret.",
        })

        guardrails = [
            "Do not rewrite the full reward function in one step.",
            "Do not chase higher reward scale when fitness is flat or declining.",
        ]

        return {
            "method": "trend-evidence-to-mutation-constraints",
            "evidence": evidence,
            "hypotheses": hypotheses,
            "action_plan": action_plan[:3],
            "guardrails": guardrails,
            "confidence": "medium" if len(recent_df) >= 3 else "low",
        }

    def _build_reflection_summary(self, reflection: Dict[str, Any]) -> str:
        lines = ["Trend Reflection:"]
        for item in (reflection.get("evidence") or [])[:3]:
            lines.append(f"- {item}")
        for item in (reflection.get("hypotheses") or [])[:2]:
            lines.append(f"- 假设: {item}")
        for item in (reflection.get("action_plan") or [])[:2]:
            lines.append(f"- 下一步: {item.get('change', '')}")
        return "\n".join(lines)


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
        
        structured_reflection = self._generate_structured_reflection(single_analysis, trend_analysis)
        recommendations = [
            item.get("change", "")
            for item in structured_reflection.get("action_plan", [])
            if item.get("change")
        ]
        
        result = {
            "exp_folder": exp_folder,
            "single_experiment_analysis": single_analysis,
            "trend_analysis": trend_analysis,
            "recommendations": recommendations,
            "structured_reflection": structured_reflection,
            "reflection_summary": self._build_structured_reflection_summary(structured_reflection),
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
    
    def _generate_structured_reflection(
        self,
        single: Dict[str, Any],
        trend: Dict[str, Any]
    ) -> Dict[str, Any]:
        single_reflection = single.get("llm_analysis", {}) if isinstance(single, dict) else {}
        trend_reflection = trend.get("reflection_plan", {}) if isinstance(trend, dict) else {}

        evidence = []
        evidence.extend(single_reflection.get("evidence", []) if isinstance(single_reflection, dict) else [])
        evidence.extend(trend_reflection.get("evidence", []) if isinstance(trend_reflection, dict) else [])

        hypotheses = []
        hypotheses.extend(single_reflection.get("hypotheses", []) if isinstance(single_reflection, dict) else [])
        hypotheses.extend(trend_reflection.get("hypotheses", []) if isinstance(trend_reflection, dict) else [])

        action_plan = []
        action_plan.extend(single_reflection.get("action_plan", []) if isinstance(single_reflection, dict) else [])
        action_plan.extend(trend_reflection.get("action_plan", []) if isinstance(trend_reflection, dict) else [])

        guardrails = []
        guardrails.extend(single_reflection.get("guardrails", []) if isinstance(single_reflection, dict) else [])
        guardrails.extend(trend_reflection.get("guardrails", []) if isinstance(trend_reflection, dict) else [])
        guardrails.extend([
            "Treat fitness as a held-out preference signal, not a code template to imitate.",
            "Use historical best experiments as baselines for comparison, not as exact code to copy blindly.",
        ])

        return {
            "method": "evidence-hypothesis-minimal-change",
            "evidence": self._dedup_strings(evidence)[:6],
            "hypotheses": self._dedup_strings(hypotheses)[:5],
            "action_plan": action_plan[:3],
            "guardrails": self._dedup_strings(guardrails)[:5],
            "confidence": single_reflection.get("confidence") or trend_reflection.get("confidence") or "medium",
        }

    def _build_structured_reflection_summary(self, reflection: Dict[str, Any]) -> str:
        lines = ["Structured Reflection:"]
        for item in (reflection.get("evidence") or [])[:2]:
            lines.append(f"- 证据: {item}")
        for item in (reflection.get("hypotheses") or [])[:2]:
            lines.append(f"- 假设: {item}")
        for item in (reflection.get("action_plan") or [])[:2]:
            lines.append(f"- 计划: {item.get('change', '')}")
        for item in (reflection.get("guardrails") or [])[:2]:
            lines.append(f"- 约束: {item}")
        return "\n".join(lines)

    def _dedup_strings(self, values: List[str]) -> List[str]:
        seen = set()
        output = []
        for value in values:
            text = str(value).strip()
            if not text or text in seen:
                continue
            seen.add(text)
            output.append(text)
        return output
