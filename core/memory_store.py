"""
MemoryStore - 实验历史与知识管理

负责存储和检索：
- Agent 的动作历史
- 实验结果
- 反思记录
- 领域知识（未来扩展）

与 LangChain 的 Memory 的区别：
- 专门为 RL 实验设计
- 支持结构化的实验数据查询
- 集成了反思机制
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict
import json
import time
from pathlib import Path


@dataclass
class ActionRecord:
    """动作记录"""
    timestamp: float
    iteration: int
    tool: str
    args: Dict[str, Any]
    result: Dict[str, Any]
    reason: str


@dataclass
class ExperimentRecord:
    """实验记录"""
    name: str
    timestamp: float
    fitness: float
    reward: float
    metadata: Dict[str, Any]


class MemoryStore:
    """
    内存存储
    
    管理 Agent 的所有历史数据
    """
    
    def __init__(self, storage_path: Optional[str] = None):
        """
        初始化内存存储
        
        Args:
            storage_path: 持久化存储路径（可选）
        """
        self.storage_path = Path(storage_path) if storage_path else None
        
        self._action_history: List[ActionRecord] = []
        self._experiments: List[ExperimentRecord] = []
        self._reflections: List[Dict[str, Any]] = []
        
        self._iteration_counter = 0
        
        # 存储工具返回的上下文信息（避免在prompt中重复添加）
        self._cached_context: Dict[str, Any] = {}
        
        # 如果有存储路径，尝试加载历史数据
        if self.storage_path and self.storage_path.exists():
            self._load_from_disk()
    
    def add_action(
        self,
        tool: str,
        args: Dict[str, Any],
        result: Dict[str, Any],
        reason: str = ""
    ):
        """
        添加动作记录
        
        Args:
            tool: 工具名称
            args: 工具参数
            result: 执行结果
            reason: 选择该动作的原因
        """
        self._iteration_counter += 1
        
        record = ActionRecord(
            timestamp=time.time(),
            iteration=self._iteration_counter,
            tool=tool,
            args=args,
            result=result,
            reason=reason
        )
        
        self._action_history.append(record)
        
        # 持久化
        if self.storage_path:
            self._save_to_disk()
    
    def add_experiment(
        self,
        name: str,
        fitness: float,
        reward: float,
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        添加实验记录
        
        Args:
            name: 实验名称
            fitness: fitness score
            reward: 平均奖励
            metadata: 额外元数据
        """
        record = ExperimentRecord(
            name=name,
            timestamp=time.time(),
            fitness=fitness,
            reward=reward,
            metadata=metadata or {}
        )
        
        self._experiments.append(record)
        
        # 持久化
        if self.storage_path:
            self._save_to_disk()
    
    def add_reflection(self, reflection: Dict[str, Any]):
        """
        添加反思记录
        
        Args:
            reflection: 反思内容
        """
        reflection["timestamp"] = time.time()
        self._reflections.append(reflection)
        
        # 持久化
        if self.storage_path:
            self._save_to_disk()
    
    def get_recent_history(self, limit: int = 10) -> List[Dict[str, Any]]:
        """
        获取最近的动作历史
        
        Args:
            limit: 返回数量
        
        Returns:
            动作记录列表
        """
        recent = self._action_history[-limit:]
        return [asdict(record) for record in recent]
    
    def get_all_history(self) -> List[Dict[str, Any]]:
        """获取所有动作历史"""
        return [asdict(record) for record in self._action_history]
    
    def get_all_experiments(self) -> List[Dict[str, Any]]:
        """获取所有实验记录"""
        return [asdict(record) for record in self._experiments]

    def get_recent_experiments(self, limit: int = 5) -> List[Dict[str, Any]]:
        recent = self._experiments[-limit:]
        return [asdict(record) for record in recent]
    
    def get_best_experiment(self) -> Optional[Dict[str, Any]]:
        """获取最佳实验"""
        if not self._experiments:
            return None
        
        best = max(self._experiments, key=lambda x: x.fitness)
        return asdict(best)
    
    def get_reflections(self) -> List[Dict[str, Any]]:
        """获取所有反思记录"""
        return self._reflections.copy()

    def get_recent_reflections(self, limit: int = 5) -> List[Dict[str, Any]]:
        return self._reflections[-limit:].copy()

    def get_last_action(self) -> Optional[Dict[str, Any]]:
        if not self._action_history:
            return None
        return asdict(self._action_history[-1])

    def invalidate_context(self, key: Optional[str] = None):
        if key is None:
            self._cached_context.clear()
        else:
            self._cached_context.pop(key, None)

        if self.storage_path:
            self._save_to_disk()

    def get_progress_snapshot(self) -> Dict[str, Any]:
        best = self.get_best_experiment()
        recent = self.get_recent_experiments(limit=5)

        recent_best = max((item["fitness"] for item in recent), default=float('-inf'))
        recent_mean = (
            sum(item["fitness"] for item in recent) / len(recent)
            if recent else float('-inf')
        )

        return {
            "total_actions": len(self._action_history),
            "total_experiments": len(self._experiments),
            "best_experiment": best,
            "recent_experiments": recent,
            "recent_reflections": self.get_recent_reflections(limit=3),
            "recent_best_fitness": recent_best,
            "recent_mean_fitness": recent_mean,
        }
    
    def clear(self):
        """清空所有记录"""
        self._action_history.clear()
        self._experiments.clear()
        self._reflections.clear()
        self._iteration_counter = 0
    
    def _save_to_disk(self):
        """持久化到磁盘"""
        if not self.storage_path:
            return
        
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        data = {
            "action_history": [asdict(record) for record in self._action_history],
            "experiments": [asdict(record) for record in self._experiments],
            "reflections": self._reflections,
            "iteration_counter": self._iteration_counter,
            "cached_context": self._cached_context
        }
        
        with open(self.storage_path / "memory.json", "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    def _load_from_disk(self):
        """从磁盘加载"""
        if not self.storage_path:
            return
        
        memory_file = self.storage_path / "memory.json"
        if not memory_file.exists():
            return
        
        try:
            with open(memory_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            self._action_history = [
                ActionRecord(**record) for record in data.get("action_history", [])
            ]
            self._experiments = [
                ExperimentRecord(**record) for record in data.get("experiments", [])
            ]
            self._reflections = data.get("reflections", [])
            self._iteration_counter = data.get("iteration_counter", 0)
            self._cached_context = data.get("cached_context", {})
        
        except Exception as e:
            print(f"⚠️  加载历史数据失败: {e}")
    
    def set_context(self, key: str, value: Any):
        """
        设置上下文信息（用于存储工具返回的内容）
        
        Args:
            key: 上下文的键（如 "global_info"）
            value: 上下文的值
        """
        self._cached_context[key] = value
        
        # 持久化
        if self.storage_path:
            self._save_to_disk()
    
    def get_context(self, key: str, default: Any = None) -> Any:
        """
        获取上下文信息
        
        Args:
            key: 上下文的键
            default: 默认值
            
        Returns:
            上下文的值，如果不存在则返回默认值
        """
        return self._cached_context.get(key, default)
    
    def has_context(self, key: str) -> bool:
        """
        检查是否已经有某个上下文
        
        Args:
            key: 上下文的键
            
        Returns:
            是否存在该上下文
        """
        return key in self._cached_context
