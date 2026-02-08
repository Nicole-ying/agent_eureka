"""
BaseTool - 统一的工具接口定义

这是 Agentic Eureka 框架的核心抽象，定义了所有工具的统一接口。
与 LangChain 的 Tool 不同，这是我们自己设计的接口，更适合 RL 场景。

设计原则：
1. 简单：只包含必要的字段（name, description, input_schema, call）
2. 可扩展：支持任意类型的输入输出
3. 可追溯：每次调用返回 ToolResult，包含执行状态和元数据
4. 类型安全：使用 dataclass 保证类型一致性
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Callable, Optional, List
from abc import ABC, abstractmethod
import time


@dataclass
class ToolSpec:
    """
    工具规格说明
    
    用于向 LLM 描述工具的功能和使用方法
    """
    name: str
    description: str
    input_schema: Dict[str, Any]  # JSON Schema 格式
    examples: Optional[List[str]] = None  # 使用示例
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式（用于 prompt）"""
        result = {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
        if self.examples:
            result["examples"] = self.examples
        return result


@dataclass
class ToolResult:
    """
    工具执行结果
    
    统一的返回格式，包含执行状态、输出数据和元数据
    """
    success: bool
    output: Any
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    execution_time: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "metadata": self.metadata,
            "execution_time": self.execution_time,
        }


class BaseTool(ABC):
    """
    工具基类
    
    所有工具都必须继承这个类并实现 _execute 方法
    
    使用示例：
    ```python
    class TrainModelTool(BaseTool):
        def __init__(self):
            super().__init__(
                name="train_model",
                description="Train RL model with custom reward function",
                input_schema={
                    "type": "object",
                    "properties": {
                        "compute_reward": {"type": "string", "description": "Python code"}
                    },
                    "required": ["compute_reward"]
                }
            )
        
        def _execute(self, **kwargs) -> Any:
            compute_reward = kwargs["compute_reward"]
            # ... 训练逻辑 ...
            return {"exp_folder": "exp_001", "avg_fitness": 123.45}
    ```
    """
    
    def __init__(
        self,
        name: str,
        description: str,
        input_schema: Dict[str, Any],
        examples: Optional[List[str]] = None
    ):
        self.spec = ToolSpec(
            name=name,
            description=description,
            input_schema=input_schema,
            examples=examples
        )
    
    @property
    def name(self) -> str:
        return self.spec.name
    
    @property
    def description(self) -> str:
        return self.spec.description
    
    @abstractmethod
    def _execute(self, **kwargs) -> Any:
        """
        工具的实际执行逻辑（子类必须实现）
        
        Args:
            **kwargs: 工具参数（根据 input_schema 定义）
        
        Returns:
            工具输出（任意类型）
        
        Raises:
            Exception: 执行失败时抛出异常
        """
        pass
    
    def call(self, **kwargs) -> ToolResult:
        """
        调用工具（统一入口）
        
        这个方法会：
        1. 记录开始时间
        2. 调用 _execute
        3. 捕获异常
        4. 返回 ToolResult
        
        Args:
            **kwargs: 工具参数
        
        Returns:
            ToolResult: 统一的执行结果
        """
        start_time = time.time()
        
        try:
            output = self._execute(**kwargs)
            execution_time = time.time() - start_time
            
            return ToolResult(
                success=True,
                output=output,
                error=None,
                metadata={"tool_name": self.name},
                execution_time=execution_time
            )
        
        except Exception as e:
            execution_time = time.time() - start_time
            
            return ToolResult(
                success=False,
                output=None,
                error=str(e),
                metadata={"tool_name": self.name},
                execution_time=execution_time
            )
    
    def get_spec(self) -> ToolSpec:
        """获取工具规格说明"""
        return self.spec
    
    def to_prompt_string(self) -> str:
        """
        生成用于 prompt 的工具描述
        
        Returns:
            格式化的工具描述字符串
        """
        lines = [
            f"Tool: {self.name}",
            f"Description: {self.description}",
            f"Input Schema: {self.spec.input_schema}",
        ]
        
        if self.spec.examples:
            lines.append("Examples:")
            for example in self.spec.examples:
                lines.append(f"  {example}")
        
        return "\n".join(lines)


class ToolRegistry:
    """
    工具注册表
    
    管理所有可用的工具，支持动态注册和查询
    """
    
    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}
    
    def register(self, tool: BaseTool):
        """注册一个工具"""
        self._tools[tool.name] = tool
    
    def get(self, name: str) -> Optional[BaseTool]:
        """根据名称获取工具"""
        return self._tools.get(name)
    
    def list_tools(self) -> List[str]:
        """列出所有工具名称"""
        return list(self._tools.keys())
    
    def get_all_specs(self) -> List[ToolSpec]:
        """获取所有工具的规格说明"""
        return [tool.get_spec() for tool in self._tools.values()]
    
    def to_prompt_string(self) -> str:
        """生成用于 prompt 的工具列表描述"""
        lines = ["Available Tools:", ""]
        for tool in self._tools.values():
            lines.append(tool.to_prompt_string())
            lines.append("")
        return "\n".join(lines)
