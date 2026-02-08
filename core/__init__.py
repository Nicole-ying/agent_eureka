"""
Core Framework Layer - Agentic Eureka 核心框架

这是论文方法贡献的核心部分，包括：
- BaseTool: 统一的工具接口抽象
- AgentExecutor: Agent 决策与执行循环
- MemoryStore: 实验历史与知识管理

与 LangChain 的区别：
- 这是我们自己设计的框架，不依赖任何第三方 Agent 框架
- 工具接口、决策循环都是原创设计
- 这部分是论文的核心贡献
"""

from .base_tool import BaseTool, ToolSpec, ToolResult
from .agent_executor import AgentExecutor
from .memory_store import MemoryStore

__all__ = [
    'BaseTool',
    'ToolSpec', 
    'ToolResult',
    'AgentExecutor',
    'MemoryStore',
]
