from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph import add_messages


class AgentState(TypedDict):
    """智能体全局状态定义。

    字段最小化原则：只放跨节点共享的状态。工具参数（如 CSV 路径）走 tool_call args，
    不进入 state。
    """
    # 对话消息历史，自动追加归约（核心）
    messages: Annotated[list[BaseMessage], add_messages]
    # 循环计数，防止死循环
    loop_count: int
    # 最大允许循环步数
    max_steps: int
    # 上下文保留的消息条数上限（与 max_steps 解耦；一次 ReAct 轮次约 1+N 条消息）
    max_context_messages: int
    # HITL 用户决策："approved" | "rejected" | None
    human_feedback: str | None
    # 分析结果缓存
    analysis_result: Any | None
    # 记录致命异常，供 CLI 顶层判断退出码（如 1 或 2）
    error: str | None
