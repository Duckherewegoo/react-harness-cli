import json
from typing import Any, Protocol, runtime_checkable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt

from tools.calculator import calculator
from tools.csv_analyzer import csv_analyzer
from tools.weather import get_weather
from utils.content_moderation import moderate_content
from utils.context_trimmer import trim_messages

from .state import AgentState


@runtime_checkable
class MCPClientProtocol(Protocol):
    """MCP 客户端协议：MockMCPClient 与 RealMCPClient 均结构化满足。"""
    def get_langchain_tools(self) -> list: ...
    def has_tool(self, name: str) -> bool: ...
    def call_tool(self, name: str, args: dict) -> Any: ...


LOCAL_TOOLS = {
    "calculator": calculator,
    "csv_analyzer": csv_analyzer,
    "get_weather": get_weather,
}

# 危险工具清单：执行前触发 HITL 中断。
# csv_analyzer 读取任意本地路径，存在信息泄露风险，登记。
# get_weather 外发网络请求，但只读、仅发送城市名、无副作用、无敏感信息泄露，
# 不登记（每次查天气都确认会让 HITL 变成噪音）。如需严格，可加入。
DANGEROUS_TOOLS: set[str] = {"csv_analyzer"}

_PROGRAMMING_ERRORS = (AttributeError, TypeError, NameError, KeyError, IndexError)

SYSTEM_PROMPT_TEMPLATE = """
你具备数据分析、数值计算、信息查询、文本摘要与关键词提取能力。
严格遵循 ReAct 流程：
1. 能直接回答的问题直接回答
2. 需要工具时，明确调用对应工具，不要编造结果
3. 工具返回结果后，基于结果生成分析
4. 禁止编造数据，所有结论必须有工具结果支撑
可用工具：{tool_names}
""".strip()


def is_dangerous_tool(tool_name: str) -> bool:
    return tool_name in DANGEROUS_TOOLS


def _get_all_tools(mcp_client: MCPClientProtocol) -> list:
    """合并本地工具（BaseTool）与 MCP 工具（OpenAI function schema dict）"""
    return list(LOCAL_TOOLS.values()) + mcp_client.get_langchain_tools()


def _tool_name(tool) -> str:
    """兼容 BaseTool（.name）与 OpenAI schema dict（['function']['name']）"""
    name = getattr(tool, "name", None)
    if name:
        return name
    return tool["function"]["name"]


def _format_tool_result(result: Any) -> str:
    if isinstance(result, (dict, list)):
        try:
            return json.dumps(result, ensure_ascii=False)
        except (TypeError, ValueError):
            return str(result)
    return str(result)


def input_moderation_node(state: AgentState) -> dict[str, Any]:
    """内容审核节点：校验用户输入合法性"""
    last_msg = state["messages"][-1]
    if not isinstance(last_msg, HumanMessage):
        return {"loop_count": state["loop_count"]}

    if not isinstance(last_msg.content, str):
        return {"loop_count": state["loop_count"]}

    is_safe, reason = moderate_content(last_msg.content)
    if not is_safe:
        return {
            "messages": [SystemMessage(content=f"请求被拦截：{reason}")],
            "loop_count": state["loop_count"],
            "error": "内容审核未通过",
        }

    return {"loop_count": state["loop_count"]}


def agent_node(state: AgentState, llm, mcp_client: MCPClientProtocol) -> dict[str, Any]:
    """ReAct 推理节点：生成思考与工具调用"""
    max_context = state.get("max_context_messages") or max(40, state.get("max_steps", 12) * 4)
    trimmed_messages = trim_messages(state["messages"], max_context)

    tools = _get_all_tools(mcp_client)
    tool_names = "、".join(_tool_name(t) for t in tools)
    system_prompt = SystemMessage(
        content=SYSTEM_PROMPT_TEMPLATE.format(tool_names=tool_names)
    )
    llm_with_tools = llm.bind_tools(tools)

    try:
        response = llm_with_tools.invoke([system_prompt] + trimmed_messages)
    except Exception as e:
        error_msg = AIMessage(content=f"LLM 调用失败：{type(e).__name__}: {e}")
        return {
            "messages": [error_msg],
            "loop_count": state["loop_count"] + 1,
            "error": f"LLM 调用失败：{type(e).__name__}",
        }

    return {
        "messages": [response],
        "loop_count": state["loop_count"] + 1,
    }


def human_confirm_node(state: AgentState) -> dict[str, Any]:
    """HITL 节点：仅当本轮 tool_calls 含危险工具时被路由到此处。

    通过 LangGraph 原生 interrupt() 暂停图，等待 CLI 以 Command(resume=...) 恢复。

    语义为「全有或全无」：一轮 tool_calls 中只要含危险工具即中断，用户批准/拒绝
    作用于该轮全部 tool_call（LangGraph 整节点中断的固有粒度，非细粒度审批）。
    """
    last_msg = state["messages"][-1]
    dangerous_names = [
        tc["name"] for tc in last_msg.tool_calls if is_dangerous_tool(tc["name"])
    ]

    decision = interrupt({
        "type": "confirm_dangerous_tools",
        "tools": dangerous_names,
    })

    if str(decision).lower() in ("y", "yes", "true", "1"):
        return {"human_feedback": "approved"}

    reject_msgs = [
        ToolMessage(content="用户拒绝执行该工具，请改用其他方式或直接回答。",
                    tool_call_id=tc["id"])
        for tc in last_msg.tool_calls
    ]
    return {"messages": reject_msgs, "human_feedback": "rejected"}


def tool_execution_node(state: AgentState, mcp_client: MCPClientProtocol) -> dict[str, Any]:
    """工具执行节点：统一执行本地工具与 MCP 工具"""
    last_msg = state["messages"][-1]
    if not hasattr(last_msg, "tool_calls") or not last_msg.tool_calls:
        # 兼容 human_confirm 拒绝后直接进入本节点的路径
        return {"messages": []}

    tool_results = []
    for tool_call in last_msg.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        try:
            if tool_name in LOCAL_TOOLS:
                result = LOCAL_TOOLS[tool_name].invoke(tool_args)
            elif not mcp_client.has_tool(tool_name):
                raise ValueError(f"工具 '{tool_name}' 不存在，请从可用列表中选择。")
            else:
                result = mcp_client.call_tool(tool_name, tool_args)

            tool_results.append(ToolMessage(
                content=_format_tool_result(result),
                tool_call_id=tool_id,
            ))
        except _PROGRAMMING_ERRORS:
            raise
        except Exception as e:
            tool_results.append(ToolMessage(
                content=f"工具执行失败：{str(e)}",
                tool_call_id=tool_id,
            ))

    return {"messages": tool_results}


def loop_check_node(state: AgentState) -> str:
    """循环条件判断：继续推理 / 请求人工确认 / 输出最终结果"""
    last_msg = state["messages"][-1]

    if state.get("error"):
        return "final_analysis"

    if state["loop_count"] >= state.get("max_steps", 12):
        return "final_analysis"

    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        if any(is_dangerous_tool(tc["name"]) for tc in last_msg.tool_calls):
            return "human_confirm"
        return "tool_execution"

    return "final_analysis"


def final_analysis_node(state: AgentState) -> dict[str, Any]:
    """最终分析节点：整合所有信息输出结果"""
    if state.get("error"):
        return {
            "analysis_result": state["messages"][-1].content,
            "error": state["error"],
        }

    last_msg = state["messages"][-1]
    # AIMessage 恒有 tool_calls 属性（默认 []），必须判断非空，
    # 否则所有「直接回答」都会被误判为「超过最大步数」
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        msg = "已达到最大推理步数，无法完成分析"
        return {
            "messages": [SystemMessage(content=msg)],
            "analysis_result": msg,
            "error": "超过最大步数",
        }

    return {"analysis_result": last_msg.content}
