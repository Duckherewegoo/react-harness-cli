import json
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from mcp.client import MockMCPClient
from tools.calculator import calculator
from tools.csv_analyzer import csv_analyzer
from tools.weather import get_weather
from utils.content_moderation import moderate_content
from utils.context_trimmer import trim_messages

from .state import AgentState

# 建立工具映射表，消灭 if/elif 地狱，新增工具只需在这里注册
LOCAL_TOOLS = {
    "calculator": calculator,
    "csv_analyzer": csv_analyzer,
    "get_weather": get_weather,
}

# 编程错误：属于代码 bug，不应伪装成工具故障喂回模型，应向上抛出暴露问题
_PROGRAMMING_ERRORS = (AttributeError, TypeError, NameError, KeyError, IndexError)

# 工具清单从注册表动态生成，避免 prompt 和实际工具不一致
_TOOL_NAMES = "、".join(LOCAL_TOOLS.keys())

SYSTEM_PROMPT = f"""
你具备数据分析、数值计算、信息查询能力。
严格遵循 ReAct 流程：
1. 能直接回答的问题直接回答
2. 需要工具时，明确调用对应工具，不要编造结果
3. 工具返回结果后，基于结果生成分析
4. 禁止编造数据，所有结论必须有工具结果支撑
可用工具：{_TOOL_NAMES}
""".strip()


def _get_all_tools(mcp_client: MockMCPClient):
    """合并本地工具与 MCP 工具"""
    # TODO: 每轮重建有开销，若 mcp_client.get_langchain_tools() 涉及 IPC，
    # 考虑在 client 侧缓存或按连接生命周期复用
    local_tools = list(LOCAL_TOOLS.values())
    mcp_tools = mcp_client.get_langchain_tools()
    return local_tools + mcp_tools


def _format_tool_result(result: Any) -> str:
    """工具结果统一格式化：结构化数据用 JSON，其余用 str"""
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

    # 多模态 content 可能是 list，不是 str，跳过文本审核避免崩溃
    if not isinstance(last_msg.content, str):
        return {"loop_count": state["loop_count"]}

    is_safe, reason = moderate_content(last_msg.content)
    if not is_safe:
        reject_msg = SystemMessage(content=f"请求被拦截：{reason}")
        # 记录拦截原因，供 CLI 退出时判断
        return {
            "messages": [reject_msg],
            "loop_count": state["loop_count"],
            "error": "内容审核未通过",
        }

    return {"loop_count": state["loop_count"]}


def agent_node(state: AgentState, llm, mcp_client: MockMCPClient) -> dict[str, Any]:
    """ReAct 推理节点：生成思考与工具调用"""
    # 先截断上下文，控制 Token 消耗
    # 注意：max_steps 是推理步数上限，此处传给 trim_messages 是按其「保留条数」语义使用，
    # 需与 utils.context_trimmer.trim_messages 的签名核对；若签名不符应改为独立的 trim 配置项
    max_steps = state.get("max_steps", 12)
    # max_count 是消息条数，与推理步数解耦；一次 ReAct 轮次约 1 + 平均工具数 条消息
    max_context_messages = max(40, max_steps * 4)
    trimmed_messages = trim_messages(state["messages"], max_context_messages)
    system_prompt = SystemMessage(content=SYSTEM_PROMPT)

    # 绑定所有工具并调用 LLM
    tools = _get_all_tools(mcp_client)
    llm_with_tools = llm.bind_tools(tools)

    try:
        response = llm_with_tools.invoke([system_prompt] + trimmed_messages)
    except Exception as e:
        # LLM 调用是全流程最易失败点：网络、限流、schema 不合法都会走到这里。
        # 不吞异常，转为可追踪的错误消息 + error 标记，让 loop_check 终止，避免整图崩溃。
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


def tool_execution_node(state: AgentState, mcp_client: MockMCPClient) -> dict[str, Any]:
    """工具执行节点：统一执行本地工具与 MCP 工具"""
    last_msg = state["messages"][-1]
    if not hasattr(last_msg, "tool_calls") or not last_msg.tool_calls:
        return {"messages": []}

    tool_results = []
    for tool_call in last_msg.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        tool_id = tool_call["id"]

        try:
            # 字典分发
            if tool_name in LOCAL_TOOLS:
                result = LOCAL_TOOLS[tool_name].invoke(tool_args)
            # 防止模型幻觉调用不存在的 MCP 工具
            elif hasattr(mcp_client, "has_tool") and not mcp_client.has_tool(tool_name):
                raise ValueError(f"工具 '{tool_name}' 不存在，请从可用列表中选择。")
            else:
                result = mcp_client.call_tool(tool_name, tool_args)

            tool_results.append(
                ToolMessage(
                    content=_format_tool_result(result),
                    tool_call_id=tool_id,
                )
            )
        except _PROGRAMMING_ERRORS:
            # 编程错误向上抛，避免被伪装成工具故障导致模型无限重试
            raise
        except Exception as e:
            # 工具业务异常：错误即反馈，把错误信息喂回给大模型，逼它自我纠正
            tool_results.append(
                ToolMessage(
                    content=f"工具执行失败：{str(e)}",
                    tool_call_id=tool_id,
                )
            )

    return {"messages": tool_results}


def loop_check_node(state: AgentState) -> str:
    """循环条件判断：决定继续推理还是输出最终结果"""
    last_msg = state["messages"][-1]
    loop_count = state["loop_count"]
    max_steps = state.get("max_steps", 12)

    # 审核被拦截，直接结束
    if state.get("error") == "内容审核未通过":
        return "final_analysis"

    # LLM 调用失败，不再重试，直接结束
    if state.get("error", "").startswith("LLM 调用失败"):
        return "final_analysis"

    if loop_count >= max_steps:
        return "final_analysis"

    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "human_confirm"

    return "final_analysis"


def final_analysis_node(state: AgentState) -> dict[str, Any]:
    """最终分析写作节点：整合所有信息输出专业报告"""
    # 审核未通过：直接输出拒绝信息
    if state.get("error") == "内容审核未通过":
        return {"analysis_result": state["messages"][-1].content}

    # LLM 调用失败：输出错误信息
    if state.get("error", "").startswith("LLM 调用失败"):
        return {
            "analysis_result": state["messages"][-1].content,
            "error": state["error"],
        }

    last_msg = state["messages"][-1]
    # 关键：AIMessage 恒有 tool_calls 属性（默认 []），必须判断非空，
    # 否则所有「直接回答」都会被误判为「超过最大步数」
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return {
            "messages": [SystemMessage(content="已达到最大推理步数，无法完成分析")],
            "error": "超过最大步数",
        }

    return {"analysis_result": last_msg.content}
