from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import (
    MCPClientProtocol,
    agent_node,
    final_analysis_node,
    human_confirm_node,
    input_moderation_node,
    loop_check_node,
    tool_execution_node,
)
from .state import AgentState


def build_agent_graph(llm, mcp_client: MCPClientProtocol):
    """构建智能体图。

    拓扑：
        START → input_moderation
            ├─(state["error"] 非空)→ final_analysis → END
            └─(无 error)→ agent

        agent → loop_check
            ├─(state["error"] 非空)────────────→ final_analysis → END
            ├─(loop_count >= max_steps)────────→ final_analysis → END
            ├─(tool_calls 含危险工具)──────────→ human_confirm → tool_execution → agent
            ├─(tool_calls 不含危险工具)────────→ tool_execution → agent
            └─(无 tool_calls)──────────────────→ final_analysis → END

    final_analysis 的三种入边对应不同输出：
        - 审核拦截 / LLM 失败 / 其他 error → analysis_result = 错误信息
        - 超步数                          → analysis_result = "已达到最大推理步数"
        - 正常回答                        → analysis_result = AIMessage.content

    可达性依赖（本文件之外）：
        - 「含危险工具」分支依赖 nodes.DANGEROUS_TOOLS 非空且命中。
          该集合为空时，human_confirm 与 interrupt() 路径不可达，
          图退化为「审核 → ReAct → 工具 → 结束」的线性流程。
        - interrupt() 依赖 checkpointer 才能恢复。本函数挂载 MemorySaver，
          重启即丢；跨进程恢复需替换为持久化 checkpointer（Sqlite/Postgres）。
        - human_confirm 的审批粒度为「整轮 tool_calls」，非单个工具；
          一轮中含危险工具即中断，批准/拒绝作用于该轮全部调用。

    不在本文件承诺的事：
        - 工具危险性判定在 nodes.is_dangerous_tool，本文件只做路由。
        - 上下文截断、内容审核策略在 utils/ 与 nodes/，本文件不感知。
    """
    graph = StateGraph(AgentState)

    graph.add_node("input_moderation", input_moderation_node)
    graph.add_node("agent", lambda s: agent_node(s, llm, mcp_client))
    graph.add_node("human_confirm", human_confirm_node)
    graph.add_node("tool_execution", lambda s: tool_execution_node(s, mcp_client))
    graph.add_node("final_analysis", final_analysis_node)

    def route_after_moderation(state: AgentState) -> str:
        # 审核环节任何 error 都不向下游放行（当前仅「内容审核未通过」一种，
        # 用语义判断而非精确匹配，避免未来新增 error 类型时静默放行）
        if state.get("error"):
            return "final_analysis"
        return "agent"

    graph.add_edge(START, "input_moderation")
    graph.add_conditional_edges("input_moderation", route_after_moderation, {
        "agent": "agent",
        "final_analysis": "final_analysis",
    })

    graph.add_conditional_edges("agent", loop_check_node, {
        "human_confirm": "human_confirm",
        "tool_execution": "tool_execution",
        "final_analysis": "final_analysis",
    })

    graph.add_edge("human_confirm", "tool_execution")
    graph.add_edge("tool_execution", "agent")
    graph.add_edge("final_analysis", END)

    # interrupt() 依赖 checkpointer 才能恢复；个人项目用内存版即可，
    # 若要跨进程恢复需换 SqliteSaver / PostgresSaver。
    memory = MemorySaver()
    return graph.compile(checkpointer=memory)
