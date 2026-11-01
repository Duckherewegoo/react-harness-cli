"""冒烟测试：所有模块能 import，图能构建，三条核心路径能跑通。"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from core.graph import build_agent_graph


def test_all_modules_importable():
    """所有 src 模块能 import，无循环依赖、无 import 期副作用。"""
    import core.graph, core.llm, core.nodes, core.state  # noqa
    import tools.calculator, tools.csv_analyzer, tools.weather  # noqa
    import utils.content_moderation, utils.context_summarizer, utils.context_trimmer  # noqa


def test_graph_builds(fake_llm_factory, fake_mcp_client):
    """图能构建，返回带 checkpointer 的 CompiledGraph。"""
    llm = fake_llm_factory([AIMessage(content="ok")])
    graph = build_agent_graph(llm, fake_mcp_client)
    assert graph is not None


def test_smoke_direct_answer(fake_llm_factory, fake_mcp_client):
    """路径 1：用户直接提问，模型直接回答，无工具。"""
    llm = fake_llm_factory([AIMessage(content="你好，我是助手")])
    graph = build_agent_graph(llm, fake_mcp_client)
    state = {
        "messages": [HumanMessage(content="你好")],
        "loop_count": 0, "max_steps": 6, "max_context_messages": 24,
        "human_feedback": None, "analysis_result": None, "error": None,
    }
    result = graph.invoke(state, config={"configurable": {"thread_id": "smoke-1"}})
    assert result["analysis_result"] == "你好，我是助手"
    assert not result.get("error")


def test_smoke_tool_call(fake_llm_factory, fake_mcp_client):
    """路径 2：模型调用工具，工具返回后模型给出最终回答。"""
    tool_call_msg = AIMessage(content="", tool_calls=[{
        "name": "mcp_summarize", "args": {"text": "长文本"},
        "id": "call_1", "type": "tool_call",
    }])
    llm = fake_llm_factory([tool_call_msg, AIMessage(content="摘要完成")])
    graph = build_agent_graph(llm, fake_mcp_client)
    state = {
        "messages": [HumanMessage(content="帮我摘要")],
        "loop_count": 0, "max_steps": 6, "max_context_messages": 24,
        "human_feedback": None, "analysis_result": None, "error": None,
    }
    result = graph.invoke(state, config={"configurable": {"thread_id": "smoke-2"}})
    assert result["analysis_result"] == "摘要完成"
    assert fake_mcp_client.calls  # 工具确实被调用了


def test_smoke_moderation_blocks(fake_llm_factory, fake_mcp_client, monkeypatch):
    """路径 3：审核拦截，图不进入 agent。"""
    import utils.content_moderation as mod
    # 用内置词表拦截（_BUILTIN_WORDS 里有「违禁词示例1」）
    llm = fake_llm_factory([AIMessage(content="不该到这")])
    graph = build_agent_graph(llm, fake_mcp_client)
    state = {
        "messages": [HumanMessage(content="包含违禁词示例1的内容")],
        "loop_count": 0, "max_steps": 6, "max_context_messages": 24,
        "human_feedback": None, "analysis_result": None, "error": None,
    }
    result = graph.invoke(state, config={"configurable": {"thread_id": "smoke-3"}})
    assert result.get("error") == "内容审核未通过"
    assert llm._idx == 0  # LLM 一次都没被调用
