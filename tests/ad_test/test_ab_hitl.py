"""A/B：DANGEROUS_TOOLS 为空 vs 含 csv_analyzer。

指标：危险工具触发 interrupt 的比例。
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage

from core import nodes
from core.graph import build_agent_graph
from conftest import FakeMCPClient, FakeToolCallingLLM


def _state(text):
    return {
        "messages": [HumanMessage(content=text)],
        "loop_count": 0, "max_steps": 6, "max_context_messages": 24,
        "human_feedback": None, "analysis_result": None, "error": None,
    }


def _ai_tool(name):
    return AIMessage(content="", tool_calls=[{
        "name": name, "args": {}, "id": "c1", "type": "tool_call",
    }])


@pytest.mark.parametrize("dangerous_set,expect_interrupt", [
    (set(), False),
    ({"csv_analyzer"}, True),
])
def test_hitl_interrupts_dangerous(dangerous_set, expect_interrupt, monkeypatch):
    monkeypatch.setattr(nodes, "DANGEROUS_TOOLS", dangerous_set)
    llm = FakeToolCallingLLM([_ai_tool("csv_analyzer"), AIMessage(content="done")])
    g = build_agent_graph(llm, FakeMCPClient())
    out = g.invoke(_state("分析 csv"), config={"configurable": {"thread_id": f"ab-{len(dangerous_set)}"}})
    assert ("__interrupt__" in out) is expect_interrupt
