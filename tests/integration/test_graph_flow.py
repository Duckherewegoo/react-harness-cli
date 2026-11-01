"""图拓扑五条路径 + HITL 批准/拒绝。interrupt 在 graph 上下文里才能真正触发。"""
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from core.graph import build_agent_graph
from conftest import FakeToolCallingLLM


def _base_state(text="hi"):
    return {
        "messages": [HumanMessage(content=text)],
        "loop_count": 0, "max_steps": 6, "max_context_messages": 24,
        "human_feedback": None, "analysis_result": None, "error": None,
    }


def _ai_tool_call(name, call_id="c1"):
    return AIMessage(content="", tool_calls=[{
        "name": name, "args": {}, "id": call_id, "type": "tool_call",
    }])


def test_path_direct_answer():
    llm = FakeToolCallingLLM([AIMessage(content="直接回答")])
    g = build_agent_graph(llm, __import__("conftest").FakeMCPClient())
    out = g.invoke(_base_state(), config={"configurable": {"thread_id": "p1"}})
    assert out["analysis_result"] == "直接回答"


def test_path_moderation_blocked():
    llm = FakeToolCallingLLM([AIMessage(content="不该到这")])
    g = build_agent_graph(llm, __import__("conftest").FakeMCPClient())
    out = g.invoke(_base_state("违禁词示例1"), config={"configurable": {"thread_id": "p2"}})
    assert out["error"] == "内容审核未通过"
    assert llm._idx == 0


def test_path_safe_tool_no_interrupt():
    """普通工具不触发 HITL，直接执行。"""
    llm = FakeToolCallingLLM([_ai_tool_call("calculator"), AIMessage(content="done")])
    mcp = __import__("conftest").FakeMCPClient()
    g = build_agent_graph(llm, mcp)
    out = g.invoke(_base_state(), config={"configurable": {"thread_id": "p3"}})
    assert out["analysis_result"] == "done"


def test_path_dangerous_tool_interrupts():
    """P0 回归：csv_analyzer 是危险工具，必须触发 interrupt。"""
    llm = FakeToolCallingLLM([_ai_tool_call("csv_analyzer"), AIMessage(content="done")])
    g = build_agent_graph(llm, __import__("conftest").FakeMCPClient())
    out = g.invoke(_base_state(), config={"configurable": {"thread_id": "p4"}})
    assert "__interrupt__" in out
    payload = out["__interrupt__"][0].value
    assert "csv_analyzer" in payload["tools"]


def test_path_hitl_approve():
    """批准后工具执行，模型给最终回答。"""
    llm = FakeToolCallingLLM([_ai_tool_call("csv_analyzer"), AIMessage(content="done")])
    g = build_agent_graph(llm, __import__("conftest").FakeMCPClient())
    cfg = {"configurable": {"thread_id": "p5"}}
    g.invoke(_base_state(), config=cfg)  # 触发 interrupt
    out = g.invoke(Command(resume="y"), config=cfg)
    assert out["analysis_result"] == "done"
    assert out["human_feedback"] == "approved"


def test_path_hitl_reject_replans():
    """P0 回归：拒绝后走拒绝分支，模型重新规划，不退出。"""
    llm = FakeToolCallingLLM([
        _ai_tool_call("csv_analyzer"),
        AIMessage(content="好的，不分析了"),  # 拒绝后模型的新回答
    ])
    g = build_agent_graph(llm, __import__("conftest").FakeMCPClient())
    cfg = {"configurable": {"thread_id": "p6"}}
    g.invoke(_base_state(), config=cfg)
    out = g.invoke(Command(resume="n"), config=cfg)
    assert out["analysis_result"] == "好的，不分析了"
    assert out["human_feedback"] == "rejected"


def test_path_llm_failure_terminates():
    """LLM 失败后图终止，不无限重试。"""
    class FailingLLM:
        def bind_tools(self, tools): return self
        def invoke(self, msgs, **kw): raise RuntimeError("down")
    g = build_agent_graph(FailingLLM(), __import__("conftest").FakeMCPClient())
    out = g.invoke(_base_state(), config={"configurable": {"thread_id": "p7"}})
    assert "LLM 调用失败" in out["error"]
