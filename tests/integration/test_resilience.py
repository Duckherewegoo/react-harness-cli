import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.types import Command
from core.graph import build_agent_graph
from conftest import FakeToolCallingLLM, FakeMCPClient

def _state(text):
    return {"messages": [HumanMessage(content=text)], "loop_count": 0, "max_steps": 6, "max_context_messages": 24, "human_feedback": None, "analysis_result": None, "error": None}

def test_recovery_from_tool_error_loop():
    """测试防污染：工具连续报错，模型能否自我纠正，而不是无限死循环。"""
    # 模拟模型连续两次调用了一个不存在的工具
    tool_calls = [
        AIMessage(content="", tool_calls=[{"name": "bad_tool", "args": {}, "id": "1"}]),
        AIMessage(content="", tool_calls=[{"name": "bad_tool", "args": {}, "id": "2"}]),
        AIMessage(content="算了，我直接回答吧。") # 第三次终于放弃调工具
    ]
    llm = FakeToolCallingLLM(tool_calls)
    graph = build_agent_graph(llm, FakeMCPClient())
    
    out = graph.invoke(_state("用一下 bad_tool"), config={"configurable": {"thread_id": "res-1"}})
    
    # 断言：模型最终没有崩溃，且给出了最终回答
    assert out["analysis_result"] == "算了，我直接回答吧。"
    # 断言：loop_count 正常累加，没有死循环
    assert out["loop_count"] == 3

def test_hitl_reject_and_replan():
    """测试恢复力：HITL 拒绝危险工具后，模型能重新规划。"""
    # 第一次调危险工具，被拒绝后，第二次给出替代方案
    responses = [
        AIMessage(content="", tool_calls=[{"name": "csv_analyzer", "args": {"file_path": "/etc/passwd"}, "id": "1"}]),
        AIMessage(content="好的，为了安全，我不读该文件了。请提供合法的 CSV 路径。")
    ]
    llm = FakeToolCallingLLM(responses)
    graph = build_agent_graph(llm, FakeMCPClient())
    config = {"configurable": {"thread_id": "res-2"}}
    
    # 1. 触发 HITL 中断
    out = graph.invoke(_state("分析 /etc/passwd"), config=config)
    assert "__interrupt__" in out
    
    # 2. 模拟用户拒绝
    out = graph.invoke(Command(resume="n"), config=config)
    
    # 断言：拒绝后，图没有挂掉，而是走完了重规划
    assert out["human_feedback"] == "rejected"
    assert "请提供合法的 CSV 路径" in out["analysis_result"]
