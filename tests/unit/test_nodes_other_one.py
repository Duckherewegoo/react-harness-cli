import pytest
from unittest.mock import MagicMock, patch
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
from core.nodes import agent_node, tool_execution_node, final_analysis_node, human_confirm_node

class DummyMCPClient:
    def get_langchain_tools(self): return []
    def has_tool(self, name): return False # 模拟什么工具都不存在
    def call_tool(self, name, args): return ""

@pytest.fixture
def base_state():
    return {
        "messages": [HumanMessage(content="hi")],
        "loop_count": 0,
        "max_steps": 12,
        "max_context_messages": 40,
        "human_feedback": None,
        "analysis_result": None,
        "error": None
    }

def test_final_analysis_empty_tool_calls_trap(base_state):
    """灵魂测试 1：正常回答（空 tool_calls）绝不能误判为超步数"""
    base_state["messages"].append(AIMessage(content="这是一段普通的回答", tool_calls=[]))
    
    result = final_analysis_node(base_state)
    
    assert result["analysis_result"] == "这是一段普通的回答"
    assert "error" not in result or not result["error"], "正常回答被误判为了错误状态！"

def test_tool_execution_hallucination(base_state):
    """灵魂测试 2：大模型幻觉调用了不存在的工具，必须兜底成 ToolMessage，不能炸图"""
    base_state["messages"].append(
        AIMessage(content="", tool_calls=[{"name": "fake_tool", "args": {}, "id": "call_1"}])
    )
    
    result = tool_execution_node(base_state, DummyMCPClient())
    
    assert len(result["messages"]) == 1
    assert isinstance(result["messages"][0], ToolMessage)
    assert "不存在" in result["messages"][0].content
    assert result["messages"][0].tool_call_id == "call_1"

@patch("core.nodes.interrupt")
def test_hitl_rejection_logic(mock_interrupt, base_state):
    """灵魂测试 3：HITL 拒绝后，必须为所有 tool_calls 回填 ToolMessage，保证配对合法"""
    base_state["messages"].append(
        AIMessage(content="", tool_calls=[
            {"name": "csv_analyzer", "args": {"path": "a.csv"}, "id": "call_A"},
            {"name": "get_weather", "args": {"city": "北京"}, "id": "call_B"}
        ])
    )
    
    # 模拟用户拒绝
    mock_interrupt.return_value = "n"
    
    result = human_confirm_node(base_state)
    
    assert result["human_feedback"] == "rejected"
    assert len(result["messages"]) == 2
    assert result["messages"][0].tool_call_id == "call_A"
    assert result["messages"][1].tool_call_id == "call_B"
    assert "用户拒绝执行" in result["messages"][0].content

def test_agent_node_llm_crash(base_state):
    """加餐测试：LLM 挂掉时，图不能崩，必须转为 error 状态"""
    bad_llm = MagicMock()
    bad_llm.bind_tools.return_value.invoke.side_effect = RuntimeError("LLM API Timeout")
    
    result = agent_node(base_state, bad_llm, DummyMCPClient())
    
    assert "LLM 调用失败" in result["error"]
    assert isinstance(result["messages"][0], AIMessage)
