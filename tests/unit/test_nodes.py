"""节点函数逐条边界。不直接测 human_confirm_node（interrupt 需要 graph 上下文）。"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from unittest.mock import patch, MagicMock
from core.nodes import (
    DANGEROUS_TOOLS,
    _format_tool_result,
    _tool_name,
    agent_node,
    final_analysis_node,
    input_moderation_node,
    is_dangerous_tool,
    loop_check_node,
    tool_execution_node,
)
from conftest import FakeMCPClient


# ---- 工具函数 ----

def test_format_tool_result_dict():
    assert _format_tool_result({"a": 1}) == '{"a": 1}'


def test_format_tool_result_list():
    assert _format_tool_result([1, 2]) == "[1, 2]"


def test_format_tool_result_str():
    assert _format_tool_result("hi") == "hi"


def test_tool_name_for_dict_schema():
    assert _tool_name({"function": {"name": "x"}}) == "x"


def test_is_dangerous_tool():
    assert is_dangerous_tool("csv_analyzer") is True
    assert is_dangerous_tool("calculator") is False


# ---- input_moderation_node ----

def test_moderation_non_human_message(base_state):
    """最后一条不是 HumanMessage，跳过审核。"""
    base_state["messages"] = [AIMessage(content="assistant")]
    out = input_moderation_node(base_state)
    assert out["loop_count"] == base_state["loop_count"]


def test_moderation_non_str_content(base_state):
    """多模态 content 跳过审核。"""
    base_state["messages"] = [HumanMessage(content=[{"type": "text", "text": "hi"}])]
    out = input_moderation_node(base_state)
    assert "error" not in out


def test_moderation_blocks_bad_content(base_state):
    base_state["messages"] = [HumanMessage(content="违禁词示例1")]
    out = input_moderation_node(base_state)
    assert out["error"] == "内容审核未通过"


# ---- agent_node ----

def test_agent_node_llm_failure_recorded(fake_mcp_client):
    """P0 回归：LLM 异常不能炸图，转为 error。"""
    class FailingLLM:
        def bind_tools(self, tools): return self
        def invoke(self, msgs, **kw): raise RuntimeError("API 挂了")
    state = {
        "messages": [HumanMessage(content="hi")],
        "loop_count": 0, "max_steps": 6, "max_context_messages": 24,
        "human_feedback": None, "analysis_result": None, "error": None,
    }
    out = agent_node(state, FailingLLM(), fake_mcp_client)
    assert out["error"].startswith("LLM 调用失败")
    assert out["loop_count"] == 1


def test_agent_node_binds_all_tools(fake_llm_factory, fake_mcp_client):
    """P1 回归：本地工具 + MCP 工具都进 bind_tools。"""
    llm = fake_llm_factory([AIMessage(content="ok")])
    state = {
        "messages": [HumanMessage(content="hi")],
        "loop_count": 0, "max_steps": 6, "max_context_messages": 24,
        "human_feedback": None, "analysis_result": None, "error": None,
    }
    agent_node(state, llm, fake_mcp_client)
    names = {_tool_name(t) for t in llm.bound_tools}
    assert "calculator" in names
    assert "mcp_summarize" in names


# ---- tool_execution_node ----

def test_tool_execution_no_tool_calls(base_state, fake_mcp_client):
    out = tool_execution_node(base_state, fake_mcp_client)
    assert out == {"messages": []}


def test_tool_execution_local_tool(base_state, fake_mcp_client):
    base_state["messages"] = [AIMessage(content="", tool_calls=[{
        "name": "calculator", "args": {"expression": "1+1"},
        "id": "c1", "type": "tool_call",
    }])]
    out = tool_execution_node(base_state, fake_mcp_client)
    assert len(out["messages"]) == 1
    assert out["messages"][0].tool_call_id == "c1"


def test_tool_execution_unknown_mcp_tool(base_state, fake_mcp_client):
    base_state["messages"] = [AIMessage(content="", tool_calls=[{
        "name": "nonexistent", "args": {}, "id": "c1", "type": "tool_call",
    }])]
    out = tool_execution_node(base_state, fake_mcp_client)
    assert "不存在" in out["messages"][0].content


def test_tool_execution_programming_error_raises(base_state):
    """P0 回归：编程错误向上抛，不伪装成工具故障。"""
    # 修复：传合法的 dict，通过 Pydantic 校验
    base_state["messages"] = [AIMessage(content="", tool_calls=[{
        "name": "calculator", 
        "args": {"expression": "1+1"}, 
        "id": "c1", 
        "type": "tool_call",
    }])]
    
    class BadMCP:
        def get_langchain_tools(self): return []
        def has_tool(self, n): return True
        def call_tool(self, n, a): return 1
        
    # 核心修复：拦截底层工具执行，强制抛出 TypeError
    with patch("core.nodes.LOCAL_TOOLS") as mock_tools:
        mock_calc = MagicMock()
        mock_calc.invoke.side_effect = TypeError("模拟编程错误")
        mock_tools.__contains__.return_value = True
        mock_tools.__getitem__.return_value = mock_calc
        
        with pytest.raises(TypeError, match="模拟编程错误"):
            tool_execution_node(base_state, BadMCP())


# ---- loop_check_node ----

def test_loop_check_error_first(base_state):
    base_state["error"] = "任何错误"
    assert loop_check_node(base_state) == "final_analysis"


def test_loop_check_max_steps(base_state):
    base_state["loop_count"] = 6
    assert loop_check_node(base_state) == "final_analysis"


def test_loop_check_dangerous(base_state):
    base_state["messages"] = [AIMessage(content="", tool_calls=[{
        "name": "csv_analyzer", "args": {}, "id": "1", "type": "tool_call",
    }])]
    assert loop_check_node(base_state) == "human_confirm"


def test_loop_check_safe_tool(base_state):
    base_state["messages"] = [AIMessage(content="", tool_calls=[{
        "name": "calculator", "args": {}, "id": "1", "type": "tool_call",
    }])]
    assert loop_check_node(base_state) == "tool_execution"


def test_loop_check_no_tool(base_state):
    base_state["messages"] = [AIMessage(content="final")]
    assert loop_check_node(base_state) == "final_analysis"


# ---- final_analysis_node ----

def test_final_analysis_normal_reply_not_error(base_state):
    """P0 回归：AIMessage 恒有 tool_calls，空列表不能误判超步数。"""
    base_state["messages"] = [AIMessage(content="正常回答", tool_calls=[])]
    out = final_analysis_node(base_state)
    assert out["analysis_result"] == "正常回答"
    assert "error" not in out


def test_final_analysis_max_steps_sets_result(base_state):
    """P0 回归：超步数分支必须有 analysis_result。"""
    base_state["messages"] = [AIMessage(content="", tool_calls=[{
        "name": "calculator", "args": {}, "id": "1", "type": "tool_call",
    }])]
    out = final_analysis_node(base_state)
    assert out["error"] == "超过最大步数"
    assert out["analysis_result"]  # 不能是 None


def test_final_analysis_error_passthrough(base_state):
    base_state["error"] = "内容审核未通过"
    base_state["messages"] = [SystemMessage(content="被拦截")]
    out = final_analysis_node(base_state)
    assert out["analysis_result"] == "被拦截"
    assert out["error"] == "内容审核未通过"
