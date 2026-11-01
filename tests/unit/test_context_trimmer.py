"""trim_messages 的边界条件。每个 test 对应一个已知的 P0/P1 问题。"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from utils.context_trimmer import trim_messages


def _ai_with_tool_call(call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": "calculator", "args": {"expression": "1+1"},
        "id": call_id, "type": "tool_call",
    }])


def test_trim_does_not_mutate_input():
    """P0 回归：trim 不能修改传入的消息对象。"""
    msg = HumanMessage(content="x" * 10000)
    original = msg.content
    trim_messages([msg], 12)
    assert msg.content == original


def test_trim_truncates_long_content_in_new_object():
    """超长内容被截断，但原对象不变。"""
    msg = HumanMessage(content="x" * 10000)
    out = trim_messages([msg], 12)
    assert len(out[0].content) < 10000
    assert "已截断" in out[0].content
    assert out[0] is not msg


def test_trim_preserves_system_messages():
    """SystemMessage 永远保留，且置前。"""
    sys_msg = SystemMessage(content="system prompt")
    msgs = [sys_msg] + [HumanMessage(content=f"m{i}") for i in range(30)]
    out = trim_messages(msgs, 5)
    assert out[0] is sys_msg


def test_trim_no_orphan_tool_message():
    """P0 回归：截断后不能出现孤儿 ToolMessage。"""
    msgs = [
        HumanMessage(content="hi"),
        _ai_with_tool_call("1"),
        ToolMessage(content="result1", tool_call_id="1"),
        AIMessage(content="done"),
        HumanMessage(content="next"),
        _ai_with_tool_call("2"),
        ToolMessage(content="result2", tool_call_id="2"),
    ]
    out = trim_messages(msgs, 3)
    tool_ids = {m.tool_call_id for m in out if isinstance(m, ToolMessage)}
    call_ids = {
        tc["id"] for m in out if isinstance(m, AIMessage)
        for tc in (m.tool_calls or [])
    }
    assert tool_ids <= call_ids, f"孤儿 ToolMessage: {tool_ids - call_ids}"


def test_trim_max_count_zero_no_indexerror():
    """P0 回归：max_count=0 不应越界。"""
    msgs = [HumanMessage(content=f"m{i}") for i in range(5)]
    out = trim_messages(msgs, 0)  # 不抛异常
    assert isinstance(out, list)


def test_trim_multimodal_content_not_broken():
    """多模态 list content 不经过 str()，结构保留。"""
    content = [{"type": "text", "text": "hi"}]
    msg = HumanMessage(content=content)
    out = trim_messages([msg], 12)
    assert out[0].content == content


def test_trim_short_history_unchanged():
    """消息数未超上限，原样返回（引用相同）。"""
    msgs = [HumanMessage(content="a"), AIMessage(content="b")]
    out = trim_messages(msgs, 12)
    assert out == msgs
