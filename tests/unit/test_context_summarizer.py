"""上下文摘要的边界条件，重点打 summary 递归累积 P0。"""
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from utils.context_summarizer import (
    _SUMMARY_PREFIX,
    compress_context_messages,
    summarize_chat_history,
)
from conftest import FakeSummaryLLM


def _long_history(n: int) -> list:
    """生成足够长的消息历史，超过 token_threshold。"""
    msgs = []
    for i in range(n):
        msgs.append(HumanMessage(content=f"问题{i}：" + "x" * 500))
        msgs.append(AIMessage(content=f"回答{i}：" + "y" * 500))
    return msgs


def test_summarize_renders_tool_message():
    """P1 回归：ToolMessage 必须进入摘要输入，不能丢。"""
    llm = FakeSummaryLLM()
    msgs = [
        HumanMessage(content="查天气"),
        AIMessage(content="", tool_calls=[{"name": "get_weather", "args": {}, "id": "1"}]),
        ToolMessage(content="北京晴 26度", tool_call_id="1"),
    ]
    summarize_chat_history(llm, msgs)
    rendered = str(llm.calls[0])
    assert "北京晴" in rendered  # 工具结果在摘要输入里


def test_compress_no_orphan_tool_message():
    """P0 回归：切分后 recent 的第一条不能是孤儿 ToolMessage。"""
    msgs = _long_history(10) + [
        HumanMessage(content="查"),
        AIMessage(content="", tool_calls=[{"name": "x", "args": {}, "id": "1"}]),
        ToolMessage(content="r", tool_call_id="1"),
        AIMessage(content="final"),
    ]
    llm = FakeSummaryLLM()
    out = compress_context_messages(llm, msgs, max_recent_messages=2, token_threshold=100)
    tool_ids = {m.tool_call_id for m in out if isinstance(m, ToolMessage)}
    call_ids = {
        tc["id"] for m in out if isinstance(m, AIMessage)
        for tc in (m.tool_calls or [])
    }
    assert tool_ids <= call_ids


def test_summary_does_not_accumulate():
    """P0 回归：连续两次超阈值压缩，summary_msg 数量恒为 1。"""
    llm = FakeSummaryLLM(summary="第一次摘要")
    msgs = _long_history(20)
    out1 = compress_context_messages(llm, msgs, max_recent_messages=2, token_threshold=100)
    summaries_1 = [m for m in out1 if isinstance(m, SystemMessage) and m.content.startswith(_SUMMARY_PREFIX)]
    assert len(summaries_1) == 1

    # 再塞一批长消息，第二次压缩
    llm.summary = "第二次摘要"
    msgs2 = out1 + _long_history(20)
    out2 = compress_context_messages(llm, msgs2, max_recent_messages=2, token_threshold=100)
    summaries_2 = [m for m in out2 if isinstance(m, SystemMessage) and m.content.startswith(_SUMMARY_PREFIX)]
    assert len(summaries_2) == 1, f"summary 累积了: {len(summaries_2)}"


def test_old_summary_folded_into_new():
    """P0 回归：旧摘要必须作为 old_history 的一部分被重新摘要。"""
    llm = FakeSummaryLLM(summary="合并摘要")
    old_summary = SystemMessage(content=f"{_SUMMARY_PREFIX}旧摘要内容")
    msgs = [old_summary] + _long_history(20)
    compress_context_messages(llm, msgs, max_recent_messages=2, token_threshold=100)
    rendered = str(llm.calls[0])
    assert "旧摘要内容" in rendered  # 旧摘要进了摘要输入


def test_summary_failure_keeps_original():
    """P1 回归：摘要失败时保留原文，不用占位符丢信息。"""
    class FailingLLM:
        def invoke(self, input, **kwargs):
            raise RuntimeError("LLM 挂了")

    msgs = _long_history(20)
    out = compress_context_messages(FailingLLM(), msgs, max_recent_messages=2, token_threshold=100)
    # 原文还在（数量不变或只增 summary 失败）
    assert len(out) >= len(msgs) - 2


def test_system_prompt_not_summarized():
    """真 system prompt 不被归入 old_history。"""
    llm = FakeSummaryLLM()
    sys_prompt = SystemMessage(content="你是助手")
    msgs = [sys_prompt] + _long_history(20)
    out = compress_context_messages(llm, msgs, max_recent_messages=2, token_threshold=100)
    rendered = str(llm.calls[0])
    assert "你是助手" not in rendered
    # 原 system prompt 仍在最前
    assert out[0] is sys_prompt
