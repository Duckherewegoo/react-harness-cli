"""A/B：只 trim vs trim + summarize。指标：最终发给 LLM 的消息数、summary 数。"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from utils.context_summarizer import _SUMMARY_PREFIX, compress_context_messages
from utils.context_trimmer import trim_messages
from conftest import FakeSummaryLLM


def _history(n):
    out = []
    for i in range(n):
        out.append(HumanMessage(content=f"q{i}:" + "x" * 500))
        out.append(AIMessage(content=f"a{i}:" + "y" * 500))
    return out


@pytest.mark.parametrize("variant", ["trim_only", "trim_plus_summary"])
def test_context_strategy(variant):
    msgs = _history(30)
    if variant == "trim_only":
        result = trim_messages(msgs, 10)
        summaries = [m for m in result if isinstance(m, SystemMessage)]
        assert len(summaries) == 0
        assert len(result) <= 10 + 5  # trim 后条数可控
    else:
        llm = FakeSummaryLLM()
        compressed = compress_context_messages(llm, msgs, max_recent_messages=10, token_threshold=100)
        summaries = [m for m in compressed if isinstance(m, SystemMessage) and m.content.startswith(_SUMMARY_PREFIX)]
        assert len(summaries) == 1  # 有摘要
        result = trim_messages(compressed, 10)
        assert len(result) <= 10 + 1 + 5  # 摘要 + recent
