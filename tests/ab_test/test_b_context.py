import pytest
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from utils.context_trimmer import trim_messages
from utils.context_summarizer import compress_context_messages
from conftest import FakeSummaryLLM

def _generate_long_history(rounds=10):
    msgs = []
    for i in range(rounds):
        msgs.append(HumanMessage(content=f"第{i}轮：请记住暗号是 Apple-{i}"))
        msgs.append(AIMessage(content=f"收到，暗号 Apple-{i} 已记录。"))
    return msgs

def test_ab_context_strategy_length():
    """对比两种策略最终产出的消息长度。"""
    msgs = _generate_long_history(10) # 20条消息
    
    # 策略 A：只 Trim
    trimmed_only = trim_messages(msgs, max_count=4)
    
    # 策略 B：先 Summarize，后 Trim
    fake_llm = FakeSummaryLLM(summary="之前记录了暗号 Apple-0 到 Apple-9")
    summarized = compress_context_messages(fake_llm, msgs, max_recent_messages=4, token_threshold=100)
    trimmed_summarized = trim_messages(summarized, max_count=4)
    
    # 断言：策略 A 丢失了早期的苹果暗号
    text_a = " ".join([str(m.content) for m in trimmed_only])
    assert "Apple-0" not in text_a
    
    # 断言：策略 B 通过摘要，保留了早期的苹果暗号
    text_b = " ".join([str(m.content) for m in trimmed_summarized])
    assert "Apple-0" in text_b
