import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """
你是对话历史压缩总结助手。
把下面多轮对话浓缩成一段精简、完整、信息不丢失的摘要。
要求：
1. 保留用户核心诉求、关键数据、工具返回的重要结果；
2. 删除重复闲聊；
3. 不超过200字；
4. 不编造内容。
    """.strip()),
    ("human", "待压缩对话记录：\n{chat_history}")
])

# 单条消息喂给摘要模型的最大字符数，防止摘要阶段炸裂
_MAX_MSG_CHARS = 2000

_SUMMARY_PREFIX = "【历史对话摘要】"


def _is_summary_msg(m: BaseMessage) -> bool:
    return isinstance(m, SystemMessage) and str(m.content).startswith(_SUMMARY_PREFIX)



def _render_message(msg: BaseMessage) -> str | None:
    content = msg.content if isinstance(msg.content, str) else str(msg.content)
    if len(content) > _MAX_MSG_CHARS:
        content = content[:_MAX_MSG_CHARS] + "…(截断)"

    if isinstance(msg, HumanMessage):
        return f"用户：{content}"
    if isinstance(msg, AIMessage):
        return f"AI：{content}"
    if isinstance(msg, ToolMessage):
        return f"工具结果：{content}"
    if isinstance(msg, SystemMessage) and content.startswith(_SUMMARY_PREFIX):
        return f"历史摘要：{content[len(_SUMMARY_PREFIX):]}"
    return None


def summarize_chat_history(llm: BaseChatModel, chat_messages: list[BaseMessage]) -> str:
    blocks = [b for m in chat_messages if (b := _render_message(m))]
    if not blocks:
        return ""
    full_text = "\n".join(blocks)[:8000]
    try:
        summary = (SUMMARY_PROMPT | llm).invoke({"chat_history": full_text})
        return summary.content.strip()
    except Exception as e:
        logger.error("上下文摘要生成失败: %s", e)
        return ""


def compress_context_messages(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    max_recent_messages: int = 8,
    token_threshold: int = 2000,
) -> list[BaseMessage]:
    """超阈值时将旧消息摘要化。旧摘要会被并入本次摘要，避免递归累积。"""
    # 真正的 system prompt（不含历史摘要）
    system_msgs = [
        m for m in messages
        if isinstance(m, SystemMessage) and not _is_summary_msg(m)
    ]
    # 上一次的摘要：是历史，参与本次摘要
    old_summaries = [m for m in messages if _is_summary_msg(m)]
    chat_msgs = [m for m in messages if not isinstance(m, SystemMessage)]

    if not chat_msgs:
        return system_msgs + old_summaries

    total_chars = sum(len(str(m.content)) for m in messages)
    if total_chars * 2 < token_threshold:
        return system_msgs + old_summaries + chat_msgs

    split_idx = len(chat_msgs) - max_recent_messages
    if split_idx <= 1:
        return system_msgs + old_summaries + chat_msgs

    while split_idx > 0 and isinstance(chat_msgs[split_idx], ToolMessage):
        split_idx -= 1

    # 旧摘要 + 旧对话一起作为本次摘要的输入
    old_history = old_summaries + chat_msgs[:split_idx]
    recent_history = chat_msgs[split_idx:]

    summary_text = summarize_chat_history(llm, old_history)
    if summary_text:
        summary_msg = SystemMessage(content=f"{_SUMMARY_PREFIX}{summary_text}")
        # 只保留一个 summary_msg
        return system_msgs + [summary_msg] + recent_history

    logger.warning("摘要失败，保留原始历史消息不压缩")
    return system_msgs + old_summaries + chat_msgs


def auto_trim_and_summarize(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    max_retain: int = 8,
    threshold_tokens: int = 2000,
) -> list[BaseMessage]:
    return compress_context_messages(
        llm=llm,
        messages=messages,
        max_recent_messages=max_retain,
        token_threshold=threshold_tokens,
    )
