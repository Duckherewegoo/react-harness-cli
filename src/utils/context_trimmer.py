from langchain_core.messages import BaseMessage, SystemMessage, ToolMessage

# 单条消息内容上限（字符数）。
# 注意：这是字符数不是 token 数，中文约 1.5-2 token/字符。
# 若接入 tiktoken 应改为按 token 估算。
MAX_CONTENT_CHARS = 8000


def _truncate_content(content, limit: int = MAX_CONTENT_CHARS) -> tuple[object, bool]:
    """返回 (新内容, 是否被截断)。仅处理 str，多模态 list 原样返回避免破坏结构。"""
    if not isinstance(content, str):
        return content, False
    if len(content) <= limit:
        return content, False
    return content[:limit] + "\n...【内容过长已截断】", True


def _copy_with_content(msg: BaseMessage, new_content) -> BaseMessage:
    """基于原消息创建新对象，避免原地修改污染 state。"""
    if hasattr(msg, "model_copy"):  # Pydantic v2
        return msg.model_copy(update={"content": new_content})
    return msg.copy(update={"content": new_content})  # Pydantic v1 兼容


def trim_messages(messages: list[BaseMessage], max_count: int = 12) -> list[BaseMessage]:
    """
    截断对话历史，保留最近消息，控制上下文长度。

    :param messages: 原始消息列表（不会被修改）
    :param max_count: 保留的「非 system」消息条数上限。
                      注意：这是消息条数，不是推理步数。一次 ReAct 轮次通常产生
                      1 条 AIMessage + N 条 ToolMessage，调用方应使用独立于
                      max_steps 的配置（建议 >= max_steps * (1 + 平均工具数)）。
    :return: 新的消息列表（system 消息置前 + 最近 max_count 条对话消息）

    保证：
    - 不修改传入的消息对象
    - 截断后不出现孤儿 ToolMessage（向前回退到其依赖的 AIMessage）
    """
    system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
    chat_msgs = [m for m in messages if not isinstance(m, SystemMessage)]

    # 1. 防御单条超长：截断内容，不删消息，且不修改原对象
    safe_chat_msgs: list[BaseMessage] = []
    for m in chat_msgs:
        new_content, changed = _truncate_content(m.content)
        safe_chat_msgs.append(_copy_with_content(m, new_content) if changed else m)

    # 2. 条数没超，直接返回
    if len(safe_chat_msgs) <= max_count:
        return system_msgs + safe_chat_msgs

    # 3. 截断并保证上下文合法性
    effective_max = max(1, max_count)  # 防止 split_idx 越界
    split_idx = len(safe_chat_msgs) - effective_max

    # 若切出来的第一条是 ToolMessage，向前回退到其依赖的 AIMessage，
    # 保证 AIMessage(tool_calls) 与 ToolMessage 成对保留
    while split_idx > 0 and isinstance(safe_chat_msgs[split_idx], ToolMessage):
        split_idx -= 1

    recent_msgs = safe_chat_msgs[split_idx:]
    return system_msgs + recent_msgs
