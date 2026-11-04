import pytest
from langchain_core.messages import HumanMessage, AIMessage
import utils.content_moderation as mod

def test_multimodal_input_does_not_crash():
    """边界测试：多模态内容（List格式）进审核节点不应崩溃。"""
    from core.nodes import input_moderation_node
    
    # 多模态结构，content 是 list 而不是 str
    state = {
        "messages": [HumanMessage(content=[{"type": "text", "text": "看图"}]),
                      ],
        "loop_count": 0, "error": None
    }
    # 不应该抛 TypeError
    out = input_moderation_node(state)
    assert out["loop_count"] == 0

def test_moderation_disabled_fallback(monkeypatch, tmp_path):
    """防污染：词库路径完全错误时，应回退到内置词表，不能变成空放行。"""
    monkeypatch.setattr(mod, "_DEFAULT_VOCAB_DIR", str(tmp_path / "not_exist"))
    
    # 强制重置全局缓存
    mod._initialized = False
    
    # 输入内置违禁词
    is_safe, reason = mod.moderate_content("含有违禁词示例1的内容")
    
    assert is_safe is False
    assert "违禁词示例1" in reason
