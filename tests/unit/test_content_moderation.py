"""审核的边界条件，重点打「审核是空操作」P0。"""
import utils.content_moderation as mod
from utils.content_moderation import moderate_content, is_audit_enabled


def test_builtin_words_fallback(tmp_path, monkeypatch):
    """P0 回归：词库为空时回退内置词表，审核不是空操作。"""
    monkeypatch.setattr(mod, "_DEFAULT_VOCAB_DIR", str(tmp_path / "nonexistent"))
    # 内置词表里有「违禁词示例1」
    is_safe, reason = moderate_content("包含违禁词示例1的内容")
    assert not is_safe
    assert "违禁词示例1" in reason


def test_vocab_dir_loads_custom_words(tmp_path, monkeypatch):
    """配置 SENSITIVE_WORDS_DIR 时加载自定义词库。"""
    vocab = tmp_path / "vocab"
    vocab.mkdir()
    (vocab / "bad.txt").write_text("自定义敏感词\n另一个词\n", encoding="utf-8")
    monkeypatch.setattr(mod, "_DEFAULT_VOCAB_DIR", str(vocab))
    is_safe, _ = moderate_content("这里有自定义敏感词")
    assert not is_safe


def test_safe_content_passes():
    """正常内容放行。"""
    is_safe, reason = moderate_content("今天天气不错")
    assert is_safe
    assert reason == ""


def test_audit_enabled_flag():
    """is_audit_enabled 反映真实状态。"""
    assert is_audit_enabled() is True  # 内置词表兜底，永远启用


def test_init_only_once(monkeypatch):
    """P0 回归：初始化只执行一次，不重复读盘。"""
    import utils.content_moderation as m
    original = m._load_vocab
    calls = []
    def spy(d):
        calls.append(d)
        return original(d)
    monkeypatch.setattr(m, "_load_vocab", spy)
    # 重置后调三次
    m._initialized = False
    moderate_content("a")
    moderate_content("b")
    moderate_content("c")
    assert len(calls) == 1
