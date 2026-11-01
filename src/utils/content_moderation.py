import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

try:
    import ahocorasick
    HAS_AC = True
except ImportError:
    HAS_AC = False
    logger.warning("未安装 pyahocorasick，敏感词匹配将降级为纯 Python 模式。")

# 默认词库目录，可通过环境变量覆盖
_DEFAULT_VOCAB_DIR = os.getenv("SENSITIVE_WORDS_DIR", "vocab")

# 最小内置词表：词库缺失/加载失败时的兜底，保证审核不是空操作。
# 仅为占位示例，真实项目应通过 SENSITIVE_WORDS_DIR 配置完整词库。
_BUILTIN_WORDS = frozenset({
    "违禁词示例1", "违禁词示例2", "违禁词示例3",
})

_SENSITIVE_AC = None
_FALLBACK_WORDS: frozenset[str] = frozenset()
_initialized = False
_audit_enabled = False


def _load_vocab(vocab_dir: str) -> set[str]:
    vocab_path = Path(vocab_dir)
    if not vocab_path.exists() or not vocab_path.is_dir():
        logger.warning("敏感词库目录不存在: %s", vocab_dir)
        return set()
    words: set[str] = set()
    for txt_file in vocab_path.glob("*.txt"):
        try:
            with open(txt_file, encoding="utf-8") as f:
                words.update(line.strip() for line in f if line.strip())
        except UnicodeDecodeError:
            logger.warning("文件 %s 编码非 utf-8，已跳过", txt_file.name)
        except Exception as e:
            logger.error("读取词库文件 %s 失败: %s", txt_file.name, e)
    return words


def _init_audit() -> None:
    """进程内只初始化一次。加载失败时回退到内置词表，保证审核非空操作。"""
    global _SENSITIVE_AC, _FALLBACK_WORDS, _initialized, _audit_enabled
    if _initialized:
        return
    _initialized = True

    words = _load_vocab(_DEFAULT_VOCAB_DIR)
    if not words:
        logger.error(
            "词库 %s 加载为空，回退到内置最小词表（%d 词）。"
            "请配置 SENSITIVE_WORDS_DIR 以启用完整审核。",
            _DEFAULT_VOCAB_DIR, len(_BUILTIN_WORDS),
        )
        words = set(_BUILTIN_WORDS)

    if HAS_AC:
        automaton = ahocorasick.Automaton()
        for word in words:
            automaton.add_word(word, word)
        automaton.make_automaton()
        _SENSITIVE_AC = automaton
    else:
        _FALLBACK_WORDS = frozenset(words)

    _audit_enabled = True
    logger.info("审核词库加载完成：%d 词（%s）", len(words),
                "AC自动机" if HAS_AC else "纯Python")


def is_audit_enabled() -> bool:
    """供 main.py 启动时检查审核是否真正启用。"""
    _init_audit()
    return _audit_enabled


def moderate_content(content: str) -> tuple[bool, str]:
    """内容安全审核。返回 (is_safe, reason)。"""
    _init_audit()

    if _SENSITIVE_AC is not None:
        for _, word in _SENSITIVE_AC.iter(content):
            return False, f"包含敏感内容：{word}"
    elif _FALLBACK_WORDS:
        for word in _FALLBACK_WORDS:
            if word in content:
                return False, f"包含敏感内容：{word}"

    return True, ""
