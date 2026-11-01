import re
import sys
from collections import Counter

import jieba
from mcp.server.fastmcp import FastMCP

# 初始化 MCP 服务端，命名为 "TaskPlannerTools"
mcp = FastMCP("TaskPlannerTools")

# 精简中文停用词表（高频虚词 + 常见代词/连词）。
# 不追求全覆盖，目标是去掉「的了和是在」这类纯语法词，避免污染词频。
_STOPWORDS = frozenset("""
的 了 和 是 就 都 而 及 与 着 或 一个 没有 我们 你们 他们 它们 这个 那个 这些 那些
在 有 我 你 他 她 它 这 那 之 为 以 于 上 下 中 也 很 到 说 要 去 会 能 可以 但 但是
如果 因为 所以 虽然 然后 现在 已经 还是 只是 就是 不是 什么 怎么 为什么 这样 那样
并且 而且 或者 不过 因此 于是 其实 可能 应该 需要 进行 通过 关于 对于 由于 以及
""".split())

# 按中英文句末/句中标点分句，保留标点在句尾（lookbehind 固定单字符宽度，安全）
_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])")


def _tokenize(text: str) -> list[str]:
    """精确模式分词，过滤停用词、单字、纯空白。"""
    return [
        w for w in jieba.cut(text, cut_all=False)
        if len(w.strip()) > 1 and w not in _STOPWORDS and not w.isspace()
    ]


@mcp.tool()
def mcp_summarize(text: str, max_sentences: int = 3) -> str:
    """
    对长文本做抽取式摘要：按句子词频打分，选取得分最高的若干句按原序拼接。

    这是基于统计的抽取式摘要（extractive），不是生成式，也不需要外部 LLM。
    适用于快速提炼长文要点；对短文本直接返回原文。
    """
    if not text or not text.strip():
        return "摘要失败：文本为空"

    cleaned = text.strip().replace("\r", " ").replace("\n", " ")
    sentences = [s.strip() for s in _SENT_SPLIT.split(cleaned) if s.strip()]
    max_sentences = max(1, max_sentences)

    if len(sentences) <= max_sentences:
        return f"摘要：{cleaned}"

    word_freq = Counter(_tokenize(cleaned))
    if not word_freq:
        # 全文只有停用词/单字，退化为首句
        return f"摘要：{sentences[0]}"

    def score(sent: str) -> float:
        words = _tokenize(sent)
        if not words:
            return 0.0
        # 句内词频和 / √句长：惩罚长句，避免一句超长文本霸榜
        return sum(word_freq[w] for w in words) / (len(words) ** 0.5)

    ranked = sorted(range(len(sentences)), key=lambda i: score(sentences[i]), reverse=True)
    chosen = sorted(ranked[:max_sentences])  # 还原原序
    summary = "".join(sentences[i] for i in chosen)
    return f"摘要：{summary}（原文 {len(sentences)} 句，选取 {len(chosen)} 句）"


@mcp.tool()
def mcp_keyword_extract(text: str, top_k: int = 5) -> str:
    """
    提取文本核心关键词：精确分词 + 停用词/单字过滤 + 按词频排序。

    关键词按出现频次降序返回，不是按首次出现位置。
    """
    if not text or not text.strip():
        return "提取失败：文本为空"

    words = _tokenize(text)
    if not words:
        return "提取关键词：未找到明显关键词"

    top_k = max(1, top_k)
    freq = Counter(words)
    keywords = [w for w, _ in freq.most_common(top_k)]
    return f"提取关键词：{', '.join(keywords)}"


if __name__ == "__main__":
    # 默认以 stdio 模式运行，完美适配 RealMCPClient 的 stdio_client
    try:
        mcp.run()
    except KeyboardInterrupt:
        print("\nMCP 服务端已优雅退出。", file=sys.stderr)
        sys.exit(0)
