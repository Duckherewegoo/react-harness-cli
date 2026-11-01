import os
import sys

from langchain_openai import ChatOpenAI


def create_llm() -> ChatOpenAI:
    """创建并返回配置好的 LLM 实例。

    环境变量：
        LLM_API_KEY / LLM_BASE_URL / LLM_MODEL
        （兼容旧的 SILI_API_KEY / SILI_BASE_URL）
    缺失必填项时直接退出：CLI 应在启动期失败，而非运行到一半崩。
    """
    api_key = os.getenv("LLM_API_KEY") or os.getenv("SILI_API_KEY")
    if not api_key:
        print("❌ 错误：未配置 LLM_API_KEY（或 SILI_API_KEY），请检查 .env 文件。",
              file=sys.stderr)
        sys.exit(2)

    model = os.getenv("LLM_MODEL")
    if not model:
        print("❌ 错误：未配置 LLM_MODEL，请检查 .env 文件。", file=sys.stderr)
        sys.exit(2)

    # 硅基流动默认 base_url，OpenAI 官方可留空
    base_url = (
        os.getenv("LLM_BASE_URL")
        or os.getenv("SILI_BASE_URL")
        or "https://api.siliconflow.cn/v1"
    )

    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=0.1,
        timeout=30.0,
        max_retries=2,
    )


if __name__ == "__main__":
    # 连通性自检：python -m src.core.llm
    from langchain_core.messages import HumanMessage
    llm = create_llm()
    print(llm.invoke([HumanMessage(content="你好")]).content)
