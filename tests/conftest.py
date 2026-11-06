"""共享 fixture：所有外部依赖（LLM、MCP、网络）在此 mock。

原则：src 里的 mock 是死代码，tests 里的 mock 是测试基础设施。
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable

class FakeToolCallingLLM:
    """鸭子类型 fake LLM：按顺序返回预定义 AIMessage，记录 bind_tools 收到的工具。

    不继承 BaseChatModel——agent_node 只需要 .bind_tools() 和 .invoke()，
    鸭子类型足够，且避免 Pydantic 对 mutable 字段的限制。
    """

    def __init__(self, responses: list[AIMessage]):
        self._responses = list(responses)
        self._idx = 0
        self.bound_tools: list = []

    def bind_tools(self, tools):
        self.bound_tools = list(tools)
        return self

    def invoke(self, messages, **kwargs):
        if self._idx >= len(self._responses):
            return self._responses[-1]
        resp = self._responses[self._idx]
        self._idx += 1
        return resp


class FakeSummaryLLM(Runnable):
    """继承 Runnable 以支持 LCEL 语法 (prompt | llm)"""
    def __init__(self, summary: str = "这是摘要内容"):
        super().__init__()
        self.summary = summary
        self.calls: list = []

    def invoke(self, input, config=None, **kwargs):
        self.calls.append(input)
        return AIMessage(content=self.summary)


class FakeMCPClient:
    """满足 MCPClientProtocol 的测试替身。"""

    def __init__(self, tools: list[dict] | None = None, fail_tools: set[str] | None = None):
        self._tools = {t["function"]["name"]: t for t in (tools or [])}
        self._fail = fail_tools or set()
        self.calls: list[tuple[str, dict]] = []

    def get_langchain_tools(self) -> list[dict]:
        return list(self._tools.values())

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def call_tool(self, name: str, args: dict):
        self.calls.append((name, args))
        if name in self._fail:
            raise RuntimeError(f"{name} 执行失败")
        return f"{name} 返回: {args}"


@pytest.fixture
def fake_llm_factory():
    """按需构造 FakeToolCallingLLM。"""
    return lambda responses: FakeToolCallingLLM(responses)


@pytest.fixture
def fake_mcp_client():
    """默认提供一个 mcp_summarize 工具。"""
    return FakeMCPClient(tools=[{
        "type": "function",
        "function": {
            "name": "mcp_summarize",
            "description": "对长文本进行摘要提炼",
            "parameters": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
        },
    }])


@pytest.fixture
def base_state():
    """最小合法 AgentState。"""
    return {
        "messages": [HumanMessage(content="你好")],
        "loop_count": 0,
        "max_steps": 6,
        "max_context_messages": 24,
        "human_feedback": None,
        "analysis_result": None,
        "error": None,
    }


@pytest.fixture
def tmp_csv(tmp_path):
    """生成一个临时 CSV。"""
    p = tmp_path / "sample.csv"
    p.write_text("a,b,c\n1,2,3\n4,5,6\n", encoding="utf-8")
    return str(p)


@pytest.fixture(autouse=True)
def reset_moderation():
    """content_moderation 有全局缓存，测试间必须重置。"""
    import utils.content_moderation as mod
    def _reset():
        mod._SENSITIVE_AC = None
        mod._FALLBACK_WORDS = frozenset()
        mod._initialized = False
        mod._audit_enabled = False
    _reset()
    yield
    _reset()
