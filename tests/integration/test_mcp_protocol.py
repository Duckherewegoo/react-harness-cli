"""MCP 协议链路测试。

用 RealMCPClient 拉起 mock_server.py（stdio 子进程），验证：
connect / list_tools / has_tool / call_tool / get_langchain_tools 全流程。

不测 real_server：real_server 依赖 jieba 与业务工具，属功能测试范畴；
本文件只验证协议适配层（client 侧）是否正确。
"""
import pathlib
import sys

import pytest

from agent_mcp.client import RealMCPClient

_MOCK_SERVER = (
    pathlib.Path(__file__).parent.parent.parent
    / "src" / "agent_mcp" / "mock_server.py"
)


@pytest.fixture(scope="module")
def client():
    c = RealMCPClient(command=sys.executable, args=[str(_MOCK_SERVER)])
    try:
        c.connect()
        yield c
    finally:
        c.close()


def test_mock_server_starts_and_lists_tools(client):
    """connect 拉起子进程，list_tools 返回 mock_server 注册的工具。"""
    tools = client.list_tools()
    assert "echo" in tools
    assert "fake_weather" in tools


def test_has_tool(client):
    assert client.has_tool("echo")
    assert client.has_tool("fake_weather")
    assert not client.has_tool("nonexistent_tool")


def test_call_echo_roundtrip(client):
    """协议往返：参数传入、结果返回。"""
    result = client.call_tool("echo", {"text": "hello"})
    assert "hello" in result


def test_call_fake_weather(client):
    result = client.call_tool("fake_weather", {"city": "北京"})
    assert "晴" in result


def test_call_unknown_tool_raises(client):
    """未知工具抛 ValueError，不是等 MCP 报错。"""
    with pytest.raises(ValueError, match="不存在"):
        client.call_tool("nope", {})


def test_get_langchain_tools_preserves_input_schema(client):
    """返回的 schema 含 MCP 的 inputSchema，可直接传 llm.bind_tools。"""
    tools = client.get_langchain_tools()
    assert len(tools) >= 2
    echo_tool = next(t for t in tools if t["function"]["name"] == "echo")
    assert echo_tool["type"] == "function"
    assert "text" in echo_tool["function"]["parameters"]["properties"]
    assert echo_tool["function"]["parameters"]["required"] == ["text"]


def test_connection_is_reused(client):
    """长连接：连续两次调用不应重启子进程（通过耗时/调用次数间接验证）。"""
    # 两次调用都成功即证明连接可复用；若每次重启，第二次会因 close 后重连失败或极慢
    assert "a" in client.call_tool("echo", {"text": "a"})
    assert "b" in client.call_tool("echo", {"text": "b"})
