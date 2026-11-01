"""MCP stdio 测试服务端。

用途：为 tests/integration/test_mcp_protocol.py 提供可拉起的 stdio 服务端，
验证 RealMCPClient 的 connect / list_tools / call_tool 协议链路。

设计约束（避免腐化）：
- 只提供 echo / fake_weather 两个纯假工具，不依赖 LLM / jieba / 网络；
- 不复制 real_server 的业务工具，功能不重叠，不会随 real_server 改动而过时；
- 唯一调用方是测试，生产路径由 real_server.py 承担。

启动：python src/agent_mcp/mock_server.py
"""
import sys

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("MockDemoTools")


@mcp.tool()
def echo(text: str) -> str:
    """原样返回输入文本，用于验证 MCP 协议往返链路。"""
    return f"echo: {text}"


@mcp.tool()
def fake_weather(city: str) -> str:
    """返回硬编码天气数据，仅用于协议测试，不代表真实天气。"""
    data = {
        "北京": "晴，26℃（fake）",
        "上海": "多云，28℃（fake）",
    }
    return data.get(city, f"暂无{city}数据（fake）")


if __name__ == "__main__":
    try:
        mcp.run()
    except KeyboardInterrupt:
        print("\nMock MCP 服务端已退出。", file=sys.stderr)
        sys.exit(0)
