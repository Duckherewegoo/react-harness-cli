import asyncio
import atexit
import sys
import threading
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class RealMCPClient:
    """真实 MCP 协议客户端（同步 CLI 版）。

    生命周期：connect() 启动子进程并保持 stdio + session 长连接，
    call_tool() 复用同一连接，close() 或进程退出时优雅关闭。
    长连接避免每次调用重启子进程（如 jieba 词典重复加载）的开销。
    """

    def __init__(self, command: str, args: list[str], timeout: float = 60.0):
        self.command = command
        self.args = args
        self.timeout = timeout
        self._tools_cache: dict[str, Any] = {}
        self._connected = False
        self._closed = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._stdio_cm = None
        self._session_cm = None
        atexit.register(self.close)

    # ---------- 事件循环桥接 ----------
    def _ensure_loop(self) -> None:
        if self._loop is None or self._loop.is_closed():
            self._loop = asyncio.new_event_loop()
            self._thread = threading.Thread(
                target=self._loop.run_forever, name="mcp-client-loop", daemon=True
            )
            self._thread.start()

    def _run(self, coro, timeout: float | None = None):
        self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return future.result(timeout=timeout or self.timeout)

    # ---------- 连接管理 ----------
    def connect(self) -> None:
        if self._connected:
            return
        try:
            self._run(self._connect_async(), timeout=30.0)
        except Exception as e:
            raise RuntimeError(
                f"MCP 服务端连接失败 ({self.command} {' '.join(self.args)}): {e}"
            ) from e

    async def _connect_async(self) -> None:
        params = StdioServerParameters(command=self.command, args=self.args)
        self._stdio_cm = stdio_client(params)
        read, write = await self._stdio_cm.__aenter__()
        self._session_cm = ClientSession(read, write)
        self._session = await self._session_cm.__aenter__()
        await self._session.initialize()
        response = await self._session.list_tools()
        self._tools_cache = {t.name: t for t in response.tools}
        self._connected = True

    # ---------- 工具访问 ----------
    def list_tools(self) -> dict[str, Any]:
        if not self._connected:
            self.connect()
        return self._tools_cache

    def has_tool(self, name: str) -> bool:
        return name in self.list_tools()

    def call_tool(self, tool_name: str, args: dict) -> str:
        if not self._connected:
            self.connect()
        if tool_name not in self._tools_cache:
            raise ValueError(f"MCP 工具 '{tool_name}' 不存在，请从可用列表中选择。")
        return self._run(self._call_async(tool_name, args))

    async def _call_async(self, tool_name: str, args: dict) -> str:
        result = await self._session.call_tool(tool_name, args)
        texts = [c.text for c in result.content if c.type == "text"]
        return "\n".join(texts) if texts else ""

    def get_langchain_tools(self) -> list[dict]:
        """返回 OpenAI function schema 列表，可直接传给 llm.bind_tools。

        不包装成 LangChain StructuredTool：执行分发在 tool_execution_node 按名字进行，
        无需 Tool 对象；直接给 schema 保留 MCP 的 inputSchema，避免 JSON Schema →
        Pydantic 的转换损耗和版本兼容问题。
        """
        if not self._connected:
            self.connect()
        return [
            {
                "type": "function",
                "function": {
                    "name": info.name,
                    "description": info.description or "",
                    "parameters": info.inputSchema,
                },
            }
            for info in self._tools_cache.values()
        ]

    # ---------- 关闭 ----------
    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._session_cm is not None or self._stdio_cm is not None:
            try:
                self._run(self._close_async(), timeout=10.0)
            except Exception:
                pass
        self._connected = False
        self._stop_loop()

    async def _close_async(self) -> None:
        if self._session_cm is not None:
            try:
                await self._session_cm.__aexit__(None, None, None)
            except Exception:
                pass
        if self._stdio_cm is not None:
            try:
                await self._stdio_cm.__aexit__(None, None, None)
            except Exception:
                pass

    def _stop_loop(self) -> None:
        if self._loop is not None and not self._loop.is_closed():
            try:
                self._loop.call_soon_threadsafe(self._loop.stop)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._loop = None
        self._thread = None
