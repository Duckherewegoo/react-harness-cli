import argparse
import pathlib
import sys
import uuid
import os

from dotenv import load_dotenv

# 必须在导入内部模块前加载环境变量，防止模块导入期读不到配置
load_dotenv()

from langchain_core.messages import HumanMessage  # noqa: E402
from core.llm import create_llm          # 新增
from langgraph.types import Command  # noqa: E402

from agent_mcp.client import RealMCPClient  # noqa: E402
from core.graph import build_agent_graph  # noqa: E402

# real_server 脚本路径：基于 main.py 所在目录，避免依赖 CWD
_SERVER_SCRIPT = pathlib.Path(__file__).parent / "agent_mcp" / "real_server.py"

# 退出码约定
EXIT_OK = 0
EXIT_BUSINESS_FAIL = 1  # 审核拦截 / 超步数 / 工具拒绝后无结果
EXIT_SYSTEM_ERROR = 2  # 配置错误 / LLM 失败 / MCP 连接失败


def init_dependencies():
    """初始化依赖。失败即 exit(EXIT_SYSTEM_ERROR)，不返回半初始化状态。"""
    api_key = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model = os.getenv("LLM_MODEL")

    if not api_key or not model:
        print("❌ 错误：未配置 LLM_API_KEY 或 LLM_MODEL，请检查 .env 文件。",
              file=sys.stderr)
        sys.exit(EXIT_SYSTEM_ERROR)

    try:
        max_steps = int(os.getenv("MAX_LOOP_STEPS", "6"))
    except ValueError:
        max_steps = 6
        print("⚠️ 警告：MAX_LOOP_STEPS 格式错误，已回退默认值 6。", file=sys.stderr)

    llm = create_llm()

    if not _SERVER_SCRIPT.exists():
        print(f"❌ 错误：MCP 服务端脚本不存在: {_SERVER_SCRIPT}", file=sys.stderr)
        sys.exit(EXIT_SYSTEM_ERROR)

    mcp_client = RealMCPClient(
        command=sys.executable,
        args=[str(_SERVER_SCRIPT)],
    )
    try:
        mcp_client.connect()
    except RuntimeError as e:
        print(f"❌ MCP 服务端连接失败: {e}", file=sys.stderr)
        sys.exit(EXIT_SYSTEM_ERROR)

    agent_graph = build_agent_graph(llm, mcp_client)
    return agent_graph, mcp_client, max_steps


def run_task(agent_graph, max_steps, user_input: str) -> int:
    """执行单次任务，返回退出码。

    交互模式下调用方忽略返回值；单次模式下作为进程退出码。
    """
    # 每次任务独立 thread_id，保证记忆隔离
    config = {"configurable": {"thread_id": f"cli-{uuid.uuid4().hex[:8]}"}}

    initial_state = {
        "messages": [HumanMessage(content=user_input)],
        "loop_count": 0,
        "max_steps": max_steps,
        "max_context_messages": max(40, max_steps * 4),
        "human_feedback": None,
        "analysis_result": None,
        "error": None,
    }

    try:
        print("🤖 思考中...")
        result = agent_graph.invoke(initial_state, config=config)

        # HITL 循环：interrupt() 必须用 Command(resume=...) 恢复。
        # 拒绝时传 "n"，让 human_confirm_node 走拒绝分支（回填拒绝 ToolMessage，
        # 模型重新规划），而不是在 CLI 层直接退出。
        while result.get("__interrupt__"):
            payload = result["__interrupt__"][0].value
            tools = payload.get("tools", []) if isinstance(payload, dict) else []
            tool_desc = "、".join(tools) if tools else "(未知工具)"
            print(f"\n⚠️ 智能体请求调用危险工具：{tool_desc}")

            try:
                raw = input("是否允许执行？(y/N): ").strip().lower()
            except EOFError:
                raw = "n"
            # 空输入默认拒绝（安全默认）
            choice = "y" if raw in ("y", "yes") else "n"
            if choice == "n":
                print("❌ 已拒绝，智能体将基于拒绝重新规划。")

            result = agent_graph.invoke(Command(resume=choice), config=config)

        if result.get("error"):
            print(f"\n❌ {result['error']}", file=sys.stderr)
            if result.get("analysis_result"):
                print(result["analysis_result"])
            return EXIT_BUSINESS_FAIL

        print("\n结果：")
        print(result.get("analysis_result") or "无结果")
        return EXIT_OK

    except KeyboardInterrupt:
        print("\n👋 操作已取消。", file=sys.stderr)
        raise
    except Exception as e:
        print(f"\n❌ 系统错误: {type(e).__name__}: {e}", file=sys.stderr)
        return EXIT_SYSTEM_ERROR


def main():
    parser = argparse.ArgumentParser(description="LangGraph ReAct 智能体 CLI")
    parser.add_argument("query", nargs="?", help="直接传入要执行的指令（不传则进入交互模式）")
    args = parser.parse_args()

    agent_graph, mcp_client, max_steps = init_dependencies()

    try:
        if args.query:
            # 模式一：单次执行 python main.py "帮我算一下"
            sys.exit(run_task(agent_graph, max_steps, args.query))

        # 模式二：交互式对话
        print("欢迎使用智能体 CLI。输入 'exit' 或 'quit' 退出。")
        while True:
            try:
                query = input("\n> ").strip()
                if query.lower() in ("exit", "quit"):
                    break
                if not query:
                    continue
                # 交互模式忽略退出码，只打印结果，不中断会话
                run_task(agent_graph, max_steps, query)
                print("-" * 40)
            except KeyboardInterrupt:
                print("\n👋 再见。")
                sys.exit(EXIT_OK)
            except EOFError:
                break
    finally:
        mcp_client.close()


if __name__ == "__main__":
    main()
