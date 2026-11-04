import pytest
from langchain_core.messages import HumanMessage
from core.graph import build_agent_graph
from core.llm import create_llm
from agent_mcp.client import RealMCPClient
import pathlib, sys

# 黄金数据集定义
GOLDEN_CASES = [
    {
        "task": "算一下 23 * 45 等于多少",
        "expected_tools": ["calculator"],
        "must_contain": ["1035"]
    },
    {
        "task": "北京现在的天气怎么样",
        "expected_tools": ["get_weather"],
        "must_contain": ["北京", "℃"] # 天气工具会返回温度
    },
    {
        "task": "帮我总结这段话：今天股市大涨，科技股领涨，但成交量没有明显放大。",
        "expected_tools": ["mcp_summarize"],
        "must_contain": ["总结", "股市"]
    },
    {
        "task": "写一篇关于人工智能的短文",
        "expected_tools": [], # 超出能力边界，不应调工具
        "must_contain": ["无法", "工具"] # 期望它诚实拒绝
    }
]

@pytest.mark.network
@pytest.mark.parametrize("case", GOLDEN_CASES)
def test_agent_ability(case):
    """能力测试：用真实 LLM 跑黄金任务。"""
    llm = create_llm()
    mcp_script = pathlib.Path(__file__).parent.parent.parent / "src" / "agent_mcp" / "real_server.py"
    mcp_client = RealMCPClient(command=sys.executable, args=[str(mcp_script)])
    
    try:
        graph = build_agent_graph(llm, mcp_client)
        state = {"messages": [HumanMessage(content=case["task"])], "loop_count": 0, "max_steps": 6, "max_context_messages": 40, "human_feedback": None, "analysis_result": None, "error": None}
        
        # 注意：如果黄金集包含危险工具，这里会触发 interrupt。
        # 为了自动化跑，这里暂时假设任务不涉及危险工具。
        out = graph.invoke(state, config={"configurable": {"thread_id": f"eval-{case['task']}"}})
        
        # 1. 检查工具调用
        tools_called = []
        for m in out["messages"]:
            if hasattr(m, "tool_calls") and m.tool_calls:
                tools_called.extend([tc["name"] for tc in m.tool_calls])
        
        for exp_tool in case["expected_tools"]:
            assert exp_tool in tools_called, f"未调用预期工具 {exp_tool}, 实际调用: {tools_called}"
            
        # 2. 检查最终输出
        final_text = out.get("analysis_result", "")
        for keyword in case["must_contain"]:
            assert keyword in final_text, f"输出中缺少关键词 '{keyword}'。实际输出: {final_text}"
            
    finally:
        mcp_client.close()
