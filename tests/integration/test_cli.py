"""CLI 参数解析和环境校验，不真正跑图。"""
import sys
from unittest.mock import patch

import pytest

import main


def test_init_dependencies_missing_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("SILI_API_KEY", raising=False)
    with pytest.raises(SystemExit) as exc:
        main.init_dependencies()
    assert exc.value.code == 2


def test_init_dependencies_bad_max_steps(monkeypatch, tmp_path):
    """MAX_LOOP_STEPS 格式错误时回退默认值，不崩。"""
    monkeypatch.setenv("LLM_API_KEY", "fake")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setenv("MAX_LOOP_STEPS", "not-a-number")
    # 避免真的去连 MCP
    with patch.object(main, "RealMCPClient") as mock_client:
        mock_client.return_value.connect.return_value = None
        with patch.object(main, "build_agent_graph"):
            _, _, max_steps = main.init_dependencies()
            assert max_steps == 6


def test_argparse_single_query():
    with patch.object(sys, "argv", ["main.py", "帮我算一下"]):
        with patch.object(main, "init_dependencies"), \
             patch.object(main, "run_task") as mock_run:
            main.main()
            mock_run.assert_called_once()
