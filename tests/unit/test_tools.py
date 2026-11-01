"""三个工具的边界条件。weather 用 httpx.MockTransport 离线测。"""
import httpx
import pytest

from tools.calculator import calculator
from tools.csv_analyzer import csv_analyzer
from tools.weather import get_weather


# ---- calculator ----

def test_calculator_basic():
    assert "18" in calculator.invoke({"expression": "3 * 6"})


def test_calculator_parentheses():
    assert "14" in calculator.invoke({"expression": "(2 + 5) * 2"})


def test_calculator_invalid_expression():
    """非法表达式返回失败，不抛异常。"""
    result = calculator.invoke({"expression": "1 +"})
    assert "失败" in result


# ---- csv_analyzer ----

def test_csv_summary(tmp_csv):
    result = csv_analyzer.invoke({"file_path": tmp_csv, "operation": "summary"})
    assert "describe" in result.lower() or "count" in result.lower()


def test_csv_columns(tmp_csv):
    result = csv_analyzer.invoke({"file_path": tmp_csv, "operation": "columns"})
    assert "a" in result and "b" in result


def test_csv_rows(tmp_csv):
    result = csv_analyzer.invoke({"file_path": tmp_csv, "operation": "rows"})
    assert "2" in result  # 2 行数据


def test_csv_missing_file():
    result = csv_analyzer.invoke({"file_path": "/nonexistent.csv"})
    assert "不存在" in result


def test_csv_bad_operation(tmp_csv):
    result = csv_analyzer.invoke({"file_path": tmp_csv, "operation": "delete"})
    assert "不支持" in result


# ---- weather ----

def _mock_transport(geo_json, weather_json, status=200):
    def handler(request: httpx.Request) -> httpx.Response:
        if "geocoding" in str(request.url):
            return httpx.Response(status, json=geo_json)
        return httpx.Response(status, json=weather_json)
    return httpx.MockTransport(handler)


def test_weather_happy_path(monkeypatch):
    transport = _mock_transport(
        geo_json={"results": [{"name": "北京", "country": "中国",
                                "latitude": 39.9, "longitude": 116.4}]},
        weather_json={"current": {"temperature_2m": 26.0, "relative_humidity_2m": 45,
                                   "wind_speed_10m": 12.0, "weather_code": 0}},
    )
    real = httpx.Client
    monkeypatch.setattr("tools.weather.httpx.Client",
                        lambda **kw: real(transport=transport, **kw))
    result = get_weather.invoke({"city": "北京"})
    assert "晴" in result
    assert "26" in result


def test_weather_city_not_found(monkeypatch):
    transport = _mock_transport(geo_json={"results": []}, weather_json={})
    real = httpx.Client
    monkeypatch.setattr("tools.weather.httpx.Client",
                        lambda **kw: real(transport=transport, **kw))
    result = get_weather.invoke({"city": "不存在的城市"})
    assert "未找到" in result


def test_weather_network_error(monkeypatch):
    def handler(request):
        raise httpx.ConnectError("network down")
    transport = httpx.MockTransport(handler)
    real = httpx.Client
    monkeypatch.setattr("tools.weather.httpx.Client",
                        lambda **kw: real(transport=transport, **kw))
    result = get_weather.invoke({"city": "北京"})
    assert "失败" in result


def test_weather_empty_city():
    result = get_weather.invoke({"city": ""})
    assert "为空" in result
