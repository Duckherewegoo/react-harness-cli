import httpx
from langchain_core.tools import tool

# WMO 天气代码 → 中文描述（open-meteo 用 WMO 标准编码）
_WMO_CODE = {
    0: "晴", 1: "大部晴朗", 2: "多云", 3: "阴",
    45: "雾", 48: "霜雾",
    51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    56: "冻毛毛雨", 57: "强冻毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨",
    66: "冻雨", 67: "强冻雨",
    71: "小雪", 73: "中雪", 75: "大雪", 77: "雪粒",
    80: "小阵雨", 81: "阵雨", 82: "强阵雨",
    85: "小阵雪", 86: "大阵雪",
    95: "雷暴", 96: "雷暴伴小冰雹", 99: "雷暴伴大冰雹",
}

_GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
_WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


@tool
def get_weather(city: str) -> str:
    """
    查询指定城市的实时天气（数据源：open-meteo.com，免费无需 API key）。
    参数:
        city: 城市名称，例如 "北京"、"上海"
    """
    if not city or not city.strip():
        return "查询失败：城市名为空"

    try:
        with httpx.Client(timeout=10.0) as client:
            # 1. 地理编码：城市名 → 经纬度
            geo_resp = client.get(_GEO_URL, params={
                "name": city.strip(),
                "count": 1,
                "language": "zh",
                "format": "json",
            })
            geo_resp.raise_for_status()
            results = geo_resp.json().get("results") or []
            if not results:
                return f"未找到城市「{city}」的地理信息，请检查城市名。"

            loc = results[0]

            # 2. 天气查询
            weather_resp = client.get(_WEATHER_URL, params={
                "latitude": loc["latitude"],
                "longitude": loc["longitude"],
                "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code",
                "timezone": "auto",
            })
            weather_resp.raise_for_status()
            current = weather_resp.json().get("current") or {}

            desc = _WMO_CODE.get(current.get("weather_code"), "未知天气")
            name = loc.get("name", city)
            country = loc.get("country", "")
            location = f"{name}（{country}）" if country else name

            return (
                f"{location} 实时天气：{desc}，"
                f"气温 {current.get('temperature_2m')}℃，"
                f"湿度 {current.get('relative_humidity_2m')}%，"
                f"风速 {current.get('wind_speed_10m')} km/h"
            )

    except httpx.TimeoutException:
        return f"查询「{city}」天气超时，请稍后重试。"
    except httpx.HTTPError as e:
        return f"查询「{city}」天气失败：网络错误（{type(e).__name__}）"
    except Exception as e:
        return f"查询「{city}」天气失败：{type(e).__name__}: {e}"
