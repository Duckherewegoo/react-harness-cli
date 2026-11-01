"""A/B 对比框架。不依赖真实 LLM，对比路由行为和状态变化。"""
from dataclasses import dataclass, field
from typing import Any, Callable
import time


@dataclass
class Variant:
    name: str
    setup: Callable[[], Any]
    teardown: Callable | None = None


@dataclass
class Case:
    name: str
    input: str


@dataclass
class Result:
    variant: str
    case: str
    output: Any
    latency_ms: float
    metrics: dict = field(default_factory=dict)


def run_ab(variants: list[Variant], cases: list[Case],
           run_fn: Callable[[Any, str], Any],
           metrics_fn: Callable[[Any, Case], dict] | None = None) -> list[Result]:
    results = []
    for v in variants:
        env = v.setup()
        try:
            for c in cases:
                t0 = time.perf_counter()
                out = run_fn(env, c.input)
                dt = (time.perf_counter() - t0) * 1000
                m = metrics_fn(out, c) if metrics_fn else {}
                results.append(Result(v.name, c.name, out, dt, m))
        finally:
            if v.teardown:
                v.teardown(env)
    return results


def aggregate(results: list[Result]) -> dict[str, dict[str, float]]:
    """按 variant 汇总指标。"""
    agg: dict[str, dict[str, float]] = {}
    for r in results:
        agg.setdefault(r.variant, {"count": 0, "latency_ms": 0.0})
        agg[r.variant]["count"] += 1
        agg[r.variant]["latency_ms"] += r.latency_ms
        for k, v in r.metrics.items():
            if isinstance(v, (int, float, bool)):
                agg[r.variant][k] = agg[r.variant].get(k, 0) + int(v)
    return agg
