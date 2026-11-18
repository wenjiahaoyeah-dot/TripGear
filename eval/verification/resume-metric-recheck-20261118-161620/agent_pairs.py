"""Isolated paired local-model benchmarks for dispatch and Harness behavior."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from statistics import median
import sys
import time

from app.application.agents.search_agent import SearchAgentFactory
from app.application.tools.task_dispatch_tool import build_task_dispatch_tool
from app.application.usecases.catalog_search import CatalogSearchUseCase
from app.infrastructure.context import ShoppingContext, ShoppingContextSnapshot
from app.infrastructure.eventbus import TradeEventBus, observe_run_events
from app.infrastructure.persistence.in_memory_repositories import InMemoryProductRepository
from app.infrastructure.persistence.seed_products import _product_from_record
from app.infrastructure.resilience import CircuitBreakerRegistry
from app.infrastructure.settings import load_settings
from app.infrastructure.throttle import GatewayThrottle
from scripts.eval.harness.workflows import IsolatedKnowledge, run_workflow

OUT = Path(sys.argv[1])
SETTINGS = replace(load_settings(), llm_max_retries=0, llm_fallback_model="", llm_max_concurrency=1,
                   semantic_cache_enabled=False, otlp_endpoint="", otlp_traces_endpoint="")
PRODUCTS = [json.loads(line) for line in Path("data/catalog-v1.jsonl").read_text().splitlines()][:5]
TASKS = [f"只读任务：从商品搜索工具按商品 ID {product['product_id']} 查询，寄到中国。最后仅返回该商品ID和售价，不比较其他商品，不下单。" for product in PRODUCTS[:3]]

def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")

class TrackedSearch(SearchAgentFactory):
    def __init__(self, *args):
        super().__init__(*args)
        self.models = []

    def build(self):
        agent = super().build()
        agent.model.parameters.max_tokens = 400
        agent.model.parameters.temperature = 0
        self.models.append(agent.model)
        return agent

async def timing(arm, repetition):
    folder = OUT / "isolated" / f"rt-rerun-{repetition}-{arm}"
    repo = InMemoryProductRepository([_product_from_record(row) for row in PRODUCTS])
    bus = TradeEventBus()
    settings = replace(SETTINGS, data_dir=folder)
    factory = TrackedSearch(settings, CatalogSearchUseCase(repo), bus, IsolatedKnowledge(),
                            CircuitBreakerRegistry(), GatewayThrottle(1, 0))
    dispatch = build_task_dispatch_tool(factory, None, bus)
    scope = ShoppingContext.set(ShoppingContextSnapshot(f"rt-rerun-{repetition}-{arm}", "benchmark", "zh-CN", "CNY"))
    events = []
    try:
        with observe_run_events(events.append):
            start = time.perf_counter()
            if arm == "parallel":
                results = await asyncio.gather(*(dispatch("search_agent", demand) for demand in TASKS))
            else:
                results = [await dispatch("search_agent", demand) for demand in TASKS]
            elapsed = time.perf_counter() - start
        parsed = [json.loads(item.content[0].text) for item in results]
        checks = [
            result["status"] == "completed" and product["product_id"] in result["verified_product_ids"]
            for result, product in zip(parsed, PRODUCTS)
        ]
        business_tools = [e.payload.get("tool") for e in events if e.type == "tool.invoke"]
        row = {"arm": arm, "repetition": repetition, "wall_seconds": elapsed, "checks": checks,
               "business_tools": business_tools, "results": parsed}
        print({key: value for key, value in row.items() if key != "results"}, flush=True)
        return row
    finally:
        ShoppingContext.reset(scope)
        for model in factory.models:
            await model.client.close()

async def main():
    timings = []
    for repeat, order in enumerate((("serial", "parallel"), ("parallel", "serial")), 1):
        for arm in order:
            timings.append(await timing(arm, repeat))
            write("rt-rows.json", timings)
    pairs = []
    for repetition in (1, 2):
        serial = next(r for r in timings if r["arm"] == "serial" and r["repetition"] == repetition)
        parallel = next(r for r in timings if r["arm"] == "parallel" and r["repetition"] == repetition)
        valid = all(serial["checks"] + parallel["checks"]) and sorted(serial["business_tools"]) == sorted(parallel["business_tools"])
        pairs.append({"repetition": repetition, "comparable": valid, "serial_seconds": serial["wall_seconds"],
                      "parallel_seconds": parallel["wall_seconds"],
                      "reduction_pct": 100 * (1 - parallel["wall_seconds"] / serial["wall_seconds"]) if valid else None})
    reductions = [row["reduction_pct"] for row in pairs if row["comparable"]]
    write("rt-summary.json", {"scope": "same three real SearchAgent subtasks with a fixed five-product catalog, single local inference slot, excludes MainAgent planning and synthesis",
                              "pairs": pairs, "median_reduction_pct": median(reductions) if reductions else None})
    cases = {row["id"]: row for row in json.loads(Path("eval/harness/v1/cases.json").read_text())}
    rows = []
    for index, name in enumerate(("agent-sku", "agent-form", "agent-restart")):
        for enabled in ((False, True) if index % 2 == 0 else (True, False)):
            settings = replace(SETTINGS, harness_enabled=enabled)
            case = cases[name]
            result = await run_workflow(case, settings, GatewayThrottle(1, 0),
                OUT / "isolated" / f"{name}-{enabled}", 0,
                runtime={"output_limit": 384, "request_timeout_seconds": 90})
            row = {**result, "harness_enabled": enabled}
            rows.append(row)
            write("harness-paired.json", rows)
            print({"case": name, "harness_enabled": enabled, "passed": row["passed"], "checks": row["checks"], "error": row["error"]}, flush=True)

asyncio.run(main())
