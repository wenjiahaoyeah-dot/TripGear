"""Replay local evaluation fixtures with the production pruning and memory components."""
import asyncio
import copy
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
from agentscope.message import Msg, ToolCallBlock, ToolCallState, ToolResultBlock, ToolResultState, UserMsg
from agentscope.state import AgentState

from app.domain.buyer.preference import BuyerPreference
from app.infrastructure.context import ShoppingContext, ShoppingContextSnapshot
from app.infrastructure.context_governance import LayeredContextMiddleware, blocks, governance, read_output
from app.infrastructure.context_products import business_view
from app.infrastructure.embedding.openai_embedding_client import OpenAIEmbeddingClient
from app.infrastructure.persistence.context_evidence import ContextEvidenceStore
from app.infrastructure.semantic_memory import SemanticPreferenceStore
from app.infrastructure.settings import load_settings

OUT = Path(sys.argv[1])
FIXTURE = Path("eval/verification/local-deployment-20261118/shopping.sse")
CTX_ROOT = "http://127.0.0.1:11434"
PROMPT = "你是选购助手。预算300元，寄到中国。商品历史结果仅作参考，当前价格和库存须重新核验。"
TOOL = {
    "type": "function",
    "function": {
        "name": "product_search_tool",
        "description": "搜索满足预算和配送要求的商品",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
}

def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")

def first_product_result():
    for line in FIXTURE.read_text().splitlines():
        if line.startswith("data: "):
            event = json.loads(line[6:])
            if event["type"] == "TOOL_CALL_RESULT":
                result = json.loads(event["content"])
                if result.get("hits"):
                    return business_view(result)
    raise ValueError("No product tool result found")

def provider_messages(agent, turns):
    messages = [{"role": "system", "content": PROMPT}]
    for number, (_, block) in enumerate(blocks(agent.state.context), 1):
        messages.append({"role": "user", "content": f"第{number}轮，继续查预算300元以内、寄到中国的通勤背包。"})
        messages.append({"role": "assistant", "content": None, "tool_calls": [{
            "id": block.id, "type": "function",
            "function": {"name": TOOL["function"]["name"], "arguments": '{"query":"通勤背包"}'},
        }]})
        messages.append({"role": "tool", "tool_call_id": block.id, "content": json.dumps(read_output(block), ensure_ascii=False)})
    assert len(messages) == 1 + turns * 3
    messages.append({"role": "user", "content": "请按已给条件比较最近的候选。"})
    return messages

async def tokenize(client, messages):
    rendered = await client.post("/apply-template", json={"messages": messages, "tools": [TOOL]})
    rendered.raise_for_status()
    count = await client.post("/tokenize", json={"content": rendered.json()["prompt"], "add_special": False})
    count.raise_for_status()
    return len(count.json()["tokens"])

async def context():
    base = first_product_result()
    write("context-tool-fixture.json", base)
    store = ContextEvidenceStore(OUT / "context-evidence.db")
    policy = LayeredContextMiddleware(store, product_tokens=6000, timing="pressure", summary=False)
    rows = []
    async with httpx.AsyncClient(base_url=CTX_ROOT, trust_env=False, timeout=30) as client:
        for turns in (8, 12, 20):
            agent = SimpleNamespace(state=AgentState())
            original = {}
            buyer, session = "resume-context", f"turns-{turns}"
            scope = ShoppingContext.set(ShoppingContextSnapshot(session, buyer, "zh-CN", "CNY"))
            try:
                for index in range(turns):
                    identifier = f"call-{index + 1:03d}"
                    result = copy.deepcopy(base)
                    result.pop("result_ref", None)
                    original[identifier] = result
                    block = ToolResultBlock(id=identifier, name="product_search_tool",
                        state=ToolResultState.SUCCESS, output=json.dumps(result, ensure_ascii=False))
                    call = ToolCallBlock(id=identifier, name=block.name, state=ToolCallState.FINISHED,
                        input='{"query":"通勤背包"}')
                    agent.state.context.append(UserMsg(buyer, f"第{index + 1}轮，继续查预算300元以内的通勤背包。"))
                    agent.state.context.append(Msg(name="agent", role="assistant", content=[call, block]))
                    governance(agent).setdefault("consumed", {})[identifier] = hashlib.sha256(block.output.encode()).hexdigest()
                before = await tokenize(client, provider_messages(agent, turns))
                archived = await policy.prune(agent)
                after = await tokenize(client, provider_messages(agent, turns))
                check = []
                results = [block for _, block in blocks(agent.state.context)]
                for block in results:
                    output = read_output(block)
                    if output.get("archived"):
                        saved = await store.get(buyer, session, output["result_ref"])
                        check.append(saved is not None and saved["data"] == original[block.id])
                row = {"turns": turns, "prompt_tokens_before": before, "prompt_tokens_after": after,
                    "reduction_pct": round(100 * (1 - after / before), 2), "archives": archived,
                    "archive_roundtrip_matches": sum(check), "latest_two_intact": all(
                        read_output(block) == original[block.id] for block in results[-2:])}
                assert len(check) == archived and all(check) and row["latest_two_intact"]
                rows.append(row)
                print(row, flush=True)
            finally:
                ShoppingContext.reset(scope)
    write("context.json", {"mode": "replayed historical tool results, exact local tokenizer, no generation",
        "fixture": str(FIXTURE), "hits_per_turn": len(base["hits"]), "policy": "pressure, 6000 product tokens",
        "conditions": "same system and tools, no model summarization, repeated real product batch, isolated SQLite", "cases": rows})

class EmptyLegacy:
    async def list_by_buyer(self, buyer_id):
        return []

class NormalizedFixture:
    async def extract(self, preference, existing=()):
        return [{"kind": preference.kind, "statement": preference.statement}]

PAIRS = [
    ("喜欢卷口防水通勤背包", ["想买一个适合雨天上班的双肩包", "找个能淋小雨的上下班书包"]),
    ("喜欢轻量钛合金露营锅", ["徒步露营想带轻便的煮锅", "户外做饭用的超轻炉上锅"]),
    ("喜欢静音机械键盘", ["办公室想买打字声很小的键盘", "推荐不吵人的机械轴打字设备"]),
    ("喜欢浅烘焙手冲咖啡豆", ["想在家做花香果味的滤杯咖啡", "找适合手冲的轻度烘焙豆子"]),
    ("喜欢蓝色亚麻衬衫", ["夏天想买透气的蓝色上衣", "找一款蓝色天然纤维的有领上衣"]),
    ("喜欢无香保湿护手霜", ["洗手后皮肤干想买无香味护手乳", "推荐没有香精气味的滋润手霜"]),
]

async def memory():
    settings = load_settings()
    embedder = OpenAIEmbeddingClient(settings)
    path = OUT / "memory.db"
    def open_store():
        return SemanticPreferenceStore(path, EmptyLegacy(), NormalizedFixture(), embedder, settings.embedding_model)

    store = open_store()
    buyer = "resume-memory"
    negatives = {"避免购买羊毛围巾", "避免购买塑料食品盒"}
    for statement in sorted(negatives):
        await store.append(BuyerPreference(buyer, "dislike", statement))
    for statement, _ in PAIRS:
        await store.append(BuyerPreference(buyer, "like", statement))
    await store.append(BuyerPreference("another-buyer", "like", "喜欢绿色摩托车头盔"))
    reopened = open_store()
    preferences = await reopened.list_by_buyer(buyer)
    rows = []
    for expected, queries in PAIRS:
        for query in queries:
            started = time.perf_counter_ns()
            found = await reopened.select(preferences, query, 1)
            ms = (time.perf_counter_ns() - started) / 1e6
            like = next((p.statement for p in found if p.kind == "like"), None)
            rows.append({"query": query, "expected": expected, "top1": like, "hit": like == expected,
                "negative_constraints_retained": {p.statement for p in found if p.kind == "dislike"} == negatives,
                "elapsed_ms": round(ms, 2)})
    victim = next(p for p in preferences if p.statement == PAIRS[0][0])
    await reopened.delete_by_id(buyer, victim.memory_id, victim.version)
    after_delete = await open_store().select(preferences, PAIRS[0][1][0], 6)
    summary = {"scope": "fixed normalized preference fixtures, real local embeddings, reopened SQLite",
        "model": settings.embedding_model, "preferences_reopened": len(preferences), "queries": len(rows),
        "top1_hits": sum(r["hit"] for r in rows), "negative_constraints_retained": sum(r["negative_constraints_retained"] for r in rows),
        "median_recall_ms": round(statistics.median(r["elapsed_ms"] for r in rows), 2),
        "cross_buyer_isolated": all(p.buyer_id == buyer for p in preferences),
        "deleted_fact_not_recalled_with_stale_list": all(p.memory_id != victim.memory_id for p in after_delete),
        "cases": rows}
    write("memory.json", summary)
    print({k: v for k, v in summary.items() if k != "cases"}, flush=True)

async def main():
    await context()
    await memory()

if __name__ == "__main__":
    asyncio.run(main())
