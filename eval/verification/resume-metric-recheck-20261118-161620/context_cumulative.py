"""Count cumulative rendered prompt tokens for an identical fixed 12-round replay."""
import asyncio
import copy
import hashlib
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import httpx
from agentscope.message import Msg, ToolCallBlock, ToolCallState, ToolResultBlock, ToolResultState, UserMsg
from agentscope.state import AgentState
from app.infrastructure.context import ShoppingContext, ShoppingContextSnapshot
from app.infrastructure.context_governance import LayeredContextMiddleware, governance
from app.infrastructure.persistence.context_evidence import ContextEvidenceStore

out = Path(sys.argv[1])
prior = Path(".local/resume-benchmark-dir").read_text().strip()
helpers = runpy.run_path(f"{prior}/measure_components.py")
base = helpers["first_product_result"]()
base.pop("result_ref", None)


def append(agent, turn):
    result = copy.deepcopy(base)
    identifier = f"call-{turn:03d}"
    block = ToolResultBlock(id=identifier, name="product_search_tool", state=ToolResultState.SUCCESS,
                            output=json.dumps(result, ensure_ascii=False))
    call = ToolCallBlock(id=identifier, name=block.name, state=ToolCallState.FINISHED,
                         input='{"query":"通勤背包"}')
    agent.state.context.extend([
        UserMsg("bench", f"第{turn}轮，继续查预算300元以内的通勤背包。"),
        Msg(name="agent", role="assistant", content=[call, block]),
    ])
    governance(agent).setdefault("consumed", {})[identifier] = hashlib.sha256(block.output.encode()).hexdigest()


async def main():
    method = LayeredContextMiddleware(ContextEvidenceStore(out / "context.db"), product_tokens=6000,
                                      timing="pressure", summary=False)
    agents = {"baseline": SimpleNamespace(state=AgentState()), "archive": SimpleNamespace(state=AgentState())}
    rows = []
    scope = ShoppingContext.set(ShoppingContextSnapshot("context-12", "bench", "zh-CN", "CNY"))
    try:
        async with httpx.AsyncClient(base_url="http://127.0.0.1:11434", trust_env=False, timeout=60) as client:
            for turn in range(1, 13):
                counts = {}
                for arm, agent in agents.items():
                    append(agent, turn)
                    if arm == "archive":
                        await method.prune(agent)
                    messages = helpers["provider_messages"](agent, turn)
                    counts[arm] = await helpers["tokenize"](client, messages)
                rows.append({"turn": turn, **counts})
                print(rows[-1], flush=True)
    finally:
        ShoppingContext.reset(scope)
    totals = {arm: sum(row[arm] for row in rows) for arm in agents}
    summary = {"scope": "12-round controlled replay from actual emitted product results, one post-tool model input counted per round, using Qwen chat template and tokenizer; no generation or cache metric",
               "totals": totals, "reduction_pct": 100 * (1 - totals["archive"] / totals["baseline"]), "rows": rows}
    (out / "context-cumulative.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(totals, summary["reduction_pct"], flush=True)


asyncio.run(main())
