"""Audit event counts and repeated requests on a known synthetic local run."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import httpx
from app.infrastructure.eventbus import EVENT_TYPES

out = Path(sys.argv[1])
supp = Path(Path(".local/resume-supplement-dir").read_text().strip())
sample = json.loads((supp / "agui-live-summary.json").read_text())
run = sample["run_id"]
unique = run.removeprefix("resume-agui-")
params = {"buyer_id": "resume-agui-verification"}
body = {"runId": run, "threadId": f"resume-gear-{unique}", "state": {}, "tools": [], "context": [],
        "messages": [{"id": f"user-{unique}", "role": "user",
                      "content": "预算300元，寄到中国。请查样例目录里有哪些轻便通勤背包，只推荐两款，简短回答。"}],
        "forwardedProps": {"buyerId": params["buyer_id"], "locale": "zh-CN", "currency": "CNY"}}
backend_log = Path(".local/logs/backend.log")
offset = backend_log.stat().st_size
attempts = []
with httpx.Client(base_url="http://127.0.0.1:5173", trust_env=False, timeout=45) as client:
    original = client.get(f"/commerce/ag-ui/runs/{run}/events", params=params)
    original.raise_for_status()
    for _ in range(20):
        result = client.post("/commerce/ag-ui/run", json=body)
        result.raise_for_status()
        assert result.content == original.content
        attempts.append({"request_id": result.headers["x-request-id"], "payload_sha256": hashlib.sha256(result.content).hexdigest()})
with backend_log.open("rb") as stream:
    stream.seek(offset)
    logs = stream.read().decode(errors="replace").splitlines()
request_markers = {f"request={row['request_id']}" for row in attempts}
new_model_requests = sum("/v1/chat/completions" in log and any(r in log for r in request_markers) for log in logs)
assert new_model_requests == 0

database = Path("data/ag_ui_runs.db").resolve()
with sqlite3.connect(f"file:{database}?mode=ro", uri=True) as conn:
    local_rollup = [{"day": day, "distinct_demo_buyer_ids": buyer_ids, "runs": runs}
                    for day, buyer_ids, runs in conn.execute(
        "SELECT date(created_at, 'unixepoch', '+8 hours'), COUNT(DISTINCT buyer_id), COUNT(*) "
        "FROM agui_runs GROUP BY 1 ORDER BY 1"
    )]

summary = {"websocket_eventbus_definition_count": len(EVENT_TYPES), "websocket_eventbus_types": list(EVENT_TYPES),
           "agui_sse_distinct_event_types_in_prior_run": len(sample["events_by_type"]),
           "original_run_frames": sample["frames"], "identical_resubmissions": len(attempts),
           "extra_model_requests": new_model_requests, "payload_identical": True,
           "scope": "repeat POST with same runId and body; counts idempotent reuse, not user behavior",
           "local_demo_run_rollup": local_rollup, "attempts": attempts}
(out / "event-metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
print({key: value for key, value in summary.items() if key not in ("attempts", "websocket_eventbus_types")})
