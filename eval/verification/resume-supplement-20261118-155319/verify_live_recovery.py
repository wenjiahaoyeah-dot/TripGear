"""Measure actual local AG-UI disconnect, cursor replay and identical resubmission."""
import asyncio
from collections import Counter
import json
from pathlib import Path
import sys
from uuid import uuid4

import httpx


async def iter_frames(response):
    response.raise_for_status()
    cursor = None
    async for line in response.aiter_lines():
        if line.startswith("id:"):
            cursor = line[3:].strip()
        elif line.startswith("data:"):
            if not cursor:
                raise ValueError("SSE frame without ID")
            yield cursor, json.loads(line[5:].strip())
            cursor = None


async def replay(client, endpoint, params, cursor=None):
    headers = {"Last-Event-ID": cursor} if cursor else {}
    async with client.stream("GET", endpoint, params=params, headers=headers) as response:
        return [frame async for frame in iter_frames(response)]


async def main(output):
    unique = uuid4().hex[:12]
    buyer = "resume-agui-verification"
    run = f"resume-agui-{unique}"
    endpoint = f"/commerce/ag-ui/runs/{run}/events"
    body = {"runId": run, "threadId": f"resume-gear-{unique}", "state": {}, "tools": [], "context": [],
            "messages": [{"id": f"user-{unique}", "role": "user",
                          "content": "预算300元，寄到中国。请查样例目录里有哪些轻便通勤背包，只推荐两款，简短回答。"}],
            "forwardedProps": {"buyerId": buyer, "locale": "zh-CN", "currency": "CNY"}}
    log_path = Path(".local/logs/backend.log")
    offset = log_path.stat().st_size
    params = {"buyer_id": buyer}
    async with httpx.AsyncClient(base_url="http://127.0.0.1:5173", trust_env=False, timeout=180) as client:
        prefix = []
        async with client.stream("POST", "/commerce/ag-ui/run", json=body) as response:
            initial_request = response.headers.get("x-request-id")
            async for frame in iter_frames(response):
                prefix.append(frame)
                if frame[1]["type"] == "TEXT_MESSAGE_CONTENT":
                    break
        if prefix[-1][1]["type"] != "TEXT_MESSAGE_CONTENT":
            raise RuntimeError("No live streamed reply to disconnect")
        suffix = await replay(client, endpoint, params, prefix[-1][0])
        stitched = prefix + suffix
        stored = await replay(client, endpoint, params)
        assert stored == stitched and stored[-1][1]["type"] == "RUN_FINISHED"
        assert [int(cursor.rsplit(":", 1)[1]) for cursor, _ in stored] == list(range(1, len(stored) + 1))

        positions = [i * len(stored) // 10 for i in range(10)]
        matches = 0
        for index in positions:
            events = await replay(client, endpoint, params, stored[index][0])
            matches += events == stored[index + 1:]
        assert matches == len(positions)

        async with client.stream("POST", "/commerce/ag-ui/run", json=body) as response:
            duplicate_request = response.headers.get("x-request-id")
            duplicate = [frame async for frame in iter_frames(response)]
        assert duplicate == stored

    with log_path.open("rb") as log:
        log.seek(offset)
        new_logs = log.read().decode(errors="replace").splitlines()
    log_excerpt = [
        line for line in new_logs
        if (initial_request and f"request={initial_request}" in line)
        or (duplicate_request and f"request={duplicate_request}" in line)
    ]
    completion_marker = "/v1/chat/completions"
    first_model_requests = sum(1 for line in log_excerpt if f"request={initial_request}" in line and completion_marker in line)
    duplicate_model_requests = sum(1 for line in log_excerpt if f"request={duplicate_request}" in line and completion_marker in line)
    summary = {"run_id": run, "frames": len(stored), "break_after_frames": len(prefix),
               "restored_frames": len(suffix), "cursor_positions_verified": len(positions),
               "cursor_positions_exact": matches, "duplicate_post_events_equal": duplicate == stored,
               "initial_model_requests_observed": first_model_requests,
               "duplicate_model_requests_observed": duplicate_model_requests,
               "terminal_event": stored[-1][1]["type"],
               "events_by_type": dict(Counter(payload["type"] for _, payload in stored))}
    assert first_model_requests > 0 and duplicate_model_requests == 0
    (output / "agui-live-summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (output / "agui-live-events.json").write_text(json.dumps(stored, ensure_ascii=False, indent=2) + "\n")
    (output / "agui-live-correlated.log").write_text("\n".join(log_excerpt) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
