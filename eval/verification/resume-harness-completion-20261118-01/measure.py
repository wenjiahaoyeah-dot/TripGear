"""生产工厂 Harness 开关配对诊断，固定全部八种工作流、各重复三次。"""
import asyncio
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import html
import json
import math
from pathlib import Path
import random
import statistics
import tarfile
import time

from app.infrastructure.context_usage import evaluation_evidence_sink
from app.infrastructure.settings import load_settings
from app.infrastructure.throttle import GatewayThrottle
from scripts.eval.harness.contracts import ROOT, execution_environment, source_manifest, write_json
from scripts.eval.harness.runner import evidence_writer
from scripts.eval.harness.workflows import run_workflow

OUT = Path(__file__).resolve().parent
REPETITIONS = 3
SEED = 20261118
RUNTIME = {"output_limit": 1024, "request_timeout_seconds": 90, "scenario_timeout_seconds": 420}


def wilson(successes, total):
    if not total:
        return None
    z = 1.959963984540054
    rate = successes / total
    center = (rate + z * z / (2 * total)) / (1 + z * z / total)
    radius = z * math.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [center - radius, center + radius]


def report(manifest, rows):
    groups = {}
    for enabled in (False, True):
        selected = [row for row in rows if row["harness_enabled"] == enabled]
        passed = sum(row["passed"] for row in selected)
        failures = Counter(check for row in selected for check, valid in row["checks"].items() if not valid)
        groups[str(enabled).lower()] = {
            "completed": len(selected), "expected": len(manifest["cases"]) * REPETITIONS,
            "passed": passed, "success_rate": passed / len(selected) if selected else None,
            "wilson_95_ci": wilson(passed, len(selected)), "failed_checks": dict(failures),
            "errors": dict(Counter(row["error"] for row in selected if row.get("error"))),
            "median_seconds": statistics.median(row["elapsed_ms"] / 1000 for row in selected) if selected else None,
        }
    pairs = []
    for case in manifest["cases"]:
        for repetition in range(REPETITIONS):
            a = next((row for row in rows if row["case_id"] == case and row["repetition"] == repetition and not row["harness_enabled"]), None)
            b = next((row for row in rows if row["case_id"] == case and row["repetition"] == repetition and row["harness_enabled"]), None)
            if a and b:
                pairs.append({"case_id": case, "repetition": repetition, "off": a["passed"], "on": b["passed"]})
    wins = sum(not pair["off"] and pair["on"] for pair in pairs)
    losses = sum(pair["off"] and not pair["on"] for pair in pairs)
    complete = len(pairs) == len(manifest["cases"]) * REPETITIONS
    difference = (groups["true"]["success_rate"] - groups["false"]["success_rate"]) * 100 if complete else None
    summary = {"status": manifest["status"], "scope": manifest["scope"], "matrix_complete": complete,
               "groups": groups, "paired_wins": wins, "paired_losses": losses,
               "difference_percentage_points": difference, "pairs": pairs,
               "limits": manifest["limits"]}
    write_json(OUT / "summary.json", summary)
    write_json(OUT / "results.json", rows)
    entries = []
    for row in rows:
        failed = [key for key, valid in row["checks"].items() if not valid]
        values = [row["case_id"], row["repetition"] + 1, "开启" if row["harness_enabled"] else "关闭",
                  "通过" if row["passed"] else "失败", ", ".join(failed), row.get("error") or "", round(row["elapsed_ms"] / 1000, 1)]
        entries.append("<tr>" + "".join("<td>" + html.escape(str(value)) + "</td>" for value in values) + "</tr>")
    body = "<!doctype html><html lang='zh-CN'><meta charset='utf-8'><title>Harness 完成率配对实测</title><style>body{font:15px system-ui;margin:32px}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:8px}pre{white-space:pre-wrap}</style><h1>Harness 完成率配对实测</h1>"
    body += "<pre>" + html.escape(json.dumps({key: value for key, value in summary.items() if key != "pairs"}, ensure_ascii=False, indent=2)) + "</pre>"
    body += "<table><tr><th>场景</th><th>轮次</th><th>Harness</th><th>结果</th><th>未通过检查</th><th>异常</th><th>秒</th></tr>" + "".join(entries) + "</table></html>"
    (OUT / "report.html").write_text(body)
    return summary


async def main():
    cases = [case for case in json.loads((ROOT / "eval/harness/v1/cases.json").read_text()) if case["layer"] == "agent"]
    if len(cases) != 8:
        raise ValueError("工作流集合发生变化，请先重新冻结设计")
    if (OUT / "manifest.json").exists():
        raise ValueError("禁止覆盖已有运行")
    base = replace(load_settings(), llm_fallback_model="", llm_max_retries=0, llm_max_concurrency=1,
                   llm_min_interval_seconds=0, semantic_cache_enabled=False, redis_url="", queue_enabled=False,
                   tavily_api_key="", otlp_endpoint="", otlp_traces_endpoint="", otlp_headers="", otlp_traces_headers="")
    frozen = source_manifest()
    with tarfile.open(OUT / "source.tar.gz", "w:gz") as archive:
        for path in frozen["files"]:
            archive.add(ROOT / path, arcname=path, recursive=False)
    manifest = {"status": "running", "profile": "diagnostic", "scope": "八类生产工厂工作流的 Harness 开关消融，每类各重复三次",
                "cases": [case["id"] for case in cases], "repetitions": REPETITIONS, "runtime": RUNTIME,
                "seed": SEED, "model": base.llm_model, "temperature": 0,
                "gateway_sha256": hashlib.sha256(base.llm_base_url.encode()).hexdigest(),
                "execution_environment": execution_environment(base), "source": frozen,
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "started_at": datetime.now(timezone.utc).isoformat(),
                "limits": ["本机 Qwen3-4B 与五商品合成目录，隔离 SQLite，真实模型和生产工具调用",
                           "完成率要求每个工作流既有检查全部通过，异常和超时计失败，不剔除失败样本",
                           "仅切换 harness_enabled，循环上限、工具超时熔断、输出限长与上下文策略两组相同",
                           "覆盖 dev 与 holdout 的全部八个 Agent 工作流，属于诊断，不是全量发布验收",
                           "各组24次包含同类任务重复，不能视为24种独立任务或线上用户完成率",
                           "不验证外部知识检索、浏览器、支付或物流"]}
    write_json(OUT / "manifest.json", manifest)
    write_json(OUT / "cases.json", cases)
    (OUT / "rows").mkdir()
    (OUT / "traces").mkdir()
    (OUT / "attempts.jsonl").touch()
    rows = []
    throttle = GatewayThrottle(1, 0)
    random.Random(SEED).shuffle(cases)
    report(manifest, rows)
    try:
        for repetition in range(REPETITIONS):
            for index, case in enumerate(cases):
                order = (False, True) if (index + repetition) % 2 == 0 else (True, False)
                for enabled in order:
                    identity = {"case_id": case["id"], "repetition": repetition, "harness_enabled": enabled}
                    write_json(OUT / "active.json", identity)
                    name = f"{case['id']}-{int(enabled)}-{repetition}"
                    token = evaluation_evidence_sink.set(evidence_writer(OUT / "traces" / f"{name}.jsonl", identity))
                    samples = []
                    def collect(sample):
                        samples.append(sample)
                        with (OUT / "attempts.jsonl").open("a") as ledger:
                            ledger.write(json.dumps({**identity, "sample": sample}, ensure_ascii=False) + "\n")
                    started = time.monotonic()
                    try:
                        result = await asyncio.wait_for(run_workflow(case, replace(base, harness_enabled=enabled), throttle,
                            OUT / "isolated" / name, repetition, usage_hook=collect, runtime=RUNTIME), RUNTIME["scenario_timeout_seconds"])
                    except Exception as error:
                        result = {"checks": {"execution_completed": False}, "passed": False,
                                  "error": type(error).__name__, "usage": samples, "elapsed_ms": (time.monotonic() - started) * 1000}
                    finally:
                        evaluation_evidence_sink.reset(token)
                    row = {**result, **identity, "evidence_trace": f"traces/{name}.jsonl"}
                    write_json(OUT / "rows" / f"{name}.json", row)
                    rows.append(row)
                    summary = report(manifest, rows)
                    print(json.dumps({**identity, "passed": row["passed"], "checks": row["checks"], "error": row.get("error"),
                                      "progress": len(rows), "total": 48}, ensure_ascii=False), flush=True)
        manifest["status"] = "completed"
    except BaseException:
        manifest["status"] = "interrupted"
        raise
    finally:
        manifest["source_stable"] = source_manifest()["sha256"] == frozen["sha256"]
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        write_json(OUT / "manifest.json", manifest)
        summary = report(manifest, rows)
        print(json.dumps({"final": summary}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
