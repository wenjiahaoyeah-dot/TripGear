"""Compare document-level Recall@3 under the same embedding and query set."""
import asyncio
from pathlib import Path
import json
import statistics
import sys

from app.infrastructure.rag.category_knowledge import build_category_knowledge_base
from app.infrastructure.rag.knowledge_retrieval import unsupported_fact_reason
from app.infrastructure.settings import load_settings
from scripts.eval.metrics import recall_at_k
from scripts.eval.run_category_recall import source_of

async def main(folder):
    manifest = json.loads(next((folder / "knowledge").glob("*.json")).read_text())
    cases = manifest["execution"]["observations"]
    kb = build_category_knowledge_base(load_settings())
    rows = []
    for case in cases:
        baseline = []
        if not unsupported_fact_reason(case["query"]):
            chunks = await kb.search(queries=[case["query"]], top_k=24)
            baseline = list(dict.fromkeys(source_of(item) for item in chunks))[:3]
        row = dict(case, baseline_documents=baseline)
        if not case["expected_unanswerable"]:
            row["baseline_recall"] = recall_at_k(baseline, case["relevant"], 3)
            row["application_recall"] = recall_at_k(case["retrieved"], case["relevant"], 3)
        rows.append(row)
    scored = [row for row in rows if "baseline_recall" in row]
    summary = {"k": 3, "cases": len(rows), "recall_denominator": len(scored),
        "pure_vector_recall": statistics.mean(row["baseline_recall"] for row in scored),
        "application_recall": statistics.mean(row["application_recall"] for row in scored),
        "policy_rejections": sum(row.get("policy_pass") is True for row in rows),
        "policy_cases": sum("policy_pass" in row for row in rows), "rows": rows}
    (folder / "knowledge-vector-comparison.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print({key: value for key, value in summary.items() if key != "rows"})

asyncio.run(main(Path(sys.argv[1])))
