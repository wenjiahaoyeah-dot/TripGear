"""Compare BM25, dense and RRF candidate ranks on the pinned multilingual catalog."""
import asyncio
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
from statistics import mean
import sys

from app.application.usecases.catalog_search import CatalogSearchUseCase
from app.domain.catalog.product_search_spec import ProductSearchSpec
from app.infrastructure.embedding.openai_embedding_client import OpenAIEmbeddingClient
from app.infrastructure.persistence.in_memory_repositories import InMemoryProductRepository
from app.infrastructure.persistence.seed_products import _product_from_record
from app.infrastructure.retrieval.bm25 import bm25_rank, reciprocal_rank_fusion
from app.infrastructure.settings import load_settings
from app.infrastructure.vector.qdrant_product_index import QdrantProductIndex

OUT = Path(sys.argv[1])
CATALOG = Path("data/catalog-v3.jsonl")
DATASET = Path("eval/v3/multilingual_retrieval.jsonl")
K = 100
CANDIDATES = 200


def snapshot(source, target):
    """Read the running Qdrant local store via SQLite's consistent backup API."""
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "meta.json", target / "meta.json")
    for db in sorted(source.glob("collection/*/storage.sqlite")):
        copy = target / db.relative_to(source)
        copy.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(f"file:{db.resolve()}?mode=ro", uri=True) as reader, sqlite3.connect(copy) as writer:
            reader.backup(writer)


def canonical_top(ranking):
    return list(dict.fromkeys(item.canonical_product_id or item.product_id for _, item in ranking))[:K]


async def collect():
    source = Path("data/qdrant")
    local = OUT / "retrieval-store"
    snapshot(source, local / "qdrant")
    config = replace(load_settings(), data_dir=local, qdrant_url="")
    embedding = OpenAIEmbeddingClient(config)
    index = QdrantProductIndex(config)
    cases = [json.loads(line) for line in DATASET.read_text().splitlines()]
    products = [_product_from_record(json.loads(line)) for line in CATALOG.read_text().splitlines()]
    by_id = {product.product_id: product for product in products}
    search = CatalogSearchUseCase(InMemoryProductRepository(products))
    queries = list(dict.fromkeys(case["query"] for case in cases))
    try:
        vectors = dict(zip(queries, await embedding.embed_batch(queries), strict=True))
        rows = []
        eligible = {}
        rankings = {}
        for row in cases:
            language = row["corpus_language"]
            destination = row["ship_to"]
            spec = ProductSearchSpec(normalized_query=row["query"], ship_to=destination)
            cohort = (language, destination)
            if cohort not in eligible:
                pool = [p for p in products if p.source_language == language and search._reject_reason(p, spec) is None]
                eligible[cohort] = (pool, [p.product_id for p in pool])
            pool, ids = eligible[cohort]
            query_key = (language, destination, row["query"])
            if query_key not in rankings:
                lexical = bm25_rank(row["query"], pool)[:CANDIDATES]
                hits = await index.search_filtered(vectors[row["query"]], CANDIDATES, product_ids=ids)
                dense = sorted(((hit.score, by_id[hit.product_id]) for hit in hits),
                               key=lambda pair: (-pair[0], pair[1].product_id))
                hybrid = reciprocal_rank_fusion(lexical, dense)
                rankings[query_key] = {key: canonical_top(value) for key, value in
                                       (("bm25", lexical), ("dense", dense), ("hybrid", hybrid))}
            relevant = set(row["relevant_canonical_ids"])
            results = rankings[query_key]
            recalls = {key: len(relevant.intersection(value)) / len(relevant) for key, value in results.items()}
            rows.append({"id": row["id"], "mode": row["mode"], "query_language": row["query_language"],
                         "corpus_language": language, "eligible": len(ids), "gold": sorted(relevant),
                         "recall_at_100": recalls, "top_100": results})
        def summarize(subset):
            values = {arm: mean(row["recall_at_100"][arm] for row in subset)
                      for arm in ("bm25", "dense", "hybrid")}
            return {"count": len(subset), **values,
                    "hybrid_vs_dense_pp": 100 * (values["hybrid"] - values["dense"]),
                    "hybrid_vs_bm25_pp": 100 * (values["hybrid"] - values["bm25"]),
                    "relative_vs_dense_pct": 100 * (values["hybrid"] / values["dense"] - 1),
                    "relative_vs_bm25_pct": 100 * (values["hybrid"] / values["bm25"] - 1)}
        summary = {"corpus": len(products), "cases": len(cases), "unique_query_embeddings": len(queries),
                   "model": config.embedding_model, "k": K, "candidates_per_route": CANDIDATES,
                   "scope": "full eligible destination and target-language pool across platforms, fixture canonical-product labels, macro Recall@100 before rerank, equal-weight RRF",
                   "data_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in (CATALOG, DATASET)},
                   "overall": summarize(rows),
                   "cross_language": summarize([row for row in rows if row["mode"] == "cross_language"]),
                   "rows": rows}
        assert max(len(row["top_100"]["hybrid"]) for row in rows) == K
        assert all(row["top_100"]["dense"] for row in rows)
        (OUT / "retrieval-top100.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print({k: v for k, v in summary.items() if k != "rows"}, flush=True)
    finally:
        await index.close()


asyncio.run(collect())
