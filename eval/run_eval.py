import argparse
import json
import os
from pathlib import Path
import sys
import time

import chromadb
from dotenv import load_dotenv
from groq import Groq
from langchain_text_splitters import RecursiveCharacterTextSplitter
import pymupdf
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT))

from build_promt import build_prompt
from dep_index import index_chunks
from extraction_and_chunking import extract_and_chunk
from generate_response import generate_answer
from retrieve_chunks import retrieve_chunks

from eval.metrics import (
    aggregate_retrieval_metrics,
    citation_hit,
    citation_precision,
    extract_cited_pages,
    hit_rate_at_k,
    judge_answer,
    ndcg_at_k,
    page_recall_at_k,
    reciprocal_rank,
)


def extract_and_chunk_custom(file_path, chunk_size=500, chunk_overlap=50):
    """Use the production extract_and_chunk for defaults, or custom splitter params for sweeps."""
    if chunk_size == 500 and chunk_overlap == 50:
        return extract_and_chunk(str(file_path))

    filename = os.path.basename(file_path)
    doc = pymupdf.open(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    chunks = []
    metadatas = []
    for page_num, page in enumerate(doc):
        page_text = page.get_text()
        for chunk in splitter.split_text(page_text):
            chunks.append(chunk)
            metadatas.append({"source": filename, "page": page_num + 1})
    doc.close()
    return chunks, metadatas


def build_ephemeral_index(pdf_path, model, chunk_size=500, chunk_overlap=50):
    """Build an in-memory Chroma collection without touching vectorstore/."""
    t0 = time.perf_counter()
    chunks, metadatas = extract_and_chunk_custom(
        pdf_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    client = chromadb.EphemeralClient()
    collection_name = f"eval_{int(time.time() * 1000)}"
    collection = client.create_collection(name=collection_name)
    nb_indexed = index_chunks(chunks, metadatas, collection, model)
    index_ms = (time.perf_counter() - t0) * 1000
    return collection, nb_indexed, round(index_ms, 2)


def run_evaluation(
    dataset_path,
    embedding_model_name="all-MiniLM-L6-v2",
    chunk_size=500,
    chunk_overlap=50,
    top_k=5,
    with_generation=False,
    groq_client=None,
    model_cache=None,
):
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    pdf_path = PROJECT_ROOT / dataset["metadata"]["source_pdf"]
    cases = dataset["cases"]

    if model_cache is not None and embedding_model_name in model_cache:
        model = model_cache[embedding_model_name]
    else:
        model = SentenceTransformer(embedding_model_name)
        if model_cache is not None:
            model_cache[embedding_model_name] = model

    collection, nb_indexed, index_ms = build_ephemeral_index(
        pdf_path, model, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )

    ks = tuple(k for k in (1, 3, 5) if k <= top_k)
    if top_k not in ks:
        ks = ks + (top_k,)

    case_results = []
    for case in cases:
        t0 = time.perf_counter()
        chunks, metadatas = retrieve_chunks(
            case["question"], collection, model, n_results=top_k
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000
        retrieved_pages = [meta["page"] for meta in metadatas]

        retrieval_scores = {
            "retrieved_pages": retrieved_pages,
            "latency_ms": round(retrieval_ms, 2),
        }
        if case["answerable"]:
            for k in ks:
                retrieval_scores[f"hit@{k}"] = hit_rate_at_k(
                    retrieved_pages, case["expected_pages"], k
                )
                retrieval_scores[f"recall@{k}"] = page_recall_at_k(
                    retrieved_pages, case["expected_pages"], k
                )
                retrieval_scores[f"ndcg@{k}"] = ndcg_at_k(
                    retrieved_pages, case["expected_pages"], k
                )
            retrieval_scores["mrr"] = reciprocal_rank(
                retrieved_pages, case["expected_pages"], k=top_k
            )

        result = {
            "id": case["id"],
            "category": case["category"],
            "language": case["language"],
            "answerable": case["answerable"],
            "question": case["question"],
            "expected_pages": case["expected_pages"],
            "retrieval": retrieval_scores,
        }

        if with_generation and groq_client is not None:
            t1 = time.perf_counter()
            prompt = build_prompt(case["question"], chunks, metadatas)
            answer = generate_answer(prompt, groq_client)
            gen_ms = (time.perf_counter() - t1) * 1000

            judge = judge_answer(
                question=case["question"],
                reference_answer=case["reference_answer"],
                answer=answer,
                chunks=chunks,
                answerable=case["answerable"],
                groq_client=groq_client,
            )
            result["generation"] = {
                "answer": answer,
                "latency_ms": round(gen_ms, 2),
                "cited_pages": extract_cited_pages(answer),
                "citation_precision": citation_precision(answer, retrieved_pages),
                "citation_hit": (
                    citation_hit(answer, case["expected_pages"])
                    if case["answerable"]
                    else None
                ),
                "judge": judge,
            }

        case_results.append(result)

    retrieval_summary = aggregate_retrieval_metrics(case_results, ks=ks)

    generation_summary = None
    if with_generation:
        generation_summary = summarize_generation(case_results)

    return {
        "config": {
            "dataset": str(dataset_path),
            "source_pdf": dataset["metadata"]["source_pdf"],
            "embedding_model": embedding_model_name,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "top_k": top_k,
            "indexed_chunks": nb_indexed,
            "index_time_ms": index_ms,
            "with_generation": with_generation,
        },
        "retrieval_summary": retrieval_summary,
        "generation_summary": generation_summary,
        "cases": case_results,
    }


def summarize_generation(case_results):
    answerable = [c for c in case_results if c["answerable"] and "generation" in c]
    unanswerable = [c for c in case_results if not c["answerable"] and "generation" in c]

    def _avg(values):
        valid = [v for v in values if isinstance(v, (int, float))]
        return round(sum(valid) / len(valid), 4) if valid else None

    summary = {
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "faithfulness_avg": _avg(
            [c["generation"]["judge"].get("faithfulness") for c in answerable]
        ),
        "relevance_avg": _avg(
            [c["generation"]["judge"].get("relevance") for c in answerable]
        ),
        "correctness_avg": _avg(
            [c["generation"]["judge"].get("correctness") for c in answerable]
        ),
        "citation_precision": _avg(
            [c["generation"]["citation_precision"] for c in answerable]
        ),
        "citation_hit": _avg(
            [c["generation"]["citation_hit"] for c in answerable]
        ),
        "avg_generation_latency_ms": _avg(
            [c["generation"]["latency_ms"] for c in answerable + unanswerable]
        ),
    }
    if unanswerable:
        abstained = [
            1.0 if c["generation"]["judge"].get("abstained") is True else 0.0
            for c in unanswerable
        ]
        summary["abstention_accuracy"] = _avg(abstained)
        summary["oos_faithfulness_avg"] = _avg(
            [c["generation"]["judge"].get("faithfulness") for c in unanswerable]
        )
    return summary


def print_report(report):
    cfg = report["config"]
    ret = report["retrieval_summary"]["overall"]
    top_k = cfg["top_k"]

    print("\n=== RAG Evaluation Report ===")
    print(
        f"Model: {cfg['embedding_model']} | chunk_size={cfg['chunk_size']} "
        f"| overlap={cfg['chunk_overlap']} | top_k={top_k} "
        f"| chunks={cfg['indexed_chunks']} ({cfg['index_time_ms']} ms)"
    )
    print("\nRetrieval (answerable queries):")
    print(f"  Count     : {ret['count']}")
    for k in (1, 3, 5):
        if f"hit@{k}" in ret:
            print(
                f"  @{k}        : Hit={ret[f'hit@{k}']:.2%} | "
                f"Recall={ret[f'recall@{k}']:.2%} | NDCG={ret[f'ndcg@{k}']:.4f}"
            )
    print(f"  MRR       : {ret['mrr']:.4f}")
    print(f"  Latency   : {ret['avg_latency_ms']:.2f} ms / query")

    print("\nBreakdown by language:")
    for lang, stats in report["retrieval_summary"]["by_language"].items():
        print(
            f"  {lang.upper():<4} (n={stats['count']:>2}): "
            f"Hit@{top_k}={stats[f'hit@{top_k}']:.2%} | "
            f"MRR={stats['mrr']:.4f} | NDCG@{top_k}={stats[f'ndcg@{top_k}']:.4f}"
        )

    missed = [
        c
        for c in report["cases"]
        if c["answerable"] and c["retrieval"][f"hit@{top_k}"] == 0.0
    ]
    if missed:
        print(f"\nMissed queries (Hit@{top_k} == 0): {len(missed)}")
        for c in missed:
            print(
                f"  - [{c['id']}] ({c['language']}) expected={c['expected_pages']} "
                f"got={c['retrieval']['retrieved_pages']} | {c['question']}"
            )

    gen = report.get("generation_summary")
    if gen:
        print("\nGeneration & Guardrails (LLM-as-a-judge, 1-5 scale):")
        print(f"  Faithfulness       : {gen['faithfulness_avg']} / 5")
        print(f"  Relevance          : {gen['relevance_avg']} / 5")
        print(f"  Correctness        : {gen['correctness_avg']} / 5")
        print(f"  Citation precision : {gen['citation_precision']:.2%}" if gen["citation_precision"] is not None else "  Citation precision : N/A")
        print(f"  Citation hit       : {gen['citation_hit']:.2%}" if gen["citation_hit"] is not None else "  Citation hit       : N/A")
        if "abstention_accuracy" in gen:
            print(f"  Abstention (OOS)   : {gen['abstention_accuracy']:.2%} (n={gen['unanswerable_count']})")
        print(f"  Avg latency        : {gen['avg_generation_latency_ms']} ms / query")


def run_comparison(dataset_path):
    """Compare baseline chunking/top_k settings side by side (offline, no API needed)."""
    configs = [
        {"label": "baseline (500/50, k=5)", "chunk_size": 500, "chunk_overlap": 50, "top_k": 5},
        {"label": "larger chunks (1000/150, k=5)", "chunk_size": 1000, "chunk_overlap": 150, "top_k": 5},
        {"label": "small chunks (300/50, k=5)", "chunk_size": 300, "chunk_overlap": 50, "top_k": 5},
        {"label": "baseline top_k=10 (500/50, k=10)", "chunk_size": 500, "chunk_overlap": 50, "top_k": 10},
    ]
    model_cache = {}
    rows = []
    for cfg in configs:
        report = run_evaluation(
            dataset_path=dataset_path,
            chunk_size=cfg["chunk_size"],
            chunk_overlap=cfg["chunk_overlap"],
            top_k=cfg["top_k"],
            with_generation=False,
            model_cache=model_cache,
        )
        ret = report["retrieval_summary"]["overall"]
        k = cfg["top_k"]
        rows.append(
            {
                "label": cfg["label"],
                "chunks": report["config"]["indexed_chunks"],
                "hit@1": ret["hit@1"],
                "hit@3": ret["hit@3"],
                "hit@5": ret["hit@5"],
                "hit@k": ret[f"hit@{k}"],
                "mrr": ret["mrr"],
                "ndcg@5": ret["ndcg@5"],
                "latency_ms": ret["avg_latency_ms"],
            }
        )

    print("\n=== Retrieval Configuration Comparison ===")
    print("| Config | Chunks | Hit@1 | Hit@3 | Hit@5 | MRR | NDCG@5 | Latency (ms) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['label']} | {r['chunks']} | {r['hit@1']:.2%} | {r['hit@3']:.2%} | "
            f"{r['hit@5']:.2%} | {r['mrr']:.4f} | {r['ndcg@5']:.4f} | {r['latency_ms']:.1f} |"
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description="Evaluate the RAG Study Assistant pipeline.")
    parser.add_argument(
        "--dataset",
        default=str(PROJECT_ROOT / "eval" / "dataset.json"),
        help="Path to the golden evaluation dataset JSON.",
    )
    parser.add_argument(
        "--embedding-model",
        default="all-MiniLM-L6-v2",
        help="SentenceTransformer model name.",
    )
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--chunk-overlap", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Also run Groq answer generation + LLM-as-a-judge evaluation.",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run a side-by-side retrieval config sweep (offline).",
    )
    parser.add_argument(
        "--output",
        default=str(PROJECT_ROOT / "eval" / "results" / "latest_eval.json"),
        help="Where to write the JSON evaluation report.",
    )
    args = parser.parse_args()

    if args.compare:
        rows = run_comparison(args.dataset)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"comparison": rows}, indent=2), encoding="utf-8")
        print(f"\nSaved comparison to {out_path}")
        return

    groq_client = None
    if args.with_generation:
        load_dotenv(PROJECT_ROOT / ".env")
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is required when using --with-generation.")
        groq_client = Groq(api_key=api_key)

    report = run_evaluation(
        dataset_path=args.dataset,
        embedding_model_name=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        top_k=args.top_k,
        with_generation=args.with_generation,
        groq_client=groq_client,
    )
    print_report(report)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full report to {out_path}")


if __name__ == "__main__":
    main()
