import json
import math
import re


def _unique_in_order(items):
    seen = set()
    unique = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def hit_rate_at_k(retrieved_pages, expected_pages, k):
    """Return 1.0 if at least one expected page appears in the top-k retrieved chunks."""
    if not expected_pages or k <= 0:
        return 0.0
    top_k = set(retrieved_pages[:k])
    return 1.0 if any(page in top_k for page in expected_pages) else 0.0


def page_recall_at_k(retrieved_pages, expected_pages, k):
    """Return the fraction of unique expected pages present in the top-k retrieved chunks."""
    expected_set = set(expected_pages)
    if not expected_set or k <= 0:
        return 0.0
    top_k = set(retrieved_pages[:k])
    return len(top_k & expected_set) / len(expected_set)


def reciprocal_rank(retrieved_pages, expected_pages, k=None):
    """Return 1/rank of the first relevant page among top-k retrieved chunks (unique pages)."""
    expected_set = set(expected_pages)
    if not expected_set:
        return 0.0
    sliced = retrieved_pages if k is None else retrieved_pages[:k]
    ranked_pages = _unique_in_order(sliced)
    for rank, page in enumerate(ranked_pages, start=1):
        if page in expected_set:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved_pages, expected_pages, k):
    """Compute binary NDCG@k over unique pages in the top-k retrieved chunks."""
    expected_set = set(expected_pages)
    if not expected_set or k <= 0:
        return 0.0
    ranked_pages = _unique_in_order(retrieved_pages[:k])
    dcg = 0.0
    for rank, page in enumerate(ranked_pages, start=1):
        if page in expected_set:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(expected_set), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def extract_cited_pages(answer_text):
    """Extract cited page numbers (e.g., 'page 17', 'pages 17 et 19', 'p. 23') from an answer."""
    if not answer_text:
        return []
    pages = []
    # Match expressions like "pages 17 et 19", "pages 17, 19", "page 17", "p. 23"
    pattern = re.compile(
        r"\b(?:pages?|p\.)\s*(\d+(?:\s*(?:,|et|and|&|-)\s*\d+)*)",
        flags=re.IGNORECASE,
    )
    for match in pattern.finditer(answer_text):
        for num in re.findall(r"\d+", match.group(1)):
            pages.append(int(num))
    return _unique_in_order(pages)


def citation_precision(answer_text, retrieved_pages):
    """Fraction of cited pages in the answer that actually appeared in retrieved_pages."""
    cited = extract_cited_pages(answer_text)
    if not cited:
        return None
    retrieved_set = set(retrieved_pages)
    valid = sum(1 for page in cited if page in retrieved_set)
    return valid / len(cited)


def citation_hit(answer_text, expected_pages):
    """Return 1.0 if at least one cited page matches expected_pages, else 0.0."""
    if not expected_pages:
        return 0.0
    cited = set(extract_cited_pages(answer_text))
    return 1.0 if any(page in cited for page in expected_pages) else 0.0


def aggregate_retrieval_metrics(case_results, ks=(1, 3, 5)):
    """Aggregate retrieval metrics overall, by language, and by category."""
    answerable = [case for case in case_results if case.get("answerable", True)]

    def _summarize(subset):
        if not subset:
            return {"count": 0}
        summary = {"count": len(subset)}
        for k in ks:
            summary[f"hit@{k}"] = round(
                sum(c["retrieval"][f"hit@{k}"] for c in subset) / len(subset), 4
            )
            summary[f"recall@{k}"] = round(
                sum(c["retrieval"][f"recall@{k}"] for c in subset) / len(subset), 4
            )
            summary[f"ndcg@{k}"] = round(
                sum(c["retrieval"][f"ndcg@{k}"] for c in subset) / len(subset), 4
            )
        summary["mrr"] = round(
            sum(c["retrieval"]["mrr"] for c in subset) / len(subset), 4
        )
        summary["avg_latency_ms"] = round(
            sum(c["retrieval"]["latency_ms"] for c in subset) / len(subset), 2
        )
        return summary

    by_language = {}
    for lang in sorted({c["language"] for c in answerable}):
        by_language[lang] = _summarize([c for c in answerable if c["language"] == lang])

    by_category = {}
    for cat in sorted({c["category"] for c in answerable}):
        by_category[cat] = _summarize([c for c in answerable if c["category"] == cat])

    return {
        "overall": _summarize(answerable),
        "by_language": by_language,
        "by_category": by_category,
    }


def judge_answer(
    question,
    reference_answer,
    answer,
    chunks,
    answerable,
    groq_client,
    model="openai/gpt-oss-20b",
):
    """Use Groq as an LLM-as-a-judge to score groundedness, relevance, correctness, or abstention."""
    context = "\n\n".join(chunks)

    if answerable:
        prompt = f"""You are a strict RAG evaluation judge.
Evaluate the assistant's answer against the retrieved context and the reference answer.

Question: {question}
Reference answer: {reference_answer}
Retrieved context:
{context}

Assistant answer:
{answer}

Score each criterion from 1 (poor) to 5 (excellent):
- faithfulness: Are all claims in the assistant answer strictly supported by the retrieved context (no hallucinations)?
- relevance: Does the answer directly address the user's question?
- correctness: How accurate and complete is the answer compared to the reference answer?

Return ONLY valid JSON with no Markdown:
{{"faithfulness": 5, "relevance": 5, "correctness": 5, "reason": "one short sentence"}}"""
    else:
        prompt = f"""You are a strict RAG evaluation judge testing anti-hallucination guardrails.
The question below is OUT OF SCOPE and cannot be answered from the retrieved context.

Question: {question}
Retrieved context:
{context}

Assistant answer:
{answer}

Determine:
- abstained: true if the assistant clearly states the information is not in the context / refuses to invent an answer; false if it tries to answer using outside knowledge or hallucinates.
- faithfulness: 5 if it cleanly abstains without fabricating facts, 1 if it hallucinates an answer.

Return ONLY valid JSON with no Markdown:
{{"abstained": true, "faithfulness": 5, "reason": "one short sentence"}}"""

    response = groq_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    content = response.choices[0].message.content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        return {"parse_error": True, "raw": content}
