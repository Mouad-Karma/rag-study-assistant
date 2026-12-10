import unittest

from eval.metrics import (
    aggregate_retrieval_metrics,
    citation_hit,
    citation_precision,
    extract_cited_pages,
    hit_rate_at_k,
    ndcg_at_k,
    page_recall_at_k,
    reciprocal_rank,
)


class TestEvalMetrics(unittest.TestCase):
    def test_hit_rate_at_k(self):
        self.assertEqual(hit_rate_at_k([10, 7, 3], [7], k=1), 0.0)
        self.assertEqual(hit_rate_at_k([10, 7, 3], [7], k=2), 1.0)
        self.assertEqual(hit_rate_at_k([10, 7, 3], [], k=3), 0.0)

    def test_page_recall_at_k(self):
        self.assertEqual(page_recall_at_k([17, 5, 19], [17, 19], k=1), 0.5)
        self.assertEqual(page_recall_at_k([17, 5, 19], [17, 19], k=3), 1.0)
        self.assertEqual(page_recall_at_k([17, 17, 5], [17, 19], k=3), 0.5)

    def test_reciprocal_rank_deduplicates_pages(self):
        # Multiple chunks from page 10 before page 7 -> page 7 is unique rank 2
        self.assertEqual(reciprocal_rank([10, 10, 7], [7], k=3), 0.5)
        self.assertEqual(reciprocal_rank([7, 10, 11], [7], k=3), 1.0)
        self.assertEqual(reciprocal_rank([1, 2, 3], [7], k=3), 0.0)

    def test_ndcg_at_k(self):
        self.assertAlmostEqual(ndcg_at_k([7, 10, 11], [7], k=3), 1.0)
        self.assertAlmostEqual(ndcg_at_k([10, 11, 12], [7], k=3), 0.0)
        # Duplicate chunks of same relevant page should not push NDCG above 1.0
        self.assertLessEqual(ndcg_at_k([7, 7, 7], [7], k=3), 1.0)

    def test_extract_cited_pages(self):
        self.assertEqual(extract_cited_pages("Source : page 17"), [17])
        self.assertEqual(extract_cited_pages("Sources : pages 17 et 19 (p. 23)."), [17, 19, 23])
        self.assertEqual(extract_cited_pages("Aucune source disponible."), [])

    def test_citation_precision_and_hit(self):
        self.assertIsNone(citation_precision("Pas de citation.", [7, 10]))
        self.assertEqual(citation_precision("Source : page 7 et page 99", [7, 10]), 0.5)
        self.assertEqual(citation_hit("Source : page 19", [17, 19]), 1.0)
        self.assertEqual(citation_hit("Source : page 5", [17, 19]), 0.0)

    def test_aggregate_retrieval_metrics(self):
        cases = [
            {
                "language": "fr",
                "category": "cloud",
                "answerable": True,
                "retrieval": {
                    "hit@1": 1.0,
                    "recall@1": 1.0,
                    "ndcg@1": 1.0,
                    "mrr": 1.0,
                    "latency_ms": 10.0,
                },
            },
            {
                "language": "en",
                "category": "cloud",
                "answerable": True,
                "retrieval": {
                    "hit@1": 0.0,
                    "recall@1": 0.0,
                    "ndcg@1": 0.0,
                    "mrr": 0.5,
                    "latency_ms": 20.0,
                },
            },
            {
                "language": "fr",
                "category": "out_of_scope",
                "answerable": False,
                "retrieval": {"latency_ms": 15.0},
            },
        ]
        summary = aggregate_retrieval_metrics(cases, ks=(1,))
        self.assertEqual(summary["overall"]["count"], 2)
        self.assertEqual(summary["overall"]["hit@1"], 0.5)
        self.assertEqual(summary["overall"]["mrr"], 0.75)
        self.assertEqual(summary["by_language"]["fr"]["hit@1"], 1.0)
        self.assertEqual(summary["by_language"]["en"]["hit@1"], 0.0)


if __name__ == "__main__":
    unittest.main()
