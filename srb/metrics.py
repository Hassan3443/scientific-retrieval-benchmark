"""Ranking metrics, written out by hand (checked against hand-computed values in tests/)."""
import math


def ndcg_at_k(ranked, rels, k=10):
    """ranked: list of doc ids, rels: {doc id: gain}. Linear gain, log2 discount."""
    dcg = sum(rels.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(rels.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked, rels, k=100):
    if not rels:
        return 0.0
    return sum(1 for d in ranked[:k] if rels.get(d, 0) > 0) / len(rels)


def mrr_at_k(ranked, rels, k=10):
    for i, d in enumerate(ranked[:k]):
        if rels.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def per_query(run, qrels, k_ndcg=10, k_recall=100):
    """run: {qid: ranked doc id list}. Returns {metric: {qid: value}} for qids in qrels."""
    out = {"ndcg@10": {}, "recall@100": {}, "mrr@10": {}}
    for q, rels in qrels.items():
        ranked = run.get(q, [])
        out["ndcg@10"][q] = ndcg_at_k(ranked, rels, k_ndcg)
        out["recall@100"][q] = recall_at_k(ranked, rels, k_recall)
        out["mrr@10"][q] = mrr_at_k(ranked, rels, 10)
    return out
