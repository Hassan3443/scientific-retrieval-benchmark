"""Run BM25, dense, hybrid and reranked retrieval on a BEIR dataset.

python run_benchmark.py scifact      (resumable: embeddings and reranker scores are cached in cache/)
Outputs results/<dataset>_summary.json and results/<dataset>_per_query.json
"""
import json
import os
import pickle
import sys
import time

import numpy as np

from srb import config as C
from srb.bm25 import BM25
from srb.data import DATASETS, ROOT, doc_text, load, load_qrels
from srb.fusion import minmax, rrf, weighted
from srb.metrics import per_query
from srb.stats import paired

CACHE = os.path.join(ROOT, "cache")
RES = os.path.join(ROOT, "results")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(RES, exist_ok=True)


def dense_embeddings(name, texts, kind):
    path = os.path.join(CACHE, f"{name}_{kind}_emb.npy")
    if os.path.exists(path):
        return np.load(path)
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(C.DENSE_MODEL, device="cpu")
    model.max_seq_length = C.MAX_DOC_TOKENS
    t0 = time.time()
    emb = model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
    print(f"encoded {len(texts)} {kind} in {time.time()-t0:.0f}s", flush=True)
    np.save(path, emb)
    return emb


def rerank_scores(name, pairs_by_q, corpus_texts):
    """pairs_by_q: {qid: (query text, [doc ids])}. Cached on disk, resumable."""
    path = os.path.join(CACHE, f"{name}_rerank.pkl")
    cache = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    from sentence_transformers import CrossEncoder
    model = None
    t0 = time.time()
    for i, (q, (qtext, dids)) in enumerate(pairs_by_q.items()):
        todo = [d for d in dids if (q, d) not in cache]
        if not todo:
            continue
        if model is None:
            model = CrossEncoder(C.RERANK_MODEL, device="cpu", max_length=C.MAX_DOC_TOKENS * 2)
        sc = model.predict([(qtext, corpus_texts[d]) for d in todo], batch_size=16, show_progress_bar=False)
        for d, s in zip(todo, sc):
            cache[(q, d)] = float(s)
        if i % 20 == 0:
            pickle.dump(cache, open(path, "wb"))
            print(f"rerank {i}/{len(pairs_by_q)} ({time.time()-t0:.0f}s)", flush=True)
    pickle.dump(cache, open(path, "wb"))
    return cache


def main(name):
    cfg = DATASETS[name]
    corpus, queries = load(name)
    qrels_tune = load_qrels(name, cfg["tune_split"])
    qrels_test = load_qrels(name, cfg["test_split"])
    doc_ids = list(corpus)
    texts = {d: doc_text(corpus, d) for d in doc_ids}
    qids = sorted(set(qrels_tune) | set(qrels_test))
    print(f"{name}: {len(doc_ids)} docs, tune queries {len(qrels_tune)}, test queries {len(qrels_test)}", flush=True)

    bm = BM25(C.BM25_K1, C.BM25_B).fit([texts[d] for d in doc_ids])
    S_bm = {q: bm.scores(queries[q]) for q in qids}
    D = dense_embeddings(name, [texts[d] for d in doc_ids], "doc")
    Q = dense_embeddings(name, [queries[q] for q in qids], "query")
    S_de = {q: D @ Q[i] for i, q in enumerate(qids)}

    def ranked(scorefn, qs):
        return {q: [doc_ids[i] for i in np.argsort(-scorefn(q), kind="stable")[:1000]] for q in qs}

    # weighted fusion: alpha tuned on the tune split only
    best_alpha, best_val = None, -1
    for a in C.ALPHA_GRID:
        run = ranked(lambda q: weighted(S_bm[q], S_de[q], a), list(qrels_tune))
        v = np.mean(list(per_query(run, qrels_tune)["ndcg@10"].values()))
        print(f"alpha {a}: tune ndcg@10 {v:.4f}", flush=True)
        if v > best_val:
            best_alpha, best_val = a, v
    print("chosen alpha", best_alpha, flush=True)

    test_q = list(qrels_test)
    systems = {
        "BM25": lambda q: S_bm[q],
        "Dense (MiniLM-L6)": lambda q: S_de[q],
        "Hybrid RRF": lambda q: rrf([S_bm[q], S_de[q]], k=C.RRF_K),
        f"Hybrid weighted (alpha={best_alpha})": lambda q: weighted(S_bm[q], S_de[q], best_alpha),
    }
    runs = {s: ranked(fn, test_q) for s, fn in systems.items()}

    # cross-encoder reranking of the top RERANK_DEPTH of the RRF hybrid
    base = runs["Hybrid RRF"]
    pairs = {q: (queries[q], base[q][:C.RERANK_DEPTH]) for q in test_q}
    ce = rerank_scores(name, pairs, texts)
    rr = {}
    for q in test_q:
        top = sorted(base[q][:C.RERANK_DEPTH], key=lambda d: -ce[(q, d)])
        rr[q] = top + base[q][C.RERANK_DEPTH:]
    runs["Hybrid RRF + cross-encoder rerank"] = rr

    pq = {s: per_query(r, qrels_test) for s, r in runs.items()}
    summary = {"dataset": name, "n_docs": len(doc_ids), "n_test_queries": len(test_q),
               "alpha": best_alpha, "systems": {}}
    for s in runs:
        summary["systems"][s] = {m: float(np.mean([pq[s][m][q] for q in test_q])) for m in pq[s]}
    # paired tests against BM25 and against the plain hybrid
    summary["paired"] = {}
    for a, b in [("Hybrid RRF", "BM25"), ("Dense (MiniLM-L6)", "BM25"),
                 ("Hybrid RRF + cross-encoder rerank", "Hybrid RRF"),
                 ("Hybrid RRF + cross-encoder rerank", "BM25")]:
        x = [pq[a]["ndcg@10"][q] for q in test_q]
        y = [pq[b]["ndcg@10"][q] for q in test_q]
        m, lo, hi, p = paired(x, y)
        summary["paired"][f"{a} vs {b}"] = {"ndcg@10 diff": m, "ci95": [lo, hi], "wilcoxon_p": p}
    json.dump(summary, open(os.path.join(RES, f"{name}_summary.json"), "w"), indent=1)
    json.dump({"queries": {q: queries[q] for q in test_q}, "per_query": pq,
               "top10": {s: {q: r[q][:10] for q in test_q} for s, r in runs.items()}},
              open(os.path.join(RES, f"{name}_per_query.json"), "w"))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
