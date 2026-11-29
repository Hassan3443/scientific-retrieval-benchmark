"""Per-query latency of each step on a 50-query sample (one shared CPU core; indicative)."""
import json
import os
import time

import numpy as np

from srb import config as C
from srb.bm25 import BM25
from srb.data import DATASETS, doc_text, load, load_qrels
from srb.fusion import rrf
from run_benchmark import CACHE, RES

from sentence_transformers import CrossEncoder, SentenceTransformer

dense = SentenceTransformer(C.DENSE_MODEL, device="cpu")
ce = CrossEncoder(C.RERANK_MODEL, device="cpu", max_length=C.MAX_DOC_TOKENS * 2)
res = {}
for name in DATASETS:
    corpus, queries = load(name)
    ids = list(corpus)
    texts = [doc_text(corpus, d) for d in ids]
    bm = BM25(C.BM25_K1, C.BM25_B).fit(texts)
    D = np.load(os.path.join(CACHE, f"{name}_doc_emb.npy"))
    qs = [queries[q] for q in list(load_qrels(name, DATASETS[name]["test_split"]))[:50]]
    t = {"bm25": 0.0, "dense_encode_and_search": 0.0, "rrf_fusion": 0.0, "rerank_30_pairs": 0.0}
    for q in qs:
        a = time.perf_counter(); sb = bm.scores(q); b = time.perf_counter()
        e = dense.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]; sd = D @ e; c = time.perf_counter()
        f = rrf([sb, sd]); d = time.perf_counter()
        top = np.argsort(-f)[:C.RERANK_DEPTH]
        ce.predict([(q, texts[i]) for i in top], batch_size=16, show_progress_bar=False); g = time.perf_counter()
        t["bm25"] += b - a; t["dense_encode_and_search"] += c - b; t["rrf_fusion"] += d - c; t["rerank_30_pairs"] += g - d
    res[name] = {k: 1000 * v / len(qs) for k, v in t.items()}
    print(name, res[name], flush=True)
json.dump(res, open(os.path.join(RES, "latency.json"), "w"), indent=1)
