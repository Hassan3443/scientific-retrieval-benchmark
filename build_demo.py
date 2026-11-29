"""Build the static demo in docs/ (GitHub Pages) from results/*.json.

The demo shows the first N_DEMO test queries of each dataset in file order (no hand picking):
the top 5 documents of every system, relevant documents (from the dataset's labels) highlighted.
"""
import json
import os

from srb.data import DATASETS, load, load_qrels

ROOT = os.path.dirname(os.path.abspath(__file__))
N_DEMO = 40
data = {"datasets": {}}
for ds in DATASETS:
    sp = os.path.join(ROOT, "results", f"{ds}_summary.json")
    if not os.path.exists(sp):
        continue
    summ = json.load(open(sp))
    pq = json.load(open(os.path.join(ROOT, "results", f"{ds}_per_query.json")))
    corpus, _ = load(ds)
    qrels = load_qrels(ds, DATASETS[ds]["test_split"])
    qs = list(pq["queries"])[:N_DEMO]
    systems = list(summ["systems"])
    docs = {}
    items = []
    for q in qs:
        rows = {}
        for s in systems:
            top = pq["top10"][s][q][:5]
            rows[s] = top
            for d in top:
                t, x = corpus[d]
                docs[d] = [t, (x[:320] + "...") if len(x) > 320 else x]
        items.append({"id": q, "text": pq["queries"][q], "relevant": sorted(qrels[q]), "top": rows,
                      "ndcg": {s: round(pq["per_query"][s]["ndcg@10"][q], 3) for s in systems}})
    data["datasets"][ds] = {"summary": summ["systems"], "n_docs": summ["n_docs"],
                            "n_test": summ["n_test_queries"], "queries": items, "docs": docs,
                            "paired": summ["paired"], "alpha": summ["alpha"]}
os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
json.dump(data, open(os.path.join(ROOT, "docs", "demo_data.json"), "w"), separators=(",", ":"))
print("demo data written:", os.path.getsize(os.path.join(ROOT, "docs", "demo_data.json")), "bytes")
