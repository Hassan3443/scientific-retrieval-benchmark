"""Load a BEIR dataset (corpus, queries, qrels) from data/<name>/."""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")

# one place for the settings that were fixed before looking at test scores
DATASETS = {
    "scifact": {"tune_split": "train", "test_split": "test"},
    "nfcorpus": {"tune_split": "dev", "test_split": "test"},
}


def load(name):
    base = os.path.join(DATA, name)
    corpus = {}
    with open(os.path.join(base, "corpus.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["_id"]] = ((d.get("title") or "").strip(), (d.get("text") or "").strip())
    queries = {}
    with open(os.path.join(base, "queries.jsonl"), encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            queries[d["_id"]] = d["text"]
    return corpus, queries


def load_qrels(name, split):
    """dict query id -> {doc id: graded relevance (> 0 only)}"""
    qrels = {}
    with open(os.path.join(DATA, name, "qrels", f"{split}.tsv"), encoding="utf-8") as f:
        r = csv.reader(f, delimiter="\t")
        next(r)
        for q, d, s in r:
            if int(s) > 0:
                qrels.setdefault(q, {})[d] = int(s)
    return qrels


def doc_text(corpus, doc_id):
    t, x = corpus[doc_id]
    return (t + " " + x).strip()
