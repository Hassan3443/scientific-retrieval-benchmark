# Scientific Retrieval Benchmark

A small, reproducible comparison of five retrieval pipelines on two scientific/biomedical search sets from [BEIR](https://github.com/beir-cellar/beir): **SciFact** (claim to abstract) and **NFCorpus** (nutrition questions to medical documents). Everything runs on a CPU. Every number below is produced by the code in this repo.

**Live demo:** https://hassan3443.github.io/scientific-retrieval-benchmark/ (precomputed results for the first 40 test queries of each dataset, no server)

![nDCG@10 comparison](images/ndcg_comparison.png)

## Systems

| system | what it is |
|---|---|
| BM25 | own sparse implementation, k1=1.2, b=0.75 |
| Dense | `sentence-transformers/all-MiniLM-L6-v2`, cosine similarity |
| Hybrid RRF | reciprocal rank fusion of BM25 and dense, k=60 (fixed, not tuned) |
| Hybrid weighted | min-max normalised BM25 and dense scores, weight alpha tuned on a separate split |
| RRF + rerank | top 30 of Hybrid RRF re-scored by `cross-encoder/ms-marco-MiniLM-L-6-v2` |

## Protocol

- Test sets: BEIR test qrels, 300 queries (SciFact) and 323 queries (NFCorpus). Metrics: nDCG@10, Recall@100, MRR@10.
- The only tuned value is alpha of the weighted hybrid. It is chosen on the train split (SciFact) or dev split (NFCorpus) and never on test queries. Chosen: 0.7 (SciFact), 0.8 (NFCorpus). RRF k=60, rerank depth 30 and the BM25 parameters were fixed before looking at any test score (`srb/config.py`).
- Uncertainty: 95% CIs from a 10,000-sample bootstrap over queries. Paired differences use the same bootstrap plus a two-sided Wilcoxon signed-rank test. No correction for multiple comparisons.
- Documents are truncated to 256 tokens for encoding; the cross-encoder uses 512.

## Results




### scifact (5183 documents, 300 test queries)

| system | nDCG@10 | 95% CI | Recall@100 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.664 | [0.619, 0.710] | 0.879 | 0.632 |
| Dense (MiniLM-L6) | 0.645 | [0.601, 0.691] | 0.925 | 0.605 |
| Hybrid RRF | 0.681 | [0.638, 0.722] | 0.958 | 0.641 |
| Hybrid weighted (alpha=0.7) | 0.716 | [0.674, 0.757] | 0.968 | 0.679 |
| Hybrid RRF + cross-encoder rerank | 0.697 | [0.655, 0.738] | 0.958 | 0.664 |

Paired differences in nDCG@10 (10,000-sample paired bootstrap CI, two-sided Wilcoxon signed-rank):

| comparison | mean diff | 95% CI | p |
|---|---|---|---|
| Hybrid RRF vs BM25 | +0.017 | [-0.007, +0.040] | 0.15 |
| Dense (MiniLM-L6) vs BM25 | -0.019 | [-0.059, +0.021] | 0.27 |
| Hybrid RRF + cross-encoder rerank vs Hybrid RRF | +0.017 | [-0.010, +0.043] | 0.29 |
| Hybrid RRF + cross-encoder rerank vs BM25 | +0.033 | [+0.002, +0.066] | 0.053 |

Per-query wins/ties/losses against BM25 (nDCG@10):

| system | better | equal | worse |
|---|---|---|---|
| Dense (MiniLM-L6) | 69 | 160 | 71 |
| Hybrid RRF | 64 | 196 | 40 |
| Hybrid weighted (alpha=0.7) | 71 | 204 | 25 |
| Hybrid RRF + cross-encoder rerank | 65 | 188 | 47 |

### nfcorpus (3633 documents, 323 test queries)

| system | nDCG@10 | 95% CI | Recall@100 | MRR@10 |
|---|---|---|---|---|
| BM25 | 0.311 | [0.276, 0.345] | 0.237 | 0.520 |
| Dense (MiniLM-L6) | 0.317 | [0.282, 0.350] | 0.311 | 0.508 |
| Hybrid RRF | 0.335 | [0.302, 0.369] | 0.310 | 0.549 |
| Hybrid weighted (alpha=0.8) | 0.345 | [0.309, 0.381] | 0.325 | 0.536 |
| Hybrid RRF + cross-encoder rerank | 0.357 | [0.323, 0.392] | 0.310 | 0.581 |

Paired differences in nDCG@10 (10,000-sample paired bootstrap CI, two-sided Wilcoxon signed-rank):

| comparison | mean diff | 95% CI | p |
|---|---|---|---|
| Hybrid RRF vs BM25 | +0.024 | [+0.011, +0.038] | 0.00011 |
| Dense (MiniLM-L6) vs BM25 | +0.006 | [-0.017, +0.029] | 0.45 |
| Hybrid RRF + cross-encoder rerank vs Hybrid RRF | +0.022 | [+0.009, +0.037] | 0.0019 |
| Hybrid RRF + cross-encoder rerank vs BM25 | +0.047 | [+0.032, +0.063] | 3e-08 |

Per-query wins/ties/losses against BM25 (nDCG@10):

| system | better | equal | worse |
|---|---|---|---|
| Dense (MiniLM-L6) | 116 | 106 | 101 |
| Hybrid RRF | 114 | 138 | 71 |
| Hybrid weighted (alpha=0.8) | 126 | 122 | 75 |
| Hybrid RRF + cross-encoder rerank | 117 | 139 | 67 |

## Latency (indicative)

Mean per query on a shared CPU, first 50 test queries of each set (`measure_latency.py`, `results/latency.json`):

| step | SciFact | NFCorpus |
|---|---|---|
| BM25 scoring | 0.56 ms | 0.53 ms |
| dense encode + search | 13.5 ms | 11.9 ms |
| RRF fusion | 0.49 ms | 0.33 ms |
| cross-encoder, 30 pairs | 2519 ms | 2668 ms |

The reranker costs about two orders of magnitude more than everything else combined.

## What the numbers say, and what they do not

- On NFCorpus the gains over BM25 are clear: hybrid RRF +0.024 nDCG@10 and RRF plus rerank +0.047, both with CIs that exclude zero.
- On SciFact only the largest comparison (RRF plus rerank vs BM25, +0.033) has a CI that barely excludes zero (p=0.053 by Wilcoxon). Hybrid RRF vs BM25 and dense vs BM25 are not distinguishable from noise with 300 queries.
- The weighted hybrid has the best SciFact nDCG@10 and Recall@100, but the paired tests above do not include it. Its advantage over the others was not tested for significance.
- The reranker helps on NFCorpus and is not clearly better than the cheaper weighted hybrid on SciFact. It also improves neither Recall@100 nor the first-stage candidate pool, by construction.
- Small models only (22M parameters each). Results say nothing about larger encoders or fine-tuned models. Two datasets only; no claim about other domains.
- The absolute BM25 numbers come from this implementation and tokenizer. They were not cross-checked against other BM25 implementations.

## Reproduce

```bash
pip install -r requirements.txt
mkdir -p data && cd data
curl -O https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
curl -O https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip
unzip scifact.zip && unzip nfcorpus.zip && cd ..
python run_benchmark.py scifact      # about 10 min on CPU, caches embeddings and rerank scores
python run_benchmark.py nfcorpus
python measure_latency.py
python analyze.py                    # results/analysis.md and images/ndcg_comparison.png
python build_demo.py                 # docs/demo_data.json
python -m pytest -q                  # unit tests for metrics, BM25, fusion, statistics
```

## Layout

`srb/` library code (data, BM25, fusion, metrics, stats, config), `run_benchmark.py`, `analyze.py`, `measure_latency.py`, `build_demo.py`, `results/` raw per-query scores and summaries, `docs/` static demo, `tests/`.

## Data and citation

Datasets come from BEIR; check the BEIR repository for the terms of each dataset. If you use this, cite BEIR:

Thakur, Reimers, Ruckle, Srivastava, Gurevych. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks, 2021. https://arxiv.org/abs/2104.08663

Code in this repo: MIT license.
