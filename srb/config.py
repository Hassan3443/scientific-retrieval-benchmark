"""Settings fixed before looking at any test score."""
DENSE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"     # 22M parameters
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"      # 22M parameters
BM25_K1, BM25_B = 1.2, 0.75
RRF_K = 60            # the value from the original RRF paper, not tuned
RERANK_DEPTH = 30     # documents re-scored per query
ALPHA_GRID = [round(0.1 * i, 1) for i in range(11)]   # weighted fusion, tuned on the tune split only
MAX_DOC_TOKENS = 256
