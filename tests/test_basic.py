import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from srb.metrics import ndcg_at_k, recall_at_k, mrr_at_k
from srb.bm25 import BM25
from srb.fusion import rrf, minmax
from srb.stats import paired


class Tests(unittest.TestCase):
    def test_ndcg_hand_computed(self):
        rels = {"a": 1, "b": 1}
        # relevant docs at ranks 1 and 3: dcg = 1 + 1/2, ideal = 1 + 1/log2(3)
        got = ndcg_at_k(["a", "x", "b"], rels, 10)
        want = (1 + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
        self.assertAlmostEqual(got, want)
        self.assertEqual(ndcg_at_k(["x"], rels), 0.0)
        self.assertAlmostEqual(ndcg_at_k(["a", "b"], rels), 1.0)

    def test_graded_gain(self):
        self.assertAlmostEqual(ndcg_at_k(["b", "a"], {"a": 2, "b": 1}),
                               (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3)))

    def test_recall_mrr(self):
        self.assertEqual(recall_at_k(["a", "x"], {"a": 1, "b": 1}, 2), 0.5)
        self.assertEqual(mrr_at_k(["x", "a"], {"a": 1}), 0.5)

    def test_bm25_ranks_matching_doc_first(self):
        docs = ["cats purr softly", "dogs bark loudly at night", "stock markets fell today"]
        m = BM25().fit(docs)
        self.assertEqual(int(np.argmax(m.scores("dogs bark"))), 1)
        self.assertEqual(float(m.scores("zzzz").sum()), 0.0)

    def test_bm25_idf_and_formula(self):
        docs = ["apple banana", "apple", "cherry"]
        m = BM25(k1=1.2, b=0.75).fit(docs)
        n, df = 3, 2
        idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
        avg = 4 / 3
        want = idf * 1 * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 1 / avg))   # doc "apple", tf 1, dl 1
        self.assertAlmostEqual(float(m.scores("apple")[1]), want)

    def test_rrf_prefers_agreement(self):
        a = np.array([3.0, 2.0, 1.0])
        b = np.array([3.0, 1.0, 2.0])
        self.assertEqual(int(np.argmax(rrf([a, b]))), 0)
        self.assertTrue(np.allclose(minmax(np.array([1.0, 3.0])), [0, 1]))

    def test_paired_identical(self):
        m, lo, hi, p = paired([1, 2, 3], [1, 2, 3])
        self.assertEqual((m, p), (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
