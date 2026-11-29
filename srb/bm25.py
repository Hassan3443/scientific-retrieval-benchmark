"""Okapi BM25 (Lucene idf) on a sparse term matrix. No stemming; English stop words removed."""
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.vec = CountVectorizer(lowercase=True, stop_words="english",
                                   token_pattern=r"(?u)\b\w\w+\b")

    def fit(self, docs):
        tf = self.vec.fit_transform(docs).tocsr().astype(np.float64)
        n = tf.shape[0]
        df = np.diff(tf.tocsc().indptr)
        self.idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avg = dl.mean()
        tf = tf.tocoo()
        denom = tf.data + self.k1 * (1 - self.b + self.b * dl[tf.row] / avg)
        w = tf.data * (self.k1 + 1) / denom * self.idf[tf.col]
        self.W = sparse.csr_matrix((w, (tf.row, tf.col)), shape=tf.shape).T.tocsr()  # terms x docs
        return self

    def scores(self, query):
        """BM25 score of every document for one query (query term frequency ignored)."""
        q = self.vec.transform([query])
        idx = q.indices
        if len(idx) == 0:
            return np.zeros(self.W.shape[1])
        return np.asarray(self.W[idx].sum(axis=0)).ravel()
