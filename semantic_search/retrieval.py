"""Ranked retrieval: cosine similarity over document vectors (and the TF-IDF baseline)."""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from time import perf_counter

import numpy as np
import pandas as pd

from .config import RESULT_COLUMNS, ModelConfig
from .embeddings import build_document_vectors, get_document_vector, train_tfidf
from .preprocessing import clean_text, preprocess, tokenize_text


class Method(str, Enum):
    WORD2VEC = "word2vec"
    FASTTEXT = "fasttext"
    TFIDF = "tfidf"


METHOD_LABELS = {
    Method.WORD2VEC: "Word2Vec",
    Method.FASTTEXT: "FastText",
    Method.TFIDF: "TF-IDF (keywords)",
}
DENSE_METHODS = (Method.WORD2VEC, Method.FASTTEXT)

NO_VECTOR_MESSAGE = "None of the words in this query are known to the model, so it cannot rank anything."
NO_OVERLAP_MESSAGE = (
    "No article shares a word with this query, so keyword search finds nothing. "
    "Meaning-based search can still match it."
)


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


def top_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k best positive scores, best first."""
    k = max(1, min(k, scores.size))
    if k < scores.size:
        idx = np.argpartition(-scores, k - 1)[:k]
    else:
        idx = np.arange(scores.size)
    idx = idx[np.argsort(-scores[idx])]
    return idx[scores[idx] > 0]


@dataclass
class Collection:
    """A searchable set of documents with one index per method."""

    id: str
    name: str
    docs: pd.DataFrame            # RESULT_COLUMNS + cleaned_text
    dense: dict                   # Method -> unit-normalised (n_docs, dim) matrix
    tfidf_vectorizer: object
    tfidf_matrix: object
    builtin: bool = False
    detected_columns: dict = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))

    @property
    def size(self) -> int:
        return len(self.docs)

    @property
    def categories(self) -> list:
        return sorted(self.docs["category"].unique().tolist())


@dataclass
class SearchResult:
    method: Method
    results: list
    query_tokens: list
    message: str | None
    elapsed_ms: float

    def to_dict(self) -> dict:
        return {
            "method": self.method.value,
            "label": METHOD_LABELS[self.method],
            "results": self.results,
            "query_tokens": self.query_tokens,
            "message": self.message,
            "elapsed_ms": round(self.elapsed_ms, 2),
        }


class SearchEngine:
    """Holds the trained embeddings and searches any ``Collection``."""

    def __init__(self, word2vec_wv, fasttext_wv):
        self.wv = {Method.WORD2VEC: word2vec_wv, Method.FASTTEXT: fasttext_wv}

    # -- indexing ---------------------------------------------------------
    def index_documents(self, prepared: pd.DataFrame, *, name: str, config: ModelConfig,
                        collection_id: str | None = None, detected_columns: dict | None = None) -> Collection:
        """Index a prepared DataFrame (output of ``prepare_documents``).

        Embeddings come from the trained models (FastText copes with words it never saw);
        TF-IDF is fitted on this collection because it has no pre-trained knowledge.
        """
        tokens = prepared["tokens"].tolist()
        dense = {m: _unit_rows(build_document_vectors(tokens, self.wv[m])) for m in DENSE_METHODS}
        vectorizer, matrix = train_tfidf(prepared["cleaned_text"], config)
        docs = prepared[RESULT_COLUMNS + ["cleaned_text"]].reset_index(drop=True)
        return Collection(
            id=collection_id or uuid.uuid4().hex[:8], name=name, docs=docs, dense=dense,
            tfidf_vectorizer=vectorizer, tfidf_matrix=matrix, detected_columns=detected_columns or {},
        )

    # -- querying ---------------------------------------------------------
    def embed_tokens(self, tokens: list, method: Method) -> np.ndarray:
        return get_document_vector(tokens, self.wv[method])

    def _scores(self, collection: Collection, query: str, tokens: list, method: Method):
        """Cosine similarity of the query against every document. Returns (scores, message)."""
        if method is Method.TFIDF:
            q = collection.tfidf_vectorizer.transform([clean_text(query)])
            scores = (collection.tfidf_matrix @ q.T).toarray().ravel()
            return scores, None
        q = self.embed_tokens(tokens, method)
        norm = np.linalg.norm(q)
        if norm == 0:
            return None, NO_VECTOR_MESSAGE
        return collection.dense[method] @ (q / norm), None

    def search(self, collection: Collection, query: str, method: Method, top_k: int = 5) -> SearchResult:
        start = perf_counter()
        tokens = preprocess(query)
        scores, message = self._scores(collection, query, tokens, method)
        rows = []
        if scores is not None:
            idx = top_indices(scores, top_k)
            if len(idx) == 0 and method is Method.TFIDF:
                message = NO_OVERLAP_MESSAGE
            token_set = set(tokens)
            for rank, i in enumerate(idx, start=1):
                doc = collection.docs.iloc[int(i)]
                doc_tokens = set(tokenize_text(doc["cleaned_text"]))
                rows.append({
                    "rank": rank,
                    "document_id": doc["document_id"],
                    "category": doc["category"],
                    "title": doc["title"],
                    "content": doc["content"],
                    "keywords": doc["keywords"],
                    "score": round(float(scores[i]), 4),
                    "matched_terms": sorted(token_set & doc_tokens),
                })
        return SearchResult(method, rows, tokens, message, (perf_counter() - start) * 1000)

    def compare(self, collection: Collection, query: str, top_k: int = 5) -> list:
        return [self.search(collection, query, m, top_k) for m in Method]

    def score_batch(self, collection: Collection, queries: list, method: Method) -> np.ndarray:
        """Dense (n_queries, n_docs) cosine scores; used by the evaluation module."""
        if method is Method.TFIDF:
            q = collection.tfidf_vectorizer.transform([clean_text(x) for x in queries])
            return (q @ collection.tfidf_matrix.T).toarray()
        q = np.vstack([self.embed_tokens(preprocess(x), method) for x in queries])
        return _unit_rows(q) @ collection.dense[method].T
