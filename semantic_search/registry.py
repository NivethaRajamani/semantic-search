"""Loads the trained artifacts and manages searchable collections (default + uploaded)."""
from __future__ import annotations

import threading
from pathlib import Path

from .config import RESULT_COLUMNS, ModelConfig
from .persistence import load_artifacts
from .retrieval import Collection, Method, SearchEngine, _unit_rows

DEFAULT_ID = "default"
DEFAULT_NAME = "Support knowledge base"


def load_default_engine(artifact_dir: Path, config: ModelConfig):
    """Returns (engine, default_collection, held_out_test_docs, metadata)."""
    a = load_artifacts(artifact_dir)
    engine = SearchEngine(a["word2vec_wv"], a["fasttext_wv"])
    docs = a["train_docs"][RESULT_COLUMNS + ["cleaned_text"]]
    collection = Collection(
        id=DEFAULT_ID, name=DEFAULT_NAME, docs=docs,
        dense={Method.WORD2VEC: _unit_rows(a["vec_word2vec"]), Method.FASTTEXT: _unit_rows(a["vec_fasttext"])},
        tfidf_vectorizer=a["tfidf"], tfidf_matrix=a["tfidf_matrix"], builtin=True,
    )
    return engine, collection, a["test_docs"], a["metadata"]


class CollectionRegistry:
    """Thread-safe in-memory store of collections."""

    def __init__(self, default: Collection):
        self._lock = threading.Lock()
        self._items = {default.id: default}

    def list(self) -> list:
        with self._lock:
            return list(self._items.values())

    def get(self, collection_id: str) -> Collection | None:
        with self._lock:
            return self._items.get(collection_id)

    def add(self, collection: Collection) -> None:
        with self._lock:
            self._items[collection.id] = collection

    def remove(self, collection_id: str) -> bool:
        with self._lock:
            item = self._items.get(collection_id)
            if item is None or item.builtin:
                return False
            del self._items[collection_id]
            return True

    def uploaded_count(self) -> int:
        with self._lock:
            return sum(not c.builtin for c in self._items.values())
