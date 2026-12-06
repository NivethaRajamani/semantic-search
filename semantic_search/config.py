"""Central configuration.

Every value in ``ModelConfig`` is copied from the original notebook
(Semantic_Similarity.ipynb) so the trained model behaves identically.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Columns the knowledge base must provide (same as the notebook).
REQUIRED_COLUMNS = ["document_id", "category", "title", "content", "keywords"]
TEXT_COLUMNS = ["category", "title", "content", "keywords"]
RESULT_COLUMNS = ["document_id", "category", "title", "content", "keywords"]


@dataclass(frozen=True)
class ModelConfig:
    # Embeddings (notebook: "Model Building" cell)
    vector_size: int = 150
    window: int = 5
    min_count: int = 2
    epochs: int = 15
    workers: int = 4
    seed: int = 42
    # FastText sub-word range (notebook: min_n=2, max_n=5)
    fasttext_min_n: int = 2
    fasttext_max_n: int = 5
    # gensim's default number of hash buckets. Lower it (SS_FASTTEXT_BUCKET) to
    # shrink the ~1.2 GB FastText file, at the cost of changing the model.
    fasttext_bucket: int = 2_000_000
    # Train / test split (notebook: test_size=0.20, stratified by category)
    test_size: float = 0.20
    # TF-IDF baseline (notebook: "tfidf_vectorizer" cell)
    tfidf_ngram_range: tuple = (1, 2)
    tfidf_max_features: int = 200_000

    @classmethod
    def from_env(cls) -> "ModelConfig":
        return cls(
            workers=int(os.getenv("SS_WORKERS", cls.workers)),
            fasttext_bucket=int(os.getenv("SS_FASTTEXT_BUCKET", cls.fasttext_bucket)),
        )


@dataclass(frozen=True)
class AppSettings:
    data_path: Path = Path(os.getenv("SS_DATA_PATH", BASE_DIR / "data" / "knowledge_base_improved_1.csv"))
    artifact_dir: Path = Path(os.getenv("SS_ARTIFACT_DIR", BASE_DIR / "artifacts"))
    default_top_k: int = 5
    max_top_k: int = 50
    max_query_chars: int = 500
    max_upload_mb: int = 20
    max_upload_rows: int = 60_000
    max_uploaded_collections: int = 5
