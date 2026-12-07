"""End-to-end training pipeline (the notebook, as one reproducible function)."""
from __future__ import annotations

import platform
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import gensim
import sklearn

from .config import ModelConfig
from .data_loader import load_csv, prepare_documents, split_documents
from .embeddings import build_document_vectors, train_fasttext, train_tfidf, train_word2vec
from .persistence import save_artifacts


def train_pipeline(data_path, artifact_dir, config: ModelConfig | None = None,
                   sample: int | None = None, log=print) -> dict:
    """Load -> clean -> split -> train Word2Vec / FastText / TF-IDF -> index -> save."""
    config = config or ModelConfig.from_env()

    log(f"Loading {data_path}")
    raw = load_csv(data_path)
    df = prepare_documents(raw)
    log(f"  {len(df):,} documents after cleaning")

    if sample and sample < len(df):  # quick smoke tests only
        frac = sample / len(df)
        df = df.groupby("category", group_keys=False).sample(frac=frac, random_state=config.seed).reset_index(drop=True)
        log(f"  using a stratified sample of {len(df):,} documents")

    train_df, test_df = split_documents(df, config)
    log(f"  train={len(train_df):,}  test={len(test_df):,}")
    corpus = train_df["tokens"].tolist()

    log("Training Word2Vec (skip-gram) ...")
    w2v = train_word2vec(corpus, config)
    log(f"  vocabulary: {len(w2v.wv):,}")

    log("Training FastText (skip-gram, char n-grams 2-5) ...")
    ft = train_fasttext(corpus, config)
    log(f"  vocabulary: {len(ft.wv):,}")

    log("Fitting TF-IDF baseline ...")
    tfidf, tfidf_matrix = train_tfidf(train_df["cleaned_text"], config)

    log("Building document vectors ...")
    vec_w2v = build_document_vectors(corpus, w2v.wv)
    vec_ft = build_document_vectors(corpus, ft.wv)

    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_path": str(data_path),
        "documents_total": int(len(df)),
        "documents_indexed": int(len(train_df)),
        "documents_held_out": int(len(test_df)),
        "categories": sorted(df["category"].unique().tolist()),
        "word2vec_vocab": len(w2v.wv),
        "fasttext_vocab": len(ft.wv),
        "tfidf_vocab": len(tfidf.vocabulary_),
        "config": asdict(config),
        "versions": {"python": platform.python_version(), "gensim": gensim.__version__, "scikit-learn": sklearn.__version__},
    }
    save_artifacts(Path(artifact_dir), word2vec=w2v, fasttext=ft, tfidf=tfidf, tfidf_matrix=tfidf_matrix,
                   vec_word2vec=vec_w2v, vec_fasttext=vec_ft, train_df=train_df, test_df=test_df, metadata=metadata)
    log(f"Saved artifacts to {artifact_dir}")
    return metadata
