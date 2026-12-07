"""Save / load everything the web app needs, so the app never retrains."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from gensim.models import KeyedVectors
from gensim.models.fasttext import FastTextKeyedVectors
from scipy import sparse

from .config import RESULT_COLUMNS

FILES = {
    "word2vec": "word2vec.wv",
    "fasttext": "fasttext.wv",
    "tfidf": "tfidf_vectorizer.joblib",
    "tfidf_matrix": "tfidf_matrix.npz",
    "vec_word2vec": "doc_vectors_word2vec.npy",
    "vec_fasttext": "doc_vectors_fasttext.npy",
    "train_docs": "train_docs.csv.gz",
    "test_docs": "test_docs.csv.gz",
    "metadata": "metadata.json",
}


def artifacts_exist(directory: Path) -> bool:
    return all((Path(directory) / FILES[k]).exists() for k in FILES)


def save_artifacts(directory: Path, *, word2vec, fasttext, tfidf, tfidf_matrix, vec_word2vec,
                   vec_fasttext, train_df, test_df, metadata: dict) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    # Only the word vectors are needed at search time (smaller than the full models).
    word2vec.wv.save(str(d / FILES["word2vec"]))
    fasttext.wv.save(str(d / FILES["fasttext"]))
    joblib.dump(tfidf, d / FILES["tfidf"])
    sparse.save_npz(d / FILES["tfidf_matrix"], tfidf_matrix)
    np.save(d / FILES["vec_word2vec"], vec_word2vec)
    np.save(d / FILES["vec_fasttext"], vec_fasttext)
    cols = RESULT_COLUMNS + ["cleaned_text"]
    train_df[cols].to_csv(d / FILES["train_docs"], index=False)
    test_df[cols].to_csv(d / FILES["test_docs"], index=False)
    (d / FILES["metadata"]).write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_artifacts(directory: Path) -> dict:
    d = Path(directory)
    read = lambda name: pd.read_csv(d / FILES[name], dtype=str, keep_default_na=False)  # noqa: E731
    return {
        "word2vec_wv": KeyedVectors.load(str(d / FILES["word2vec"]), mmap="r"),
        "fasttext_wv": FastTextKeyedVectors.load(str(d / FILES["fasttext"]), mmap="r"),
        "tfidf": joblib.load(d / FILES["tfidf"]),
        "tfidf_matrix": sparse.load_npz(d / FILES["tfidf_matrix"]).tocsr(),
        "vec_word2vec": np.load(d / FILES["vec_word2vec"]),
        "vec_fasttext": np.load(d / FILES["vec_fasttext"]),
        "train_docs": read("train_docs"),
        "test_docs": read("test_docs"),
        "metadata": json.loads((d / FILES["metadata"]).read_text(encoding="utf-8")),
    }
