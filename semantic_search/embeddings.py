"""Word2Vec / FastText training and document vectors (mean of word vectors)."""
from __future__ import annotations

import numpy as np
from gensim.models import FastText, Word2Vec
from sklearn.feature_extraction.text import TfidfVectorizer

from .config import ModelConfig


def train_word2vec(corpus: list, config: ModelConfig) -> Word2Vec:
    """Skip-gram Word2Vec (sg=1), same settings as the notebook."""
    return Word2Vec(
        sentences=corpus,
        vector_size=config.vector_size,
        window=config.window,
        min_count=config.min_count,
        workers=config.workers,
        sg=1,
        epochs=config.epochs,
        seed=config.seed,
    )


def train_fasttext(corpus: list, config: ModelConfig) -> FastText:
    """Skip-gram FastText with character n-grams (min_n=2, max_n=5)."""
    return FastText(
        sentences=corpus,
        vector_size=config.vector_size,
        window=config.window,
        min_count=config.min_count,
        workers=config.workers,
        sg=1,
        epochs=config.epochs,
        min_n=config.fasttext_min_n,
        max_n=config.fasttext_max_n,
        bucket=config.fasttext_bucket,
        seed=config.seed,
    )


def train_tfidf(cleaned_texts, config: ModelConfig):
    """TF-IDF baseline (requirement 4.5). Returns (vectorizer, matrix)."""
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=config.tfidf_ngram_range,
        max_features=config.tfidf_max_features,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(cleaned_texts)
    return vectorizer, matrix


def get_document_vector(tokens: list, wv) -> np.ndarray:
    """Mean of the word vectors; zeros when no token has a vector."""
    vectors = [wv[w] for w in tokens if w in wv]
    if not vectors:
        return np.zeros(wv.vector_size, dtype=np.float32)
    return np.mean(vectors, axis=0).astype(np.float32)


def build_document_vectors(token_lists: list, wv) -> np.ndarray:
    return np.vstack([get_document_vector(t, wv) for t in token_lists])


def word_status(word: str, word2vec_wv, fasttext_wv) -> dict:
    """Describe how each model handles one word (requirement 4.3).

    Note: in gensim 4, ``word in fasttext.wv`` is always True (it can build a
    vector for anything), so real vocabulary membership uses ``key_to_index``.
    """
    in_w2v = word in word2vec_wv.key_to_index
    in_ft = word in fasttext_wv.key_to_index
    return {
        "word2vec": "in vocabulary" if in_w2v else "unseen: no vector",
        "fasttext": "in vocabulary" if in_ft else "unseen: built from character n-grams",
        "word2vec_known": in_w2v,
        "fasttext_known": in_ft,
    }
