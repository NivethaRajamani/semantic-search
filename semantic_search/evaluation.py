"""Retrieval-quality evaluation on held-out articles (criteria 6.1, 6.2, 6.3).

Queries are the titles of the 20 % test split, which the models never trained on
and which are not in the index. An article counts as relevant when it has the same
category as the query's source article. This is a proxy for true relevance (two
articles in one category can still be about different things), but it needs no
manual labelling and works for any labelled collection.
"""
from __future__ import annotations

import random

import numpy as np

from .retrieval import METHOD_LABELS, Method, SearchEngine

KS = (1, 3, 5, 10)


def add_typos(text: str, rng: random.Random, rate: float = 0.4) -> str:
    """Simulate messy input: drop, swap or double one letter in some longer words."""
    words = []
    for word in text.split():
        if len(word) >= 5 and rng.random() < rate:
            i = rng.randrange(1, len(word) - 1)
            op = rng.choice(("drop", "swap", "double"))
            if op == "drop":
                word = word[:i] + word[i + 1:]
            elif op == "swap":
                word = word[:i] + word[i + 1] + word[i] + word[i + 2:]
            else:
                word = word[:i] + word[i] + word[i:]
        words.append(word)
    return " ".join(words)


def _score_condition(engine, collection, queries, query_cats, chunk=100) -> dict:
    labels = collection.docs["category"].to_numpy()
    max_k = max(KS)
    report = {}
    for method in Method:
        n = 0
        prec = {k: 0.0 for k in KS}
        hit = {k: 0.0 for k in KS}
        rr = 0.0
        empty = 0
        for s in range(0, len(queries), chunk):
            scores = engine.score_batch(collection, queries[s:s + chunk], method)
            cats = query_cats[s:s + chunk]
            order = np.argsort(-scores, axis=1)[:, :max_k]
            top = np.take_along_axis(scores, order, axis=1)
            rel = (labels[order] == cats[:, None]) & (top > 0)
            for k in KS:
                prec[k] += (rel[:, :k].sum(axis=1) / k).sum()
                hit[k] += rel[:, :k].any(axis=1).sum()
            first = rel.argmax(axis=1)
            rr += np.where(rel.any(axis=1), 1.0 / (first + 1), 0.0).sum()
            empty += int((top[:, 0] <= 0).sum())
            n += len(cats)
        report[method.value] = {
            "label": METHOD_LABELS[method],
            "precision": {str(k): round(prec[k] / n, 4) for k in KS},
            "hit_rate": {str(k): round(hit[k] / n, 4) for k in KS},
            "mrr": round(rr / n, 4),
            "no_result_rate": round(empty / n, 4),
        }
    return report


def run_evaluation(engine: SearchEngine, collection, test_docs, sample_size: int = 500, seed: int = 42) -> dict:
    sample = test_docs.sample(n=min(sample_size, len(test_docs)), random_state=seed)
    clean_queries = sample["title"].tolist()
    rng = random.Random(seed)
    noisy_queries = [add_typos(q, rng) for q in clean_queries]
    cats = sample["category"].to_numpy()
    return {
        "n_queries": len(sample),
        "collection_size": collection.size,
        "query_source": "titles of held-out test articles",
        "relevance_rule": "same category as the query's article",
        "ks": list(KS),
        "example_noisy_query": {"clean": clean_queries[0], "noisy": noisy_queries[0]},
        "conditions": {
            "clean": _score_condition(engine, collection, clean_queries, cats),
            "typos": _score_condition(engine, collection, noisy_queries, cats),
        },
    }
