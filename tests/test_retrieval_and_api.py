import io

import numpy as np
import pytest

from semantic_search.config import ModelConfig
from semantic_search.evaluation import add_typos
from semantic_search.registry import load_default_engine
from semantic_search.retrieval import Method


@pytest.fixture(scope="module")
def loaded(artifact_dir):
    return load_default_engine(artifact_dir, ModelConfig())


def test_results_ranked_best_first_and_top_k_respected(loaded):
    engine, collection, _, _ = loaded
    for method in Method:
        res = engine.search(collection, "invoice payment refund", method, top_k=4)
        scores = [r["score"] for r in res.results]
        assert len(res.results) <= 4
        assert scores == sorted(scores, reverse=True)
        assert [r["rank"] for r in res.results] == list(range(1, len(res.results) + 1))


@pytest.mark.parametrize("method", [Method.WORD2VEC, Method.FASTTEXT, Method.TFIDF])
def test_topic_query_returns_matching_category(loaded, method):
    engine, collection, _, _ = loaded
    res = engine.search(collection, "courier tracking parcel delivery", method, top_k=5)
    assert res.results and all(r["category"] == "Shipping" for r in res.results)


def test_word2vec_cannot_embed_unknown_words_but_fasttext_can(loaded):
    engine, collection, _, _ = loaded
    w2v = engine.search(collection, "xqzvtw", Method.WORD2VEC)
    assert w2v.results == [] and w2v.message
    ft = engine.search(collection, "pasword", Method.FASTTEXT, top_k=3)   # typo, never seen
    assert ft.results


def test_tfidf_reports_when_nothing_overlaps(loaded):
    engine, collection, _, _ = loaded
    res = engine.search(collection, "xqzvtw", Method.TFIDF)
    assert res.results == [] and "keyword" in res.message.lower()


def test_typo_helper_is_deterministic():
    import random
    a = add_typos("verification code troubleshooting", random.Random(3), rate=1.0)
    b = add_typos("verification code troubleshooting", random.Random(3), rate=1.0)
    assert a == b != "verification code troubleshooting"


# ----------------------------------------------------------------------- API
def test_health(client):
    d = client.get("/api/health").json()
    assert d["ready"] and d["documents_indexed"] > 0


def test_search_endpoint_and_top_k_validation(client):
    r = client.post("/api/search", json={"query": "password reset", "top_k": 3, "method": "fasttext"})
    assert r.status_code == 200
    assert len(r.json()["result"]["results"]) == 3
    assert client.post("/api/search", json={"query": "x", "top_k": 500}).status_code == 422
    assert client.post("/api/search", json={"query": "", "top_k": 3}).status_code == 422
    assert client.post("/api/search", json={"query": "x", "collection_id": "nope"}).status_code == 404


def test_compare_returns_all_three_methods(client):
    d = client.post("/api/compare", json={"query": "invoice refund", "top_k": 2}).json()
    assert set(d["methods"]) == {"word2vec", "fasttext", "tfidf"}


def test_words_endpoint_flags_unseen(client):
    d = client.post("/api/words", json={"text": "password passwordz"}).json()["tokens"]
    by = {t["token"]: t for t in d}
    assert by["password"]["word2vec_known"] and by["password"]["fasttext_known"]
    assert not by["passwordz"]["word2vec_known"] and not by["passwordz"]["fasttext_known"]
    assert by["passwordz"]["neighbours"]


def test_upload_search_and_delete_collection(client):
    csv = b"id,text\n1,the cat purred on the mat\n2,stocks rallied on strong earnings\n3,the dog chased the ball\n"
    r = client.post("/api/collections/upload", files={"file": ("pets.csv", io.BytesIO(csv), "text/csv")},
                    data={"name": "Mixed"})
    assert r.status_code == 200, r.text
    cid = r.json()["id"]
    assert r.json()["size"] == 3
    s = client.post("/api/search", json={"query": "cat", "top_k": 2, "method": "tfidf", "collection_id": cid})
    assert s.json()["result"]["results"][0]["document_id"] == "1"
    assert client.delete(f"/api/collections/{cid}").status_code == 200
    assert client.delete("/api/collections/default").status_code == 404


def test_upload_without_text_column_is_rejected(client):
    r = client.post("/api/collections/upload", files={"file": ("n.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
    assert r.status_code == 422


def test_evaluation_report_shape(client):
    r = client.post("/api/evaluation", json={"sample_size": 50})
    assert r.status_code == 200
    d = r.json()
    for cond in ("clean", "typos"):
        for m in ("word2vec", "fasttext", "tfidf"):
            row = d["conditions"][cond][m]
            assert 0 <= row["mrr"] <= 1 and set(row["precision"]) == {"1", "3", "5", "10"}
    assert client.get("/api/evaluation").status_code == 200


def test_homepage_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Semantic Help Search" in r.text
