"""HTTP routes. CPU-bound work uses plain ``def`` so FastAPI runs it in a thread pool."""
from __future__ import annotations

import io
import json
import uuid

import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from semantic_search.data_loader import prepare_documents, standardise_columns
from semantic_search.embeddings import word_status
from semantic_search.evaluation import run_evaluation
from semantic_search.preprocessing import preprocess
from semantic_search.retrieval import Method

from .schemas import (CollectionInfo, CompareEnvelope, CompareRequest, EvaluationRequest, SearchEnvelope,
                      SearchRequest, WordsRequest, WordsResponse)

router = APIRouter(prefix="/api")


def _state(request: Request):
    state = request.app.state.ss
    if state.engine is None:
        raise HTTPException(503, "The models are not trained yet. Run: python -m scripts.train")
    return state


def _collection(state, collection_id: str):
    collection = state.registry.get(collection_id)
    if collection is None:
        raise HTTPException(404, f"Collection '{collection_id}' not found")
    return collection


def _info(c) -> CollectionInfo:
    return CollectionInfo(id=c.id, name=c.name, size=c.size, builtin=c.builtin, categories=len(c.categories),
                          created_at=c.created_at, detected_columns={k: str(v) for k, v in c.detected_columns.items()})


@router.get("/health")
def health(request: Request):
    s = request.app.state.ss
    meta = s.metadata or {}
    return {
        "ready": s.engine is not None,
        "message": None if s.engine is not None else "Models not trained yet. Run: python -m scripts.train",
        "documents_indexed": meta.get("documents_indexed"),
        "word2vec_vocab": meta.get("word2vec_vocab"),
        "fasttext_vocab": meta.get("fasttext_vocab"),
        "trained_at": meta.get("trained_at"),
        "limits": {"max_top_k": s.settings.max_top_k, "max_upload_mb": s.settings.max_upload_mb,
                   "max_upload_rows": s.settings.max_upload_rows},
    }


@router.get("/collections", response_model=list[CollectionInfo])
def list_collections(request: Request):
    return [_info(c) for c in _state(request).registry.list()]


@router.post("/search", response_model=SearchEnvelope)
def search(body: SearchRequest, request: Request):
    state = _state(request)
    collection = _collection(state, body.collection_id)
    top_k = min(body.top_k, state.settings.max_top_k)
    result = state.engine.search(collection, body.query, body.method, top_k)
    return {"query": body.query, "top_k": top_k, "collection_id": collection.id, "result": result.to_dict()}


@router.post("/compare", response_model=CompareEnvelope)
def compare(body: CompareRequest, request: Request):
    state = _state(request)
    collection = _collection(state, body.collection_id)
    top_k = min(body.top_k, state.settings.max_top_k)
    results = state.engine.compare(collection, body.query, top_k)
    return {
        "query": body.query, "top_k": top_k, "collection_id": collection.id,
        "query_tokens": preprocess(body.query),
        "methods": {r.method.value: r.to_dict() for r in results},
    }


@router.post("/words", response_model=WordsResponse)
def analyse_words(body: WordsRequest, request: Request):
    """Show how each model treats every word, including words it never saw (requirement 4.3)."""
    state = _state(request)
    w2v, ft = state.engine.wv[Method.WORD2VEC], state.engine.wv[Method.FASTTEXT]
    out = []
    for token in preprocess(body.text)[:12]:
        info = word_status(token, w2v, ft)
        info["token"] = token
        try:
            info["neighbours"] = [{"word": w, "score": round(float(s), 3)} for w, s in ft.most_similar(token, topn=5)]
        except KeyError:
            info["neighbours"] = []
        out.append(info)
    return {"tokens": out}


# ---------------------------------------------------------------- collections
def _read_csv_bytes(data: bytes, max_rows: int) -> pd.DataFrame:
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(io.BytesIO(data), encoding=encoding, nrows=max_rows + 1)
        except UnicodeDecodeError:
            continue
        except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
            raise ValueError(f"Could not read the file as CSV: {exc}") from exc
    raise ValueError("Could not decode the file. Save it as UTF-8 CSV.")


def _build_uploaded(state, data: bytes, name: str, mapping: dict):
    df = _read_csv_bytes(data, state.settings.max_upload_rows)
    if len(df) > state.settings.max_upload_rows:
        raise ValueError(f"Too many rows. The limit is {state.settings.max_upload_rows:,}.")
    standard, detected = standardise_columns(df, mapping)
    prepared = prepare_documents(standard)
    return state.engine.index_documents(prepared, name=name, config=state.model_config,
                                        collection_id=uuid.uuid4().hex[:8], detected_columns=detected)


@router.post("/collections/upload", response_model=CollectionInfo)
async def upload_collection(request: Request, file: UploadFile = File(...), name: str = Form(""),
                            columns: str = Form("")):
    state = _state(request)
    limit = state.settings.max_upload_mb * 1024 * 1024
    if state.registry.uploaded_count() >= state.settings.max_uploaded_collections:
        raise HTTPException(409, "Upload limit reached. Remove a collection first.")
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"File is larger than {state.settings.max_upload_mb} MB.")
    try:
        mapping = json.loads(columns) if columns else {}
        label = (name.strip() or (file.filename or "Uploaded collection").rsplit(".", 1)[0])[:60]
        collection = await run_in_threadpool(_build_uploaded, state, data, label, mapping)
    except (ValueError, json.JSONDecodeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    state.registry.add(collection)
    return _info(collection)


@router.delete("/collections/{collection_id}")
def delete_collection(collection_id: str, request: Request):
    state = _state(request)
    if not state.registry.remove(collection_id):
        raise HTTPException(404, "Collection not found, or it is the built-in knowledge base.")
    return {"deleted": collection_id}


# ----------------------------------------------------------------- evaluation
@router.post("/evaluation")
def evaluate(body: EvaluationRequest, request: Request):
    state = _state(request)
    default = state.registry.get("default")
    report = run_evaluation(state.engine, default, state.test_docs, sample_size=body.sample_size)
    state.last_evaluation = report
    return report


@router.get("/evaluation")
def last_evaluation(request: Request):
    state = _state(request)
    if state.last_evaluation is None:
        raise HTTPException(404, "No evaluation has been run yet.")
    return state.last_evaluation
