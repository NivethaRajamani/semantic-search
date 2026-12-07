"""Request / response models for the HTTP API."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from semantic_search.retrieval import Method


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, description="Plain-text query")
    top_k: int = Field(5, ge=1, le=50, description="How many documents to return (requirement 4.7)")
    method: Method = Method.FASTTEXT
    collection_id: str = "default"


class CompareRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(5, ge=1, le=50)
    collection_id: str = "default"


class ResultItem(BaseModel):
    rank: int
    document_id: str
    category: str
    title: str
    content: str
    keywords: str
    score: float
    matched_terms: list[str]


class SearchResponse(BaseModel):
    method: str
    label: str
    results: list[ResultItem]
    query_tokens: list[str]
    message: Optional[str] = None
    elapsed_ms: float


class SearchEnvelope(BaseModel):
    query: str
    top_k: int
    collection_id: str
    result: SearchResponse


class CompareEnvelope(BaseModel):
    query: str
    top_k: int
    collection_id: str
    query_tokens: list[str]
    methods: dict[str, SearchResponse]


class WordsRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=300)


class WordInfo(BaseModel):
    token: str
    word2vec: str
    fasttext: str
    word2vec_known: bool
    fasttext_known: bool
    neighbours: list[dict]


class WordsResponse(BaseModel):
    tokens: list[WordInfo]


class CollectionInfo(BaseModel):
    id: str
    name: str
    size: int
    builtin: bool
    categories: int
    created_at: str
    detected_columns: dict


class EvaluationRequest(BaseModel):
    sample_size: int = Field(300, ge=50, le=2000)
