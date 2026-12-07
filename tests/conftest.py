"""Shared fixtures: a tiny synthetic knowledge base, trained once per test session."""
import random
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from semantic_search.config import AppSettings, ModelConfig
from semantic_search.pipeline import train_pipeline

TOPICS = {
    "Billing": ["invoice", "payment", "charge", "card", "refund", "receipt", "billing", "price"],
    "Shipping": ["package", "delivery", "courier", "tracking", "parcel", "address", "shipping", "carrier"],
    "Login": ["password", "account", "login", "reset", "verify", "access", "username", "security"],
}
TINY = ModelConfig(vector_size=20, epochs=5, min_count=1, workers=1, fasttext_bucket=5000)


def make_corpus(path: Path) -> None:
    rng = random.Random(1)
    rows = []
    for cat, words in TOPICS.items():
        for i in range(40):
            body = " ".join(rng.choices(words, k=18)) + " please contact support"
            rows.append({"document_id": f"{cat[:3].upper()}{i:03d}", "category": cat,
                         "title": " ".join(rng.sample(words, 3)).title(), "content": body,
                         "keywords": ", ".join(rng.sample(words, 3))})
    pd.DataFrame(rows).to_csv(path, index=False)


@pytest.fixture(scope="session")
def artifact_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("ss")
    csv = root / "kb.csv"
    make_corpus(csv)
    train_pipeline(csv, root / "artifacts", config=TINY, log=lambda *_: None)
    return root / "artifacts"


@pytest.fixture(scope="session")
def client(artifact_dir):
    app = create_app(AppSettings(artifact_dir=artifact_dir))
    with TestClient(app) as c:
        yield c
