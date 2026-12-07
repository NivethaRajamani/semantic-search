"""FastAPI application: JSON API under /api and the web UI at /.

Run:  uvicorn app.main:app --reload
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from semantic_search.config import BASE_DIR, AppSettings, ModelConfig
from semantic_search.persistence import artifacts_exist
from semantic_search.registry import CollectionRegistry, load_default_engine

from .routes import router

log = logging.getLogger("semantic_search")
WEB_DIR = BASE_DIR / "web"


@dataclass
class AppState:
    settings: AppSettings
    model_config: ModelConfig
    engine: object = None
    registry: CollectionRegistry | None = None
    test_docs: object = None
    metadata: dict = field(default_factory=dict)
    last_evaluation: dict | None = None


def create_app(settings: AppSettings | None = None) -> FastAPI:
    settings = settings or AppSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = AppState(settings=settings, model_config=ModelConfig.from_env())
        if artifacts_exist(settings.artifact_dir):
            log.info("Loading artifacts from %s", settings.artifact_dir)
            engine, default, test_docs, metadata = load_default_engine(settings.artifact_dir, state.model_config)
            state.engine, state.test_docs, state.metadata = engine, test_docs, metadata
            state.registry = CollectionRegistry(default)
        else:
            log.warning("No trained artifacts in %s. Run: python -m scripts.train", settings.artifact_dir)
        app.state.ss = state
        yield

    app = FastAPI(title="Semantic Similarity Search", version="1.0.0", lifespan=lifespan,
                  description="Meaning-based document search with Word2Vec, FastText and a TF-IDF baseline.")
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    return app


app = create_app()
