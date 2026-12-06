"""Loading, validating, cleaning and splitting document collections."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import REQUIRED_COLUMNS, TEXT_COLUMNS, ModelConfig
from .preprocessing import clean_text, tokenize_text


def load_csv(source) -> pd.DataFrame:
    return pd.read_csv(source)


def prepare_documents(df: pd.DataFrame) -> pd.DataFrame:
    """Notebook 'Data Preparation' + 'Combine text columns' + cleaning + tokenising."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df.copy()
    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("").astype(str).str.strip()

    df = df.drop_duplicates().copy()
    df = df.drop_duplicates(subset=["document_id"]).copy()
    df = df.reset_index(drop=True)

    df["document_text"] = (df["title"] + " " + df["content"] + " " + df["keywords"]).str.replace(
        r"\s+", " ", regex=True
    ).str.strip()
    df["cleaned_text"] = df["document_text"].apply(clean_text)
    df["tokens"] = df["cleaned_text"].apply(tokenize_text)
    return df


def split_documents(df: pd.DataFrame, config: ModelConfig):
    """80/20 split stratified by category (notebook: random_state=42)."""
    train_df, test_df = train_test_split(
        df, test_size=config.test_size, random_state=config.seed, stratify=df["category"]
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Requirement 4.6 (generalisation): accept *other* text collections.
# --------------------------------------------------------------------------
_CANDIDATES = {
    "content": ["content", "text", "body", "description", "document", "review", "answer", "abstract"],
    "title": ["title", "name", "subject", "headline", "question"],
    "document_id": ["document_id", "doc_id", "id", "uuid"],
    "category": ["category", "label", "topic", "type", "class", "genre"],
    "keywords": ["keywords", "tags", "keyword"],
}


def standardise_columns(df: pd.DataFrame, mapping: dict | None = None):
    """Map an arbitrary CSV onto the five standard columns.

    Only a text column is mandatory. Returns ``(standard_df, detected_mapping)``.
    """
    mapping = dict(mapping or {})
    lookup = {str(c).strip().lower(): c for c in df.columns}
    detected = {}

    for target, names in _CANDIDATES.items():
        if target in mapping and mapping[target] in df.columns:
            detected[target] = mapping[target]
            continue
        detected[target] = next((lookup[n] for n in names if n in lookup), None)

    if detected["content"] is None:
        text_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) in ("str", "string")]
        if not text_cols:
            raise ValueError("No text column found. Add a column such as 'content' or 'text'.")
        detected["content"] = max(text_cols, key=lambda c: df[c].astype(str).str.len().mean())

    out = pd.DataFrame()
    out["content"] = df[detected["content"]]
    out["title"] = df[detected["title"]] if detected["title"] else ""
    out["category"] = df[detected["category"]] if detected["category"] else "Uncategorised"
    out["keywords"] = df[detected["keywords"]] if detected["keywords"] else ""
    if detected["document_id"]:
        out["document_id"] = df[detected["document_id"]].astype(str)
    else:
        out["document_id"] = [f"DOC{i + 1:06d}" for i in range(len(df))]

    out = out[REQUIRED_COLUMNS]
    out = out[out["content"].fillna("").astype(str).str.strip() != ""]
    if out.empty:
        raise ValueError("The text column is empty.")
    return out.reset_index(drop=True), {k: v for k, v in detected.items() if v is not None}
