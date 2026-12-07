# Semantic Similarity Search System

Meaning-based document search for the Nexora AI *NLP Engineer* assessment (Ref NX-NLP-2026-017).
A query is matched to documents by **vector similarity** (Word2Vec and FastText, cosine similarity),
and compared against a **TF-IDF keyword baseline**. A FastAPI back end serves a small web app.

The model is the one from `Semantic_Similarity.ipynb`: same preprocessing, same hyperparameters, same
train/test split. It has been split into modules, saved to disk, and wrapped in an API and UI.

---

## 1. Quick start

```bash
# 1. environment (Python 3.10+)
python -m venv .venv
.venv\Scripts\activate            # Windows      |  source .venv/bin/activate   (macOS / Linux)
pip install -r requirements.txt

# 2. put the dataset here:  data/knowledge_base_improved_1.csv

# 3. train once (saves everything to ./artifacts)
python -m scripts.train

# 4. optional: print retrieval metrics on held-out articles
python -m scripts.evaluate --queries 1000

# 5. start the web app, then open http://127.0.0.1:8000
uvicorn app.main:app --reload
```

Interactive API docs: <http://127.0.0.1:8000/docs>

**Notes**
- NLTK stop-words download automatically on first run (needs internet once).
- Training uses the notebook's settings (`workers=4`). Expect several minutes on the full 50,000 documents.
- FastText keeps gensim's default of 2,000,000 character n-gram buckets, so `artifacts/fasttext.wv.vectors_ngrams.npy`
  is about **1.2 GB** and training needs roughly 3 GB of free RAM. The app memory-maps it, so serving needs far less.
  To shrink it, set `SS_FASTTEXT_BUCKET=500000` before training. That changes the model, so only do it if you must.
- Quick smoke test on a small sample: `python -m scripts.train --sample 5000`.

## 2. Project layout

```
semantic-search/
├── semantic_search/          # the NLP package (no web code)
│   ├── config.py             # all hyperparameters (copied from the notebook) and app limits
│   ├── preprocessing.py      # clean_text, tokenize_text, preprocess  (req 4.1)
│   ├── data_loader.py        # load, validate, clean, split; CSV column auto-mapping (req 4.6)
│   ├── embeddings.py         # Word2Vec, FastText, TF-IDF, document vectors (req 4.2, 4.3, 4.5)
│   ├── retrieval.py          # cosine ranking, top-k, matched words (req 4.4, 4.7)
│   ├── evaluation.py         # held-out metrics, typo robustness test (criteria 6.1-6.3)
│   ├── persistence.py        # save / load trained artifacts
│   ├── pipeline.py           # the notebook as one training function
│   └── registry.py           # default + uploaded collections
├── app/                      # FastAPI: main.py (app factory), routes.py, schemas.py
├── web/                      # index.html + static/style.css, app.js  (served by FastAPI)
├── scripts/                  # train.py, evaluate.py (command line)
├── tests/                    # pytest suite (runs in seconds, no dataset needed)
├── data/                     # put the CSV here
└── artifacts/                # generated: models, vectors, metadata (git-ignored)
```

Run the tests with `python -m pytest -q`.

## 3. How the brief is covered

| Req | What the brief asks | Where it lives |
|---|---|---|
| 4.1 | Same cleaning for query and documents | `preprocessing.preprocess` is used for both; stop-words removed, negations (`no`, `not`, `cannot`, `without`, …) kept |
| 4.2 | Dense vectors from Word2Vec | Skip-gram, 150 dimensions, window 5; a document vector is the mean of its word vectors (`embeddings.py`) |
| 4.3 | Words not seen in training | FastText (character n-grams 2-5). The **Unseen words** tab shows Word2Vec failing and FastText recovering |
| 4.4 | Cosine similarity, ranked output | `retrieval.SearchEngine.search`; rows are unit-normalised so a dot product equals cosine |
| 4.5 | Baseline comparison with TF-IDF | `Compare all` view and `/api/compare`; TF-IDF uses unigrams + bigrams, sublinear tf |
| 4.6 | Works on other collections | **Collections** tab / `POST /api/collections/upload` accepts any CSV with a text column. For another subject, retrain: `python -m scripts.train --data other.csv` |
| 4.7 | User sets number of results | Slider in the UI, `top_k` (1-50) in the API |
| 6.1 | Retrieval quality | **Evaluation** tab / `scripts.evaluate`: Precision@k, Hit@k, MRR on held-out titles |
| 6.2 | Robustness | Same evaluation repeated with typos injected into queries; empty-query and no-vector cases return a clear message |
| 6.3 | Generalisation | Evaluation queries come from the 20 % test split: not used to train, not in the index |
| 6.4 / 6.5 | Clarity, code quality | Modules above, type hints, docstrings, tests |

## 4. API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | readiness, index size, vocabulary sizes |
| POST | `/api/search` | `{query, top_k, method: word2vec\|fasttext\|tfidf, collection_id}` |
| POST | `/api/compare` | same query through all three methods |
| POST | `/api/words` | per-word vocabulary status and FastText neighbours |
| GET | `/api/collections` | list collections |
| POST | `/api/collections/upload` | multipart CSV upload (limits: 20 MB, 60,000 rows, 5 collections) |
| DELETE | `/api/collections/{id}` | remove an uploaded collection |
| POST / GET | `/api/evaluation` | run / fetch the evaluation report |

Every result carries `score` (cosine similarity) and `matched_terms` (words shared with the query).
The UI underlines those words; a result with none is shown as "found by meaning".

```bash
curl -X POST http://127.0.0.1:8000/api/search -H "Content-Type: application/json" \
     -d '{"query": "I forgot my password", "top_k": 3, "method": "fasttext"}'
```

## 5. What is unchanged from the notebook, and what is not

**Unchanged:** cleaning and tokenising, stop-word list, every Word2Vec / FastText / TF-IDF setting, the
80/20 stratified split (`random_state=42`), mean-vector document representation, and searching the training
split only (the notebook indexes `train_df`; the 20 % test split is kept for evaluation).

**Changed or added (all outside the model itself):**
1. Only word vectors are saved, not full gensim models (they are not needed for search).
2. Results with a score of 0 or below are dropped. The notebook's `argsort` would otherwise return arbitrary
   zero-score documents when TF-IDF finds no shared word.
3. "In vocabulary" is checked with `key_to_index`. In gensim 4, `word in fasttext.wv` is always `True`, which
   hides which words are truly unseen.
4. Added: evaluation (the notebook's *Model Evaluations* section was empty), uploads, API and UI.

gensim trains with several threads, so a retrained model will differ slightly from the Colab run.

## 6. Known limitations

- **Domain-specific vectors.** Embeddings learn from the support knowledge base. Uploading text about another
  subject works mechanically but ranks poorly until you retrain on it.
- **Mean pooling.** Averaging word vectors blurs word order, and negations are kept as ordinary words, so a query
  dominated by "not" or "cannot" can drift. TF-IDF can win on queries that reuse an article's own wording.
- **Category-based relevance.** The evaluation treats "same category" as relevant. It is automatic and repeatable, but
  coarse. For a stronger test, write paraphrase queries by hand with no shared words and judge them manually.
- **In-memory uploads.** Uploaded collections disappear when the server restarts.

## 7. Submission checklist (brief section 7)

- [x] Source code: this repository
- [x] README: this file
- [ ] Report: method, choices, evaluation table from the **Evaluation** tab, limitations (section 6)
- [ ] Output screenshots: compare view, FastText view, Unseen words, Evaluation
- [ ] Explanation video: (a) approach and choices, (b) preprocessing to ranking, (c) one query end to end

## 8. Libraries used

Python, pandas, NumPy, SciPy, scikit-learn (TF-IDF, cosine, split), gensim (Word2Vec, FastText), NLTK (stop-words),
joblib, FastAPI, Uvicorn, python-multipart, pytest, httpx.
