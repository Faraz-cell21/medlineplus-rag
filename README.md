# MedlinePlus RAG

Ask health questions in plain English and get short answers written only from
[MedlinePlus](https://medlineplus.gov) health topics, with a link to every source.
Built to learn Retrieval-Augmented Generation (RAG) end to end.

> General health information, not medical advice. In an emergency, call your
> local emergency number.

## How it works

RAG has two phases. Indexing runs once; answering runs for every question.

```
INDEXING (run once)                         ANSWERING (every question)
MedlinePlus XML                             "What does a high A1C mean?"
  │ download_data  →  data/raw/               │ 1. vector search: 20 candidates (cosine >= MIN_SCORE)
  │ parser         →  topics.jsonl            │ 2. reranker re-scores them (>= RERANK_MIN_SCORE)
  │ chunker        →  chunks.jsonl            │ 3. keep top 5, max 2 per topic
  │ build_index    →  data/chroma/            │ 4. nothing left? reply "couldn't find", no LLM call
  ▼                                           │ 5. LLM answers from numbered sources only
ChromaDB: 3,265 chunks, 384-d vectors         ▼
                                            answer with [1] [2] citations + source links
```

- **Data:** 1,017 English MedlinePlus health topics, split into 3,265 chunks of up to 150 words.
- **Embeddings:** `all-MiniLM-L6-v2` (local, no API key). Each chunk is embedded with its title in front.
- **Vector database:** ChromaDB, stored on disk, cosine similarity.
- **Reranker:** `cross-encoder/ms-marco-MiniLM-L6-v2` (local). It reads the question and each candidate together, which fixes cases vector search ranks badly.
- **LLM:** `openai/gpt-oss-120b` on Groq (free tier). The prompt allows only facts from the sources, requires a citation for each fact and refuses non-health requests.
- **API:** FastAPI. **UI:** Streamlit.

## Setup

Requires Python 3.13.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Put your free Groq API key (from the Groq console) in `.env` as `GROQ_API_KEY`.
Without a key, search still works, but answers are off.

## Build the index

Run once, in this order, from the project root. The first run downloads the
embedding model from Hugging Face.

```bash
python -m scripts.download_data      # newest MedlinePlus XML -> data/raw/
python -m app.ingestion.parser       # English topics, clean text -> data/processed/topics.jsonl
python -m app.ingestion.chunker      # chunks -> data/processed/chunks.jsonl
python -m scripts.build_index        # embed and store in ChromaDB -> data/chroma/
```

Re-running `build_index` rebuilds the index from scratch and removes folders
left over from earlier builds.

## Run the app

Start the API, then the UI, in two terminals from the project root:

```bash
uvicorn app.main:app --reload
streamlit run ui/app.py
```

- UI: http://localhost:8501. Turn on **Show retrieved chunks** in the sidebar to see what the LLM was given, with both scores.
- API docs: http://127.0.0.1:8000/docs, where you can try every endpoint.

| Endpoint | What it does |
|---|---|
| `GET /health` | Status, number of chunks indexed, reranker on/off, whether an LLM key is set |
| `POST /search` | Retrieval only, no LLM. Body: `{"question": "...", "top_k": 5, "use_reranker": true}` |
| `POST /ask` | Full RAG: answer plus the sources it cites. Body: `{"question": "..."}` |

The API loads both models at startup (a few seconds), so the first question is not slow.

## Command line tools

```bash
python -m scripts.ask "What does a high A1C mean?"                   # full answer
python -m scripts.ask "What does a high A1C mean?" --show-prompt     # also print the exact LLM prompt
python -m scripts.search "sudden weakness on one side of the face"   # retrieval only, with scores
python -m scripts.search "sudden weakness on one side of the face" --no-rerank
python -m scripts.eval_retrieval                                     # measure retrieval quality
```

Learning scripts from the early steps: `scripts/inspect_topics.py` (summary length
statistics, used to choose the chunk size) and `scripts/explore_embeddings.py`
(semantic search with plain numpy, no database).

## Settings

All settings live in `.env` (see `.env.example`), with defaults in `app/config.py`.
A shell variable overrides `.env`, for example `TOP_K=3 python -m scripts.search "..."`.

| Setting | Default | After changing it |
|---|---|---|
| `GROQ_API_KEY` | empty | Restart the API |
| `GROQ_MODEL`, `LLM_TEMPERATURE`, `LLM_MAX_TOKENS`, `LLM_REASONING_EFFORT` | `openai/gpt-oss-120b`, `0.2`, `1024`, `low` | Restart the API |
| `TOP_K` | `5` | Restart the API |
| `MIN_SCORE` (vector cutoff, 0 to 1) | `0.35` | Restart the API |
| `MAX_CHUNKS_PER_TOPIC` | `2` | Restart the API |
| `RERANK_ENABLED`, `RERANK_MODEL`, `RERANK_CANDIDATES` | `true`, MiniLM-L6, `20` | Restart the API |
| `RERANK_MIN_SCORE` (raw score, above 0 = likely relevant) | `-8.0` | Restart the API |
| `CHUNK_MAX_WORDS`, `CHUNK_OVERLAP_WORDS` | `150`, `30` | Re-run the chunker and `build_index` |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Re-run `build_index` |
| `CHROMA_COLLECTION` | `medlineplus_topics` | Re-run `build_index` |
| `API_URL` (used by the UI) | `http://127.0.0.1:8000` | Restart the UI |

## Retrieval quality

`scripts/eval_retrieval.py` runs 15 real questions (including vague wording) and
8 off-topic ones (including some full of health words):

| | Vector search only | With reranker |
|---|---|---|
| Correct topic ranked first | 13 / 15 | 14 / 15 |
| Correct topic in top 3 | 14 / 15 | 15 / 15 |
| Off-topic queries blocked (full pipeline) | 7 / 8 | 8 / 8 |

The cutoffs were chosen from these runs. Comments in `app/config.py` explain why.

## Project structure

```
app/
  config.py          All settings (pydantic-settings, reads .env)
  main.py            FastAPI app, loads models at startup
  api/               routes.py (endpoints), schemas.py (request and response shapes)
  ingestion/         parser.py (XML to clean topics), chunker.py (topics to chunks)
  retrieval/         embedder.py, vector_store.py (ChromaDB), reranker.py, retriever.py (two-stage search)
  generation/        prompt.py (rules and sources), llm.py (Groq), rag.py (the full pipeline)
scripts/             download, build, search, ask, evaluation and learning scripts
ui/app.py            Streamlit UI (talks to the API over HTTP only)
data/                raw/, processed/, chroma/ (generated, git-ignored)
```

## Known limitations

- **No drug information.** The data covers health topics only, so questions about specific medicines (for example "side effects of metformin") get "I couldn't find this".
- **No memory.** Each question is answered on its own, so follow-ups like "what about in children?" do not work.
- **The LLM does not always follow every rule.** A code check makes sure emergency advice comes first whenever the answer mentions emergency care, but other rules (short answers, a citation on every sentence) rely on the prompt.
- **Small evaluation set.** 23 questions are enough to tune the cutoffs, but not to prove quality across all topics.
- **English only.** Spanish MedlinePlus topics are skipped.

## Data attribution

Health information comes from [MedlinePlus.gov](https://medlineplus.gov), National
Library of Medicine. This is a learning project and is not affiliated with or
endorsed by the NLM. Any interface built on it should credit MedlinePlus.
