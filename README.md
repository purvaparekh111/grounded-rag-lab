# Grounded RAG Lab

A runnable document Q&A project by **Purvaa Parekh**, built around a simple rule: an answer should come with the context that supports it.

The default mode runs without API keys or model downloads. It retrieves document passages using BM25 and returns those passages with source references. Optional sentence embeddings add a semantic ranking component, and an optional OpenAI-compatible model adapter can generate answers from the retrieved passages.

This is a new, standalone portfolio demonstration using fictional example documents. It contains no employer or client source code.

## Run locally

Python 3.10 or later is required.

```sh
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
uvicorn app.main:create_app --factory --reload
```

Open `http://127.0.0.1:8000` for the interactive UI, or `/docs` for the API explorer. Three fictional documents are seeded on first run.

```sh
curl -X POST http://127.0.0.1:8000/query \
  -H 'Content-Type: application/json' \
  -d '{"question":"What approval is required before creating a scenario?","top_k":3}'
```

## What is implemented

- Chunking with overlap and document/source metadata
- Persistent SQLite storage with content deduplication and version-aware replacement
- BM25 retrieval, with optional sentence-embedding ranking
- Source references containing document ID, version, source and chunk index
- Conservative query-term coverage gate, with simple plural normalization; this is not a semantic answerability classifier
- Optional model generation with citation-index validation and an extractive fallback
- Bearer-token protection for document writes
- A browser UI, API documentation, Dockerfile and CI workflow

## Architecture

```mermaid
flowchart TD
    D[Document text] --> C[Chunk and version]
    C --> S[SQLite document store]
    Q[Question] --> R[Retrieve context]
    S --> R
    R --> A[Excerpts or optional generation]
    A --> O[Answer with source references]
```

## Add or update a document

Document writes are disabled until you configure `RAG_WRITE_TOKEN`. Generate a token, put it in your local environment or `.env`, and restart the app. Keep `.env` out of Git.

```sh
python -c 'import secrets; print(secrets.token_urlsafe(32))'
# Copy .env.example to .env and fill RAG_WRITE_TOKEN with the generated value.
uvicorn app.main:create_app --factory --reload --env-file .env
```

Send `POST /documents` with `Authorization: Bearer <your write token>` and a JSON body containing `id`, `title`, `source` and `text`. Reusing the same ID replaces its current chunks and increments the version when its content or metadata changes. Identical content does not create a new version.

## Optional semantic retrieval

```sh
python -m pip install -e '.[semantic]'
```

Set `RAG_RETRIEVER=hybrid` and `RAG_EMBEDDING_MODEL` to a local SentenceTransformers model path or a compatible model identifier. A remote identifier downloads model weights on first use. The default offline mode does not download anything. A bounded process-local LRU cache reuses embeddings for unchanged text. Updated content has a new cache key. The cache is lost on restart; a larger deployment should persist embeddings with versioned document metadata.

## Optional model generation

Set `LLM_API_BASE`, `LLM_API_KEY` and `LLM_MODEL` for your chosen OpenAI-compatible provider. The API base is the provider root without `/chat/completions`. Use a model that supports JSON-object responses. Without all three settings, the API stays in extractive mode.

The adapter checks that the model’s citation numbers refer to the supplied passages. This is a structural check, not proof that every generated statement is semantically supported. Provider errors or invalid citation output return retrieved excerpts instead.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Readiness, document count and retrieval mode |
| `GET /documents` | Indexed document metadata |
| `POST /documents` | Add/update a document; write token required |
| `DELETE /documents/{id}` | Delete a document and its chunks; write token required |
| `POST /query` | Retrieve context and return source-cited output |

## Evaluation

Run `python -m app.eval --output eval/current-bm25.json`. The committed 30 hand-authored development cases use three fictional documents: 20 answerable and 10 unanswerable. These fixtures informed the fix; they are not a held-out benchmark.

| Metric | Original baseline | Updated BM25 |
| --- | ---: | ---: |
| Document recall at 3 (20 answerable) | 95% | 95% |
| MRR at 3 (20 answerable) | 0.95 | 0.95 |
| Abstention on 10 unanswerable cases | 50% | 100% |
| False abstention on answerable cases | 5% | 5% |
| Answerability decisions (30 cases) | 80% | 96.7% |

Full case results: [baseline](eval/baseline-bm25.json), [current](eval/current-bm25.json). One known failure remains: “How is the execution result verified?” is answerable but the lexical gate abstains. Results measure retrieval/abstention, not the semantic correctness of generated answers. Hybrid evaluation has **not** been run: no model weights were downloaded. To run it with your own local weights: `python -m app.eval --mode hybrid --model /path/to/local-model --output eval/hybrid.json`.

## Limitations

- Default answers are retrieved passages joined together, not LLM-generated prose.
- Keyword overlap and simple plural normalization can miss paraphrases or admit irrelevant passages; no universal answerability guarantee.
- Citation indices validate membership in retrieved passages, not claim-level support.
- The optional embedding cache is process-local and bounded, not a distributed vector index.
- This small authored evaluation is development evidence; broader unseen data and human review are needed before production use.

## Tests

```sh
python -m unittest discover -s tests -v
```

Tests cover retrieval relevance, unknown questions, document replacement, deduplication, chunk bounds, source metadata, write authorization, input validation and model citation checks. The model adapter tests use a mocked HTTP transport; they do not make paid provider calls or download model weights.

## Docker

```sh
docker build -t grounded-rag-lab .
docker run --rm -p 127.0.0.1:8000:8000 grounded-rag-lab
```

Bind a persistent volume at `/app/data` if you want to retain indexed documents between container runs.

## Example response

For the scenario-approval request above, default mode returns `mode: "extractive"` and a source with `document_id: "approval"`, `version: 1`, `chunk_index: 0`. The answer contains the retrieved approval passage. Unknown questions return `mode: "abstained"` and an empty sources list.

## Design decisions

- Re-indexing replaces superseded chunks transactionally, so current retrieval does not mix versions.
- Invalid model citations fall back to source excerpts. This preserves traceability without claiming semantic verification.
- Writes stay disabled until a token is configured; the read-only sample can run without keys.
- Tests mock provider HTTP calls. The factory startup command is also exercised with a real local Uvicorn process.

## Author

**Purvaa Parekh** — AI Engineer working on RAG and agentic workflows.

[Portfolio](https://purvaa-parekh-portfolio.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/purvaparekh-342022350/) · [Email](mailto:Purva.parekh111@gmail.com)
