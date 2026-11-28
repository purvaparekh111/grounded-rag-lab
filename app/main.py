from contextlib import asynccontextmanager
import hmac
import os
from pathlib import Path
from typing import Annotated

import httpx
from fastapi import FastAPI, Depends, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator

from .generation import model_answer
from .embeddings import CachedEmbedder
from .retrieval import retrieve
from .store import DocumentStore

SAMPLE_DOCUMENTS = [
    ('indexing', 'Indexing notes', 'example/indexing.md', 'When a document changes, re-chunk and re-embed its current content. Update the indexed version and keep document, section and row metadata. Exclude superseded content from active retrieval. Failed ingestion runs can be retried.'),
    ('approval', 'Workflow approval guide', 'example/workflows.md', 'Before creating a scenario, propose the fields and check for duplicates. Request explicit user approval. Execute the API call only after approval, then verify the result. Corrections return to the validation step.'),
    ('grounding', 'Answering rules', 'example/answering.md', 'Use retrieved source material to support the answer and include source references. If the documents do not contain the requested information, state that the information is missing and ask for clarification. Do not invent an answer.'),
]


class DocumentInput(BaseModel):
    id: str = Field(pattern=r'^[a-z0-9][a-z0-9_-]{0,63}$')
    title: str = Field(min_length=1, max_length=180)
    source: str = Field(min_length=1, max_length=500)
    text: str = Field(min_length=1, max_length=100_000)

    @field_validator('title', 'source', 'text')
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError('Value must not be blank.')
        return value.strip()


class QueryInput(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    top_k: int = Field(default=3, ge=1, le=5)


def create_app(db_path: str | None = None, seed: bool = True, embedder=None) -> FastAPI:
    store = DocumentStore(db_path or os.getenv('RAG_DB_PATH', './data/knowledge.db'))
    if seed:
        existing = {document['id'] for document in store.documents()}
        for sample in SAMPLE_DOCUMENTS:
            if sample[0] not in existing:
                store.put(*sample)

    @asynccontextmanager
    async def lifespan(application):
        if os.getenv('RAG_RETRIEVER') == 'hybrid' and application.state.embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError('Hybrid retrieval requires the semantic extra. Run pip install -e ".[semantic]".') from exc
            model_name = os.getenv('RAG_EMBEDDING_MODEL')
            if not model_name:
                raise RuntimeError('Set RAG_EMBEDDING_MODEL to a local path or a supported SentenceTransformers model.')
            model = SentenceTransformer(model_name)
            application.state.embedder = CachedEmbedder(lambda texts: model.encode(texts, normalize_embeddings=True).tolist())
        yield

    app = FastAPI(title='Grounded RAG Lab', version='0.2.0', lifespan=lifespan, description='Document retrieval with source citations, version-aware updates and an optional LLM. Fictional example data is included.')
    app.state.embedder = CachedEmbedder(embedder) if embedder else None

    def authorize_write(authorization: Annotated[str | None, Header()] = None):
        expected = os.getenv('RAG_WRITE_TOKEN', '')
        if not expected:
            raise HTTPException(503, 'Document writes are disabled. Configure RAG_WRITE_TOKEN to enable them.')
        supplied = authorization.removeprefix('Bearer ') if authorization else ''
        if not authorization or not authorization.startswith('Bearer ') or not hmac.compare_digest(supplied, expected):
            raise HTTPException(401, 'A valid write token is required.', headers={'WWW-Authenticate':'Bearer'})

    @app.get('/', include_in_schema=False)
    def home():
        return FileResponse(Path(__file__).parent / 'web/index.html')

    @app.get('/health')
    def health():
        return {'status':'ok', 'documents':len(store.documents()), 'retriever':'hybrid' if app.state.embedder else 'bm25'}

    @app.get('/documents')
    def documents():
        return {'documents':store.documents()}

    @app.post('/documents', dependencies=[Depends(authorize_write)])
    def put_document(document: DocumentInput):
        return store.put(document.id, document.title, document.source, document.text)

    @app.delete('/documents/{document_id}', dependencies=[Depends(authorize_write)])
    def delete_document(document_id: str):
        if not store.delete(document_id):
            raise HTTPException(404, 'Document not found.')
        return {'deleted':document_id}

    @app.post('/query')
    def query(request: QueryInput):
        matches = retrieve(store.passages(), request.question, request.top_k, app.state.embedder)
        if not matches:
            return {'answer':'The indexed documents do not contain supporting context for this question.', 'sources':[], 'mode':'abstained', 'warnings':[]}
        answer = '\n\n'.join(f'[{index+1}] {match.passage.text}' for index,match in enumerate(matches))
        citation_indices = list(range(1,len(matches)+1))
        mode, warnings = 'extractive', []
        api_key, api_url, model = (os.getenv(name,'') for name in ['LLM_API_KEY','LLM_API_BASE','LLM_MODEL'])
        if api_key and api_url and model:
            try:
                answer, citation_indices = model_answer(request.question, matches, api_url, api_key, model)
                mode = 'generated'
            except (ValueError, KeyError, IndexError, TypeError, httpx.HTTPError):
                warnings.append('Model output could not be used. Returning retrieved excerpts instead.')
        sources = []
        for index in citation_indices:
            match = matches[index-1]
            sources.append({'citation':index, 'document_id':match.passage.document_id, 'title':match.passage.title,
                            'source':match.passage.source, 'version':match.passage.version,
                            'chunk_index':match.passage.chunk_index, 'text':match.passage.text, 'score':match.score})
        return {'answer':answer, 'sources':sources, 'mode':mode, 'warnings':warnings}

    return app


# Uvicorn factory usage keeps database creation inside application initialization.
# Start with: uvicorn app.main:create_app --factory --reload
