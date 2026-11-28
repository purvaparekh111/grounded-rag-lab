"""SQLite document lifecycle: deduplication, versions and current chunks."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sqlite3
from .retrieval import Passage, chunk_text


class DocumentStore:
    def __init__(self, path: str):
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, source TEXT NOT NULL,
                    content_hash TEXT NOT NULL, version INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL, text TEXT NOT NULL,
                    PRIMARY KEY(document_id, chunk_index)
                );
            """)

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def put(self, document_id: str, title: str, source: str, text: str) -> dict:
        text = text.strip()
        if not text:
            raise ValueError("Document content must not be blank.")
        digest = sha256((title + "\0" + source + "\0" + text).encode()).hexdigest()
        pieces = chunk_text(text)
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = conn.execute("SELECT * FROM documents WHERE id=?", (document_id,)).fetchone()
            if existing and existing['content_hash'] == digest:
                return {"id": document_id, "version": existing['version'], "changed": False, "chunks": len(pieces)}
            version = existing['version'] + 1 if existing else 1
            conn.execute("INSERT INTO documents VALUES (?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET title=excluded.title, source=excluded.source, content_hash=excluded.content_hash, version=excluded.version", (document_id, title, source, digest, version))
            conn.execute("DELETE FROM chunks WHERE document_id=?", (document_id,))
            conn.executemany("INSERT INTO chunks VALUES (?,?,?)", [(document_id, index, piece) for index, piece in enumerate(pieces)])
        return {"id": document_id, "version": version, "changed": True, "chunks": len(pieces)}

    def documents(self) -> list[dict]:
        with self.connection() as conn:
            return [dict(row) for row in conn.execute("SELECT d.id,d.title,d.source,d.version,COUNT(c.chunk_index) AS chunks FROM documents d JOIN chunks c ON c.document_id=d.id GROUP BY d.id ORDER BY d.id")]

    def passages(self) -> list[Passage]:
        with self.connection() as conn:
            return [Passage(**dict(row)) for row in conn.execute("SELECT d.id AS document_id,d.title,d.source,d.version,c.chunk_index,c.text FROM chunks c JOIN documents d ON d.id=c.document_id ORDER BY d.id,c.chunk_index")]

    def delete(self, document_id: str) -> bool:
        with self.connection() as conn:
            return conn.execute("DELETE FROM documents WHERE id=?", (document_id,)).rowcount > 0
