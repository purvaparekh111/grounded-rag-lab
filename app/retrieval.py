"""Deterministic lexical retrieval with an optional semantic ranking component."""
from collections import Counter
from dataclasses import dataclass
from math import log, sqrt
import re
from typing import Callable

STOP_WORDS = set("a an the is are was were do does how what when which where why who i you it to of in for on and or with from can be before after your my that this needed happens have has please tell me about should must could would".split())


def tokens(text: str) -> list[str]:
    words = [word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOP_WORDS]
    # Minimal plural normalization shared by documents and questions. This is
    # deliberately not a full lemmatizer; synonyms/verb inflections can miss.
    return [word[:-1] if len(word) > 4 and word.endswith('s') and not word.endswith(('ss', 'us', 'is')) else word for word in words]


def chunk_text(text: str, size: int = 800, overlap: int = 120) -> list[str]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("Chunk size must be positive and overlap must be smaller than size.")
    text = text.strip()
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        next_start = max(start + 1, end - overlap)
        # Start the overlapping chunk at a word boundary.
        while next_start < end and next_start > 0 and not text[next_start - 1].isspace():
            next_start += 1
        start = next_start
    return chunks


@dataclass(frozen=True)
class Passage:
    document_id: str
    title: str
    source: str
    version: int
    chunk_index: int
    text: str


@dataclass(frozen=True)
class Match:
    passage: Passage
    score: float


def cosine(a: list[float], b: list[float]) -> float:
    norm = sqrt(sum(x*x for x in a)) * sqrt(sum(x*x for x in b))
    return sum(x*y for x, y in zip(a, b)) / norm if norm else 0.0


def retrieve(passages: list[Passage], query: str, limit: int = 3,
             embedder: Callable[[list[str]], list[list[float]]] | None = None) -> list[Match]:
    """BM25 by default. Optional sentence embeddings add a semantic component.

    Scores are ranking values, not probabilities or answer-confidence estimates.
    """
    terms = set(tokens(query))
    if not terms or not passages:
        return []
    corpus = [tokens(p.title + " " + p.text) for p in passages]
    counts = [Counter(words) for words in corpus]
    average_length = sum(map(len, corpus)) / len(corpus) or 1
    frequencies = {term: sum(term in count for count in counts) for term in terms}
    raw_scores = []
    for words, count in zip(corpus, counts):
        score = 0.0
        for term in terms:
            frequency = count[term]
            if not frequency:
                continue
            inverse = log(1 + (len(corpus) - frequencies[term] + .5) / (frequencies[term] + .5))
            score += inverse * frequency * 2.5 / (frequency + 1.5 * (.25 + .75 * len(words) / average_length))
        raw_scores.append(score)
    semantic_scores = [0.0] * len(passages)
    if embedder:
        vectors = embedder([query] + [p.title + "\n" + p.text for p in passages])
        if len(vectors) != len(passages) + 1 or not vectors[0] or any(len(v) != len(vectors[0]) for v in vectors):
            raise ValueError("Embedding output does not match the document batch.")
        semantic_scores = [max(0.0, cosine(vectors[0], vector)) for vector in vectors[1:]]
    matches = []
    maximum = max(raw_scores) or 1
    for passage, count, lexical, semantic in zip(passages, counts, raw_scores, semantic_scores):
        if lexical <= 0 and (not embedder or semantic < .5):
            continue
        # One incidental shared word should not answer a multi-topic question.
        # This is a conservative lexical heuristic, not semantic verification.
        overlap = len(terms.intersection(count))
        enough_lexical_context = overlap / len(terms) >= .5 and (len(terms) < 3 or overlap >= 2)
        if not enough_lexical_context and (not embedder or semantic < .8):
            continue
        score = .55 * lexical / maximum + .45 * semantic if embedder else lexical / (lexical + 1)
        matches.append(Match(passage, round(score, 6)))
    return sorted(matches, key=lambda match: (-match.score, match.passage.document_id, match.passage.chunk_index))[:limit]
