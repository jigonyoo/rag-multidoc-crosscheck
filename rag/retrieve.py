"""Retrievers. Two interchangeable backends, one interface:

    retriever.fit(chunks)
    retriever.search(query, k) -> [(Chunk, score in 0..1), ...]

* ``LexicalRetriever``  - TF-IDF cosine, pure standard library. Runs anywhere
  with zero dependencies or network, so the whole pipeline (and its evaluation)
  is reproducible offline. Good default for demos and for keyword-heavy corpora.
* ``EmbeddingRetriever`` - OpenAI embeddings + cosine. The production path for
  semantic recall (handles paraphrases the lexical index misses). Needs a key.
  Swap in a persistent vector store (Chroma/pgvector) behind the same interface
  when the corpus outgrows in-memory search.

Retrieval quality is where RAG systems live or die, so it is isolated behind
this interface and measured by ``rag/evaluate.py``.
"""
from __future__ import annotations

import math
import re
from collections import Counter

from .chunk import Chunk

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = {
    "the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "are", "be",
    "on", "at", "by", "with", "as", "that", "this", "it", "must", "may", "any",
    "per", "into", "from", "if", "not", "your", "you", "can", "should", "than",
}


def _stem(w: str) -> str:
    """Very light stemmer: plurals/verb endings so 'carried' ~ 'carry',
    'expenses' ~ 'expense', 'days' ~ 'day'. Not linguistically perfect — just
    enough to blunt the sparsity of a tiny lexical index."""
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)]
            break
    if w.endswith("i"):
        w = w[:-1] + "y"
    return w


def _tokens(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class LexicalRetriever:
    """TF-IDF cosine retriever (standard library only)."""

    def __init__(self):
        self.chunks: list[Chunk] = []
        self._idf: dict[str, float] = {}
        self._vecs: list[dict[str, float]] = []

    def fit(self, chunks: list[Chunk]):
        self.chunks = list(chunks)
        n = len(chunks)
        df: Counter = Counter()
        toks_per_doc = []
        for c in chunks:
            toks = _tokens(c.text)
            toks_per_doc.append(toks)
            for t in set(toks):
                df[t] += 1
        self._idf = {t: math.log((n + 1) / (dfi + 1)) + 1.0 for t, dfi in df.items()}
        self._vecs = [self._vectorize(toks) for toks in toks_per_doc]
        return self

    def _vectorize(self, toks: list[str]) -> dict[str, float]:
        if not toks:
            return {}
        tf = Counter(toks)
        vec = {t: (tf[t] / len(toks)) * self._idf.get(t, math.log(1) + 1.0) for t in tf}
        norm = math.sqrt(sum(w * w for w in vec.values())) or 1.0
        return {t: w / norm for t, w in vec.items()}

    def search(self, query: str, k: int = 3):
        q = self._vectorize(_tokens(query))
        scored = []
        for c, v in zip(self.chunks, self._vecs):
            score = sum(q.get(t, 0.0) * w for t, w in v.items())
            scored.append((c, round(score, 4)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


class EmbeddingRetriever:
    """OpenAI-embedding cosine retriever (production path). Needs OPENAI_API_KEY."""

    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self.chunks: list[Chunk] = []
        self._emb: list[list[float]] = []

    def _embed(self, texts: list[str]) -> list[list[float]]:
        from openai import OpenAI  # lazy: offline path never imports this

        client = OpenAI()
        resp = client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]

    def fit(self, chunks: list[Chunk]):
        self.chunks = list(chunks)
        self._emb = self._embed([c.text for c in chunks])
        return self

    def search(self, query: str, k: int = 3):
        qv = self._embed([query])[0]
        scored = [(c, round(_cosine(qv, e), 4)) for c, e in zip(self.chunks, self._emb)]
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)
