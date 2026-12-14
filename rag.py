"""A tiny, dependency-free retrieval layer for the Christmas Trivia RAG.

Design choice: retrieval is TF-IDF cosine similarity implemented with the
standard library only. That keeps hosting at $0 (no embedding API, no token
bill) and makes every answer traceable to a specific corpus chunk.

The generation step is deliberately extractive in v1: the app returns the
best-matching passage with its citation instead of asking an LLM to rewrite
it. An LLM rewriter can be added behind the same interface later; the
refusal rule below is what keeps the system honest either way.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

CORPUS_DIR = Path(__file__).parent / "corpus"

# Below this similarity, the system refuses instead of guessing.
# Tuned against eval/questions.jsonl — see eval/run_eval.py.
REFUSAL_THRESHOLD = 0.12

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "did", "do", "does",
    "for", "from", "how", "in", "is", "it", "of", "on", "or", "the", "to",
    "was", "were", "what", "when", "where", "which", "who", "why", "with",
}


@dataclass
class Chunk:
    source: str          # corpus file name, used as the citation
    title: str           # document title (first heading)
    text: str            # the passage itself
    tokens: Counter      # term frequencies


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if t not in STOPWORDS and len(t) > 2]


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        title = path.stem.replace("-", " ").title()
        for line in raw.splitlines():
            if line.startswith("# "):
                title = line[2:].strip()
                break
        # One chunk per paragraph (headings and source lines excluded).
        for para in raw.split("\n\n"):
            para = para.strip()
            if not para or para.startswith("#") or para.startswith("Sources:"):
                continue
            # Title terms are weighted: a question naming the topic should
            # prefer the document about that topic.
            tokens = Counter(tokenize(para)) + Counter(tokenize(title) * 3)
            chunks.append(Chunk(path.name, title, para, tokens))
    return chunks


class Index:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        n = len(chunks)
        df: Counter = Counter()
        for c in chunks:
            df.update(c.tokens.keys())
        self.idf = {t: math.log((n + 1) / (d + 1)) + 1 for t, d in df.items()}
        self.vectors = [self._vector(c.tokens) for c in chunks]

    def _vector(self, tokens: Counter) -> dict[str, float]:
        vec = {t: (1 + math.log(c)) * self.idf.get(t, 1.0)
               for t, c in tokens.items()}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        return {t: v / norm for t, v in vec.items()}

    def search(self, question: str, top_k: int = 3) -> list[tuple[float, Chunk]]:
        q = self._vector(Counter(tokenize(question)))
        scored = []
        for chunk, vec in zip(self.chunks, self.vectors):
            score = sum(q[t] * vec.get(t, 0.0) for t in q)
            scored.append((score, chunk))
        return sorted(scored, key=lambda s: s[0], reverse=True)[:top_k]


def answer(question: str, index: Index | None = None) -> dict:
    """Return an answer dict: text, citations, score, refused flag."""
    index = index or Index(load_corpus())
    results = index.search(question)
    best_score, best = results[0] if results else (0.0, None)
    # Coverage guard: a single shared word ("Santa", "Toronto") must not
    # turn an out-of-scope question into a confident answer. At least half
    # the question's content words must appear in the best passage.
    q_terms = set(tokenize(question))
    coverage = (len(q_terms & set(best.tokens)) / len(q_terms)
                if best is not None and q_terms else 0.0)
    if best is None or best_score < REFUSAL_THRESHOLD or coverage < 0.5:
        return {
            "text": "I don't know — that's not in my Christmas documents. "
                    "Try asking about a tradition's origin, Christmas in "
                    "Canada around 1980, or how countries celebrate.",
            "citations": [],
            "score": round(best_score, 3),
            "refused": True,
        }
    citations = [
        {"source": c.source, "title": c.title, "score": round(s, 3)}
        for s, c in results if s >= REFUSAL_THRESHOLD
    ]
    return {
        "text": best.text,
        "citations": citations,
        "score": round(best_score, 3),
        "refused": False,
    }
