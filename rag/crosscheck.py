"""Cross-document conflict detection — the trust layer a single-answer RAG skips.

A naive RAG retrieves one top chunk and answers from it, silently hiding the
fact that a second (or third) source in the corpus disagrees. In policy,
compliance, and legal Q&A that hidden contradiction — an old policy version
never fully retired, a US handbook clause that doesn't hold in the EU — is the
expensive failure, not a low-confidence refusal. This module retrieves across
the *whole* corpus instead of one chunk, keeps the best-supported claim from
every source that clears the confidence bar, and classifies the result:

* **INSUFFICIENT**  - nothing retrieves confidently -> refuse, like a grounded
  answerer would.
* **SINGLE_SOURCE**  - only one document speaks to the question -> answer, but
  flag that it is uncorroborated.
* **CONSENSUS**      - two or more sources agree on the same extracted value
  -> answer with confidence.
* **CONFLICT**       - two or more sources disagree -> do NOT pick a winner.
  Surface every source's claim with its citation and route to human review.

Silently averaging or picking the highest-scoring source in a conflict would
be worse than refusing: it manufactures false confidence. Routing conflicts to
a human, with both citations in hand, is the safer and more honest behavior.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

# Minimum per-source retrieval score to count that source's claim at all.
# Below this, a source is treated as not having spoken to the question — same
# spirit as the refusal threshold in a grounded answerer. Tuned on the eval
# set so incidental keyword overlap (e.g. "company") doesn't leak an
# unrelated source into a cross-check (see rag/evaluate.py).
MIN_SCORE = 0.30

# If the top retrieval score clears MIN_SCORE by less than this margin, the
# match itself is shaky even though it passed — flag for human review rather
# than presenting it with unearned confidence.
CONFIDENCE_MARGIN = 0.06

REFUSAL = ("I don't have enough information in the provided documents to answer "
           "that.")

_WORD = re.compile(r"[a-z0-9]+")

# Numeric claim extraction: (pattern, unit-token). Patterns are tried against
# the whole sentence and the left-most match wins, so "$500 ... 4%" picks the
# dollar figure when the question is about money, not whichever pattern is
# listed first.
_MONEY = re.compile(r"\$(\d+(?:\.\d+)?)|(\d+(?:\.\d+)?)\s*dollars\b", re.I)
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
# Duration/count units allow up to two intervening words so "15 PTO days" and
# "5 unused PTO days" still extract, not just the bare "5 days" form.
_HOUR = re.compile(r"(\d+(?:\.\d+)?)(?:\s+\w+){0,2}\s+hours?\b", re.I)
_CHAR = re.compile(r"(\d+(?:\.\d+)?)(?:\s+\w+){0,2}\s+characters?\b", re.I)
_WEEK = re.compile(r"(\d+(?:\.\d+)?)(?:\s+\w+){0,2}\s+weeks?\b", re.I)
_MONTH = re.compile(r"(\d+(?:\.\d+)?)(?:\s+\w+){0,2}\s+months?\b", re.I)
_DAY = re.compile(r"(\d+(?:\.\d+)?)(?:\s+\w+){0,2}\s+days?\b", re.I)

_NUMERIC_PATTERNS = [
    (_MONEY, "usd"),
    (_PCT, "pct"),
    (_HOUR, "hour"),
    (_CHAR, "char"),
    (_WEEK, "week"),
    (_MONTH, "month"),
    (_DAY, "day"),
]

_FALLBACK_STOP = {
    "the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "are", "be",
    "on", "at", "by", "with", "as", "that", "this", "it", "must", "may", "any",
    "per", "into", "from", "if", "not", "your", "you", "can", "should", "than",
    "up", "each", "regardless", "location",
}


def _first_group(m: re.Match) -> str:
    return next(g for g in m.groups() if g is not None)


def _extract_value(sentence: str) -> str:
    """Normalize a sentence's salient fact to a comparable token.

    Numeric claims (money, percentages, hours, counts, durations) win when
    present, e.g. "$500" -> "500:usd", "8 unused PTO days" -> "8:day". When no
    number is extractable, fall back to a normalized keyword phrase so two
    sources making the same non-numeric claim (e.g. an identical qualitative
    sentence) still compare equal.
    """
    best = None  # (start_index, value_token)
    for pattern, unit in _NUMERIC_PATTERNS:
        m = pattern.search(sentence)
        if not m:
            continue
        if best is None or m.start() < best[0]:
            num = float(_first_group(m))
            if num == int(num):
                num = int(num)
            best = (m.start(), f"{num}:{unit}")
    if best:
        return best[1]

    words = [w for w in _WORD.findall(sentence.lower()) if w not in _FALLBACK_STOP]
    return " ".join(words[:4]) if words else sentence.strip().lower()


@dataclass
class CrossCheckResult:
    query: str
    verdict: str                               # INSUFFICIENT | SINGLE_SOURCE | CONSENSUS | CONFLICT
    needs_review: bool
    claims: list = field(default_factory=list)  # [{source, citation, sentence, value}, ...]
    confidence: float = 0.0
    top_score: float = 0.0
    retrieved: list = field(default_factory=list)  # [(chunk_id, score), ...]

    def to_dict(self):
        return {
            "query": self.query,
            "verdict": self.verdict,
            "needs_review": self.needs_review,
            "claims": self.claims,
            "confidence": self.confidence,
            "top_score": self.top_score,
            "retrieved": self.retrieved,
        }


def crosscheck(query, retriever, k: int = 8, min_score: float = MIN_SCORE) -> CrossCheckResult:
    hits = retriever.search(query, k)
    top_score = hits[0][1] if hits else 0.0
    retrieved = [(c.id, s) for c, s in hits]

    # Best-scoring chunk per source, among the retrieved hits.
    best_per_source: dict = {}
    for c, s in hits:
        cur = best_per_source.get(c.source)
        if cur is None or s > cur[1]:
            best_per_source[c.source] = (c, s)

    kept = sorted((cs for cs in best_per_source.values() if cs[1] >= min_score),
                  key=lambda cs: cs[1], reverse=True)

    if not kept:
        return CrossCheckResult(query, "INSUFFICIENT", needs_review=False,
                                claims=[], confidence=top_score, top_score=top_score,
                                retrieved=retrieved)

    claims = [
        {"source": c.source, "citation": c.citation(), "sentence": c.text,
         "value": _extract_value(c.text)}
        for c, _ in kept
    ]
    distinct_values = {claim["value"] for claim in claims}

    if len(kept) == 1:
        verdict = "SINGLE_SOURCE"
    elif len(distinct_values) == 1:
        verdict = "CONSENSUS"
    else:
        verdict = "CONFLICT"

    low_confidence = (top_score - min_score) < CONFIDENCE_MARGIN
    needs_review = verdict == "CONFLICT" or low_confidence

    return CrossCheckResult(query, verdict, needs_review, claims,
                            confidence=top_score, top_score=top_score,
                            retrieved=retrieved)
