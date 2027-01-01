"""In-memory keyword and tag retriever: the one retriever that actually works in v0.1.

Scoring is deliberately simple. Each query token earns the weight of the
best field it matches in an equation (tags 3, name 2, domain 2, variable
names and descriptions 1). The sum is normalized by the best possible score
for the query. Small bonuses then sort out equations that match the same
words: one for how much of the equation's own name the query covers, so
"momentum" finds "Momentum" before "Relativistic momentum", and one for the
entry's reviewed confidence, so the well-used basic form comes before a
specialized one. A stated length ("100 m") also counts as the word "distance".
These only order the hits: the score reported with each hit
stays the plain match, because an answer's confidence is computed from it. A
classifier domain hint adds a small boost and breaks ties in favor of hinted
domains. Remaining ties break by id, so ordering is deterministic.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from askphysics.models import (
    Equation,
    RetrievalResult,
    ScoredEquation,
    ScoredExample,
    WorkedExample,
)
from askphysics.retrieval.aliases import alias_words, states_length

TAG_WEIGHT = 3.0
NAME_WEIGHT = 2.0
DOMAIN_WEIGHT = 2.0
VARIABLE_WEIGHT = 1.0
DOMAIN_BOOST = 0.1
NAME_COVERAGE_BOOST = 0.1
# Added per unit of confidence_in_entry above the floor: 0.12 for an entry at 0.98.
CONFIDENCE_BOOST = 1.5
CONFIDENCE_FLOOR = 0.9

STOPWORDS = frozenset(
    """
    a an and are as at be by can could do does for from had has have how i if in into is it its
    long many much of on or so than that the then this to was what when where which while who
    why will with would you your take
    """.split()  # noqa: SIM905 - a word list reads better than 50 quoted strings
)
_WORD = re.compile(r"[a-z][a-z0-9]*")


def stem(word: str) -> str:
    """Strip common English suffixes so "falling", "falls", and "fall" match.

    Crude on purpose: it only has to map query and data words onto the same
    form, not produce real roots.
    """
    if len(word) > 5 and word.endswith("ing"):
        word = word[:-3]
    elif (len(word) > 5 and word.endswith("ed")) or word.endswith("sses"):
        word = word[:-2]
    elif len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "aeiouls":
        word = word[:-1]  # "dropp" -> "drop"
    return word


def tokenize(text: str) -> set[str]:
    """Lowercase, split into words, drop stopwords and one-letter tokens, stem."""
    return {stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS and len(w) > 1}


def _tokens(texts: Iterable[str]) -> set[str]:
    out: set[str] = set()
    for t in texts:
        out |= tokenize(t)
    return out


class KeywordRetriever:
    """``Retriever`` over in-memory equations and worked examples."""

    def __init__(
        self, equations: Iterable[Equation], examples: Iterable[WorkedExample] = ()
    ) -> None:
        self._equations = sorted(equations, key=lambda e: e.id)
        self._examples = sorted(examples, key=lambda e: e.id)
        self._eq_fields = {
            eq.id: [
                (TAG_WEIGHT, _tokens(eq.tags)),
                (NAME_WEIGHT, tokenize(eq.name)),
                (DOMAIN_WEIGHT, tokenize(eq.domain)),
                (VARIABLE_WEIGHT, _tokens(f"{v.name} {v.description}" for v in eq.variables)),
            ]
            for eq in self._equations
        }
        self._eq_names = {eq.id: tokenize(eq.name) for eq in self._equations}
        self._ex_fields = {
            ex.id: [(TAG_WEIGHT, _tokens(ex.tags)), (VARIABLE_WEIGHT, tokenize(ex.problem_text))]
            for ex in self._examples
        }

    @staticmethod
    def _score(query: set[str], fields: list[tuple[float, set[str]]]) -> float:
        if not query:
            return 0.0
        best = max(w for w, _ in fields)
        total = sum(max((w for w, toks in fields if tok in toks), default=0.0) for tok in query)
        return total / (best * len(query))

    def _bonus(self, query: set[str], eq: Equation) -> float:
        """Tie-sorting bonus of an equation that already matched the query."""
        name = self._eq_names[eq.id]
        covered = len(name & query) / len(name) if name else 0.0
        reviewed = max(0.0, eq.confidence_in_entry - CONFIDENCE_FLOOR)
        return NAME_COVERAGE_BOOST * covered + CONFIDENCE_BOOST * reviewed

    def search(
        self, query: str, k: int, *, domains: Sequence[str] | None = None
    ) -> RetrievalResult:
        q = tokenize(f"{query} {' '.join(alias_words(query))}")
        boosted = set(domains or ())
        # A stated length counts as the word "distance" for the order only.
        ordering = q | {"distance"} if states_length(query) else q

        ranked: list[tuple[float, ScoredEquation]] = []
        for eq in self._equations:
            score = self._score(q, self._eq_fields[eq.id])
            if score <= 0:
                continue
            hint = DOMAIN_BOOST if eq.domain in boosted else 0.0
            hit = ScoredEquation(equation=eq, score=min(score + hint, 1.0))
            rank = self._score(ordering, self._eq_fields[eq.id]) + hint + self._bonus(ordering, eq)
            ranked.append((round(rank, 9), hit))
        ranked.sort(key=lambda r: (-r[0], r[1].equation.domain not in boosted, r[1].equation.id))
        eq_hits = [hit for _, hit in ranked[:k]]

        ex_hits = [
            ScoredExample(example=ex, score=min(s, 1.0))
            for ex in self._examples
            if (s := self._score(q, self._ex_fields[ex.id])) > 0
        ]
        ex_hits.sort(key=lambda h: (-h.score, h.example.id))

        return RetrievalResult(query=query, equations=eq_hits, examples=ex_hits[:k])
