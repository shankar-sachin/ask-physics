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
Index = dict[str, dict[str, float]]  # word -> entry id -> weight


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


def _index(entries: Iterable[tuple[str, list[tuple[float, set[str]]]]]) -> Index:
    """Map each word to the entries that contain it, with the weight of its best field.

    A search then touches only the entries that share a word with the query.
    """
    index: Index = {}
    for entry, fields in entries:
        for weight, tokens in fields:
            for token in tokens:
                weights = index.setdefault(token, {})
                weights[entry] = max(weight, weights.get(entry, 0.0))
    return index


class KeywordRetriever:
    """``Retriever`` over in-memory equations and worked examples."""

    def __init__(
        self, equations: Iterable[Equation], examples: Iterable[WorkedExample] = ()
    ) -> None:
        self._equations = sorted(equations, key=lambda e: e.id)
        self._examples = sorted(examples, key=lambda e: e.id)
        self._eq_index = _index(
            (
                eq.id,
                [
                    (TAG_WEIGHT, _tokens(eq.tags)),
                    (NAME_WEIGHT, tokenize(eq.name)),
                    (DOMAIN_WEIGHT, tokenize(eq.domain)),
                    (VARIABLE_WEIGHT, _tokens(f"{v.name} {v.description}" for v in eq.variables)),
                ],
            )
            for eq in self._equations
        )
        self._eq_names = {eq.id: tokenize(eq.name) for eq in self._equations}
        self._ex_index = _index(
            (ex.id, [(TAG_WEIGHT, _tokens(ex.tags)), (VARIABLE_WEIGHT, tokenize(ex.problem_text))])
            for ex in self._examples
        )

    @staticmethod
    def _scores(query: set[str], index: Index) -> dict[str, float]:
        """The score of every entry that shares a word with the query, by id."""
        totals: dict[str, float] = {}
        for token in query:
            for entry, weight in index.get(token, {}).items():
                totals[entry] = totals.get(entry, 0.0) + weight
        return {entry: total / (TAG_WEIGHT * len(query)) for entry, total in totals.items()}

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

        scores = self._scores(q, self._eq_index)
        order_scores = scores if ordering == q else self._scores(ordering, self._eq_index)
        ranked: list[tuple[float, float, Equation]] = []
        for eq in self._equations:
            if eq.id not in scores:
                continue
            hint = DOMAIN_BOOST if eq.domain in boosted else 0.0
            rank = order_scores[eq.id] + hint + self._bonus(ordering, eq)
            ranked.append((round(rank, 9), min(scores[eq.id] + hint, 1.0), eq))
        ranked.sort(key=lambda r: (-r[0], r[2].domain not in boosted, r[2].id))
        eq_hits = [ScoredEquation(equation=eq, score=score) for _, score, eq in ranked[:k]]

        ex_scores = self._scores(q, self._ex_index)
        ex_hits = [
            ScoredExample(example=ex, score=min(ex_scores[ex.id], 1.0))
            for ex in self._examples
            if ex.id in ex_scores
        ]
        ex_hits.sort(key=lambda h: (-h.score, h.example.id))

        return RetrievalResult(query=query, equations=eq_hits, examples=ex_hits[:k])
