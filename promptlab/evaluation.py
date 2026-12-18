"""Automatic measurements for comparing answers.

These are heuristics, not judgements. Accuracy and completeness are only computed when the
user supplies reference facts or required points; otherwise they are None ("not measured").
"""
from __future__ import annotations

import re
from itertools import combinations

CRITERIA = ["Relevance", "Accuracy", "Completeness", "Formatting"]  # manual ratings, 1 to 5

METHODS = {
    "Relevance": "Share of the task's content words that appear in the answer.",
    "Accuracy": "Share of your reference facts found in the answer. Not measured without reference facts.",
    "Completeness": "Share of your required points mentioned in the answer. Not measured without required points.",
    "Format consistency": "How often repeated answers share the same layout (JSON, table, heading, lists, or one or "
                          "several paragraphs). Needs at least two runs.",
}

_STOP = set("a an the and or of to in on at by for with from as is are was were be been do does did what which who how "
            "why when where it its this that these those i you we they your my our their me us can could should would "
            "will may might must not no if than then so about into over one two three sentence sentences word words "
            "explain describe write list give tell please mean means".split())


def _stem(w: str) -> str:
    for suffix in ("ing", "ies", "es", "ed", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            return w[: -len(suffix)]
    return w


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[^\W_]+", text.lower()) if w not in _STOP and len(w) > 1}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"(?<=\d),(?=\d)", "", text.lower().replace("-", " "))).strip()


def contains(text: str, phrase: str) -> bool:
    """Whole-word match. 'a / b' accepts either wording."""
    hay = _norm(text)
    return any(re.search(rf"(?<!\w){re.escape(_norm(p))}(?!\w)", hay) for p in phrase.split("/") if p.strip())


def relevance(task: str, answer: str) -> float | None:
    words = content_words(task)
    return len(words & content_words(answer)) / len(words) if words else None


def coverage(points: list[str], answer: str) -> float | None:
    points = [p for p in points if p.strip()]
    return sum(contains(answer, p) for p in points) / len(points) if points else None


def layout(text: str) -> frozenset[str]:
    """Structural features of an answer."""
    s, found = text.strip(), set()
    if re.match(r"(```(json)?\s*)?\{", s):
        found.add("json")
    if re.search(r"^\|.*\|\s*$", s, re.M):
        found.add("table")
    if re.search(r"^#{1,6} ", s, re.M):
        found.add("heading")
    if re.search(r"^\s*[-*•] ", s, re.M):
        found.add("bullets")
    if re.search(r"^\s*\d+[.)] ", s, re.M):
        found.add("numbered")
    if not found:
        found.add("several paragraphs" if len(re.split(r"\n\s*\n", s)) > 1 else "single paragraph")
    return frozenset(found)


def format_consistency(answers: list[str]) -> float | None:
    pairs = list(combinations([layout(a) for a in answers], 2))
    return sum(a == b for a, b in pairs) / len(pairs) if pairs else None


def word_overlap(answers: list[str]) -> float | None:
    """Mean Jaccard similarity of the answers' words. 1 = same vocabulary, 0 = nothing shared."""
    sets = [set(re.findall(r"\w+", a.lower())) for a in answers]
    pairs = [(a, b) for a, b in combinations(sets, 2) if a | b]
    return sum(len(a & b) / len(a | b) for a, b in pairs) / len(pairs) if pairs else None


def mean(values) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None
