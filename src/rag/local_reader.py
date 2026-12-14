"""Offline retrieval of source sentences containing a requested measurement or Boolean claim."""
from __future__ import annotations

from functools import lru_cache
from math import log1p
import re

from src.rag.extractive import _DIRECT, _OTHER_CLAUSE, _QUALIFIED, _SENTENCES, _subjects, _terms
from src.rag.quantities import NUMBER, SCALES, UNIT_END, _decimal, _unit
from src.schemas import Answer, Hit


_DERIVED = re.compile(
    r"\b(?:if|would|could|compar\w*|versus|relative|more than|less than|difference|ratio|"
    r"times|fold|factor|combined|together|sum|subtract\w*|divid\w*|multipl\w*|calculat\w*|"
    r"average|growth|increase\w*|decrease\w*|change\w*|fraction|reconcil\w*|percent of)\b", re.I,
)
_RANGE = re.compile(r"\b(?:range|interval|minimum and maximum)\b", re.I)
_BOOL = re.compile(r"^\s*(?:true\s*(?:or|/)\s*false\b[:?,.\s]*|(?:is|are|was|were|do|does|did)\b)", re.I)
_BOOL_PREFIX = re.compile(r"^\s*true\s*(?:or|/)\s*false\b[:?,.\s]*", re.I)
_BOOL_WORDS = re.compile(r"[a-z0-9]+")
_BOOL_SKIP = {"the", "a", "an", "is", "are", "was", "were", "do", "does", "did"}
_NEGATION = re.compile(r"\bnot\b", re.I)
_HEDGE = re.compile(
    r"\b(?:may|might|perhaps|usually|often|sometimes|rarely|never|no|except|only if|unlikely|"
    r"up to|at least|at most|approximately|about|nearly|respectively)\b|[<>≤≥≈~±]", re.I,
)
_RANGE_TERMS = {"range", "interval", "minimum", "maximum"}
_QUALIFIERS = set(
    "annual daily monthly maximum minimum peak nominal rated initial final baseline idle "
    "active actual forecast gross net training inference input output".split()
)
_ALIASES = {
    "consumed": "consumption", "consume": "consumption", "usage": "consumption",
    "released": "release", "emitted": "emission", "emitting": "emission",
    "yearly": "annual", "drawn": "draw", "cooling": "cool", "cooled": "cool",
}


def _canonical(terms: set[str]) -> set[str]:
    return {_ALIASES.get(term, term) for term in terms}


def _blank(unit: str, reason: str) -> Answer:
    return Answer(question_id="", value="is_blank", unit=unit, is_blank=True, evidence="is_blank",
                  answer_text="Unable to answer with confidence based on the provided documents.",
                  explanation=reason)


def _claim(text: str) -> tuple[list[str], int, bool]:
    # Preserve subject/object order and modal verbs. Negation is the only logical transform.
    parts = _BOOL_WORDS.findall(text.casefold())
    return ([word for word in parts if word not in _BOOL_SKIP and word != "not"],
            parts.count("not"), any(word in ("did", "was", "were") for word in parts))


@lru_cache(maxsize=128)
def _measurement_patterns(unit: str):
    same_scale = {name for name in SCALES if SCALES[name] == _unit(unit)} | {unit}
    forms = []
    for name in sorted(same_scale, key=len, reverse=True):
        literal = r"\s+".join(map(re.escape, name.split()))
        forms.append(f"(?i:{literal})" if name.islower() and len(name) > 3 else literal)
    label = "(?:" + "|".join(forms) + ")"
    end = UNIT_END
    if _unit(unit)[0] == "W":
        end += r"(?![\s-]*(?i:h|hours?)\b)"
    start = r"(?<![\w.,/^×*+−-])"
    scalar = re.compile(start + rf"(?P<value>{NUMBER})\s*{label}{end}")
    interval = re.compile(start + rf"(?P<low>{NUMBER})\s*(?:{label})?\s*"
                          rf"(?:\bto\b|\band\b|[–—-])\s*(?P<high>{NUMBER})\s*{label}{end}")
    return scalar, interval


def answer_locally(question: str, hits: list[Hit], texts: dict[str, str], unit_hint: str = "") -> Answer:
    """Read an explicitly supported field or abstain. The pipeline handles ordinary scalar facts first."""
    unit = (unit_hint or "").strip()
    if unit.lower() in ("", "nan", "none"):
        unit = "is_blank"
    if _DERIVED.search(question):
        return _blank(unit, "The question requires a calculation or comparison across measurements.")
    boolean = bool(_BOOL.match(question))
    is_range = bool(_RANGE.search(question))
    if not boolean and (unit == "is_blank" or not _DIRECT.match(question.strip())):
        return _blank(unit, "The requested answer needs an explicit unit or a directly stated claim.")

    required, topics = _subjects(question, unit)
    topics = _canonical(topics)
    if is_range:
        topics -= _RANGE_TERMS
    query_claim, query_negations, past_tense = _claim(_BOOL_PREFIX.sub("", question))
    if boolean:
        if len(query_claim) < 2 or query_negations > 1 or _HEDGE.search(question):
            return _blank(unit, "The question does not specify a simple affirmative or negative claim.")
    elif len(required) + len(topics) < 2:
        return _blank(unit, "Too few subject terms to locate a specific measurement.")

    # IDF is computed over distinct retrieved sentences, before inspecting any numbers.
    sentences = {}
    for hit in hits:
        for line in _SENTENCES.split(texts.get(hit.chunk_id, hit.snippet)):
            quote = line.strip()
            if quote and len(quote) <= 350 and not _OTHER_CLAUSE.search(quote):
                sentences.setdefault((hit.ref_id, quote), _canonical(_terms(quote)))
    weights = {t: log1p((len(sentences) + 1) / (1 + sum(t in s for s in sentences.values()))) for t in sorted(topics)}
    total_weight = sum(weights.values())
    scalar, interval = _measurement_patterns(unit)
    candidates = []
    for (ref, quote), terms in sentences.items():
        score = 1.0
        if boolean:
            words, negatives, was_past = _claim(quote)
            if words != query_claim or was_past != past_tense or negatives > 1 or _HEDGE.search(quote):
                continue
            value = "1" if negatives == query_negations else "0"
        else:
            if not all(name.search(quote) for name in required) or not (topics & _QUALIFIERS).issubset(terms):
                continue
            matched = topics & terms
            if len(matched) + len(required) < 2:
                continue
            score = sum(weights[t] for t in sorted(matched)) / total_weight if total_weight else 1.0
            if score < 0.55:
                continue
            if _DERIVED.search(quote) or _HEDGE.search(quote) or _NEGATION.search(quote):
                continue
            if is_range:
                bounds = list(interval.finditer(quote))
                if len(bounds) != 1:
                    continue
                bounds = bounds[0]
                if not re.search(r"\b(?:between|from|range\w*|interval)\b|[–—-]", quote, re.I):
                    continue
                try:
                    lo = _decimal(bounds.group("low"))
                    hi = _decimal(bounds.group("high"))
                    if lo > hi:
                        continue
                except ValueError:
                    continue
                value = f"({lo:f},{hi:f})"
            else:
                matches = list(scalar.finditer(quote))
                if len(matches) != 1 or _QUALIFIED.search(quote):
                    continue
                match = matches[0]
                # Additional values or model codes invite accidentally reading the
                # right unit from the wrong condition. The query must identify them.
                context = quote[:match.start()] + " " + quote[match.end():]
                extra_numbers = set(re.findall(r"\d+(?:\.\d+)?", context))
                if extra_numbers - set(re.findall(r"\d+(?:\.\d+)?", question)):
                    continue
                value = match.group("value").replace(",", "")
            value = value.replace("−", "-")
        candidates.append((score, value, ref, quote))
    if not candidates:
        return _blank(unit, "The retrieved passages did not establish one unambiguous reading.")
    best, value, ref, quote = max(candidates, key=lambda entry: entry[0])
    for score, other_value, other_ref, _ in candidates:
        if (other_value, other_ref) != (value, ref) and score >= best - 0.12:
            return _blank(unit, "Competing measurements or sources have similar sentence-level evidence.")
    unit_text = "" if unit == "is_blank" else f" {unit}"
    return Answer(question_id="", value=value, unit=unit, answer_text=f"{value}{unit_text}.",
                  citation_ref_ids=[ref], evidence=quote,
                  explanation="The cited sentence states the requested quantity or claim.")
