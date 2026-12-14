"""Resolve direct measurements from a single unambiguous quotation."""
from __future__ import annotations

import re
from decimal import Decimal, localcontext
from functools import lru_cache

from src.rag.quantities import NUMBER, SCALES, STOP_WORDS, UNIT_END, _decimal, _unit
from src.schemas import Answer, Hit

_DIRECT = re.compile(r"^(?:what\b|how (?:many|much)\b)", re.I)
_COMPLEX = re.compile(
    r"\b(?:if|would|ratio|range|difference|combined|sum|convert(?:ed)?|calculate\w*|"
    r"comparison|compare\w*|versus|times|reconcile\w*|average|increase\w*|decrease\w*|"
    r"change\w*|percent of|fraction|true|false|between|minus|multipl\w*|divid\w*)\b", re.I,
)
_QUALIFIED = re.compile(
    r"\b(?:not|never|no|rather than|up to|at (?:most|least)|(?:less|more) than|"
    r"nearly|approximately|about|estimated to|might|could|between|respectively)\b|"
    r"n['’]t\b|[<>≤≥≈~±]|\d\s*[–—-]\s*\d", re.I,
)
_MEASUREMENT = re.compile(
    r"(?:\b(?:is|are|was|were|of|at|reach(?:es|ed)|equals?|total(?:ed|led|s)|used|consumed|"
    r"reported|produced|measured|recorded|released|absorbed|delivered|requires?|required|"
    r"held|contained|emitted|lasted|drew|draws|amounted)(?:\s+(?:at|as|to|be))?|[=:])\s*$", re.I,
)
_OTHER_CLAUSE = re.compile(r"\b(?:but|whereas|while|versus|compared|unlike|instead)\b|[;]", re.I)
_SKIP = STOP_WORDS | set("who during as quantity amount measurement measured recorded register "
                         "registered listed specified determine expressed units unit".split())
_QUALIFIERS = set("annual daily monthly maximum minimum average peak rated nominal mean median idle "
                  "net gross total input output active initial final baseline".split())
_WORD = re.compile(r"[a-z0-9]+")
_IDENTIFIER = re.compile(r'\b[A-Za-z0-9]+(?:[-.][A-Za-z0-9]+)*\b')
_SENTENCES = re.compile(r"(?<=[.!?])\s+|[\r\n]+|\[\.\.\.(?:preceding|following) context\.\.\.\]")
_NUMERIC = re.compile(r"(?<![\w.,+\-−])" + NUMBER + r"(?![\w,])")


def _terms(text: str) -> set[str]:
    words = _WORD.findall(text.lower())
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in words if w not in _SKIP}


@lru_cache(maxsize=128)
def _quantity_pattern(unit: str) -> re.Pattern:
    dimension, _ = _unit(unit)
    aliases = {name for name, (kind, _) in SCALES.items() if kind == dimension} | {unit}
    patterns = []
    for name in sorted(aliases, key=len, reverse=True):
        literal = r"\s+".join(re.escape(word) for word in name.split())
        # Keep SI symbols case-sensitive, including mW versus MW.
        patterns.append(f"(?i:{literal})" if name.islower() and len(name) > 3 else literal)
    end = UNIT_END + (r"(?![\s-]*(?i:h|hours?)\b)" if dimension == "W" else "")
    return re.compile(r"(?<![\w.,/^×*+−-])(?P<value>" + NUMBER + r")\s*(?P<unit>"
                      + "|".join(patterns) + ")" + end)


def _subjects(question: str, unit: str):
    unit_terms = _terms(unit)
    named = []
    for token in _IDENTIFIER.findall(question):
        if token.lower() in _SKIP or token.lower() in unit_terms or token in SCALES:
            continue
        if token[0].isupper() or any(c.isdigit() for c in token):
            named.append(token)
    named.extend(re.findall(r'["“]([^"”]+)["”]', question))
    required = [re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.I) for name in set(named)]
    dimension, _ = _unit(unit)
    implied = {"W": {"power"}, "Wh": {"energy", "electricity"}}.get(dimension, set())
    topics = _terms(question) - unit_terms - _terms(" ".join(named)) - implied
    return required, topics


def try_extract_answer(question: str, hits: list[Hit], chunk_texts: dict[str, str],
                       unit_hint: str = "") -> Answer | None:
    """Return None for derived quantities, sparse grounding, or competing readings."""
    unit = unit_hint.strip()
    if not unit or unit.lower() in {"is_blank", "nan", "none"}:
        return None
    if not _DIRECT.match(question.strip()) or _COMPLEX.search(question) or _QUALIFIED.search(question):
        return None
    required, topics = _subjects(question, unit)
    if len(topics) + len(required) < 2:
        return None

    quantity = _quantity_pattern(unit)
    _, target_scale = _unit(unit)
    qualifiers = _QUALIFIERS & topics
    reading: tuple[Decimal, str] | None = None
    answer: Answer | None = None
    question_numbers = set(_NUMERIC.findall(question))
    seen = set()
    for hit in hits:
        for clause in _SENTENCES.split(chunk_texts.get(hit.chunk_id, hit.snippet)):
            quote = clause.strip()
            entry = (hit.ref_id, quote)
            if entry in seen:
                continue
            seen.add(entry)
            if not quote or not all(name.search(quote) for name in required):
                continue
            quote_terms = _terms(quote)
            matched = len(topics & quote_terms)
            if not qualifiers.issubset(quote_terms) or matched < min(2, len(topics)) or matched * 4 < len(topics) * 3:
                continue
            if _QUALIFIED.search(quote):
                return None
            matches = list(quantity.finditer(quote))
            if not matches:
                # A grounded reading in another unit needs comparison or conversion.
                if any(_MEASUREMENT.search(quote[:n.start()]) for n in _NUMERIC.finditer(quote)):
                    return None
                continue
            if len(matches) != 1 or len(quote) > 300:
                return None
            match = matches[0]
            number = match.group("value")
            before = quote[:match.start()]
            if not _MEASUREMENT.search(before) or _OTHER_CLAUSE.search(quote):
                return None
            other_numbers = _NUMERIC.findall(quote[:match.start()] + " " + quote[match.end():])
            if any(n not in question_numbers for n in other_numbers):
                return None
            # A year at the beginning of a time qualifier can precede a unit in prose.
            if re.fullmatch(r"(?:19|20)\d{2}", number) and re.search(
                r"\b(?:in|by|during|since|for|from|until|through)\s*$", before, re.I
            ):
                return None
            value = number.replace(",", "").replace("−", "-")
            source_unit = " ".join(match.group("unit").split())
            _, source_scale = _unit(source_unit)
            try:
                with localcontext() as context:
                    context.prec = 80
                    normalized = _decimal(number) * source_scale / target_scale
                    if source_scale != target_scale:
                        value = format(normalized.normalize(), "f")
            except ValueError:
                return None
            candidate = (normalized, hit.ref_id)
            if reading is not None and reading != candidate:
                return None
            if answer is None:
                reading = candidate
                explanation = f"The cited passage states {number} {source_unit}."
                if source_scale != target_scale:
                    explanation += f" Converting to {unit} gives {value}."
                answer = Answer(
                    question_id="", value=value, unit=unit, answer_text=f"{value} {unit}.",
                    citation_ref_ids=[hit.ref_id], evidence=quote,
                    explanation=explanation,
                )
    return answer
