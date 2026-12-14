import pytest

from src.rag.extractive import try_extract_answer
from src.schemas import Hit


def _answer(question, texts, unit="MW"):
    hits = [Hit(f"s{i}:0", f"s{i}", 1.0, i + 1, text) for i, text in enumerate(texts)]
    return try_extract_answer(question, hits, {}, unit)


def test_direct_extraction_preserves_evidence_and_decimal():
    sentence = "The North reactor peak power was 1,210.50 MW."
    answer = _answer("What was the North reactor peak power?", [sentence])
    assert answer is not None and answer.value == "1210.50"
    assert answer.evidence == sentence and answer.citation_ref_ids == ["s0"]


@pytest.mark.parametrize("question, passages", [
    ("What was the North reactor peak power?", ["The South reactor peak power was 60 MW."]),
    ("What was the North reactor peak power?", ["The North reactor peak power rose by 60 mW."]),
    ("What was the North reactor peak power?", ["The North reactor peak power changed by 60 MW/h."]),
    ("What was the North reactor peak power?", ["The North reactor peak power was between 60 and 70 MW."]),
    ("What was the North reactor peak power?", ["The North reactor peak power was not 60 MW."]),
    ("What was the North reactor peak power?", ["The North reactor peak power was 60 MW.",
                                              "The North reactor peak power was 80 MW."]),
    ("What was the North reactor peak power?", ["The North reactor peak power was 60 MW.",
                                              "The North reactor peak power was 0.4 GW."]),
    ("What was the difference in North reactor peak power?", ["The North reactor peak power difference was 60 MW."]),
    ("True or false: North reactor peak power reached 60 MW?", ["The North reactor peak power was 60 MW."]),
    ("What was the North reactor peak power?", ["North reactor peak power measured in 2025 MW units."]),
    ("What was the North reactor peak power?", ["North reactor peak power for the X3 MW prototype was revised."]),
    ("What was the North reactor peak power?", ["The North reactor peak power was 30 or 60 MW."]),
    ("What was the North reactor peak power?", ["The North reactor peak power was compared with a pump rated at 60 MW."]),
])
def test_uncertain_readings_fall_back(question, passages):
    assert _answer(question, passages) is None


def test_prefix_conversion_preserves_model_and_year_under_paraphrase():
    question = "How much power did the Z9 magnet draw at nominal excitation in 2022?"
    quote = "In 2022 at nominal excitation, the Z9 magnet was measured at 4.5 kilowatts."
    distractors = [
        "In 2022 at nominal excitation, the Z90 magnet was measured at 7 kilowatts.",
        "In 2023 at nominal excitation, the Z9 magnet was measured at 8 kilowatts.",
    ]
    answer = _answer(question, [*distractors, quote], "W")
    assert answer.value == "4500" and answer.evidence == quote
    assert answer.citation_ref_ids == ["s2"]


def test_exact_energy_conversion_for_spelled_unit_and_negative_value():
    quote = "The PX-17 signed accumulator reading was −0.00031 MEGAWATT-HOURS."
    answer = _answer("What was the PX-17 signed accumulator reading?", [quote], "Wh")
    assert answer.value == "-310" and answer.evidence == quote


@pytest.mark.parametrize("phrase", ["3 MWh", "3 megawatt-hours", "3 MW/h", "3 MW HOURS", "3 MW·h"])
def test_power_question_rejects_other_dimensions_and_compounds(phrase):
    assert _answer("What was the PX-17 nominal magnet power?",
                   [f"The PX-17 nominal magnet power was {phrase}."], "W") is None


def test_different_prefixes_can_expose_a_contradiction():
    question = "What was the nominal reactor output power?"
    assert _answer(question, ["The nominal reactor output power was 6 kW.",
                              "The nominal reactor output power was 61 W."], "W") is None
