import pytest

from src.rag.local_reader import answer_locally
from src.schemas import Hit


def _answer(question, quotes, unit="kWh"):
    hits = [Hit(f"doc:{i}", f"source{i}", 1, i + 1, quote) for i, quote in enumerate(quotes)]
    return answer_locally(question, hits, {}, unit)


def test_explicit_range_preserves_source():
    sentence = "The Alpine pump consumption ranged from 16 to 22 kWh."
    result = _answer("What range of consumption does the Alpine pump report?", [sentence])
    assert (result.value, result.unit, result.citation_ref_ids, result.evidence) == (
        "(16,22)", "kWh", ["source0"], sentence,
    )


def test_table_field_reads_one_measurement():
    result = _answer("What is the Alpine pump load?", ["Alpine pump load | 25 kW"], unit="kW")
    assert result.value == "25" and result.evidence == "Alpine pump load | 25 kW"


@pytest.mark.parametrize(("question", "source", "expected"), [
    ("Is the northern pump active?", "The northern pump is active.", "1"),
    ("True or false: the northern pump is active.", "The northern pump is not active.", "0"),
    ("Is the northern pump not active?", "The northern pump is not active.", "1"),
    ("Is the northern pump active?", "The western pump is active.", "is_blank"),
    ("Is the northern pump active?", "The northern pump is usually active.", "is_blank"),
    ("Is the northern pump active?", "The northern pump was active.", "is_blank"),
    ("Does acid dissolve metal?", "Metal does dissolve acid.", "is_blank"),
])
def test_exact_assertion_requires_subject_predicate_and_polarity(question, source, expected):
    result = _answer(question, [source], unit="is_blank")
    assert result.value == expected


@pytest.mark.parametrize(("question", "lines"), [
    ("What is the difference between the two pump loads?", ["Pump loads | 2 kWh", "Pump loads | 8 kWh"]),
    ("What is the Alpine pump consumption?", ["Alpine pump consumption | 2 kWh/year"]),
    ("What is the Alpine pump consumption?", ["Alpine pump consumption | 2 kWh", "Alpine pump consumption | 3 kWh"]),
    ("What range of consumption does the Alpine pump report?", ["The Alpine pump consumption ranged from 15 kW to 20 kWh."]),
    ("What range of consumption does the Alpine pump report?", ["The Western pump consumption ranged from 16 to 22 kWh."]),
])
def test_ambiguous_or_derived_readings_abstain(question, lines):
    result = _answer(question, lines)
    assert result.is_blank and result.citation_ref_ids == [] and result.unit == "kWh"


def test_rephrased_natural_measurement_beats_an_earlier_less_relevant_candidate():
    question = "How much energy did the coastal observatory cooling circuit consume?"
    lines = [
        "The observatory circuit was idle with a measured load of 40 kWh.",
        "Across the coastal observatory, 72 kWh went into the cooling circuit.",
    ]
    result = _answer(question, lines)
    assert result.value == "72" and result.citation_ref_ids == ["source1"]


def test_conflicting_natural_measurements_with_equal_support_are_rejected():
    question = "How much energy did the kiln firing cycle consume?"
    lines = ["The kiln consumed 13 kWh in one firing cycle.", "In one firing cycle the kiln consumed 19 kWh."]
    assert _answer(question, lines).is_blank


def test_members_of_a_model_family_and_measurement_years_are_distinguished():
    question = "What was the MZ-10 circuit consumption in 2018?"
    lines = [
        "The MZ-100 circuit consumed 21 kWh in 2018.",
        "The MZ-10 circuit consumed 33 kWh in 2020.",
        "In 2018 the MZ-10 circuit consumed 12 kWh.",
    ]
    assert _answer(question, lines).value == "12"
