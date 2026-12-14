"""Numeric literals and SI unit scales shared by the extractive readers."""
from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

NUMBER = r"[+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+\-]?\d+)?"
STOP_WORDS = set("""
    a an the is are was were be been what which how much many does did do has have had
    this that those these of for in at by on with from according to and or its it per
    report reports reported study studies paper papers document documents value number
    give given stated based using use used true false table figure section chapter
    compare calculate estimate how when where why whose for if an does under assume
    assuming from besides between consider based according yes no which did please
""".split())
SCALES = {}
for symbol, name in (("W", "watt"), ("Wh", "watt hour")):
    for prefix, prefix_name, exponent in (
        ("", "", 0), ("k", "kilo", 3), ("M", "mega", 6), ("G", "giga", 9), ("T", "tera", 12),
    ):
        entry = (symbol, Decimal(10) ** exponent)
        SCALES[prefix + symbol] = entry
        for spelling in (prefix_name + name, prefix_name + name + "s"):
            SCALES[spelling] = entry
            SCALES[spelling.replace(" ", "-")] = entry
            SCALES[spelling.replace(" ", "")] = entry

for aliases, dimension in (
    (("%", "percent", "percentage"), "%"),
    (("L", "liter", "litre", "liters", "litres"), "L"),
    (("tCO2e", "metric tons of CO2 equivalent", "metric tons of CO2-equivalent"), "tCO2e"),
):
    for alias in aliases:
        SCALES[alias] = (dimension, Decimal(1))

UNIT_END = r"(?![\w/%^²³·×]|\s*(?:[/·×]|\bper\b))"


def _decimal(value: str) -> Decimal:
    if len(value) > 64 or not re.fullmatch(NUMBER, value):
        raise ValueError("Invalid numeric literal.")
    try:
        number = Decimal(value.replace(",", "").replace("−", "-"))
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal.") from exc
    if abs(number.adjusted()) > 60:
        raise ValueError("Numeric literal exceeds the calculation range.")
    return number


def _unit(unit: str) -> tuple[str, Decimal]:
    # SI symbol case carries meaning. Spelled-out units are case insensitive.
    return SCALES.get(unit, SCALES.get(unit.lower(), (unit, Decimal(1))))
