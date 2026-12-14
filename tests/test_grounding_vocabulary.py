"""The grounding engine is domain-free; domain words are plugins.

Also pins the unit and provenance rules for quantity claims, including
the "calculator laundering" case: a unit-less number the model computed
from numbers nobody supplied does not ground a claim.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from handwritten_agent_runtime.grounding import (
    GENERIC,
    Evidence,
    GroundingConfig,
    NameKind,
    QuantityKind,
    Vocabulary,
    check_grounding,
)
from handwritten_agent_runtime.grounding_rail import RAIL, rail_config

SRC = Path(__file__).resolve().parents[1] / "src" / "handwritten_agent_runtime"


def _texts(report, bucket):
    return [c.text for c in getattr(report, bucket)]


def test_engine_has_no_rail_vocabulary():
    source = (SRC / "grounding.py").read_text(encoding="utf-8")
    assert "線" not in source
    assert "Line" not in source


def test_the_runtime_does_not_load_the_rail_plugin():
    code = (
        "import sys, handwritten_agent_runtime.runtime\n"
        "print('handwritten_agent_runtime.grounding_rail' in sys.modules)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "False"


def test_generic_vocabulary_ignores_rail_names_and_the_plugin_checks_them():
    answer = "東京メトロ副都心線が便利です。"
    corpus = ["JR山手線"]
    assert check_grounding(answer, corpus).total == 0
    assert _texts(check_grounding(answer, corpus, rail_config()), "ungrounded") == [
        "東京メトロ副都心線"
    ]
    assert set(GENERIC.kinds()) < set(RAIL.kinds())


def test_a_custom_vocabulary_plugs_in():
    sku = NameKind("sku", extract=lambda text: [w for w in text.split() if w.startswith("SKU-")])
    points = QuantityKind("points", claim_after=r"pts|points?")
    config = GroundingConfig(vocabulary=Vocabulary("shop", (points,), (sku,)))
    report = check_grounding("Buy SKU-42 for 300 pts.", ["SKU-42 costs 300 points"], config)
    assert _texts(report, "grounded") == ["SKU-42", "300 pts"]
    report = check_grounding("Buy SKU-43 for 301 pts.", ["SKU-42 costs 300 points"], config)
    assert _texts(report, "ungrounded") == ["SKU-43", "301 pts"]


def test_units_are_exact_kinds():
    assert _texts(check_grounding("It is 5 km.", ["5 mi"]), "ungrounded") == ["5 km"]
    assert _texts(check_grounding("It is $5.", ["5 EUR"]), "ungrounded") == ["$5"]
    assert check_grounding("It is $5.", ["5 USD"]).rate == 1.0


def test_generic_money_key_grounds_any_currency_but_not_other_units():
    assert check_grounding("It costs $12.", ['{"price": 12}']).rate == 1.0
    report = check_grounding("It takes 12 minutes.", ['{"price": 12}'])
    assert _texts(report, "ungrounded") == ["12 minutes"]


def test_calculator_result_from_unsupplied_inputs_is_unverified():
    evidence = [Evidence("2040", echoed={2000.0, 40.0})]
    report = check_grounding("The total is 2040 JPY.", evidence)
    assert _texts(report, "unverified") == ["2040 JPY"]
    assert report.grounded == []


def test_calculator_result_from_known_inputs_is_grounded():
    fare = Evidence("fare: 2000 JPY, booking fee: 40 JPY")
    total = Evidence("2040", echoed={2000.0, 40.0})
    assert check_grounding("The total is 2040 JPY.", [fare, total]).rate == 1.0
    # numbers the user stated count as known inputs too
    report = check_grounding(
        "The total is 2040 JPY.", [total], given=["The fare is 2000 yen plus 40 yen."]
    )
    assert report.rate == 1.0 and report.unverified == []
