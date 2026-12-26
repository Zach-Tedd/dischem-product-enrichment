import json

import pandas as pd
import pytest

from dischem.fields import FIELDS
from dischem.probe import field_map, group_points
from dischem.scoring import match, norm, score


def test_probe_arithmetic_on_public_scores() -> None:
    assert group_points(0.6304, 0.4001) == pytest.approx(2.303)
    fm = field_map(0.6304, 0.4001)
    assert fm["text_points"] == pytest.approx(2.303)
    assert fm["structured_points"] == pytest.approx(4.001)
    with pytest.raises(ValueError):
        group_points(0.4, 0.6)


def test_norm_and_match() -> None:
    assert norm("Millilitre (ml)") == "ml" and norm("4,50") == "4.5" and norm("2.0") == "2"
    assert match(["a=glass", "b"], ["a=glass jar"]) == (1, 1, 0)


def test_score_pooled_f1_and_token_f1() -> None:
    row = {f: "" for f in FIELDS}
    truth = pd.DataFrame(
        [
            {
                **row,
                "online_name": "Acme Wash",
                "packaging_type": "",
                "product_specifications": json.dumps({"packaging_type": "Bottle"}),
            }
        ],
        index=["1"],
    )
    pred = pd.DataFrame(
        [{**row, "online_name": "Acme Wash 400ml", "product_specifications": json.dumps({"packaging_type": "bottle"})}],
        index=["1"],
    )
    result = score(pred, truth)
    assert result["product_specifications"] == 1.0
    assert result["online_name"] == pytest.approx(0.8)
