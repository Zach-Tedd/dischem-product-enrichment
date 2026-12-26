import json

from dischem.demo_data import RECORDS
from dischem.fields import to_cell
from dischem.merge import clean_model, merge_record, parse_model, supported
from dischem.rules import enrich, ingredients, parse_table


def test_rules_read_only_what_is_printed() -> None:
    out = enrich(dict(RECORDS[0]))
    assert out["ingredient_information"] == ["oat extract", "glycerin"]
    assert out["storage_instructions"] == ["Store below 25°C"]
    assert out["product_specifications"]["packaging_type"] == "Bottle"
    assert out["product_specifications"]["pack_size"] == {"value": "400", "unit": "ml"}
    assert out["long_description"] == "A mild wash for delicate skin. Lather onto wet skin and rinse."
    assert out["nutritional_information"] is None  # do_not_predict


def test_rules_weight_from_name_and_nutrition_json() -> None:
    out = enrich(dict(RECORDS[1]))
    assert out["weight"] == {"value": "500", "unit": "g"}
    assert out["nutritional_information"]["per_100g"] == {"energy_kj": 1650}
    assert out["nutritional_information"]["serving_size"] == {"value": "40", "unit": "g (g)"}


def test_ingredient_list_needs_three_items() -> None:
    assert ingredients("Ingredients: Aqua, Glycerin, Parfum.") == ["Aqua", "Glycerin", "Parfum"]
    assert ingredients("Ingredients: Aqua") == []
    assert parse_table("<tr><td>Weight</td><td>[MASKED]</td></tr>") == {}


def test_parse_model_repairs_split_object() -> None:
    text = '```json\n{"online_name": "X"},{"weight": {"value": "5", "unit": "g"}}\n```'
    assert parse_model(text) == {"online_name": "X", "weight": {"value": "5", "unit": "g"}}
    assert parse_model("no json") == {}


def test_merge_prefers_record_and_checks_variant_evidence() -> None:
    record = dict(RECORDS[0])
    model = json.dumps(
        {
            "short_description": "model short",
            "variant_attributes": {"fragrance": ["lavender"], "shade": [], "flavour": [], "other": []},
            "weight": {"value": "400", "unit": "ml"},
            "product_specifications": {"packaging_type": "Pump"},
        }
    )
    merged = merge_record(record, enrich(record), model)
    assert merged["short_description"] == RECORDS[0]["Short Description"]  # record's own short kept
    assert merged["variant_attributes"]["fragrance"] == []  # 'lavender' is not in the record
    assert merged["weight"] is None  # ml is a volume, not a weight
    assert merged["product_specifications"]["packaging_type"] == "Bottle"  # spec table wins
    assert merged["nutritional_information"] is None
    assert supported("oat extract", "with oat extract & glycerin")


def test_clean_model_and_cells() -> None:
    cleaned = clean_model({"ingredient_information": "Aqua", "weight": "bad"})
    assert cleaned["ingredient_information"] == ["Aqua"]
    assert cleaned["weight"] == {"value": "", "unit": ""}
    assert to_cell([]) == "" and to_cell("x") == "x" and to_cell({"a": 1}) == '{"a": 1}'
