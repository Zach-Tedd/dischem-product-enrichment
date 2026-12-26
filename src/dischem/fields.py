"""The 10 submission fields, their empty shapes, and how a value becomes a CSV cell."""

from __future__ import annotations

import json
from typing import Any

TEXT_FIELDS = ["online_name", "short_description", "long_description"]
STRUCT_FIELDS = [
    "ingredient_information",
    "storage_instructions",
    "variant_attributes",
    "product_specifications",
    "weight",
    "dimensions",
    "nutritional_information",
]
FIELDS = TEXT_FIELDS + STRUCT_FIELDS

EMPTY: dict[str, Any] = {
    "variant_attributes": {"shade": [], "flavour": [], "fragrance": [], "other": []},
    "product_specifications": {
        "pack_size": {"value": "", "unit": ""},
        "application_area": [],
        "packaging_type": "",
        "packaging_material": [],
        "other": [],
    },
    "weight": {"value": "", "unit": ""},
    "dimensions": {"height": "", "width": "", "depth": "", "unit": ""},
    "nutritional_information": {"serving_size": {"value": "", "unit": ""}, "per_100g": {}, "per_serving": {}},
}


def is_empty(value: Any) -> bool:
    """True for None, empty strings/lists/dicts, and dicts whose every value is empty."""
    if value is None or value == "" or value == [] or value == {}:
        return True
    if isinstance(value, dict):
        return all(is_empty(v) for v in value.values())
    return False


def to_cell(value: Any) -> str:
    """Submission cell: blank for empty, plain text for strings, compact JSON otherwise."""
    if value is None or value == "" or value == []:
        return ""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def do_not_predict(raw: Any) -> set[str]:
    """Field names listed in a record's do_not_predict_fields cell (a JSON list)."""
    if not isinstance(raw, str) or not raw.strip():
        return set()
    try:
        names = json.loads(raw)
    except ValueError:
        return set()
    return {str(n) for n in names} if isinstance(names, list) else set()
