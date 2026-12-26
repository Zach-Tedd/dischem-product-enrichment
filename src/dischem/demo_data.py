"""A tiny, fully synthetic catalogue for the demo and tests (invented products, no competition data)."""

from __future__ import annotations

import json

import pandas as pd

from dischem.fields import FIELDS

RECORDS = [
    {
        "record_id": "100101",
        "Product Name": "ACME GENTLE BABY WASH 400ML",
        "T_BRAND": "Acme",
        "Short Description": "A mild, tear-free wash for newborn skin.",
        "Product Description": (
            "A mild wash for delicate skin.\n"
            "Key Features: With oat extract & glycerin\n"
            "Usage Instructions: Lather onto wet skin and rinse\n"
            "Storage: Store below 25°C"
        ),
        "Nutritional Information": "",
        "Specifications": "<table><tr><td>Pack Size</td><td>400ml</td></tr>"
        "<tr><td>Packaging Type</td><td>Bottle</td></tr></table>",
        "do_not_predict_fields": json.dumps(["nutritional_information"]),
    },
    {
        "record_id": "200202",
        "Product Name": "Zeta Oat Crunch 500g",
        "T_BRAND": "Zeta",
        "Short Description": "",
        "Product Description": "",
        "Nutritional Information": json.dumps(
            {
                "serving_size": "40 g (g)",
                "nutrients": {"Energy (kJ)": {"per_100g": "1650", "per_serving": "660"}},
            }
        ),
        "Specifications": "",
        "do_not_predict_fields": "[]",
    },
    {
        "record_id": "300303",
        "Product Name": "Nova Teether Ring",
        "T_BRAND": "Nova",
        "Short Description": "",
        "Product Description": "",
        "Nutritional Information": "",
        "Specifications": "",
        "do_not_predict_fields": json.dumps(["ingredient_information", "nutritional_information"]),
    },
]

PAGES = [
    {  # record with no description + a real description on its page -> enriched
        "record_id": "200202",
        "url": "https://www.example.org/zeta-oat-crunch-500g-202",
        "capture": {"timestamp": "20250101000000", "replay": "https://web.archive.org/web/20250101000000id_/x"},
        "text": "Zeta Oat Crunch\nProduct Details\n"
        "Crunchy baked oat clusters with honey and toasted almonds, made for a quick breakfast. "
        "Enjoy with cold milk or yoghurt. High in fibre and a source of whole grains.\n"
        "More Info\nSKU:\n000000000000200202\nSign In or Register",
    },
    {  # name-only page text -> rejected by the quality gate
        "record_id": "300303",
        "url": "https://www.example.org/nova-teether-ring-303",
        "capture": {"timestamp": "20250101000000", "replay": "https://web.archive.org/web/20250101000000id_/y"},
        "text": "Product Details\nNova Teether Ring\nMore Info\nSKU:\n000000000000300303\nSign In or Register",
    },
]


def records_frame() -> pd.DataFrame:
    return pd.DataFrame(RECORDS).astype(str)


def sample_ids() -> list[str]:
    return [r["record_id"] for r in RECORDS]


def empty_submission() -> pd.DataFrame:
    return pd.DataFrame([{"article_id": rid, **dict.fromkeys(FIELDS, "")} for rid in sample_ids()])
