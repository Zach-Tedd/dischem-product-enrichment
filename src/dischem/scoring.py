"""Local proxy for the official scorer, used on the 14 labelled template rows (direction only).

- Structured fields: values flattened to comparable atoms and matched by normalised meaning
  (case, punctuation, unit spellings, numbers); a prediction also matches when it contains, or is
  contained in, a reference value. Each reference value is matched once; TP/FP/FN are pooled
  across products, then F1.
- Text fields: token F1 per product, averaged over products that have a reference.
  (The official text scorer is an LLM judge; token F1 only tracks direction.)
- Overall: unweighted mean of the evaluated fields.
"""

from __future__ import annotations

import json
import re
from typing import Any

import pandas as pd

from dischem.fields import STRUCT_FIELDS, TEXT_FIELDS

UNITS = {
    "millilitre (ml)": "ml", "millilitre": "ml", "milliliter": "ml", "gram (g)": "g", "gram": "g",
    "grams": "g", "kilogram": "kg", "kilograms": "kg", "single (s)": "s", "litre": "l", "liter": "l",
    "millimetre": "mm", "centimetre": "cm",
}  # fmt: skip


def norm(value: Any) -> str:
    text = UNITS.get(str(value).strip().lower(), str(value).strip().lower())
    try:
        number = float(text.replace(",", "."))
    except ValueError:
        return re.sub(r"[^a-z0-9%]+", " ", text).strip()
    return str(int(number)) if number.is_integer() else str(round(number, 3))


def atoms(obj: Any) -> list[str]:
    """Flatten a field value; keys are kept so per_100g.protein_g differs from per_serving.protein_g."""
    out: list[str] = []

    def walk(o: Any, path: str) -> None:
        if isinstance(o, dict):
            if set(o) == {"attribute", "value"}:
                out.append(f"{norm(o['attribute'])}={norm(o['value'])}")
                return
            if set(o) >= {"value", "unit"} and path:
                if str(o.get("value", "")).strip():
                    out.append(f"{path}={norm(o['value'])}")
                return
            for key, value in o.items():
                walk(value, f"{path}.{key}" if path else key)
        elif isinstance(o, list):
            for value in o:
                walk(value, path)
        elif str(o).strip() not in ("", "None"):
            out.append(f"{path}={norm(o)}" if path else norm(o))

    walk(obj, "")
    return [a for a in out if a and not a.endswith("=")]


def load(cell: Any) -> list[str]:
    if not isinstance(cell, str) or not cell.strip():
        return []
    try:
        return atoms(json.loads(cell))
    except ValueError:
        return [norm(cell)]


def compatible(pred: str, truth: str) -> bool:
    if pred == truth:
        return True
    pk, _, pv = pred.rpartition("=")
    tk, _, tv = truth.rpartition("=")
    if pk != tk or not pv or not tv:
        return False
    return (len(pv) > 3 and pv in tv) or (len(tv) > 3 and tv in pv)


def match(pred: list[str], truth: list[str]) -> tuple[int, int, int]:
    """(tp, fp, fn) with each reference atom used at most once."""
    used: set[int] = set()
    tp = 0
    for p in pred:
        for j, t in enumerate(truth):
            if j not in used and compatible(p, t):
                used.add(j)
                tp += 1
                break
    return tp, len(pred) - tp, len(truth) - tp


def tokens(text: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower())) if isinstance(text, str) else set()


def score(pred: pd.DataFrame, truth: pd.DataFrame) -> dict[str, float]:
    """Per-field proxy scores and OVERALL. Both frames indexed by article_id (str)."""
    result: dict[str, float] = {}
    for field in TEXT_FIELDS:
        per_product = []
        for aid, ref in truth[field].items():
            if isinstance(ref, str) and ref.strip():
                a, b = tokens(pred.loc[aid, field] if aid in pred.index else ""), tokens(ref)
                per_product.append(2 * len(a & b) / (len(a) + len(b)) if a else 0.0)
        if per_product:
            result[field] = sum(per_product) / len(per_product)
    for field in STRUCT_FIELDS:
        tp_all = fp_all = fn_all = 0
        for aid, ref in truth[field].items():
            tp, fp, fn = match(load(pred.loc[aid, field] if aid in pred.index else ""), load(ref))
            tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
        if tp_all + fn_all:
            result[field] = 2 * tp_all / (2 * tp_all + fp_all + fn_all)
    result["OVERALL"] = sum(result.values()) / len(result) if result else 0.0
    return result
