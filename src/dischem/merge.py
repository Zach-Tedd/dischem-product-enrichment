"""Merge the vision-language model's output with the rule-based extraction.

Policy (evidence first):
- Values printed in the record (spec table, nutrition JSON, explicit ingredient list, "Storage:" lines,
  size in the product name) come from the rules and override the model.
- Fields the rules cannot fill (variants, key ingredients, packaging read from the pack photo) come
  from the model; with ``evidence=True`` a model variant value is kept only if every word of it
  appears in the record text or in the OCR text of the product's own images.
- Nutrition is never taken from the model (numbers must be printed in the record).
- When the record has a short description, it is kept as the short description.
- do_not_predict fields are blanked.
"""

from __future__ import annotations

import json
import re
from typing import Any

from dischem.fields import EMPTY, FIELDS, do_not_predict, is_empty

TOP_KEYS = "|".join(FIELDS)
MASS_UNITS = {"g", "kg", "mg", "gram", "grams", "gram (g)", "kilogram", "kilogram (kg)"}


def parse_model(text: str | None) -> dict[str, Any]:
    """Parse the model's JSON answer; repair the common slip `},{"weight":` and truncated output."""
    raw_text = (text or "").strip().removeprefix("```json").removesuffix("```")
    match = re.search(r"\{.*\}", raw_text, re.S) or re.search(r"\{.*", raw_text, re.S)
    if not match:
        return {}
    raw = match.group(0)
    for candidate in (raw, re.sub(r'\}\s*,\s*\{\s*"(' + TOP_KEYS + r')"', r'},"\1"', raw)):
        try:
            parsed = json.loads(candidate)
        except ValueError:
            continue
        return parsed if isinstance(parsed, dict) else {}
    try:
        from json_repair import repair_json  # optional: repairs unbalanced or truncated JSON
    except ImportError:
        return {}
    repaired = repair_json(candidate, return_objects=True)
    return repaired if isinstance(repaired, dict) else {}


def as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def clean_model(data: dict[str, Any]) -> dict[str, Any]:
    """Coerce a parsed model answer to the submission schema (unknown keys dropped, types fixed)."""
    out: dict[str, Any] = {}
    for field in ("online_name", "short_description", "long_description"):
        out[field] = data.get(field) if isinstance(data.get(field), str) else ""
    out["ingredient_information"] = as_list(data.get("ingredient_information"))
    out["storage_instructions"] = as_list(data.get("storage_instructions"))
    variants = _dict(data.get("variant_attributes"))
    out["variant_attributes"] = {k: as_list(variants.get(k)) for k in EMPTY["variant_attributes"]}
    spec = _dict(data.get("product_specifications"))
    pack = _dict(spec.get("pack_size"))
    raw_other: list[Any] = spec["other"] if isinstance(spec.get("other"), list) else []
    other = [o for o in raw_other if isinstance(o, dict) and o.get("attribute") and o.get("value")]
    out["product_specifications"] = {
        "pack_size": {"value": str(pack.get("value", "")).strip(), "unit": str(pack.get("unit", "")).strip()},
        "application_area": as_list(spec.get("application_area")),
        "packaging_type": spec.get("packaging_type") if isinstance(spec.get("packaging_type"), str) else "",
        "packaging_material": as_list(spec.get("packaging_material")),
        "other": [{"attribute": str(o["attribute"]), "value": str(o["value"])} for o in other],
    }
    for field in ("weight", "dimensions"):
        value = _dict(data.get(field))
        out[field] = {k: str(value.get(k, "")).strip() for k in EMPTY[field]}
    nutrition = _dict(data.get("nutritional_information"))
    out["nutritional_information"] = {"serving_size": _dict(nutrition.get("serving_size"))}
    return out


def supported(value: str, source: str) -> bool:
    """Evidence check: every word (3+ letters) of the value appears in the record/OCR text."""
    words = re.findall(r"[a-z]{3,}", value.lower())
    return bool(words) and all(w in source for w in words)


def plausible_weight(weight: dict[str, Any], model: dict[str, Any]) -> bool:
    """A model weight must be a mass (ml/l is pack size) and must not just repeat the serving size."""
    unit = str(weight.get("unit", "")).strip().lower()
    if unit and unit not in MASS_UNITS:
        return False
    serving = _dict(_dict(model.get("nutritional_information")).get("serving_size"))
    return str(weight.get("value", "")).strip() != str(serving.get("value", "")).strip()


def _merge_specs(rule: dict[str, Any] | None, model: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = json.loads(json.dumps(model))
    if rule:
        if rule["pack_size"]["value"]:
            out["pack_size"] = rule["pack_size"]
        for key in ("application_area", "packaging_material"):
            if rule[key]:
                out[key] = rule[key]
        if rule["packaging_type"]:
            out["packaging_type"] = rule["packaging_type"]
        attrs = {x["attribute"] for x in rule["other"]}
        out["other"] = rule["other"] + [x for x in out["other"] if x["attribute"] not in attrs]
    return out


def merge(
    rule: dict[str, Any],
    model: dict[str, Any],
    *,
    keep_source_short: bool = True,
    evidence: bool = True,
    source: str = "",
) -> dict[str, Any]:
    """Combine one product's rule output and cleaned model output, field by field."""
    out: dict[str, Any] = {}
    for field in FIELDS:
        r = rule.get(field)
        m: Any = model.get(field)
        if field in ("online_name", "short_description", "long_description"):
            keep_rule = field == "short_description" and keep_source_short and r
            out[field] = r if keep_rule else (m or r or "")
        elif field == "nutritional_information":
            out[field] = r
        elif field == "product_specifications":
            out[field] = _merge_specs(r, m)
        elif field == "weight":
            ok = not is_empty(m) and plausible_weight(m, model)
            out[field] = r if not is_empty(r) else (m if ok else None)
        elif field == "dimensions":
            out[field] = r if not is_empty(r) else (None if is_empty(m) else m)
        elif field in ("ingredient_information", "storage_instructions"):
            out[field] = r if r else m
        else:  # variant_attributes
            base = r or EMPTY[field]
            kept = {k: [v for v in m[k] if not evidence or supported(v, source)] for k in EMPTY[field]}
            out[field] = {k: list(dict.fromkeys(base[k] + kept[k])) for k in EMPTY[field]}
    return out


def merge_record(
    record: dict[str, Any],
    rule: dict[str, Any],
    model_text: str | None,
    ocr_text: str = "",
    **options: bool,
) -> dict[str, Any]:
    """Rules + model for one record, with the record's do_not_predict fields blanked."""
    if model_text is None:
        merged = dict(rule)
    else:
        source_cols = ("Product Name", "Short Description", "Product Description", "Specifications")
        source = (" ".join(str(record.get(c) or "") for c in source_cols) + " " + ocr_text).lower()
        merged = merge(rule, clean_model(parse_model(model_text)), source=source, **options)
    for field in do_not_predict(record.get("do_not_predict_fields")):
        if field in merged:
            merged[field] = None
    return merged
