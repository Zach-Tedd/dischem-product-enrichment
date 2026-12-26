"""Rule-based extraction from the supplied record only (no model, no network).

Every value here is printed in the record itself: the specification table, the nutrition JSON,
an explicit ingredient list, "Storage:" lines, or a size written in the product name.
"""

from __future__ import annotations

import json
import re
from typing import Any

from dischem.fields import FIELDS, do_not_predict

NUTRIENT_KEYS = {
    "energy (kj)": "energy_kj",
    "carbohydrate (g)": "carbohydrate_g",
    "of which total sugar (g)": "total_sugar_g",
    "dietary fibre (g)": "dietary_fibre_g",
    "total fat (g)": "total_fat_g",
    "of which saturated fat (g)": "saturated_fat_g",
    "protein (g)": "protein_g",
    "total sodium (mg)": "sodium_mg",
    "monounsaturated fat (g)": "monounsaturated_fat_g",
    "polyunsaturated fat (g)": "polyunsaturated_fat_g",
    "trans fat (g)": "trans_fat_g",
    "cholesterol (mg)": "cholesterol_mg",
    "omega-3 fatty acids (mg)": "omega_3_mg",
}
SECTION_RE = re.compile(r"(?m)^(Key Features|Usage Instructions|Warnings|Storage|Specifications):\s*")
SIZE_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s?(ml|g|kg|l|mg|s|pack|capsules|tablets)\b", re.I)
ALLERGEN_RE = re.compile(r"(?i)(milk|soya|soy|gluten|wheat|nuts?|tree nuts|peanuts?|eggs?|fish|sesame|lactose)\.?")


def clean(text: Any) -> str:
    if not isinstance(text, str):
        return ""
    return re.sub(r"[ \t]+", " ", text.replace("\xa0", " ")).strip()


def is_masked(value: Any) -> bool:
    return value is None or "[MASKED]" in str(value) or str(value).strip() == ""


def parse_table(spec: Any) -> dict[str, str]:
    """Rows of the HTML specification table, lower-cased keys, masked cells dropped."""
    rows: dict[str, str] = {}
    if isinstance(spec, str):
        for key, value in re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td></tr>", spec):
            if not is_masked(value):
                rows[key.strip().lower()] = value.strip()
    return rows


def split_sections(desc: Any) -> tuple[str, dict[str, list[str]]]:
    """(body, {section: lines}) from a Product Description with 'Key Features:' style headings."""
    text = clean(desc)
    if not text:
        return "", {}
    parts = SECTION_RE.split(text)
    body = parts[0].strip()
    sections: dict[str, list[str]] = {}
    for i in range(1, len(parts) - 1, 2):
        block = parts[i + 1].split("\n\n")[0]
        lines = [ln.strip(" •-\n") for ln in re.split(r"\n|•", block) if ln.strip(" •-\n")]
        sections.setdefault(parts[i], []).extend(lines)
    return body, sections


def name_case(name: Any, brand: str) -> str:
    text = clean(name)
    if brand and text.lower().startswith(brand.lower()) and text[: len(brand)].isupper():
        text = brand + text[len(brand) :]
    return text


def ingredients(desc: Any) -> list[str]:
    """An explicit 'Ingredients:' list, split on top-level commas; empty if it does not look like one."""
    match = re.search(
        r"(?i)\bingredients\s*:?,?\s*(.+?)(?:\.\s*$|\.\s*(?:important|warning|storage|keep)|\n\n|$)",
        desc if isinstance(desc, str) else "",
        re.S,
    )
    if not match:
        return []
    items, depth, cur = [], 0, ""
    for ch in match.group(1):
        depth += ch in "(["
        depth -= ch in ")]"
        if ch == "," and depth == 0:
            items.append(cur.strip())
            cur = ""
        else:
            cur += ch
    items.append(cur.strip())
    items = [i.strip(" .") for i in items if i.strip(" .")]
    return items if len(items) >= 3 and all(len(i) < 60 for i in items) else []


def to_num(value: Any) -> int | float | None:
    try:
        number = float(str(value).replace(",", "."))
    except ValueError:
        return None
    return int(number) if number.is_integer() else number


def nutrition(raw: Any) -> dict[str, Any] | None:
    """Nutrition JSON from the record, mapped to the submission keys; None when nothing usable."""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    nutrients = (data.get("nutrients") or {}) if isinstance(data, dict) else {}
    if not nutrients:
        return None
    out: dict[str, Any] = {"serving_size": {"value": "", "unit": ""}, "per_100g": {}, "per_serving": {}}
    for name, vals in nutrients.items():
        key = NUTRIENT_KEYS.get(name.lower())
        if not key or not isinstance(vals, dict):
            continue
        for basis in ("per_100g", "per_serving"):
            value = vals.get(basis)
            if not is_masked(value) and to_num(value) is not None:
                out[basis][key] = to_num(value)
    serving = data.get("serving_size") or ""
    m = re.match(r"\s*([\d.,]+)\s*([A-Za-z]+)\s*\(?\s*([A-Za-z]*)", serving)
    if m and "[MASKED]" not in serving:
        unit = f"{m.group(2)} ({m.group(3)})" if m.group(3) else m.group(2)
        out["serving_size"] = {"value": m.group(1), "unit": unit}
    if not out["per_100g"] and not out["per_serving"]:
        return None
    return out


def _variants(table: dict[str, str], alltext: str) -> dict[str, list[str]]:
    variants: dict[str, list[str]] = {"shade": [], "flavour": [], "fragrance": [], "other": []}
    for key, slot in (("colour", "shade"), ("shade", "shade"), ("flavour", "flavour"), ("fragrance", "fragrance")):
        if key in table:
            variants[slot] += [s.strip() for s in table[key].split(",") if s.strip()]
    if re.search(r"fragrance[- ]free", alltext) and not variants["fragrance"]:
        variants["fragrance"].append("fragrance-free")
    return variants


def _specifications(table: dict[str, str], name: str) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "pack_size": {"value": "", "unit": ""},
        "application_area": [],
        "packaging_type": table.get("packaging type", ""),
        "packaging_material": [],
        "other": [],
    }
    m = SIZE_RE.search(table.get("pack size", "")) or SIZE_RE.search(name)
    if m:
        spec["pack_size"] = {"value": m.group(1).replace(",", "."), "unit": m.group(2).lower()}
    if "application area" in table:
        spec["application_area"] = [s.strip() for s in table["application area"].split(",")]
    if "packaging material" in table:
        spec["packaging_material"] = [s.strip() for s in table["packaging material"].split(",")]
    for key, attr in (("recyclable packaging", "recyclable_packaging"), ("certifications", "certifications")):
        if key in table:
            spec["other"].append({"attribute": attr, "value": table[key]})
    return spec


def enrich(record: dict[str, Any]) -> dict[str, Any]:
    """All 10 fields from the record alone. None means 'nothing printed in the record'."""
    brand = clean(record.get("T_BRAND"))
    name = name_case(record["Product Name"], brand)
    table = parse_table(record.get("Specifications"))
    body, sections = split_sections(record.get("Product Description"))
    short = clean(record.get("Short Description"))
    out: dict[str, Any] = dict.fromkeys(FIELDS)
    out["online_name"] = name
    out["short_description"] = short
    if body or sections:
        usage = [ln.rstrip(".") + "." for ln in sections.get("Usage Instructions", [])]
        out["long_description"] = " ".join(p for p in [body, *usage] if p)
    elif short:
        out["long_description"] = short

    found = ingredients(record.get("Product Description"))
    if not found:  # key ingredients named in a "With X & Y" feature line
        for line in sections.get("Key Features", []):
            m = re.match(r"(?i)with\s+(.+)", line)
            if m and len(m.group(1)) < 80:
                parts = re.split(r"\s*(?:&|,|\band\b)\s*", m.group(1))
                found = [x.strip(" .").lower() for x in parts if x.strip(" .")]
                break
    for warning in sections.get("Warnings", []):  # one-word allergen statements, kept as written
        w = warning.strip()
        if ALLERGEN_RE.fullmatch(w):
            found.append(w if w.endswith(".") else w + ".")
    out["ingredient_information"] = found
    out["storage_instructions"] = sections.get("Storage", [])

    alltext = " ".join(
        clean(record.get(c)) for c in ("Product Name", "Short Description", "Product Description")
    ).lower()
    out["variant_attributes"] = _variants(table, alltext)
    out["product_specifications"] = _specifications(table, name)

    if "weight" in table:
        out["weight"] = {"value": table["weight"], "unit": ""}
    else:
        m = re.search(r"(\d+(?:[.,]\d+)?)\s?(kg|g)\b", name, re.I)
        if m:
            out["weight"] = {"value": m.group(1).replace(",", "."), "unit": m.group(2).lower()}
    if any(k in table for k in ("height", "width", "depth")):
        out["dimensions"] = {
            "height": table.get("height", ""),
            "width": table.get("width", ""),
            "depth": table.get("depth", ""),
            "unit": "",
        }
    out["nutritional_information"] = nutrition(record.get("Nutritional Information"))

    for field in do_not_predict(record.get("do_not_predict_fields")):
        if field in out:
            out[field] = None
    return out
