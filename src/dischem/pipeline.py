"""Command-line stages that build a submission, in order:

    rules     record-only extraction                      (CPU, seconds)
    merge     rules + vision-language model output (+OCR)  (CPU, seconds; model output from the GPU notebook)
    assemble  tidy names + model-written descriptions      (CPU, seconds; text from the GPU notebook)
    enrich    archived-page descriptions for empty records (CPU, seconds; pages from dischem.archive)
    validate  format and rule checks before upload

Example:  python -m dischem.pipeline rules --records data/Test_Masked.csv \
              --sample data/SampleSubmission.csv --out results/rules.csv
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from dischem.enrich import apply_page_text
from dischem.fields import FIELDS, to_cell
from dischem.merge import merge_record, parse_model
from dischem.names import tidy_name
from dischem.rules import enrich
from dischem.schema import validate


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_ocr(path: Path | None, min_conf: float = 0.5) -> dict[str, str]:
    """OCR text per record (lines from confident image reads joined)."""
    if path is None:
        return {}
    texts: dict[str, list[str]] = {}
    for row in read_jsonl(path):
        lines = row.get("lines") or []
        if lines and float(row.get("conf", 0)) >= min_conf:
            texts.setdefault(str(row["record_id"]), []).append(" ".join(str(x) for x in lines))
    return {k: " ".join(v) for k, v in texts.items()}


def order_like(frame: pd.DataFrame, sample: pd.DataFrame) -> pd.DataFrame:
    ordered = sample[["article_id"]].astype(str).merge(frame, on="article_id", how="left")
    return ordered.fillna("")


def build(
    records: pd.DataFrame, model: dict[str, str] | None = None, ocr: dict[str, str] | None = None
) -> pd.DataFrame:
    """Rules for every record; merged with the model's answer where one exists."""
    rows = []
    for _, row in records.iterrows():
        record = row.to_dict()
        rid = str(record["record_id"])
        rule = enrich(record)
        text = (model or {}).get(rid)
        merged = rule if model is None else merge_record(record, rule, text, (ocr or {}).get(rid, ""))
        rows.append({"article_id": rid, **{f: to_cell(merged[f]) for f in FIELDS}})
    return pd.DataFrame(rows)


def assemble(base: pd.DataFrame, records: pd.DataFrame, generated: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """online_name = tidied record name; long = model description; short = record's own short if any."""
    out = base.copy()
    by_id = records.set_index("record_id")
    for i, aid in zip(out.index, out["article_id"].astype(str), strict=True):
        rec = by_id.loc[aid]
        gen = generated.get(aid, {})
        out.loc[i, "online_name"] = tidy_name(rec["Product Name"])
        if str(gen.get("long_description", "")).strip():
            out.loc[i, "long_description"] = str(gen["long_description"]).strip()
        if str(rec["Short Description"]).strip():
            out.loc[i, "short_description"] = str(rec["Short Description"]).strip()
        elif str(gen.get("short_description", "")).strip():
            out.loc[i, "short_description"] = str(gen["short_description"]).strip()
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Build and check a Dis-Chem enrichment submission.")
    sub = p.add_subparsers(dest="stage", required=True)
    s = sub.add_parser("rules")
    s.add_argument("--records", type=Path, required=True)
    s.add_argument("--sample", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("merge")
    s.add_argument("--records", type=Path, required=True)
    s.add_argument("--model", type=Path, required=True, help="JSONL with record_id and text (model answer)")
    s.add_argument("--ocr", type=Path, help="JSONL with record_id, lines, conf")
    s.add_argument("--sample", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("assemble")
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--records", type=Path, required=True)
    s.add_argument("--text", type=Path, required=True, help="JSONL with record_id, split, text")
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("enrich")
    s.add_argument("--base", type=Path, required=True)
    s.add_argument("--records", type=Path, required=True)
    s.add_argument("--pages", type=Path, required=True, help="archive_pages_compact.jsonl.gz")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--changes", type=Path, help="CSV log of every changed product")
    s = sub.add_parser("validate")
    s.add_argument("--sub", type=Path, required=True)
    s.add_argument("--sample", type=Path, required=True)
    s.add_argument("--records", type=Path)
    a = p.parse_args(argv)

    if a.stage in ("rules", "merge"):
        records = read_csv(a.records)
        model = None
        ocr = None
        if a.stage == "merge":
            model = {str(r["record_id"]): str(r.get("text", "")) for r in read_jsonl(a.model)}
            ocr = load_ocr(a.ocr)
        out = order_like(build(records, model, ocr), read_csv(a.sample))
    elif a.stage == "assemble":
        gen = {
            str(r["record_id"]): parse_model(r.get("text"))
            for r in read_jsonl(a.text)
            if r.get("split", "test") == "test"
        }
        out = assemble(read_csv(a.base), read_csv(a.records), gen)
    elif a.stage == "enrich":
        out, changes, skipped = apply_page_text(
            read_csv(a.base), read_csv(a.records).set_index("record_id"), read_jsonl(a.pages)
        )
        print(f"changed {len(changes)} products | skipped {len(skipped)}")
        if a.changes:
            pd.DataFrame([asdict(c) for c in changes]).to_csv(a.changes, index=False)
    else:
        problems = validate(
            read_csv(a.sub),
            list(read_csv(a.sample)["article_id"]),
            read_csv(a.records).set_index("record_id") if a.records else None,
        )
        print("OK" if not problems else "\n".join(problems))
        return 1 if problems else 0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False, quoting=csv.QUOTE_MINIMAL)
    print(f"wrote {len(out)} rows -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
