"""Submission checks run before every upload: columns, ids, JSON cells, do_not_predict blanks.

Blank cells are allowed by the format (they score zero where a reference exists), so they are not errors."""

from __future__ import annotations

import json

import pandas as pd

from dischem.fields import FIELDS, STRUCT_FIELDS, do_not_predict


def validate(sub: pd.DataFrame, sample_ids: list[str], records: pd.DataFrame | None = None) -> list[str]:
    """Problems found (empty list = file is safe to upload).

    sub: submission with str cells. sample_ids: article ids of the sample submission, in order.
    records: optional competition records indexed by record_id, to check do_not_predict blanks.
    """
    problems: list[str] = []
    expected = ["article_id", *FIELDS]
    if list(sub.columns) != expected:
        problems.append(f"columns {list(sub.columns)} != {expected}")
        return problems
    ids = [str(a) for a in sub["article_id"]]
    if ids != [str(a) for a in sample_ids]:
        problems.append("article ids differ from the sample submission (set or order)")
    for field in STRUCT_FIELDS:
        bad = 0
        for cell in sub[field].astype(str):
            if not cell.strip():
                continue
            try:
                value = json.loads(cell)
            except ValueError:
                bad += 1
                continue
            if not isinstance(value, dict | list):
                bad += 1
        if bad:
            problems.append(f"{field}: {bad} cells are not JSON objects/lists")
    if records is not None:
        by_id = sub.set_index(sub["article_id"].astype(str))
        filled = 0
        for rid, raw in records["do_not_predict_fields"].items():
            if str(rid) not in by_id.index:
                continue
            for field in do_not_predict(raw) & set(FIELDS):
                if str(by_id.loc[str(rid), field]).strip():
                    filled += 1
        if filled:
            problems.append(f"{filled} do_not_predict cells are filled")
    return problems
