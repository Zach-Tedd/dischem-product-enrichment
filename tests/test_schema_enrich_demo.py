import json

import pandas as pd
import pytest

from dischem import demo_data
from dischem.enrich import apply_page_text
from dischem.pipeline import build
from dischem.reproduce import demo
from dischem.schema import validate


def test_enrich_changes_only_empty_records_with_usable_pages() -> None:
    records = demo_data.records_frame()
    base = build(records)
    out, changes, skipped = apply_page_text(base, records.set_index("record_id"), demo_data.PAGES)
    assert [c.article_id for c in changes] == ["200202"]
    assert skipped == [("300303", "too short (name only or a fragment)")]
    unchanged = out.drop(columns=["short_description", "long_description"])
    assert unchanged.equals(base.drop(columns=["short_description", "long_description"]))
    assert out.loc[1, "short_description"].startswith("Crunchy baked oat clusters")


def test_validate_flags_problems() -> None:
    records = demo_data.records_frame()
    sub = build(records)
    assert validate(sub, demo_data.sample_ids(), records.set_index("record_id")) == []
    bad = sub.copy()
    bad.loc[0, "nutritional_information"] = json.dumps({"per_100g": {}})
    bad.loc[1, "weight"] = "not json"
    problems = validate(bad, demo_data.sample_ids()[::-1], records.set_index("record_id"))
    assert any("order" in p for p in problems)
    assert any(p.startswith("weight") for p in problems)
    assert any("do_not_predict" in p for p in problems)
    assert validate(pd.DataFrame({"x": []}), []) != []


def test_demo_is_deterministic(tmp_path: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # type: ignore[arg-type]
    first = demo()
    assert first == demo()
    assert first["validation_problems"] == []
    assert first["probe_field_map_public_lb"]["text_points"] == pytest.approx(2.303)
