import gzip
import json
from pathlib import Path

import pandas as pd

from dischem import demo_data
from dischem.pipeline import main


def write_inputs(tmp: Path) -> dict[str, Path]:
    paths = {
        "records": tmp / "records.csv",
        "sample": tmp / "sample.csv",
        "model": tmp / "model.jsonl",
        "text": tmp / "text.jsonl",
        "pages": tmp / "pages.jsonl.gz",
        "ocr": tmp / "ocr.jsonl",
    }
    demo_data.records_frame().to_csv(paths["records"], index=False)
    pd.DataFrame({"article_id": demo_data.sample_ids()}).to_csv(paths["sample"], index=False)
    answer = {"long_description": "Model long text.", "short_description": "Model short text."}
    with open(paths["model"], "w") as fh, open(paths["text"], "w") as th:
        for rid in demo_data.sample_ids():
            fh.write(json.dumps({"record_id": rid, "text": json.dumps(answer)}) + "\n")
            th.write(json.dumps({"record_id": rid, "split": "test", "text": json.dumps(answer)}) + "\n")
    with gzip.open(paths["pages"], "wt") as gz:
        for page in demo_data.PAGES:
            gz.write(json.dumps(page) + "\n")
    paths["ocr"].write_text(json.dumps({"record_id": "300303", "lines": ["BPA free"], "conf": 0.9}) + "\n")
    return paths


def test_all_stages_run_and_validate(tmp_path: Path) -> None:
    p = write_inputs(tmp_path)
    rules, merged, s1, final = (tmp_path / n for n in ("rules.csv", "merged.csv", "s1.csv", "final.csv"))
    assert main(["rules", "--records", str(p["records"]), "--sample", str(p["sample"]), "--out", str(rules)]) == 0
    args = ["merge", "--records", str(p["records"]), "--model", str(p["model"]), "--ocr", str(p["ocr"])]
    assert main([*args, "--sample", str(p["sample"]), "--out", str(merged)]) == 0
    args = ["assemble", "--base", str(merged), "--records", str(p["records"]), "--text", str(p["text"])]
    assert main([*args, "--out", str(s1)]) == 0
    changes = tmp_path / "changes.csv"
    args = ["enrich", "--base", str(s1), "--records", str(p["records"]), "--pages", str(p["pages"])]
    assert main([*args, "--out", str(final), "--changes", str(changes)]) == 0
    assert main(["validate", "--sub", str(final), "--sample", str(p["sample"]), "--records", str(p["records"])]) == 0

    out = pd.read_csv(final, dtype=str, keep_default_na=False).set_index("article_id")
    assert out.loc["100101", "online_name"] == "Acme Gentle Baby Wash 400ml"
    assert out.loc["100101", "short_description"] == demo_data.RECORDS[0]["Short Description"]
    assert out.loc["300303", "long_description"] == "Model long text."  # page rejected, model text kept
    assert pd.read_csv(changes)["article_id"].astype(str).tolist() == ["200202"]
