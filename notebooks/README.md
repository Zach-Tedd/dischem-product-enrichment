# Kaggle notebooks

Each notebook is self-contained (it writes its script and runs it). Attach the competition dataset as
Kaggle input; outputs go to `/kaggle/working`. Outputs are stripped before commit.

| Order | Notebook | Accelerator | Internet | Produces |
|---|---|---|---|---|
| 1 | `dischem_ocr_cpu.ipynb` | None | On (pip) | `ocr_results.jsonl` |
| 2 | `dischem_full_run_v3.ipynb` | GPU T4 | On (pip, model download) | structured model answers (JSONL) |
| 2b | `dischem_v9_two_pass.ipynb` | GPU T4 | On | two-pass variant (experiment) |
| 3 | `dischem_v12_descriptions.ipynb` | GPU T4 | On | `v12_text.jsonl` (descriptions) |
| 4 | `dischem_archive_pages_v4.ipynb` | None | On | archived pages by exact SKU |
| 5 | `dischem_archive_finish_v5.ipynb` | None | On | second, targeted archive pass (needs a `finish_targets.json` input built from the first pass; not published) |

Then on any CPU:

```bash
python -m dischem.pipeline merge    --records data/Test_Masked.csv --model <answers.jsonl> --ocr <ocr_results.jsonl> --sample data/SampleSubmission.csv --out results/base.csv
python -m dischem.pipeline assemble --base results/base.csv --records data/Test_Masked.csv --text <v12_text.jsonl> --out data/s1_submission.csv
make reproduce   # archived-page step + validation -> results/submission_v15a.csv
```
