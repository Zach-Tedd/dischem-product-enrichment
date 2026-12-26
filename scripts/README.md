# Scripts (kept as they were run)

These are the research scripts behind the results, kept unchanged apart from repo-relative paths.
The cleaned, typed and tested versions of the core logic live in `src/dischem/`.

## `gpu/` — run on a Kaggle T4 (the notebooks in `../notebooks/` embed these)
| Script | What it does | Runtime (measured) |
|---|---|---|
| `ocr_run.py` | RapidOCR over every pack photo (CPU) | 53 min |
| `full_run_v3.py` | Qwen3-VL-4B structured extraction for all products | 141 min |
| `run_v9.py` | two-pass variant (extract, then text) | ~143 min extract pass |
| `run_v12_text.py` | long/short descriptions for products with a source description | 53.5 min |

## `analysis/` — the gap analysis (CPU, needs `data/` and `results/submission_v15a.csv`)
| Script | Question |
|---|---|
| `s0_template_sources.py` | Where does each reference value of the 14 labelled rows come from? |
| `s1_template_siblings.py` | Would a sibling product's values match the references? |
| `s2_loo.py`, `s9_loo_by_group.py` | Leave-one-out: how often does a sibling have exactly the same weight/dimensions? |
| `s3_test_apply.py` | How many test products could such a rule reach? |
| `s4_holdout_detail.py` | Accuracy on test products whose own values are visible |
| `s5_volume_model.py` | Can catalogue columns predict weight/dimensions? |
| `s6_expected.py` | Expected pooled-F1 and overall change for each option |
| `s7_storage_template_sim.py`, `s8_near_dupes.py` | Storage-line and near-duplicate checks |

Run with `make analysis` (outputs go to `results/analysis/`).
