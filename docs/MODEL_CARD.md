# Model card

- **Model:** Qwen3-VL-4B-Instruct (open weights), fp16, Hugging Face transformers, batched greedy decoding (`do_sample=False`). See the model's own page for its licence.
- **Hardware:** one Kaggle Tesla T4 (16 GB), free tier. OCR (RapidOCR) ran on CPU.
- **Role in the pipeline:** reads the record text and up to a few pack photos and answers with one JSON object for all 10 fields. Its answer is *not* used directly: `dischem.merge` lets values printed in the record override it, drops variant values with no word-level evidence in the record or OCR text, rejects weights that are volumes or serving sizes, and never takes nutrition numbers from it. A second text-only pass writes long descriptions for products that have a source description.
- **Prompt:** an exact JSON skeleton of the submission schema, one worked example, the record fields, and the pack images.
- **Efficiency (measured, run v3):** 7.1 s per product, 49.9 output tokens/s, 14.0 GB peak GPU memory, 141 min for 1,157 products including load. Description pass: 53.5 min. OCR: 53 min on CPU.
- **Alternatives tried:** Qwen3-VL-8B in 4-bit matched the 4B fp16 model on the labelled rows (kept 4B for speed); vLLM did not run on the T4 (Turing).
- **Evaluation:** Zindi public leaderboard (overall = mean of 10 fields; text by an LLM judge, structured by pooled F1). Probe result: text fields 2.30 of 3 points, structured fields 4.00 of 7. Locally, only a token-level proxy on 14 labelled rows was available (`dischem.scoring`), used for direction only.
- **Intended use:** filling catalogue fields from a product's own record and photos, with every structured value traceable to that record, its photos or its own archived page.
- **Not for:** inventing facts that are not printed anywhere (package weights, dimensions, storage defaults) — the scorer penalises them and the competition rules forbid them.
- **Known failure modes:**
  - extra items read from photos are often wrong and lowered the score (−0.10 field-points in v13b);
  - truncated JSON on long answers (repaired with `json-repair`, else the product falls back to rules);
  - weight confused with volume or serving size (filtered by `plausible_weight`);
  - running the structured pass and the description pass back to back takes about 3.3 h on one T4, above the competition's 3-hour limit for a single final run.
