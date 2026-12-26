# Experiment log

Every leaderboard submission had one question behind it. Scores are the Zindi **public** leaderboard
(about 30% of the 1,157 test products; differences under ~0.004 are within noise). 15 submissions
were used in total; the 14 with recorded scores are below.

| # | Date (2026) | Submission | Question it answered | Public score | What I learned |
|---|---|---|---|---|---|
| 1 | 2 Dec | v2 model merge | Does a small VLM plus record rules beat rules alone? | 0.6030 | Baseline for the model pipeline. |
| 2 | 5 Dec | v3 new prompt | Does a strict JSON skeleton, one worked example and the pack photos help? | 0.6274 | +0.024. Prompt structure mattered most. ⚠️ This run also showed the model a sibling variant's record as context, which the organisers later ruled out, so v3 outputs from those products were not used in later files. |
| 3 | 5–6 Dec | v4a probe: v3 text + v2 structured | Where did v3's gain come from? | 0.5999 | Swapping v3's structured fields for v2's lost 0.0275, and v3's text was no better than v2's: the gain was in the structured fields. |
| 4 | 6 Dec | v5a precision filters | Does removing doubtful structured values help? | 0.6195 | No (−0.008). Under pooled F1 where only *wrong* extras are penalised, removing values costs recall. |
| 5 | 6 Dec | v6 union of v3 + v2 values | Does adding values from two runs help? | 0.6287 | Slightly (+0.0013). Recall matters more than precision here. |
| 6–7 | 7 Dec | v10a / v10b: new text + union of all extras | Can several improvements be stacked at once? | 0.6142 / 0.6092 | No. Too many changes at once hid which one hurt. Rule from here on: **one change per submission**. |
| 8 | 8 Dec | **S1** compliant rebuild | Clean, rule-compliant file: no sibling context, names = tidied record name, long descriptions from a dedicated text pass, short = the record's own short description | **0.6304** | Compliant baseline for everything after. |
| 9 | 8 Dec | S2 probe: S1 with the 3 text fields blank | How many points do text fields earn? | 0.4001 | Text = 10 × (0.6304 − 0.4001) = **2.30 of 3 points**; structured = **4.00 of 7**. The weak side is structured. |
| 10 | 9 Dec | v13a storage default | Is "Store in a cool, dry place." the reference's default storage line? | 0.6347 | Yes (+0.0043), but the 10 Dec staff ruling disallowed unsupported defaults, so v13a is **not** a valid final file. |
| 11 | 9 Dec | v13b + photo/OCR extras | Do extra values read from photos help? | 0.6245 | No (−0.0102 vs v13a, = −0.10 field-points). Wrong items are penalised. |
| 12 | 10 Dec | v14a precision removals | Remove weights/dimensions/ingredients not found in record or OCR text? | 0.6343 | Neutral. |
| 13 | 10 Dec | v14b exact-claim additions | Add claims stated word for word ("paraben free"), scent, packaging from the name? | 0.6339 | Neutral. |
| 14 | 11 Dec | **v15a** archived-page descriptions | Do real page descriptions help the 80 products whose record has none? | **0.6333** | +0.0029 over S1. Works per product (estimated ≈ +0.2 per text field on the changed products), but changing 7% of products cannot move the overall score much. |

**Final standing (public board at close, 14 Dec):** rank 169 of 531 active participants. The board
shows 0.6347 (v13a, a later-disallowed default); the best rule-compliant score is **0.6333 (v15a)**.
Private leaderboard: revealed 29 Jan 2027.

## Offline experiments that shaped the submissions
- **Model size:** Qwen3-VL-8B in 4-bit scored the same as Qwen3-VL-4B in fp16 on the labelled rows, so the faster 4B model was kept.
- **Serving engine:** vLLM did not run on the T4 (Turing, sm75); Hugging Face transformers with batched generation was used (run v3: 7.1 s per product, 49.9 tokens/s, 14.0 GB peak GPU memory).
- **Name rule:** 13 of 14 reference names equal the record's own name with casing tidied, so `online_name` is a rule, not a model output.
- **Sources:** the live retailer site blocked cloud servers; archived copies gave 329 exact-SKU pages (see `DATA_CARD.md`).
