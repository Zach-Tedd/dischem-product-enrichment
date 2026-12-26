# Dis-Chem product data enrichment

![ci](https://github.com/Zach-Tedd/dischem-product-enrichment/actions/workflows/ci.yml/badge.svg)

**Filling in 10 catalogue fields for 1,157 retail products with a small open vision-language model, record
rules and archived product pages — on a free 16 GB GPU, for $0. Rule-compliant public score 0.633
(public rank 169 of 531), and a field-by-field explanation of why the leaders reached 0.75.**

## The problem
Dis-Chem, a South African pharmacy and retail chain, sells thousands of health, beauty, baby and food
products online (the competition data alone covers about 15,000). Many product records are incomplete: missing descriptions, ingredient lists,
sizes, storage instructions or nutrition values. Incomplete records hurt search, product comparison,
allergy and dietary decisions, and trust. Filling them by hand does not scale.

The [Zindi Dis-Chem Product Data Enrichment Challenge](https://zindi.africa/competitions/dischem-product-data-entichment-challenge)
(13 Nov – 14 Dec 2026) asked for an automated pipeline that writes 10 fields per product from the
product's own record and pack photos:

- **3 text fields** — online name, short description, long description — scored 0–1 by an LLM judge against a reference;
- **7 structured fields** — ingredients, storage, variant attributes, product specifications, weight, dimensions, nutrition — scored by pooled F1 (wrong extra values count against you).

Constraints: open models only, a single GPU of at most 24 GB, under 3 hours and $20 for the final run,
and — from a 10 Dec ruling — no guessed or default facts; outside sources only for the exact product
and variant, documented and reproducible.

**Why I took it on:** to build a complete, constrained ML pipeline end to end — data, model, rules,
evaluation, sourcing — with no budget, and to find out how far a 4B-parameter open model gets on real
catalogue data.

## Results

| Metric | Value | Split | Hardware | Log |
|---|---|---|---|---|
| Overall score, rule-compliant (v15a) | **0.6333** | Zindi public leaderboard (~30% of products) | Kaggle T4 16 GB + CPU, $0 | [EXPERIMENTS.md](docs/EXPERIMENTS.md) |
| Public rank at close | 169 of 531 active | public leaderboard (ranked on the 0.6347 file, see below) | | |
| Leader (for context) | 0.7531 | public leaderboard | | |
| Private leaderboard | _revealed 29 Jan 2027_ | 70% of products | | |

The public board displays 0.6347 for this team: that file used a default storage line the organisers
later disallowed, so it is not the headline result. Other publicly reported free-GPU pipelines scored
0.594–0.598; rules-only pipelines 0.32–0.42.

**Measured, not guessed:** blanking the 3 text fields in an otherwise identical submission (0.6304 → 0.4001)
shows text earns **2.30 of 3 points** and structured fields **4.00 of 7** (`dischem.probe`).

## How it works

```mermaid
flowchart LR
    R[Product record] --> RU[Record rules<br/>spec table, nutrition JSON,<br/>ingredient list, sizes]
    P[Pack photos] --> OCR[RapidOCR<br/>CPU]
    P --> VLM[Qwen3-VL-4B<br/>T4, fp16]
    R --> VLM
    RU --> M[Evidence-first merge]
    VLM --> M
    OCR --> M
    M --> S1[S1: tidied names +<br/>description pass]
    A[Wayback Machine<br/>archived product pages] --> SKU{Exact 18-digit<br/>SKU match?}
    SKU -- yes --> E[Page descriptions for<br/>records with none]
    S1 --> E
    E --> V[Validate] --> F[submission_v15a.csv]
```

1. **Record rules** (`dischem.rules`): everything printed in the record — specification table, nutrition JSON, explicit ingredient lists, "Storage:" lines, sizes in the name.
2. **Vision-language model** (`notebooks/`, Qwen3-VL-4B-Instruct, fp16, one T4): one JSON answer per product from the record and pack photos (7.1 s per product).
3. **Evidence-first merge** (`dischem.merge`): record values override the model; a model variant value is kept only if its words appear in the record or OCR text; weights that are really volumes or serving sizes are rejected; nutrition never comes from the model.
4. **Names and descriptions** (`dischem.names`, `pipeline assemble`): online name = the record's own name, tidied (matches 13 of 14 references); short = the record's own short description; long = a dedicated text pass.
5. **Archived pages** (`dischem.archive`, `dischem.enrich`): the live retailer site blocked cloud servers, so I used Wayback Machine copies instead — 18,332 archived product URLs, **329 accepted only on an exact SKU match**, each stored with its capture date. Page descriptions filled the 80 products whose record had none (+0.0029).
6. **Validation** (`dischem.schema`): columns, ids, JSON cells and blanked do-not-predict fields, before every upload.

## What I learned
- **Find out where the answers come from first.** Most reference weights and dimensions are warehouse measurements printed nowhere in the data — a data-access gap, not a modelling one ([GAP_ANALYSIS.md](docs/GAP_ANALYSIS.md)).
- **Measure before optimising.** One probe submission split the score into text vs structured and redirected the work.
- **One change per submission.** Stacking several changes once dropped the score to 0.609 with no way to tell why.
- **Under pooled F1 with tolerant extras, recall beats caution** — but wrong extras still cost points (photo-read extras: −0.10 field-points).
- **A small model is enough when the rules carry the facts.** An 8B model scored the same as the 4B one.
- **Staying within the rules has a cost and I accepted it:** a storage default (+0.0043, measured) and copying values between product variants (an estimated +0.003 to +0.010) were both disallowed, so neither is in the final file.

## Reproduce

```bash
git clone https://github.com/Zach-Tedd/dischem-product-enrichment && cd dischem-product-enrichment
make setup
make check        # lint, strict type check, 30 tests
make demo         # synthetic end-to-end run -> results/results.json (no competition data needed)
# with the competition data in data/ (see docs/DATA_CARD.md):
make reproduce    # rebuilds the final submission -> results/submission_v15a.csv
make analysis     # gap-analysis scripts -> results/analysis/
```

`make reproduce` regenerates the uploaded final file **byte for byte** (SHA-256 `21a5f9bd…ec72574`) from the
S1 file and the archived pages; `pipeline assemble` likewise regenerates S1 exactly from its inputs. The GPU
stages run as Kaggle notebooks (run order in [notebooks/README.md](notebooks/README.md)). Leaderboard scores
can only come from Zindi's hidden scorer.

## Repository map
| Path | Contents |
|---|---|
| `src/dischem/` | typed, tested package: rules, merge, names, SKU check, page text, archive collector, validation, probe arithmetic, local proxy scorer, CLI |
| `tests/` | 30 tests on synthetic data (89% coverage) |
| `notebooks/` | Kaggle notebooks for OCR, model runs and archive collection |
| `scripts/` | research scripts as run: GPU stages and the gap analysis |
| `docs/` | [experiment log](docs/EXPERIMENTS.md), [gap analysis](docs/GAP_ANALYSIS.md), [data card](docs/DATA_CARD.md), [model card](docs/MODEL_CARD.md) |

## Limitations
- **The ceiling is the data:** weight, dimensions, storage and packaging for most products are not in any source I could legally use, so those fields stay mostly empty.
- **Time limit:** the structured pass (141 min) and the description pass (53.5 min) take about 3.3 h back to back on one T4, above the 3-hour limit for a single final run. They were run as separate sessions.
- **Structured base:** the structured fields in S1 were assembled from model runs during the competition; `pipeline merge` implements the same merge policy, but a fresh run gives a close, not identical, file.
- **Evaluation:** only 14 labelled rows; the official text scorer is an LLM judge, so the local proxy (token F1) shows direction only.
- **No competition data is published** here; it belongs to Dis-Chem/Zindi.

## Model card
[docs/MODEL_CARD.md](docs/MODEL_CARD.md)

MIT licence (see [LICENSE](LICENSE)).
