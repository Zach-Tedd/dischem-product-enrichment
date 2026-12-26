# Two specialist passes with Qwen3-VL-4B-Instruct (fp16) on one T4 each.
#   V9_PASS=extract : structured fields only (all pack photos, larger images, OCR text, 2 category-matched examples)
#   V9_PASS=text    : online_name / short / long description only (3 category-matched examples, no invented facts)
# Evidence = the product's own record + its own photos + OCR of those photos. No sibling or unlabelled rows.
import gc, glob, json, os, re, sys, time

import pandas as pd
from PIL import Image

PASS = os.environ.get("V9_PASS", "extract")
ON_KAGGLE = os.path.exists("/kaggle/input")
DATA_ROOT = "/kaggle/input" if ON_KAGGLE else os.environ.get("DATA_DIR", ".")
OUT_DIR = "/kaggle/working" if ON_KAGGLE else os.environ.get("OUT_DIR", ".")
TIME_BUDGET_MIN = float(os.environ.get("V9_BUDGET_MIN", "165"))
CFG = {"extract": dict(batch=4, max_new=600, n_ex=2, max_img=4),
       "text": dict(batch=6, max_new=320, n_ex=3, max_img=1)}[PASS]


def find(name):
    hits = glob.glob(f"{DATA_ROOT}/**/*{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def txt(v):
    return v.strip() if isinstance(v, str) and v.strip() else ""


tmpl_in = pd.read_csv(find("template_input.csv"))
tmpl_out = pd.read_csv(find("template.csv"))
test = pd.read_csv(find("Test_Masked.csv"))
imap = pd.read_excel(find("image_mapping.xlsx")).dropna(subset=["img_filename"])
imgs_by_id = imap.groupby("record_id").img_filename.apply(list).to_dict()
img_index = {os.path.basename(p): p for p in glob.glob(f"{DATA_ROOT}/**/*.jpg", recursive=True)}

# ---------- OCR evidence ----------
OCR_MAX_CHARS = 1200 if PASS == "extract" else 600
ocr = {}
for line in open(find("ocr_results.jsonl")):
    o = json.loads(line)
    if o.get("lines") and o.get("conf", 0) >= 0.5:
        ocr.setdefault(int(o["record_id"]), []).append((o["image"], o["lines"]))


def ocr_text(r):
    files = [os.path.basename(x) for x in imgs_by_id.get(int(r["record_id"]), []) if isinstance(x, str)]
    parts = []
    for img, lines in sorted(ocr.get(int(r["record_id"]), []), key=lambda t: files.index(t[0]) if t[0] in files else 99):
        good = [l for l in lines if len(re.findall(r"[A-Za-z]", l)) >= 4 or re.search(r"\d", l)]
        if good:
            parts.append(" / ".join(good))
    return " || ".join(parts)[:OCR_MAX_CHARS]


def table_lines(spec):
    if not isinstance(spec, str):
        return "(none)"
    rows = re.findall(r"<tr><td>(.*?)</td><td>(.*?)</td></tr>", spec)
    return "\n".join(f"- {k}: {v}" for k, v in rows) or "(none)"


def nut_lines(raw):
    try:
        d = json.loads(raw)
    except (TypeError, ValueError):
        return "(none)"
    nut = d.get("nutrients") or {}
    if not nut:
        return "(none)"
    lines = [f"- {k}: per_100g={v.get('per_100g')}, per_serving={v.get('per_serving')}" for k, v in nut.items()
             if isinstance(v, dict)]
    ss = d.get("serving_size")
    return (f"serving size: {ss}\n" if ss else "") + "\n".join(lines)


def record_block(r, n_img, ocr_t, desc_chars=None):
    skip = ", ".join(json.loads(r["do_not_predict_fields"])) if isinstance(r.get("do_not_predict_fields"), str) else ""
    d = txt(r["Product Description"])
    if desc_chars:
        d = d[:desc_chars]
    return f"""PRODUCT RECORD
Product Name: {txt(r['Product Name'])}
Brand: {txt(r['T_BRAND'])}
Category: {txt(r['category_group'])} / {txt(r['T_DEPARTMENT'])} / {txt(r['T_CATEGORY'])} / {txt(r['T_BMC'])}
Short Description: {txt(r['Short Description']) or '(blank)'}
Product Description: {d or '(blank)'}
Specifications:
{table_lines(r['Specifications'])}
Nutritional Information:
{nut_lines(r['Nutritional Information'])}
OCR text from the pack photos: {ocr_t or '(none)'}
Fields that do not apply (leave empty): {skip or '(none)'}
Pack photos attached: {n_img}"""


# ---------- output schemas ----------
TEXT_KEYS = ["online_name", "short_description", "long_description"]
STRUCT_SKELETON = ('{"ingredient_information":[],"storage_instructions":[],'
                   '"variant_attributes":{"shade":[],"flavour":[],"fragrance":[],"other":[]},'
                   '"product_specifications":{"pack_size":{"value":"","unit":""},"application_area":[],'
                   '"packaging_type":"","packaging_material":[],"other":[]},"weight":{"value":"","unit":""},'
                   '"dimensions":{"height":"","width":"","depth":"","unit":""},'
                   '"nutritional_information":{"serving_size":{"value":"","unit":""},"per_100g":{},"per_serving":{}}}')
TEXT_SKELETON = '{"online_name":"","short_description":"","long_description":""}'

EXTRACT_RULES = f"""TASK: extract product facts into this exact JSON object and return it on ONE line, nothing else:
{STRUCT_SKELETON}

Evidence: only the record text, the attached pack photos of this exact product and the OCR text read from them (OCR can misspell: check it against the photo). No general knowledge, no guessing. [MASKED] = hidden value: fill only if a photo shows it. Unsupported = leave empty. Never write N/A.
Be complete: list EVERY item the evidence supports - missing items cost more than extra true details.
- ingredient_information: full ingredient list in printed order, one item per ingredient; else named key ingredients/actives (e.g. "hyaluronic acid", "shea butter"); keep allergen / "may contain" statements as written.
- storage_instructions: every storage or keep-away sentence as written (e.g. "Store in a cool, dry place", "Keep out of reach of children").
- variant_attributes: shade/colour, flavour, fragrance/scent, other variant names (size range, age stage, design) - often in the product name. Not packaging colour.
- product_specifications: pack_size {{value, unit}} (count or volume/mass from name/pack); application_area (body area: Face, Lip, Hair, Body, Eye...); packaging_type seen in the photo (Bottle, Jar, Pouch, Box, Tube, Bag, Tub, Can, Blister pack, Sachet...); packaging_material (Plastic, Glass, Cardboard, Metal...); other = list of {{"attribute":..,"value":..}} for every printed claim or spec: certification (Halaal, Kosher, Vegan, Hypoallergenic, BPA Free, Paraben Free, Dermatologically tested, Cruelty free...), spf, age_range, model, fabric_composition, product_type, count, recyclable_packaging.
- weight: net weight/contents printed on the record or pack. dimensions: only labelled height/width/depth.
- nutritional_information: only from the record or a nutrition table visible in a photo; numeric values; keys like energy_kj, protein_g, carbohydrate_g, total_sugar_g, total_fat_g, saturated_fat_g, dietary_fibre_g, sodium_mg; per 100 g and per serving kept separate; serving_size {{value, unit}}."""

TEXT_RULES = f"""TASK: write the retail text for this product and return ONE line of JSON, nothing else:
{TEXT_SKELETON}

Evidence: only the record, the attached pack photo and its OCR text. No general knowledge: never add features, ages, skin types, ingredients, uses or numbers that the evidence does not state.
- online_name: brand + product name + variant + size, title case, as on the record/pack.
- short_description: if the record has a Short Description, copy it exactly. Otherwise 1-2 factual sentences on what the product is and its main stated benefit.
- long_description: start with the online_name followed by "is"/"are" and what the product is. Then its key stated features, benefits, use and warnings. 2-3 sentences, about 40-70 words, plain factual retail style, paraphrasing the record. If the record gives only a name, write ONE or TWO short sentences built only from the name, brand and category.
All three fields must be non-empty."""

# ---------- category-matched worked examples (from the 14 labelled template rows) ----------
FAMILY = {"BEAUTY": "beauty", "COSMETICS": "beauty", "BEAUTY EXPENSE": "beauty", "PERFUMERY": "beauty",
          "HAIR SALON PROFESSIONAL": "beauty", "PERSONAL CARE": "care", "BABY HYGIENE": "care", "BABY HEALTH": "care",
          "HOME SCENTS": "home", "BABY HOME AND SAFETY": "home", "BABY HARDWARE": "home", "BABY CLOTHING": "home",
          "BABY TOYS": "home", "NUTRITION CATEGORY": "food", "SPORTS RELATED": "food", "VITAMINS / HERBAL": "food",
          "BABY FOOD AND FEEDING": "food"}


def compact(cell):
    if not isinstance(cell, str) or not cell.strip():
        return None
    try:
        return json.loads(cell)
    except ValueError:
        return cell


def example_output(rid):
    ro = tmpl_out[tmpl_out.article_id == rid].iloc[0]
    if PASS == "text":
        return {k: txt(ro[k]) for k in TEXT_KEYS}
    obj = json.loads(STRUCT_SKELETON)
    for k in obj:
        v = compact(ro[k])
        if v is not None:
            obj[k] = v
    return obj


def pick_examples(r, n):
    own = int(r["record_id"])
    g = txt(r["category_group"]).upper()
    fam = FAMILY.get(g, "other")
    scored = []
    for _, t in tmpl_in.iterrows():
        tid = int(t["record_id"])
        if tid == own:
            continue  # never show a product its own answer
        tg = txt(t["category_group"]).upper()
        s = 3 * (tg == g) + 2 * (FAMILY.get(tg) == fam) + (tg.split()[0] == g.split()[0] if g and tg else 0)
        has_desc = bool(txt(t["Product Description"]))
        s += 0.5 * (has_desc == bool(txt(r["Product Description"])))  # similar evidence situation
        scored.append((s, tid))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [tid for _, tid in scored[:n]]


def examples_block(r):
    out = ""
    for tid in pick_examples(r, CFG["n_ex"]):
        ti = tmpl_in[tmpl_in.record_id == tid].iloc[0]
        out += (f"\n=== WORKED EXAMPLE ===\n{record_block(ti, 0, '', desc_chars=500)}\n"
                f"OUTPUT: {json.dumps(example_output(tid), ensure_ascii=False)}\n")
    return out


# ---------- images ----------
def load_images(r, k, side):
    files = [x for x in imgs_by_id.get(int(r["record_id"]), []) if isinstance(x, str)][:k]
    out = []
    for rel in files:
        p = img_index.get(os.path.basename(rel))
        if p:
            im = Image.open(p).convert("RGB")
            im.thumbnail((side, side))
            out.append(im)
    return out


def build_messages(r, light=False):
    if PASS == "extract":
        n = len([x for x in imgs_by_id.get(int(r["record_id"]), []) if isinstance(x, str)])
        k = 2 if light else CFG["max_img"]
        side = 448 if light else (1024 if min(n, k) <= 2 else 768)   # bigger photos so small print is readable
        rules = EXTRACT_RULES
    else:
        k, side, rules = (0 if light else 1), 640, TEXT_RULES
    ims = load_images(r, k, side)
    text = f"{rules}\n{examples_block(r)}\n=== NOW THIS PRODUCT ===\n{record_block(r, len(ims), ocr_text(r))}\nOUTPUT:"
    content = [{"type": "image", "image": im} for im in ims] + [{"type": "text", "text": text}]
    return [{"role": "user", "content": content}], len(ims)


ROWS = [("template", r) for _, r in tmpl_in.iterrows()] + [("test", r) for _, r in test.iterrows()]
print(f"[{PASS}] images on disk: {len(img_index)} | rows: {len(ROWS)}", flush=True)
print(f"[{PASS}] prompt chars (first test row): {len(build_messages(ROWS[14][1])[0][0]['content'][-1]['text'])}",
      flush=True)

if __name__ == "__main__":
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    DEVICE, MODEL = "cuda:0", "Qwen/Qwen3-VL-4B-Instruct"
    t0 = time.time()
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL, dtype=torch.float16, device_map={"": DEVICE}, attn_implementation="sdpa").eval()
    proc = AutoProcessor.from_pretrained(MODEL)
    proc.tokenizer.padding_side = "left"
    load_s = time.time() - t0
    torch.cuda.reset_peak_memory_stats()

    items = []
    for split, r in ROWS:
        msgs, n_img = build_messages(r)
        items.append((split, int(r["record_id"]), msgs, n_img, r))
    # template rows first (local check), then fewest photos / shortest prompt first so batches are even
    items.sort(key=lambda x: (x[0] != "template", x[3], len(x[2][0]["content"][-1]["text"])))

    out_path = f"{OUT_DIR}/v9_{PASS}.jsonl"
    open(out_path, "w").close()
    base_bs = bs = CFG["batch"]
    ok_streak, i, n_tok, skipped, stopped, t1 = 0, 0, 0, 0, False, time.time()

    def free():
        gc.collect()
        torch.cuda.empty_cache()

    def generate(msgs):
        inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                          return_dict=True, return_tensors="pt", padding=True).to(DEVICE)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=CFG["max_new"], do_sample=False)
        new = out[:, inputs["input_ids"].shape[1]:].cpu()
        del inputs, out
        return new

    while i < len(items):
        if time.time() - t1 > TIME_BUDGET_MIN * 60:
            stopped = True
            print(f"[{PASS}] time budget reached at {i}/{len(items)}", flush=True)
            break
        chunk = items[i:i + bs]
        try:
            new = generate([c[2] for c in chunk])
        except torch.cuda.OutOfMemoryError:
            free()
            ok_streak = 0
            if bs > 1:
                bs = max(1, bs // 2)
                print(f"[{PASS}] OOM -> batch {bs} (temporary)", flush=True)
                continue
            c = chunk[0]
            try:
                new = generate([build_messages(c[4], light=True)[0]])
                print(f"[{PASS}] OOM -> light retry ok {c[1]}", flush=True)
            except torch.cuda.OutOfMemoryError:
                free()
                skipped += 1
                print(f"[{PASS}] OOM -> skipped {c[1]}", flush=True)
                i += 1
                continue
        texts = proc.batch_decode(new, skip_special_tokens=True)
        with open(out_path, "a") as f:
            for c, t, ids in zip(chunk, texts, new):
                k = int((ids != proc.tokenizer.pad_token_id).sum())
                n_tok += k
                f.write(json.dumps({"split": c[0], "record_id": c[1], "n_images": c[3], "n_out_tokens": k,
                                    "text": t}, ensure_ascii=False) + "\n")
        i += len(chunk)
        free()
        ok_streak += 1
        if bs < base_bs and ok_streak >= 3:       # OOM was one heavy batch: go back up
            bs = min(base_bs, bs * 2)
            ok_streak = 0
        if i % 30 < len(chunk) or i == len(items):
            print(f"[{PASS}] {i}/{len(items)} rows {time.time() - t1:.0f}s batch {bs}", flush=True)

    gen_s = time.time() - t1
    st = {"pass": PASS, "load_s": round(load_s, 1), "gen_s": round(gen_s, 1), "rows_done": i,
          "test_rows_done": sum(1 for l in open(out_path) if '"split": "test"' in l), "skipped": skipped,
          "stopped_by_budget": stopped, "out_tokens": n_tok, "total_min_incl_load": round((load_s + gen_s) / 60, 1),
          "peak_gpu_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 2)}
    json.dump(st, open(f"{OUT_DIR}/v9_{PASS}_stats.json", "w"), indent=1)
    print(json.dumps(st), flush=True)
