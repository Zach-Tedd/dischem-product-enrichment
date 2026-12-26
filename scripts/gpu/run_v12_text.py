# Description pass with Qwen3-VL-4B-Instruct (fp16) on one T4.
# Long description = condensed rewrite of the product's own description, length scaled to the source (0.6 x words, 40-120);
# products without a description get 2-3 sentences from name, category, one pack photo and its OCR text.
# Evidence = the product's own record + its own photos + OCR of those photos. No sibling or unlabelled rows.
import gc, glob, json, os, re, sys, time

import pandas as pd
from PIL import Image

PASS = "text12"
ON_KAGGLE = os.path.exists("/kaggle/input")
DATA_ROOT = "/kaggle/input" if ON_KAGGLE else os.environ.get("DATA_DIR", ".")
OUT_DIR = "/kaggle/working" if ON_KAGGLE else os.environ.get("OUT_DIR", ".")
TIME_BUDGET_MIN = float(os.environ.get("V12_BUDGET_MIN", "150"))
CFG = dict(batch=6, max_new=360)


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
OCR_MAX_CHARS = 700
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



# ---------- v12 text pass: descriptions in the answer key's style ----------
SKEL = '{"short_description":"","long_description":""}'


def src_words(r):
    return len(txt(r["Product Description"]).split())


def target_words(r):
    n = src_words(r)
    return max(40, min(120, round(0.6 * n))) if n else 45


RULES_DESC = """TASK: rewrite this product's description for a retail catalogue and return ONE line of JSON, nothing else:
{"short_description":"","long_description":""}

- long_description: one flowing paragraph of about {N} words. Condense the Product Description, Key Features and Usage text: keep EVERY product fact (what the product is, features, key ingredients or actives with their numbers, benefits, claims such as fragrance-free or vegan, how to use it, safety notes), in the source's order. Drop marketing fluff, brand history and repetition. Start with the product name or with what the product is.
- short_description: copy the record's Short Description exactly.
- Facts only from the record. Never add anything the record does not state."""

RULES_NODESC = """TASK: write catalogue text for this product and return ONE line of JSON, nothing else:
{"short_description":"","long_description":""}

The record has no description, so use only the product name, brand, category, the attached pack photo and its OCR text.
- long_description: about {N} words, 2-3 sentences. Start with the exact product name followed by "is"/"are" and what the product is (from the name and category), then the features, claims, variant and size that the name, photo or OCR text show.
- short_description: one sentence of about 20-30 words saying what the product is and its main stated feature.
- Never invent ingredients, ages, skin types, benefits or numbers that the evidence does not show. Both fields must be non-empty."""

TEMPLATE_IN = tmpl_in.set_index("record_id")
TEMPLATE_OUT = tmpl_out.set_index("article_id")


def pick(r, n):
    own = int(r["record_id"])
    has = bool(txt(r["Product Description"]))
    g = txt(r["category_group"]).upper()
    scored = []
    for tid, t in TEMPLATE_IN.iterrows():
        if int(tid) == own or bool(txt(t["Product Description"])) != has:
            continue  # same evidence situation only; never the product itself
        tg = txt(t["category_group"]).upper()
        s = 3 * (tg == g) + 2 * (FAMILY.get(tg) == FAMILY.get(g, "x")) + (tg.split()[0] == g.split()[0] if g and tg else 0)
        scored.append((-s, int(tid)))
    return [tid for _, tid in sorted(scored)[:n]]


FAMILY = {"BEAUTY": "beauty", "COSMETICS": "beauty", "BEAUTY EXPENSE": "beauty", "PERFUMERY": "beauty",
          "HAIR SALON PROFESSIONAL": "beauty", "PERSONAL CARE": "care", "BABY HYGIENE": "care", "BABY HEALTH": "care",
          "HOME SCENTS": "home", "BABY HOME AND SAFETY": "home", "BABY HARDWARE": "home", "BABY CLOTHING": "home",
          "BABY TOYS": "home", "NUTRITION CATEGORY": "food", "SPORTS RELATED": "food", "VITAMINS / HERBAL": "food",
          "BABY FOOD AND FEEDING": "food"}


def text_block(r, ocr_t, n_img, desc_chars=None):
    d = txt(r["Product Description"])
    if desc_chars:
        d = d[:desc_chars]
    return f"""PRODUCT RECORD
Product Name: {txt(r['Product Name'])}
Brand: {txt(r['T_BRAND'])}
Category: {txt(r['category_group'])} / {txt(r['T_DEPARTMENT'])} / {txt(r['T_CATEGORY'])}
Short Description: {txt(r['Short Description']) or '(blank)'}
Product Description: {d or '(blank)'}
OCR text from the pack photo: {ocr_t or '(none)'}
Pack photos attached: {n_img}"""


def build_messages(r, light=False):
    has = bool(txt(r["Product Description"]))
    rules = (RULES_DESC if has else RULES_NODESC).replace("{N}", str(target_words(r)))
    ex = ""
    for tid in (pick(r, 2) if has else []):   # no-desc answers hold facts absent from inputs: no examples there
        ti = TEMPLATE_IN.loc[tid].copy()
        ti["record_id"] = tid
        to = TEMPLATE_OUT.loc[tid]
        out = {"short_description": txt(to["short_description"]), "long_description": txt(to["long_description"])}
        ex += f"\n=== WORKED EXAMPLE ===\n{text_block(ti, '', 0, desc_chars=1200)}\nOUTPUT: {json.dumps(out, ensure_ascii=False)}\n"
    ims = [] if (has or light) else load_images(r, 1, 640)
    text = f"{rules}\n{ex}\n=== NOW THIS PRODUCT ===\n{text_block(r, '' if has else ocr_text(r), len(ims))}\nOUTPUT:"
    content = [{"type": "image", "image": im} for im in ims] + [{"type": "text", "text": text}]
    return [{"role": "user", "content": content}], len(ims)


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


ROWS = [("template", r) for _, r in tmpl_in.iterrows()] + [("test", r) for _, r in test.iterrows()]
print(f"[{PASS}] images on disk: {len(img_index)} | rows: {len(ROWS)}", flush=True)
print(f"[{PASS}] prompt chars (first test row): {len(build_messages(ROWS[14][1])[0][0]['content'][-1]['text'])}", flush=True)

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

    out_path = f"{OUT_DIR}/v12_text.jsonl"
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
    json.dump(st, open(f"{OUT_DIR}/v12_text_stats.json", "w"), indent=1)
    print(json.dumps(st), flush=True)
