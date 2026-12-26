# %% [setup]
# Full inference run on ONE T4: Qwen3-VL-4B-Instruct (fp16).
# Prompt: exact JSON skeleton, 1 worked example, pack images, sibling-variant context.
# Rows: 13 labelled template rows (local scoring) + all 1,157 test rows. Hard time budget; unreached rows fall back to rules.
import os, subprocess, sys
ON_KAGGLE = os.path.exists("/kaggle/input")
# Kaggle images ship the google.colab package, so detect real Colab by its host marker, and Kaggle first
ON_COLAB = (not ON_KAGGLE) and os.path.exists("/var/colab/hostname")
if ON_COLAB:
    # data lives in Google Drive: MyDrive/dischem_data (CSV/XLSX files + product_images.zip)
    from google.colab import drive
    drive.mount("/content/drive")
    SRC, LOCAL = "/content/drive/MyDrive/dischem_data", "/content/data"
    os.makedirs(LOCAL, exist_ok=True)
    subprocess.run(f"cp -n {SRC}/*.csv {SRC}/*.xlsx {LOCAL}/", shell=True, check=True)
    if not os.path.exists(f"{LOCAL}/images_done"):
        subprocess.run(f"unzip -q -o {SRC}/product_images.zip -d {LOCAL}/images && touch {LOCAL}/images_done",
                       shell=True, check=True)
    os.makedirs("/content/drive/MyDrive/dischem_out", exist_ok=True)
ON_GPU_HOST = ON_KAGGLE or ON_COLAB
if ON_GPU_HOST:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.57.0", "accelerate"], check=True)
    import torch
    if not torch.cuda.is_available():
        raise SystemExit("NO GPU: set Session options > Accelerator = GPU T4 x2, then Run All again.")
    import transformers
    print("transformers", transformers.__version__, "| torch", torch.__version__)
    print("GPU:", torch.cuda.get_device_name(0))

# %% [data + prompts]
import glob, json, re, time
import pandas as pd
from PIL import Image

DATA_ROOT = "/kaggle/input" if ON_KAGGLE else "/content/data" if ON_COLAB else os.environ.get("DATA_DIR", ".")
OUT_DIR = ("/kaggle/working" if ON_KAGGLE else "/content/drive/MyDrive/dischem_out" if ON_COLAB  # Drive: survives disconnects
           else os.environ.get("OUT_DIR", "."))
TIME_BUDGET_MIN = 165                       # hard stop; leaves margin inside the 3-hour limit
EXAMPLE_IDS = [388356]                      # one worked example in the prompt (excluded from scoring)


def find(name):
    hits = glob.glob(f"{DATA_ROOT}/**/*{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


tmpl_in = pd.read_csv(find("template_input.csv"))
tmpl_out = pd.read_csv(find("template.csv"))
test = pd.read_csv(find("Test_Masked.csv"))
unl = pd.read_csv(find("unlabelled_data.csv"))
imap = pd.read_excel(find("image_mapping.xlsx")).dropna(subset=["img_filename"])
imgs_by_id = imap.groupby("record_id").img_filename.apply(list).to_dict()
img_index = {os.path.basename(p): p for p in glob.glob(f"{DATA_ROOT}/**/*.jpg", recursive=True)}
print("images on disk:", len(img_index))


def base_id(x):
    return int(x) // 1000 if int(x) >= 1_000_000 else int(x)


def txt(v):
    return v.strip() if isinstance(v, str) and v.strip() else ""


# sibling descriptions: same base product ID, from unlabelled data and from test rows that have text
sib = {}
for df in (unl, test):
    for _, r in df.iterrows():
        d = txt(r["Product Description"]) or txt(r["Short Description"])
        if d:
            sib.setdefault(base_id(r["record_id"]), []).append((int(r["record_id"]), txt(r["Product Name"]), d))


def sibling_text(r):
    own = int(r["record_id"])
    cands = [c for c in sib.get(base_id(own), []) if c[0] != own]
    if not cands or txt(r["Product Description"]):
        return ""
    rid, name, d = cands[0]
    return f"{name}: {d[:1200]}"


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


SKELETON = ('{"online_name":"","short_description":"","long_description":"","ingredient_information":[],'
            '"storage_instructions":[],"variant_attributes":{"shade":[],"flavour":[],"fragrance":[],"other":[]},'
            '"product_specifications":{"pack_size":{"value":"","unit":""},"application_area":[],"packaging_type":"",'
            '"packaging_material":[],"other":[]},"weight":{"value":"","unit":""},'
            '"dimensions":{"height":"","width":"","depth":"","unit":""},'
            '"nutritional_information":{"serving_size":{"value":"","unit":""},"per_100g":{},"per_serving":{}}}')

RULES = f"""TASK: fill this exact JSON object for the product and return it on ONE line, nothing else:
{SKELETON}

Evidence:
- Use only the record text, the sibling text (only facts true for every variant) and text clearly printed on the pack images of this exact product. No general knowledge.
- [MASKED] = hidden source value: fill it only if the pack image shows it. If a fact is unsupported, keep the empty value. Never write N/A.
- Keep qualifiers ("may help" stays "may help"). No new health, safety, suitability or free-from claims. UK English.

Fields:
- online_name: brand + product name + variant + size, title case, exact model. Never empty.
- short_description: 1-2 sentences on what it is/does. Never empty. Not the opening of long_description.
- long_description: start with the full product name and what it is for; then every supported feature, benefit, use/dosage and warning from the record, sibling text or pack (80-200 words). Never empty; if nothing is known beyond the name, one factual sentence from name and category.
- ingredient_information: the full ingredient list in printed order if the record or pack shows it (one item per ingredient); otherwise named key ingredients; keep allergen and "may contain" statements as written.
- storage_instructions: every storage sentence from the record or pack, as written.
- variant_attributes: shade/colour, flavour, fragrance/scent, other variant names (often in the product name). Not packaging colour.
- product_specifications: pack_size {{value, unit}} from name/pack; application_area; packaging_type; packaging_material; other = list of {{"attribute":..,"value":..}} e.g. certification, recyclable_packaging, model, age_range, spf.
- weight: net weight/contents printed on the record or pack. dimensions: only labelled height/width/depth.
- nutritional_information: values from the record or a nutrition table printed on the pack; numeric values; keys like energy_kj, carbohydrate_g, total_sugar_g, dietary_fibre_g, total_fat_g, saturated_fat_g, protein_g, sodium_mg; keep per 100 g and per serving separate; serving_size {{value, unit}}."""


def record_block(r, n_img, sibling):
    skip = ", ".join(json.loads(r["do_not_predict_fields"])) if isinstance(r.get("do_not_predict_fields"), str) else ""
    return f"""PRODUCT RECORD
Product Name: {txt(r['Product Name'])}
Brand: {txt(r['T_BRAND'])}
Category: {txt(r['category_group'])} / {txt(r['T_DEPARTMENT'])} / {txt(r['T_CATEGORY'])} / {txt(r['T_BMC'])}
Short Description: {txt(r['Short Description']) or '(blank)'}
Product Description: {txt(r['Product Description']) or '(blank)'}
Specifications:
{table_lines(r['Specifications'])}
Nutritional Information:
{nut_lines(r['Nutritional Information'])}
Sibling variant text: {sibling or '(none)'}
Fields that do not apply (leave empty): {skip or '(none)'}
Pack images attached: {n_img}"""


def compact(cell):
    if not isinstance(cell, str) or not cell.strip():
        return None
    try:
        return json.loads(cell)
    except ValueError:
        return cell


EXAMPLES = ""
for eid in EXAMPLE_IDS:
    ri = tmpl_in[tmpl_in.record_id == eid].iloc[0]
    ro = tmpl_out[tmpl_out.article_id == eid].iloc[0]
    obj = json.loads(SKELETON)
    for k in obj:
        v = compact(ro[k])
        if v is not None:
            obj[k] = v
    ri = ri.copy()
    ri["Product Description"] = txt(ri["Product Description"])[:600]
    EXAMPLES += f"\n=== WORKED EXAMPLE ===\n{record_block(ri, 0, '')}\nOUTPUT: {json.dumps(obj, ensure_ascii=False)}\n"


def n_images_for(r):
    """No description: up to 4 pack images. Has a description: 1 image (text already covers most facts)."""
    return 4 if not txt(r["Product Description"]) else 1


def load_images(r, k=None, side=None):
    k = k or n_images_for(r)
    files = [x for x in imgs_by_id.get(int(r["record_id"]), []) if isinstance(x, str)][:k]
    side = side or (768 if len(files) <= 2 else 640)   # more images -> smaller each
    out = []
    for rel in files:
        p = img_index.get(os.path.basename(rel))
        if p:
            im = Image.open(p).convert("RGB")
            im.thumbnail((side, side))
            out.append(im)
    return out


def build_messages(r, k=None, side=None):
    ims = load_images(r, k, side)
    sibling = sibling_text(r)
    text = f"{RULES}\n{EXAMPLES}\n=== NOW THIS PRODUCT ===\n{record_block(r, len(ims), sibling)}\nOUTPUT:"
    content = [{"type": "image", "image": im} for im in ims] + [{"type": "text", "text": text}]
    return [{"role": "user", "content": content}], len(ims), bool(sibling)


eval_rows = [("template", r) for _, r in tmpl_in.iterrows() if int(r["record_id"]) not in EXAMPLE_IDS]
test_rows = [("test", r) for _, r in test.iterrows()]
ROWS = eval_rows + test_rows
print("rows:", len(ROWS), "| sibling context in test sample:", sum(bool(sibling_text(r)) for _, r in test_rows),
      "| test rows with sibling context overall:", sum(bool(sibling_text(r)) for _, r in test.iterrows()))
print("prompt chars (first row):", len(build_messages(ROWS[0][1])[0][0]["content"][-1]["text"]))

# %% [run both models]
if ON_GPU_HOST:
    import gc
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    DEVICE, MAX_NEW = "cuda:0", 800
    CONFIGS = [("v3_4b", "Qwen/Qwen3-VL-4B-Instruct", None, 6)]
    items = []
    for split, r in ROWS:
        msgs, n_img, has_sib = build_messages(r)
        items.append((split, int(r["record_id"]), msgs, n_img, has_sib, r))
    def priority(x):
        split, r = x[0], x[5]
        group = 0 if split == "template" else (1 if not txt(r["Product Description"]) else 2)
        return (group, x[3], len(x[2][0]["content"][-1]["text"]))
    items.sort(key=priority)

    all_stats = []
    for tag, model_id, qcfg, batch in CONFIGS:
        t0 = time.time()
        kw = dict(dtype=torch.float16, device_map={"": DEVICE}, attn_implementation="sdpa")
        if qcfg is not None:
            kw["quantization_config"] = qcfg
        model = Qwen3VLForConditionalGeneration.from_pretrained(model_id, **kw).eval()
        proc = AutoProcessor.from_pretrained(model_id)
        proc.tokenizer.padding_side = "left"
        load_s = time.time() - t0
        torch.cuda.reset_peak_memory_stats()
        out_path = f"{OUT_DIR}/outputs_{tag}.jsonl"
        open(out_path, "w").close()
        n_tok, i, bs, t1 = 0, 0, batch, time.time()
        test_time, skipped, stopped = 0.0, 0, False

        def generate(msgs):
            inputs = proc.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                              return_dict=True, return_tensors="pt", padding=True).to(DEVICE)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
            new = out[:, inputs["input_ids"].shape[1]:].cpu()
            del inputs, out
            return new

        def free():
            gc.collect()
            torch.cuda.empty_cache()

        while i < len(items):
            if time.time() - t1 > TIME_BUDGET_MIN * 60:
                stopped = True
                print(f"{tag}: time budget reached, stopping at {i}/{len(items)}", flush=True)
                break
            chunk = items[i:i + bs]
            tb = time.time()
            msgs = [c[2] for c in chunk]
            try:
                new = generate(msgs)
            except torch.cuda.OutOfMemoryError:
                free()
                if bs > 1:
                    bs = max(1, bs // 2)
                    print(tag, "OOM -> batch", bs, flush=True)
                    continue
                c = chunk[0]                     # single row still too big: retry once with 2 small images
                try:
                    light, _, _ = build_messages(c[5], k=2, side=448)
                    new = generate([light])
                    print(tag, "OOM -> light retry ok", c[1], flush=True)
                except torch.cuda.OutOfMemoryError:
                    free()
                    skipped += 1
                    print(tag, "OOM -> skipped", c[1], "(rules will fill it)", flush=True)
                    i += 1
                    continue
            texts = proc.batch_decode(new, skip_special_tokens=True)
            dt = time.time() - tb
            with open(out_path, "a") as f:
                for c, t, ids in zip(chunk, texts, new):
                    k = int((ids != proc.tokenizer.pad_token_id).sum())
                    n_tok += k
                    f.write(json.dumps({"split": c[0], "record_id": c[1], "n_images": c[3], "sibling": c[4],
                                        "n_out_tokens": k, "text": t}, ensure_ascii=False) + "\n")
            test_time += dt * sum(c[0] == "test" for c in chunk) / len(chunk)
            i += len(chunk)
            free()
            print(f"{tag}: {i}/{len(items)} rows {time.time() - t1:.0f}s", flush=True)
        gen_s = time.time() - t1
        st = {"tag": tag, "model": model_id, "load_s": round(load_s, 1), "gen_s": round(gen_s, 1),
              "final_batch": bs, "out_tokens": n_tok, "tok_per_s": round(n_tok / gen_s, 1),
              "test_rows_done": sum(1 for l in open(out_path) if '"split": "test"' in l),
              "skipped": skipped, "stopped_by_budget": stopped,
              "s_per_test_row": round(test_time / max(1, sum(1 for l in open(out_path) if '"split": "test"' in l)), 2),
              "total_min_incl_load": round((load_s + gen_s) / 60, 1),
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated(0) / 1e9, 2)}
        print(json.dumps(st), flush=True)
        all_stats.append(st)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    json.dump(all_stats, open(f"{OUT_DIR}/run_stats.json", "w"), indent=2)
    print(json.dumps(all_stats, indent=2))
