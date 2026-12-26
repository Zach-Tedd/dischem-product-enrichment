# %% [setup]
# CPU-only OCR pass over every product image of the test + template rows.
# Output: ocr_results.jsonl (one line per image: record_id, image, lines in reading order, mean confidence)
#         ocr_stats.json (timing + how many images mention ingredients / nutrition / storage / weight)
# Runs on a Kaggle notebook with Accelerator = None (no GPU quota used).
import os, subprocess, sys
ON_KAGGLE = os.path.exists("/kaggle/input")
if ON_KAGGLE:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rapidocr_onnxruntime"], check=True)

# %% [data]
import glob, json, re, time
from multiprocessing import Pool
import pandas as pd
from PIL import Image

DATA_ROOT = "/kaggle/input" if ON_KAGGLE else os.environ.get("DATA_DIR", ".")
OUT_DIR = "/kaggle/working" if ON_KAGGLE else os.environ.get("OUT_DIR", ".")
TIME_BUDGET_MIN = 150
MIN_SIDE = 1280      # upscale small photos so small print is readable
MAX_SIDE = 2400      # cap very large photos (speed)


def find(name):
    hits = glob.glob(f"{DATA_ROOT}/**/*{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


test = pd.read_csv(find("Test_Masked.csv"))
tmpl = pd.read_csv(find("template_input.csv"))
imap = pd.read_excel(find("image_mapping.xlsx")).dropna(subset=["img_filename"])
img_index = {os.path.basename(p): p for p in glob.glob(f"{DATA_ROOT}/**/*.jpg", recursive=True)}
ids = set(test.record_id) | set(tmpl.record_id)
jobs = [(int(r.record_id), os.path.basename(r.img_filename)) for r in imap.itertuples() if r.record_id in ids]
jobs = [(rid, f) for rid, f in jobs if f in img_index]
print(f"images on disk: {len(img_index)} | images to OCR: {len(jobs)} | products: {len({j[0] for j in jobs})}")

# %% [ocr]
_ocr = None


def _init():
    global _ocr
    from rapidocr_onnxruntime import RapidOCR
    _ocr = RapidOCR()


def reading_order(res):
    """Group detected boxes into text lines (by vertical overlap), left to right; keep column gaps as ' | '."""
    items = []
    for box, text, score in res or []:
        xs = [p[0] for p in box]; ys = [p[1] for p in box]
        items.append({"x0": min(xs), "x1": max(xs), "y0": min(ys), "y1": max(ys), "t": text, "s": float(score)})
    items.sort(key=lambda d: (d["y0"] + d["y1"]) / 2)
    lines = []
    for it in items:
        h = it["y1"] - it["y0"]
        cy = (it["y0"] + it["y1"]) / 2
        if lines and abs(cy - lines[-1]["cy"]) < 0.5 * max(h, lines[-1]["h"]):
            lines[-1]["items"].append(it)
        else:
            lines.append({"cy": cy, "h": h, "items": [it]})
    out = []
    for ln in lines:
        segs = sorted(ln["items"], key=lambda d: d["x0"])
        txt = segs[0]["t"]
        for a, b in zip(segs, segs[1:]):
            gap = b["x0"] - a["x1"]
            txt += (" | " if gap > 1.5 * ln["h"] else " ") + b["t"]
        out.append(txt)
    conf = sum(i["s"] for i in items) / len(items) if items else 0.0
    return out, conf


def work(job):
    rid, fname = job
    t = time.time()
    try:
        im = Image.open(img_index[fname]).convert("RGB")
        w, h = im.size
        scale = 1.0
        if max(w, h) < MIN_SIDE:
            scale = MIN_SIDE / max(w, h)
        elif max(w, h) > MAX_SIDE:
            scale = MAX_SIDE / max(w, h)
        import numpy as np
        views = [im]
        if scale != 1.0:
            views.append(im.resize((int(w * scale), int(h * scale)), Image.BICUBIC))
        best = ([], 0.0)
        for v in views:  # detection varies with scale: keep the view that reads the most text
            res, _ = _ocr(np.array(v)[:, :, ::-1])   # BGR like cv2
            cand = reading_order(res)
            if sum(map(len, cand[0])) > sum(map(len, best[0])):
                best = cand
        lines, conf = best
        return {"record_id": rid, "image": fname, "size": [w, h], "lines": lines, "conf": round(conf, 3),
                "sec": round(time.time() - t, 2)}
    except Exception as e:  # never stop the whole run for one bad image
        return {"record_id": rid, "image": fname, "lines": [], "conf": 0.0, "error": repr(e)[:200]}


if __name__ == "__main__":
    out_path = f"{OUT_DIR}/ocr_results.jsonl"
    done = set()
    if os.path.exists(out_path):  # resume
        done = {json.loads(l)["image"] for l in open(out_path)}
    todo = [j for j in jobs if j[1] not in done]
    t0 = time.time()
    n_proc = max(1, os.cpu_count() or 1)
    print(f"workers: {n_proc} | to do: {len(todo)} | already done: {len(done)}")
    with open(out_path, "a") as f, Pool(n_proc, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(work, todo, chunksize=2), 1):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            if i % 50 == 0 or i == len(todo):
                f.flush()
                el = (time.time() - t0) / 60
                print(f"{i}/{len(todo)} images | {el:.1f} min | projected {el / i * len(todo):.1f} min", flush=True)
            if (time.time() - t0) / 60 > TIME_BUDGET_MIN:
                print("time budget reached, stopping (rerun to resume)")
                pool.terminate()
                break

    # %% [stats]
    rows = [json.loads(l) for l in open(out_path)]
    kw = {"ingredients": r"ingredient|ingr[eé]dient|aqua|water,", "nutrition": r"nutrition|energy|kj|protein|carbohydrate",
          "storage": r"store |storage|keep refrigerated|cool,? dry", "weight": r"\b\d+(\.\d+)?\s?(g|kg|ml|l)\b",
          "warning": r"warning|caution|keep out of reach"}
    stats = {"images": len(rows), "errors": sum("error" in r for r in rows),
             "with_text": sum(bool(r["lines"]) for r in rows),
             "mean_sec": round(sum(r.get("sec", 0) for r in rows) / max(1, len(rows)), 2),
             "wall_min": round((time.time() - t0) / 60, 1), "workers": n_proc}
    for k, p in kw.items():
        hit = {r["record_id"] for r in rows if re.search(p, " ".join(r["lines"]).lower())}
        stats[f"products_with_{k}"] = len(hit)
    json.dump(stats, open(f"{OUT_DIR}/ocr_stats.json", "w"), indent=1)
    print(json.dumps(stats, indent=1))
