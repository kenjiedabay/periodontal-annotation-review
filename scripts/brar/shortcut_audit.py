"""BRAR shortcut audit: can trivial image/age features predict Level? (read-only, no pandas)
Usage: python scripts/brar/shortcut_audit.py --root "datasets/sources/brar/BRAR-anchored multimodal dataset" --out artifacts/brar-shortcut
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def find_col(row, names):
    low = {k.lower().strip(): k for k in row}
    for n in names:
        if n in low:
            return low[n]
    raise KeyError(f"none of {names} in {list(row)}")


def image_stats(path):
    with Image.open(path) as im:
        w, h = im.size
        q = getattr(im, "quantization", None) or {}
        qmean = float(np.mean([np.mean(list(t)) for t in q.values()])) if q else float("nan")
        g = np.asarray(im.convert("L").resize((min(w, 512), max(1, int(h * min(w, 512) / w)))), np.float32)
    H, W = g.shape
    b = max(1, int(0.05 * min(H, W)))
    border = np.concatenate([g[:b].ravel(), g[-b:].ravel(), g[:, :b].ravel(), g[:, -b:].ravel()])
    p = np.percentile(g, [1, 5, 50, 95, 99])
    size = path.stat().st_size
    return {"width": w, "height": h, "aspect": w / h, "file_kb": size / 1024, "bytes_per_px": size / (w * h),
            "mean": float(g.mean()), "std": float(g.std()), "p01": float(p[0]), "p05": float(p[1]),
            "p50": float(p[2]), "p95": float(p[3]), "p99": float(p[4]),
            "border_mean": float(border.mean()), "border_std": float(border.std()),
            "top_mean": float(g[: H // 5].mean()), "bottom_mean": float(g[-H // 5:].mean()),
            "frac_black": float((g < 5).mean()), "frac_white": float((g > 250).mean()), "jpeg_q_mean": qmean}


def cv_scores(X, y, model_fn, seed, folds=5):
    skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    acc, f1 = [], []
    for tr, te in skf.split(X, y):
        pred = model_fn().fit(X[tr], y[tr]).predict(X[te])
        acc.append(accuracy_score(y[te], pred)); f1.append(f1_score(y[te], pred, average="macro"))
    return {"acc_mean": float(np.mean(acc)), "acc_sd": float(np.std(acc)),
            "macro_f1_mean": float(np.mean(f1)), "macro_f1_sd": float(np.std(f1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    with open(a.root / "meta_data.csv", newline="", encoding="utf-8-sig") as f:
        meta = list(csv.DictReader(f))
    fcol = find_col(meta[0], ["file name", "filename", "file_name"])
    lcol, acol = find_col(meta[0], ["level"]), find_col(meta[0], ["age"])

    index = {}
    for p in a.root.rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            index[p.name.lower()] = p
            index[p.stem.lower()] = p

    rows, missing = [], []
    for r in meta:
        k = str(r[fcol]).strip().lower()
        p = index.get(k) or index.get(Path(k).stem)
        if p is None:
            missing.append(k); continue
        rows.append({"file": k, "level": int(float(r[lcol])), "age": float(r[acol]), **image_stats(p)})

    feats = [c for c in rows[0] if c not in {"file", "level", "age"}]
    Ximg = np.array([[r[c] for c in feats] for r in rows], float)
    med = np.nanmedian(Ximg, axis=0)
    med = np.where(np.isnan(med), 0.0, med)
    Ximg = np.where(np.isnan(Ximg), med, Ximg)
    age = np.array([[r["age"]] for r in rows], float)
    y = np.array([r["level"] for r in rows])

    with (a.out / "image_stats.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))
    rf = lambda: RandomForestClassifier(300, class_weight="balanced", random_state=a.seed, n_jobs=-1)
    show = ["width", "height", "file_kb", "mean", "std", "border_mean", "jpeg_q_mean"]
    per_level = {}
    for lv in sorted(set(y.tolist())):
        m = y == lv
        per_level[int(lv)] = {c: round(float(np.nanmean([r[c] for r, k in zip(rows, m) if k])), 2) for c in show}
        per_level[int(lv)]["age"] = round(float(age[m].mean()), 2)

    res = {"n_images": len(rows), "missing_files": missing[:20],
           "majority_class_accuracy": float(np.bincount(y)[1:].max() / len(y)),
           "per_level_means": per_level,
           "image_stats_only_logreg": cv_scores(Ximg, y, lr, a.seed),
           "image_stats_only_rf": cv_scores(Ximg, y, rf, a.seed),
           "age_only_logreg": cv_scores(age, y, lr, a.seed),
           "age_plus_image_stats_rf": cv_scores(np.hstack([Ximg, age]), y, rf, a.seed)}
    (a.out / "shortcut_audit.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()