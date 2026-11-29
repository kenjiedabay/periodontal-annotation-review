"""Evaluate BRAR predictions: bootstrap CIs, QWK, paired comparison, age-band breakdown. (No pandas.)
Usage: python scripts/brar/evaluate_predictions.py --pred models/brar_cv_ordinal/oof_predictions.csv \
         [--compare models/brar_cv_ce/oof_predictions.csv] [--meta ".../meta_data.csv"] --out artifacts/brar-eval
"""
import argparse, csv, json, re
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score

LABELS = [1, 2, 3]


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def key(name):
    return re.sub(r"\.\w+$", "", Path(str(name).strip()).name.lower())


def find_col(row, names):
    low = {k.lower().strip(): k for k in row}
    for n in names:
        if n in low:
            return low[n]
    raise KeyError(f"none of {names} in {list(row)}")


def f1m(x, y):
    return f1_score(x, y, average="macro", labels=LABELS, zero_division=0)


def metrics(t, p):
    return {"accuracy": float(accuracy_score(t, p)), "macro_f1": float(f1m(t, p)),
            "qwk": float(cohen_kappa_score(t, p, weights="quadratic", labels=LABELS)),
            "ordinal_mae": float(np.mean(np.abs(t - p)))}


def boot(t, p, n, rng, fn):
    idx = rng.integers(0, len(t), (n, len(t)))
    vals = np.array([fn(t[i], p[i]) for i in idx])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--meta", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.seed)

    rows = read_csv(a.pred)
    names = [r["file_name"] for r in rows]
    t = np.array([int(r["y_true"]) for r in rows])
    p = np.array([int(r["y_pred"]) for r in rows])
    out = {"n": len(rows), "point": metrics(t, p), "ci95": {}}
    fns = {"accuracy": accuracy_score, "macro_f1": f1m,
           "qwk": lambda x, y: cohen_kappa_score(x, y, weights="quadratic", labels=LABELS),
           "ordinal_mae": lambda x, y: float(np.mean(np.abs(x - y)))}
    for name, fn in fns.items():
        out["ci95"][name] = boot(t, p, a.boot, rng, fn)
    out["per_class_recall"] = dict(zip(LABELS, recall_score(t, p, labels=LABELS, average=None, zero_division=0).round(3).tolist()))
    out["confusion_matrix_rows_true"] = confusion_matrix(t, p, labels=LABELS).tolist()

    if a.compare:
        other = {key(r["file_name"]): int(r["y_pred"]) for r in read_csv(a.compare)}
        missing = [n for n in names if key(n) not in other]
        if missing:
            raise SystemExit(f"{len(missing)} images in --pred are missing from --compare, e.g. {missing[:3]}")
        p2 = np.array([other[key(n)] for n in names])
        idx = rng.integers(0, len(t), (a.boot, len(t)))
        diff = np.array([f1m(t[i], p[i]) - f1m(t[i], p2[i]) for i in idx])
        out["paired_macro_f1_difference_A_minus_B"] = {
            "A": str(a.pred), "B": str(a.compare), "mean": float(diff.mean()),
            "ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "note": "CI containing 0 means the models are not distinguishable on these predictions"}
        out["B_point"] = metrics(t, p2)
        out["B_ci95"] = {name: boot(t, p2, a.boot, rng, fn) for name, fn in fns.items()}

    if a.meta:
        meta = read_csv(a.meta)
        fcol = find_col(meta[0], ["file name", "filename", "file_name"])
        acol = find_col(meta[0], ["age"])
        age = {key(r[fcol]): float(r[acol]) for r in meta if str(r[acol]).strip() != ""}
        have = [i for i, n in enumerate(names) if key(n) in age]
        out["age_merge_missing"] = len(names) - len(have)
        order = sorted(have, key=lambda i: (age[key(names[i])], i))
        out["age_tertiles"] = []
        for band, indices in enumerate(np.array_split(np.asarray(order, dtype=int), 3), 1):
            if not len(indices):
                continue
            ages = [age[key(names[i])] for i in indices]
            block = {"tertile": band, "n": len(indices), "age_min": min(ages),
                     "age_max": max(ages), "A": metrics(t[indices], p[indices]),
                     "A_macro_f1_ci95": boot(t[indices], p[indices], a.boot, rng, f1m)}
            if a.compare:
                block["B"] = metrics(t[indices], p2[indices])
                block["B_macro_f1_ci95"] = boot(t[indices], p2[indices], a.boot, rng, f1m)
            out["age_tertiles"].append(block)
        out["age_tertile_method"] = "Equal-count groups sorted by age, ties broken by prediction row order; tied ages may span groups."

    (a.out / "evaluation_report.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
