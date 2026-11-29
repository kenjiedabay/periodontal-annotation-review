"""BRAR whole-panoramic severity (Level 1-3), image only. 5-fold CV or one-time holdout.
Includes GPU thermal protection (nvidia-smi based) and fold-level resume.

  python scripts/brar/train_cv.py --mode cv --loss ordinal --out-dir models/brar_cv_ordinal
  python scripts/brar/train_cv.py --mode cv --loss ce      --out-dir models/brar_cv_ce
  python scripts/brar/train_cv.py --mode cv --loss ordinal --out-dir models/brar_cv_ordinal --resume
  python scripts/brar/train_cv.py --mode holdout --loss ordinal --evaluate-test --out-dir models/brar_final
"""
import argparse, copy, csv, json, random, subprocess, threading, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import cohen_kappa_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms as T

SPLIT_MAP = {"train": "train", "training": "train", "val": "val", "valid": "val", "validation": "val",
             "test": "test", "testing": "test"}


# ---------------- GPU thermal protection ----------------
class GpuGuard:
    """Pause work when the GPU is hot, resume when it has cooled, abort if it will not cool."""

    def __init__(self, log_path, pause_c=72.0, resume_c=65.0, abort_c=78.0, poll_s=2.0, max_pause_s=1800.0):
        self.log_path, self.pause_c, self.resume_c, self.abort_c = Path(log_path), pause_c, resume_c, abort_c
        self.poll_s, self.max_pause_s = poll_s, max_pause_s
        self.available, self.temp = False, None
        self.max_temp, self.pauses, self.paused_s = 0.0, 0, 0.0
        self._stop, self._thread, self._file = threading.Event(), None, None

    @staticmethod
    def _read():
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=temperature.gpu,power.draw,utilization.gpu,memory.used",
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
            t, p, u, m = [v.strip() for v in out.strip().splitlines()[0].split(",")]
            return float(t), p, u, m
        except Exception:
            return None

    def start(self):
        first = self._read()
        if first is None:
            print("WARNING: nvidia-smi not readable. GPU protection is OFF.")
            return
        self.available, self.temp = True, first[0]
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self.log_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["unix_time", "temp_c", "power_w", "util_pct", "mem_mib"])
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"GPU guard on: pause >= {self.pause_c}C, resume <= {self.resume_c}C, abort >= {self.abort_c}C")

    def _loop(self):
        while not self._stop.is_set():
            r = self._read()
            if r:
                self.temp = r[0]
                self.max_temp = max(self.max_temp, r[0])
                self._writer.writerow([round(time.time(), 1), r[0], r[1], r[2], r[3]])
                self._file.flush()
            self._stop.wait(self.poll_s)

    def wait(self):
        """Call before every batch. Returns immediately when the GPU is cool."""
        if not self.available or self.temp is None or self.temp < self.pause_c:
            return
        self._check_abort()
        self.pauses += 1
        t0 = time.time()
        print(f"  [GPU guard] {self.temp:.0f}C >= {self.pause_c}C, pausing until <= {self.resume_c}C", flush=True)
        while self.temp is not None and self.temp > self.resume_c:
            self._check_abort()
            if time.time() - t0 > self.max_pause_s:
                raise RuntimeError(f"GPU stayed above {self.resume_c}C for {self.max_pause_s:.0f}s. "
                                   "Check cooling, then rerun with --resume.")
            time.sleep(self.poll_s)
        waited = time.time() - t0
        self.paused_s += waited
        print(f"  [GPU guard] resumed at {self.temp:.0f}C after {waited:.0f}s", flush=True)

    def _check_abort(self):
        if self.temp is not None and self.temp >= self.abort_c:
            raise RuntimeError(f"GPU reached {self.temp:.0f}C (abort limit {self.abort_c}C). "
                               "Stopping to protect the GPU. Rerun with --resume after it cools.")

    def stats(self):
        return {"enabled": self.available, "max_temp_c": self.max_temp, "pause_events": self.pauses,
                "total_paused_seconds": round(self.paused_s, 1), "pause_c": self.pause_c,
                "resume_c": self.resume_c, "abort_c": self.abort_c}

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        if self._file:
            self._file.close()


GUARD = None
BATCH_SLEEP = 0.0


def throttle():
    if GUARD is not None:
        GUARD.wait()
    if BATCH_SLEEP > 0:
        time.sleep(BATCH_SLEEP)


# ---------------- data / model ----------------
def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def pick(df, names):
    low = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    raise KeyError(f"None of {names} found. Manifest columns are: {list(df.columns)}")


def load_manifest(path, root, height, width):
    df = pd.read_csv(path)
    f = pick(df, ["image_path", "file name", "filename", "file_name", "file", "image", "image_id", "path"])
    s = pick(df, ["split", "partition", "subset"])
    l = pick(df, ["level", "label", "y"])
    out = pd.DataFrame({"file": df[f].astype(str), "split": df[s].astype(str).str.lower().map(SPLIT_MAP),
                        "level": df[l].astype(int)})
    if out["split"].isna().any():
        raise ValueError(f"Unrecognised split values: {sorted(df[s].astype(str).unique())}")
    idx = {}
    for p in Path(root).rglob("*"):
        if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            idx[p.name.lower()] = p; idx[p.stem.lower()] = p
    imgs, missing = [], []
    for name in out["file"]:
        direct = Path(root) / name
        k = Path(name).name.lower()
        p = direct if direct.exists() else (idx.get(k) or idx.get(Path(k).stem))
        if p is None:
            missing.append(name); imgs.append(None); continue
        imgs.append(Image.open(p).convert("L").resize((width, height), Image.BILINEAR))
    if missing:
        raise FileNotFoundError(f"{len(missing)} manifest images not found under {root}, e.g. {missing[:5]}")
    out["img"] = imgs
    return out


class DS(Dataset):
    def __init__(self, df, train):
        self.imgs, self.y = list(df["img"]), df["level"].to_numpy() - 1
        aug = [T.RandomAffine(5, translate=(0.03, 0.03), scale=(0.95, 1.05)),
               T.ColorJitter(brightness=0.2, contrast=0.2)] if train else []
        self.tf = T.Compose(aug + [T.ToTensor()])
        self.norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.tf(self.imgs[i]).repeat(3, 1, 1)
        return self.norm(x), int(self.y[i])


def build_model(n_out, pretrained, backbone="resnet18"):
    if backbone == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        width, attr = m.fc.in_features, "fc"
    elif backbone == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        width, attr = m.classifier[1].in_features, "classifier"
    elif backbone == "densenet121":
        m = models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if pretrained else None)
        width, attr = m.classifier.in_features, "classifier"
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    setattr(m, attr, nn.Sequential(nn.Linear(width, 128), nn.ReLU(True), nn.Dropout(0.3), nn.Linear(128, n_out)))
    return m


def probs_and_pred(logits, loss):
    if loss == "ce":
        p = torch.softmax(logits, 1)
        return p, p.argmax(1)
    g = torch.sigmoid(logits)                                  # P(y>1), P(y>2)
    p = torch.stack([1 - g[:, 0], (g[:, 0] - g[:, 1]).clamp(min=0), g[:, 1]], 1)
    return p / p.sum(1, keepdim=True).clamp(min=1e-8), (g > 0.5).sum(1)


@torch.no_grad()
def predict(model, loader, loss, device):
    model.eval(); P, Y, Z = [], [], []
    for x, y in loader:
        throttle()
        p, z = probs_and_pred(model(x.to(device)), loss)
        P.append(p.cpu().numpy()); Z.append(z.cpu().numpy()); Y.append(y.numpy())
    return np.concatenate(P), np.concatenate(Y), np.concatenate(Z)


def metrics(y, z):
    return {"accuracy": float((y == z).mean()),
            "macro_f1": float(f1_score(y, z, average="macro", labels=[0, 1, 2], zero_division=0)),
            "qwk": float(cohen_kappa_score(y, z, weights="quadratic", labels=[0, 1, 2])),
            "ordinal_mae": float(np.abs(y - z).mean()),
            "recall_per_level": [float(v) for v in recall_score(y, z, labels=[0, 1, 2], average=None, zero_division=0)]}


def fit(tr, sel, a, device):
    """Train on `tr`. If `sel` is given, keep the epoch with best macro-F1 on it; otherwise use the last epoch."""
    model = build_model(2 if a.loss == "ordinal" else 3, not a.no_pretrained,
                        getattr(a, "backbone", "resnet18")).to(device)
    y = tr["level"].to_numpy() - 1
    if a.loss == "ce":
        cnt = np.bincount(y, minlength=3).astype(float)
        crit = nn.CrossEntropyLoss(weight=torch.tensor(len(y) / (3 * cnt), dtype=torch.float32, device=device))
    else:
        pos = np.array([(y > 0).sum(), (y > 1).sum()], float)
        crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(y) - pos) / pos, dtype=torch.float32, device=device))
    tl = DataLoader(DS(tr, True), a.batch_size, shuffle=True, num_workers=a.num_workers, drop_last=True)
    sl = DataLoader(DS(sel, False), a.batch_size, num_workers=a.num_workers) if sel is not None else None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    best, best_state, best_ep, bad = (-1, -1), None, 0, 0
    for ep in range(a.epochs):
        model.train()
        for x, yb in tl:
            throttle()
            x, yb = x.to(device), yb.to(device)
            lg = model(x)
            tgt = yb if a.loss == "ce" else torch.stack([(yb > 0), (yb > 1)], 1).float()
            loss = crit(lg, tgt)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        temp = f" gpu {GUARD.temp:.0f}C" if GUARD is not None and GUARD.available and GUARD.temp else ""
        if sl is not None:
            _, yy, zz = predict(model, sl, a.loss, device)
            m = metrics(yy, zz); score = (m["macro_f1"], m["qwk"])
            print(f"  ep {ep+1:2d} sel macro-F1 {m['macro_f1']:.3f} qwk {m['qwk']:.3f}{temp}")
            if score > best:
                best, best_state, best_ep, bad = score, copy.deepcopy(model.state_dict()), ep + 1, 0
            else:
                bad += 1
                if bad >= a.patience:
                    break
        else:
            print(f"  ep {ep+1:2d}/{a.epochs} done{temp}", flush=True)
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_ep


def pred_rows(df, P, Y, Z):
    return pd.DataFrame({"file_name": [Path(s).name for s in df["file"]], "y_true": Y + 1, "y_pred": Z + 1,
                         "p1": P[:, 0], "p2": P[:, 1], "p3": P[:, 2]})


RESUME_KEYS = ("mode", "loss", "height", "width", "epochs", "batch_size", "lr", "folds", "seed", "no_pretrained")


def main():
    global GUARD, BATCH_SLEEP
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, default=Path("dataset/brar/brar_split_manifest.csv"))
    ap.add_argument("--image-root", type=Path,
                    default=Path("datasets/sources/brar/BRAR-anchored multimodal dataset"))
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["cv", "holdout"], required=True)
    ap.add_argument("--loss", choices=["ce", "ordinal"], default="ordinal")
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--evaluate-test", action="store_true", help="holdout mode: also score the locked test split (once)")
    ap.add_argument("--resume", action="store_true", help="cv mode: skip folds already finished with identical settings")
    g = ap.add_argument_group("GPU protection")
    g.add_argument("--no-gpu-guard", action="store_true")
    g.add_argument("--pause-temp", type=float, default=72.0, help="pause when GPU reaches this C")
    g.add_argument("--resume-temp", type=float, default=65.0, help="resume when GPU cools to this C")
    g.add_argument("--abort-temp", type=float, default=78.0, help="stop the run at this C")
    g.add_argument("--max-pause-min", type=float, default=30.0, help="abort if one pause lasts longer than this")
    g.add_argument("--batch-sleep", type=float, default=0.05, help="seconds idle after each batch (duty cycle)")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    cfg = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    cfg_path = a.out_dir / "config.json"
    if a.resume and cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        diff = [k for k in RESUME_KEYS if old.get(k) != cfg.get(k)]
        if diff:
            raise SystemExit(f"--resume refused: settings differ from the saved run in {diff}. "
                             "Use the same settings or a new --out-dir.")

    BATCH_SLEEP = a.batch_sleep if device.type == "cuda" else 0.0
    if device.type == "cuda" and not a.no_gpu_guard:
        GUARD = GpuGuard(a.out_dir / "gpu_telemetry.csv", a.pause_temp, a.resume_temp, a.abort_temp,
                         max_pause_s=a.max_pause_min * 60)
        GUARD.start()
    try:
        df = load_manifest(a.manifest, a.image_root, a.height, a.width)
        cfg["counts"] = df["split"].value_counts().to_dict()
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        if a.mode == "cv":
            pool = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
            skf = StratifiedKFold(a.folds, shuffle=True, random_state=a.seed)
            folds, oof = [], []
            for k, (tri, tei) in enumerate(skf.split(pool, pool["level"])):
                fp, op = a.out_dir / f"fold_{k+1}.json", a.out_dir / f"oof_fold_{k+1}.csv"
                if a.resume and fp.exists() and op.exists():
                    folds.append(json.loads(fp.read_text(encoding="utf-8"))); oof.append(pd.read_csv(op))
                    print(f"fold {k+1}/{a.folds}: already finished, skipping")
                    continue
                print(f"fold {k+1}/{a.folds}")
                model, _ = fit(pool.iloc[tri], None, a, device)          # no selection: last epoch
                te = pool.iloc[tei]
                P, Y, Z = predict(model, DataLoader(DS(te, False), a.batch_size, num_workers=a.num_workers),
                                  a.loss, device)
                m = metrics(Y, Z); m["fold"] = k + 1
                rows = pred_rows(te, P, Y, Z)
                fp.write_text(json.dumps(m, indent=2), encoding="utf-8"); rows.to_csv(op, index=False)
                folds.append(m); oof.append(rows)
                print("  ", {x: round(m[x], 3) for x in ("accuracy", "macro_f1", "qwk", "ordinal_mae")})
            keys = ("accuracy", "macro_f1", "qwk", "ordinal_mae")
            summary = {k: {"mean": float(np.mean([f[k] for f in folds])), "sd": float(np.std([f[k] for f in folds]))}
                       for k in keys}
            summary["recall_per_level_mean"] = np.mean([f["recall_per_level"] for f in folds], 0).round(3).tolist()
            result = {"folds": folds, "summary": summary, "gpu": GUARD.stats() if GUARD else None}
            (a.out_dir / "cv_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            pd.concat(oof).to_csv(a.out_dir / "oof_predictions.csv", index=False)
            print(json.dumps(result, indent=2))
        else:
            tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
            model, best_ep = fit(tr, va, a, device)
            res = {"best_epoch": best_ep}
            P, Y, Z = predict(model, DataLoader(DS(va, False), a.batch_size), a.loss, device)
            res["validation_selection_biased"] = metrics(Y, Z)
            pred_rows(va, P, Y, Z).to_csv(a.out_dir / "val_predictions.csv", index=False)
            if a.evaluate_test:
                te = df[df["split"] == "test"]
                P, Y, Z = predict(model, DataLoader(DS(te, False), a.batch_size), a.loss, device)
                res["locked_test"] = metrics(Y, Z)
                pred_rows(te, P, Y, Z).to_csv(a.out_dir / "test_predictions.csv", index=False)
            res["gpu"] = GUARD.stats() if GUARD else None
            torch.save({"model": model.state_dict(), "config": cfg}, a.out_dir / "best.pt")
            (a.out_dir / "metrics.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
            print(json.dumps(res, indent=2))
    finally:
        if GUARD:
            GUARD.stop()


if __name__ == "__main__":
    main()
