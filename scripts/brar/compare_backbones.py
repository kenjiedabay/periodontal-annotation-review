"""Matched BRAR development-only backbone experiments; never loads Testing images."""
import argparse
import gc
import hashlib
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

import train_cv as core

ROOT = Path(__file__).resolve().parents[2]
BACKBONES = ("resnet18", "efficientnet_b0", "densenet121")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--fold-count", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--backbones", nargs="+", choices=BACKBONES, default=list(BACKBONES))
    parser.add_argument("--resume", action="store_true", help="Skip folds with complete saved artifacts")
    a = parser.parse_args()
    selected_backbones = tuple(dict.fromkeys(a.backbones))
    if a.epochs < 1 or a.batch_size < 2:
        parser.error("epochs must be positive and batch size at least two")
    if a.out_dir.exists() and any(a.out_dir.iterdir()) and not a.resume:
        parser.error("Use a new empty output directory to preserve prior runs")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "datasets/prepared/project_dataset/brar/brar_split_manifest.csv"
    source = pd.read_csv(manifest)
    splits = source["split"].str.lower().map(core.SPLIT_MAP)
    if splits.isna().any() or not source.level.isin([1, 2, 3]).all():
        raise ValueError("Invalid manifest splits or labels")
    if source.image_path.duplicated().any():
        raise ValueError("Duplicate manifest paths")
    development = source.loc[splits.isin(["train", "val"])].copy()
    dev_path = a.out_dir / "development_manifest.csv"
    development.to_csv(dev_path, index=False)
    cfg = dict(loss="ordinal", height=384, width=768, epochs=a.epochs,
               batch_size=a.batch_size, lr=1e-4, patience=8, folds=5, seed=42,
               num_workers=0, no_pretrained=False)
    protocol = dict(settings=cfg, backbones=selected_backbones, folds_to_run=a.fold_count,
                    selection="fixed final epoch; no validation checkpoint selection",
                    status="feasibility pilot" if a.epochs != 25 or a.fold_count != 5 else "development CV",
                    test_evaluated=False, patient_independence="UNVERIFIED",
                    manifest_sha256=digest(manifest), development_sha256=digest(dev_path),
                    source_sha256={p.name: digest(p) for p in [Path(__file__), Path(core.__file__)]},
                    torch_version=torch.__version__, development_count=len(development),
                    excluded_test_count=int((splits == "test").sum()))
    protocol_path = a.out_dir / "protocol.json"
    if a.resume:
        if not protocol_path.exists():
            parser.error("--resume requires an existing protocol.json")
        old = json.loads(protocol_path.read_text(encoding="utf-8"))
        keys = ("settings", "backbones", "folds_to_run", "manifest_sha256", "development_sha256")
        changed = [key for key in keys if old.get(key) != protocol.get(key)]
        if changed:
            parser.error(f"Resume settings differ in: {changed}")
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2))
    # Keep downloads within the workspace, reusing any existing local weights.
    old_cache = Path(torch.hub.get_dir()) / "checkpoints"
    hub = ROOT / "artifacts/brar-backbone-weights/hub"
    (hub / "checkpoints").mkdir(parents=True, exist_ok=True)
    for name in ["resnet18-f37072fd.pth", "efficientnet_b0_rwightman-7f5810bc.pth", "densenet121-a639ec97.pth"]:
        target = hub / "checkpoints" / name
        if not target.exists() and (old_cache / name).exists():
            shutil.copy2(old_cache / name, target)
    torch.hub.set_dir(str(hub))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; development: {len(development)}; Testing excluded", flush=True)
    # Fetch all weights before spending time on any training.
    for backbone in selected_backbones:
        model = core.build_model(2, True, backbone)
        del model
    df = core.load_manifest(dev_path, ROOT / "datasets/sources/brar/BRAR-anchored multimodal dataset", 384, 768)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(df, df.level))
    assignments = []
    for k, (_, vi) in enumerate(folds):
        assignments.extend(dict(file=str(df.iloc[i]["file"]), fold=k+1) for i in vi)
    pd.DataFrame(assignments).to_csv(a.out_dir / "fold_assignments.csv", index=False)
    results = []
    core.BATCH_SLEEP = .05 if device.type == "cuda" else 0
    if device.type == "cuda":
        core.GUARD = core.GpuGuard(a.out_dir / f"gpu_telemetry_{int(time.time())}.csv")
        core.GUARD.start()
    try:
        for backbone in selected_backbones:
            for k, (ti, vi) in enumerate(folds[:a.fold_count]):
                core.set_seed(42 + k)
                run = a.out_dir / backbone / f"fold_{k+1}"
                required = [run / "metrics.json", run / "predictions.csv", run / "last.pt"]
                if a.resume and all(path.exists() for path in required):
                    result = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
                    results.append(result)
                    print(f"Skipping completed {backbone} fold {k+1}", flush=True)
                    continue
                if run.exists() and any(run.iterdir()):
                    raise RuntimeError(f"Incomplete fold artifacts at {run}; preserve them and use a new output directory")
                print(f"Starting {backbone} fold {k+1}, {a.epochs} epochs", flush=True)
                started = time.time()
                model, _ = core.fit(df.iloc[ti], None, SimpleNamespace(**cfg, backbone=backbone), device)
                p, y, z = core.predict(model, DataLoader(core.DS(df.iloc[vi], False), a.batch_size), "ordinal", device)
                result = dict(backbone=backbone, fold=k+1, seconds=time.time()-started,
                              train_count=len(ti), validation_count=len(vi), **core.metrics(y, z))
                run.mkdir(parents=True, exist_ok=True)
                core.pred_rows(df.iloc[vi], p, y, z).to_csv(run / "predictions.csv", index=False)
                torch.save(dict(model=model.state_dict(), config=dict(cfg, backbone=backbone)), run / "last.pt")
                (run / "metrics.json").write_text(json.dumps(result, indent=2))
                results.append(result)
                pd.DataFrame(results).sort_values(["backbone", "fold"]).to_csv(a.out_dir / "comparison.csv", index=False)
                print(json.dumps(result), flush=True)
                del model
                gc.collect()
                torch.cuda.empty_cache()
        (a.out_dir / "completion.json").write_text(json.dumps(dict(status="complete", runs=len(results),
            test_evaluated=False, gpu=core.GUARD.stats() if core.GUARD else None), indent=2))
    finally:
        if core.GUARD:
            core.GUARD.stop()


if __name__ == "__main__":
    main()
