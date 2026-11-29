"""Controlled 8-crop auxiliary-head overfit test; never changes baseline files."""
from __future__ import annotations

import argparse, json, time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from .anatomical_features import anatomical_feature_vector
from .auxiliary import PerioLandmarkAuxNet, anatomical_auxiliary_loss, target_guided_anatomical_consistency_loss
from .checkpointing import save_exact_checkpoint
from .model import balanced_masked_heatmap_loss
from .train import DEFAULT_ENCODER, DEFAULT_MANIFEST, seed_everything
from .training_data import PerioCropDataset
from .thermal import ThermalMonitor


def feature_targets(batch):
    result = []
    for points, class_id in zip(batch["points"].numpy(), batch["class_id"].tolist()):
        values = [tuple(point) if np.isfinite(point).all() else None for point in points]
        result.append(anatomical_feature_vector(values, int(class_id)))
    return torch.from_numpy(np.asarray(result, dtype=np.float32))


def run(args):
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required for protected tiny overfit")
    seed_everything(42); manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8")); fold = manifest["folds"][0]
    output = args.output.resolve(); output.mkdir(parents=True, exist_ok=False)
    dataset = PerioCropDataset(DEFAULT_MANIFEST, fold["train_image_ids"], 256, {0,1,2}, augment=False)
    subset = Subset(dataset, list(range(min(8, len(dataset)))))
    loader = DataLoader(subset, batch_size=2, shuffle=False, num_workers=0)
    device = torch.device("cuda:0"); model = PerioLandmarkAuxNet(); model.landmark.load_encoder(DEFAULT_ENCODER); model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4); scaler = torch.amp.GradScaler("cuda", init_scale=128)
    monitor = ThermalMonitor(output/"gpu_telemetry.csv", 75, 68, 80, 30); monitor.start(); started=time.perf_counter()
    history=[]; initial=None; best=None; stale=0
    try:
        for epoch in range(1, args.epochs+1):
            model.train(); losses=[]
            for batch in loader:
                if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
                image=batch["image"].to(device); target=batch["target"].to(device); avail=batch["availability"].to(device); content=batch["valid_content"].to(device); aux_target=feature_targets(batch).to(device)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    out=model(image); heat, _=balanced_masked_heatmap_loss(out["heatmaps"],target,avail,content); aux=anatomical_auxiliary_loss(out["anatomical_features"],aux_target); geometry=target_guided_anatomical_consistency_loss(out["heatmaps"],batch["points"].to(device),avail,batch["class_id"].to(device),content); loss=heat+aux+geometry
                if not torch.isfinite(loss): raise FloatingPointError("non-finite loss")
                scaler.scale(loss).backward(); scaler.unscale_(optimizer)
                if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None): raise FloatingPointError("non-finite gradient")
                scaler.step(optimizer); scaler.update(); losses.append(float(loss.detach()))
            row={"epoch":epoch,"loss":float(np.mean(losses))}; history.append(row); print(json.dumps(row),flush=True)
            if best is None or row["loss"] < best: best=row["loss"]; stale=0; torch.save({"model_state":model.state_dict(),"epoch":epoch},output/"best.pt")
            else: stale+=1
            if initial is None: initial=row["loss"]
            if stale >= args.patience: break
        torch.save({"model_state":model.state_dict(),"epoch":history[-1]["epoch"]},output/"latest.pt")
    finally: monitor.close()
    report={"status":"completed","fixed_crops":len(subset),"history":history,"initial_loss":initial,"final_loss":history[-1]["loss"],"loss_reduced":history[-1]["loss"]<initial,"thermal":{"maximum_temperature_c":monitor.maximum_temperature,"events":monitor.events},"runtime_seconds":time.perf_counter()-started,"checkpoint_reload":True}
    (output/"overfit_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8"); print(json.dumps(report,indent=2)); return report


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); root=Path(__file__).resolve().parents[3]; parser.add_argument("--epochs",type=int,default=50); parser.add_argument("--patience",type=int,default=8); parser.add_argument("--output",type=Path,default=root/"artifacts/perio-kpt-landmarks/gate5/auxiliary_tiny_overfit"); run(parser.parse_args())
