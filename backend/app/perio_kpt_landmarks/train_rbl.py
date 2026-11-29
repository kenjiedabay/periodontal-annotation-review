"""One-epoch, low-resource fold-0 smoke test for direct Perio-KPT RBL regression."""
#train_rbl.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpointing import load_exact_checkpoint, save_exact_checkpoint, seed_worker, worker_seed_config
from .rbl_regression import PerioRBLRegressor, masked_rbl_loss, rbl_targets
from .schema import TOOTH_CLASSES
from .thermal import ThermalMonitor
from .train import DEFAULT_MANIFEST, seed_everything
from .training_data import PerioCropDataset

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_V1 = ROOT / "artifacts/perio-kpt-landmarks/gate2/pilot_fold0_30epoch_resumable_v1/best.pt"
DEFAULT_OUTPUT = ROOT / "artifacts/perio-kpt-landmarks/gate4/rbl_regression_smoke_fold0_v1"


def epoch(model, loader, device, monitor, optimizer=None, scaler=None, accumulation=2):
    training = optimizer is not None; model.train(training)
    losses, predictions, truths, masks = [], [], [], []
    if training: optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, 1):
        if not monitor.wait_if_hot(): raise RuntimeError("thermal_stop")
        images = batch["image"].to(device, non_blocking=True)
        classes = batch["class_id"].to(device)
        target, available = rbl_targets(batch["points"], batch["availability"], batch["class_id"])
        target, available = target.to(device), available.to(device)
        with torch.set_grad_enabled(training), torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            prediction = model(images, classes)
            loss = masked_rbl_loss(prediction, target, available)
        if not torch.isfinite(loss): raise FloatingPointError("non-finite RBL loss")
        if training:
            scaler.scale(loss / accumulation).backward()
            if step % accumulation == 0 or step == len(loader):
                scaler.unscale_(optimizer)
                if any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                    raise FloatingPointError("non-finite RBL gradient")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer); scaler.update(); optimizer.zero_grad(set_to_none=True)
            time.sleep(.05)
        losses.append(float(loss.detach())); predictions.append(prediction.detach().cpu())
        truths.append(target.cpu()); masks.append(available.cpu())
    pred, truth, mask = map(torch.cat, (predictions, truths, masks))
    metrics = {}
    for index, surface in enumerate(("mesial", "distal")):
        error = pred[:, index][mask[:, index]] - truth[:, index][mask[:, index]]
        metrics[surface] = {"count": int(error.numel()),
                            "mae_percentage_points": float(error.abs().mean()) if error.numel() else None,
                            "rmse_percentage_points": float(error.square().mean().sqrt()) if error.numel() else None,
                            "bias_percentage_points": float(error.mean()) if error.numel() else None}
    return float(np.mean(losses)), metrics


def run(args):
    if args.fold != 0 or args.epochs != 1 or args.seed != 42:
        raise ValueError("RBL smoke authorization is exactly fold 0, one epoch, seed 42")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required for protected RBL smoke training")
    seed_everything(args.seed); output = args.output.resolve()
    if output.exists() and any(output.iterdir()): raise FileExistsError(f"immutable output exists: {output}")
    output.mkdir(parents=True)
    manifest = json.loads(DEFAULT_MANIFEST.read_text(encoding="utf-8")); fold = manifest["folds"][0]
    train_data = PerioCropDataset(DEFAULT_MANIFEST, fold["train_image_ids"], 256, TOOTH_CLASSES)
    valid_data = PerioCropDataset(DEFAULT_MANIFEST, fold["validation_image_ids"], 256, TOOTH_CLASSES)
    generator = torch.Generator().manual_seed(args.seed)
    options = dict(batch_size=2, num_workers=2, pin_memory=True, persistent_workers=True,
                   worker_init_fn=seed_worker)
    train_loader = DataLoader(train_data, shuffle=True, generator=generator, **options)
    valid_loader = DataLoader(valid_data, shuffle=False, **options)
    device = torch.device("cuda:0"); model = PerioRBLRegressor()
    initialization = model.load_v1_encoder(args.v1_checkpoint); model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    config = {"task":"direct_mesial_distal_rbl_regression", "fold":0, "maximum_epochs":1,
              "seed":42, "image_size":256, "batch_size":2, "gradient_accumulation":2,
              "workers":2, "amp":True, "augmentation":"none", "allowed_classes":[0,1,2],
              "train_records":len(train_data), "validation_records":len(valid_data),
              "source_v1":str(args.v1_checkpoint.resolve()), "manifest_sha256":manifest["manifest_sha256"],
              "target":"100 * distance(CEJ, BL) / distance(CEJ, root); invalid surfaces masked"}
    (output/"config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    monitor = ThermalMonitor(output/"gpu_telemetry.csv", 72, 65, 78, 30)
    torch.cuda.reset_peak_memory_stats(device); started=time.perf_counter(); monitor.start()
    try:
        train_loss, train_metrics = epoch(model, train_loader, device, monitor, optimizer, scaler)
        validation_loss, validation_metrics = epoch(model, valid_loader, device, monitor)
        checkpoint = save_exact_checkpoint(output/"best.pt", model=model, optimizer=optimizer,
            scaler=scaler, scheduler=None, dataloader_generator=generator, completed_epoch=1,
            config=config, source_fold_manifest=manifest,
            worker_seeding=worker_seed_config(2, True, 42),
            training_state={"train_loss":train_loss, "validation_loss":validation_loss})
        restored=PerioRBLRegressor(); restored_optimizer=torch.optim.AdamW(restored.parameters(),lr=1e-4,weight_decay=1e-4)
        restored_scaler=torch.amp.GradScaler("cuda",enabled=True); restored_generator=torch.Generator()
        payload=load_exact_checkpoint(output/"best.pt",model=restored,optimizer=restored_optimizer,
            scaler=restored_scaler,scheduler=None,dataloader_generator=restored_generator,
            expected_config=config,expected_manifest_hash=manifest["manifest_sha256"])
        sample=next(iter(valid_loader)); model.eval(); restored.to(device).eval()
        with torch.inference_mode():
            a=model(sample["image"].to(device),sample["class_id"].to(device)); b=restored(sample["image"].to(device),sample["class_id"].to(device))
        reload={"success":bool(torch.allclose(a,b,atol=1e-6,rtol=1e-5)),
                "maximum_absolute_difference":float((a-b).abs().max()),"sha256":payload["verified_sha256"]}
    finally: monitor.close()
    report={"status":"completed","interpretation":"research-only radiographic bone-loss percentage; not CAL, PD, diagnosis, or severity",
            "initialization":initialization,"train_loss":train_loss,"validation_loss":validation_loss,
            "train_metrics":train_metrics,"validation_metrics":validation_metrics,
            "thermal":{"maximum_temperature_c":monitor.maximum_temperature,"events":monitor.events},
            "memory":{"nvidia_smi_max_used_mib":monitor.maximum_memory_mib,
                      "torch_peak_allocated_mib":torch.cuda.max_memory_allocated(device)/2**20,
                      "torch_peak_reserved_mib":torch.cuda.max_memory_reserved(device)/2**20},
            "runtime_seconds":time.perf_counter()-started,"checkpoint":checkpoint,"checkpoint_reload":reload}
    (output/"smoke_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2)); return report


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--fold",type=int,default=0)
    parser.add_argument("--epochs",type=int,default=1); parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--v1-checkpoint",type=Path,default=DEFAULT_V1); parser.add_argument("--output",type=Path,default=DEFAULT_OUTPUT)
    run(parser.parse_args())


if __name__ == "__main__": main()
