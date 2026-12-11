#!/usr/bin/env python3
"""Validation-only audit for the synthetic DenPAR difference-focused CNN."""
from __future__ import annotations

import argparse, csv, json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from sklearn.metrics import mean_absolute_error


def args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, default=Path("datasets/sources/denpar_periodontitis_longitudinal_synthetic"))
    p.add_argument("--prediction-dir", type=Path, default=Path("artifacts/denpar-synthetic-paired-change-crop-cnn-v1-gpu"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts/denpar-synthetic-focused-crop-validation-audit-v1"))
    return p.parse_args()


def image(root: Path, relative: str, size: int = 64) -> np.ndarray:
    path = (root / relative).resolve()
    if root.resolve() not in path.parents or not path.is_file(): raise FileNotFoundError(path)
    with Image.open(path) as item: return np.asarray(item.convert("L").resize((size, size), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def crop_center(baseline: np.ndarray, followup: np.ndarray) -> tuple[int, int]:
    diff = np.abs(followup - baseline); scores = diff.reshape(8, 8, 8, 8).mean(axis=(1, 3))
    y, x = np.unravel_index(np.argmax(scores), scores.shape)
    return int(x * 8 + 4), int(y * 8 + 4)


def summary(rows: list[dict[str, str]]) -> dict[str, float | int]:
    y = np.array([float(r["target_simulated_abs_delta_px"]) for r in rows]); p = np.array([float(r["predicted_simulated_abs_delta_px"]) for r in rows])
    return {"n": len(rows), "mae_pixels": round(float(mean_absolute_error(y, p)), 4), "mean_signed_error_pixels": round(float((p-y).mean()), 4)}


def main() -> int:
    a = args()
    if a.output_dir.exists(): raise FileExistsError(f"refusing to overwrite: {a.output_dir}")
    with (a.source_dir / "pairs.csv").open(encoding="utf-8", newline="") as h: source = {r["pair_id"]: r for r in csv.DictReader(h)}
    with (a.prediction_dir / "validation_predictions.csv").open(encoding="utf-8", newline="") as h: predictions = list(csv.DictReader(h))
    rows=[]
    for r in predictions:
        if r["evaluation_status"] != "SYNTHETIC_DEMONSTRATION_ONLY": raise ValueError("unexpected prediction status")
        s=source[r["pair_id"]]
        if s["denpar_split"] != "Validation": raise ValueError("Testing or Training prediction encountered")
        base, follow = image(a.source_dir, s["baseline_file"]), image(a.source_dir, s["followup_file"])
        x,y=crop_center(base,follow); delta=float(r["target_simulated_abs_delta_px"])
        r.update({"transition":f"{r['sev_from']} -> {r['sev_to']}","delta_bin":"small_<100" if delta<100 else "medium_100_149" if delta<150 else "large_>=150","crop_center_x_64":x,"crop_center_y_64":y,"absolute_error_pixels":f"{abs(float(r['predicted_simulated_abs_delta_px'])-delta):.4f}","baseline_file":s["baseline_file"],"followup_file":s["followup_file"]}); rows.append(r)
    report={"scope":"Validation only; Testing images and rows were not loaded.","status":"SYNTHETIC_DEMONSTRATION_ONLY","overall":summary(rows),"by_transition":{k:summary([r for r in rows if r["transition"]==k]) for k in sorted({r["transition"] for r in rows})},"by_delta_bin":{k:summary([r for r in rows if r["delta_bin"]==k]) for k in sorted({r["delta_bin"] for r in rows})},"crop_localization":"Crop centers identify the strongest paired-image difference region. This verifies synthetic change focus only, not anatomical or clinical correctness."}
    a.output_dir.mkdir(parents=True); (a.output_dir/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    worst=sorted(rows,key=lambda r:float(r["absolute_error_pixels"]),reverse=True)[:6]
    with (a.output_dir/"worst_predictions.csv").open("w",newline="",encoding="utf-8") as h: w=csv.DictWriter(h,fieldnames=tuple(rows[0]));w.writeheader();w.writerows(worst)
    sheet=Image.new("RGB",(768,6*226),"white"); d=ImageDraw.Draw(sheet)
    for i,r in enumerate(worst):
        b=image(a.source_dir,r["baseline_file"],192); f=image(a.source_dir,r["followup_file"],192); x,y=int(r["crop_center_x_64"]*3),int(r["crop_center_y_64"]*3)
        top=i*226; sheet.paste(Image.fromarray((b*255).astype(np.uint8)).convert("RGB"),(0,top+34));sheet.paste(Image.fromarray((f*255).astype(np.uint8)).convert("RGB"),(384,top+34));
        for left in (0,384): d.rectangle((left+x-48,top+34+y-48,left+x+48,top+34+y+48),outline="red",width=3)
        d.rectangle((0,top,768,top+34),fill="#182530");d.text((5,top+9),f"pair {r['pair_id']} target {float(r['target_simulated_abs_delta_px']):.1f}px prediction {float(r['predicted_simulated_abs_delta_px']):.1f}px | baseline / synthetic follow-up",fill="white")
    sheet.save(a.output_dir/"worst_predictions_crop_review.png")
    print(json.dumps(report,indent=2))

if __name__ == "__main__": main()
