#!/usr/bin/env python3
"""Create a reproducible Validation-only report for the synthetic DenPAR candidate."""
from __future__ import annotations

import csv, hashlib, json
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[2]
RUNS = {
    42: ROOT / "artifacts/denpar-synthetic-paired-change-crop-cnn-v1-gpu",
    314: ROOT / "artifacts/denpar-synthetic-paired-change-crop-cnn-v1-seed314-gpu",
    2718: ROOT / "artifacts/denpar-synthetic-paired-change-crop-cnn-v1-seed2718-gpu",
}
OUTPUT = ROOT / "artifacts/denpar-synthetic-focused-crop-candidate-validation-v1"
THRESHOLD = 24.7165


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def metric(rows: list[dict[str, str]]) -> dict[str, float | int]:
    y=np.array([float(r["target_simulated_abs_delta_px"]) for r in rows]); p=np.array([float(r["predicted_simulated_abs_delta_px"]) for r in rows])
    return {"n":len(rows),"mae_pixels":round(float(mean_absolute_error(y,p)),4),"rmse_pixels":round(float(mean_squared_error(y,p)**.5),4),"mean_signed_error_pixels":round(float((p-y).mean()),4)}


def main() -> int:
    if OUTPUT.exists(): raise FileExistsError(f"refusing to overwrite: {OUTPUT}")
    run_entries=[]; all_seed_rows={}
    source_hash=None
    for seed, directory in RUNS.items():
        report_path, pred_path, checkpoint = directory/"report.json",directory/"validation_predictions.csv",directory/"best_checkpoint.pt"
        report=json.loads(report_path.read_text(encoding="utf-8")); rows=list(csv.DictReader(pred_path.open(encoding="utf-8",newline="")))
        if report["configuration"]["seed"] != seed or report["selection"]["threshold_met"] is not True: raise ValueError(f"invalid candidate run: {directory}")
        if report["partitioning"]["testing_pairs_untouched"] != 202 or len(rows) != 157: raise ValueError(f"unexpected evaluation scope: {directory}")
        source_hash = source_hash or report["source_pairs_csv_sha256"]
        if report["source_pairs_csv_sha256"] != source_hash: raise ValueError("source hashes differ")
        for row in rows:
            delta=float(row["target_simulated_abs_delta_px"]); row["transition"]=f"{row['sev_from']} -> {row['sev_to']}"; row["delta_bin"]="small_<100" if delta<100 else "medium_100_149" if delta<150 else "large_>=150"
        all_seed_rows[seed]=rows
        run_entries.append({"seed":seed,"directory":str(directory.relative_to(ROOT)),"best_epoch":report["selection"]["best_validation_epoch"],"metrics":report["selection"]["selected_validation_metrics"],"prediction_sha256":sha256(pred_path),"checkpoint_sha256":sha256(checkpoint),"report_sha256":sha256(report_path)})
    maes=np.array([e["metrics"]["mae_pixels"] for e in run_entries]); primary=all_seed_rows[42]
    report={"report_version":"denpar-synthetic-focused-crop-candidate-validation-v1","scope":"Validation-only synthetic paired-image benchmark. Testing was not loaded, predicted, or used for selection.","status":"SYNTHETIC_DEMONSTRATION_ONLY","primary_candidate":{"seed":42,"selection_threshold_mae_pixels":THRESHOLD,"primary_validation_mae_pixels":run_entries[0]["metrics"]["mae_pixels"],"decision":"CANDIDATE_FOR_SYNTHETIC_FOLLOWUP"},"source":{"pairs_csv_sha256":source_hash,"training_pairs":636,"validation_pairs":157,"testing_pairs_untouched":202,"grouping_key":"baseline_id"},"runs":run_entries,"descriptive_seed_summary":{"mae_mean_pixels":round(float(maes.mean()),4),"mae_sd_pixels":round(float(maes.std(ddof=1)),4),"mae_min_pixels":round(float(maes.min()),4),"mae_max_pixels":round(float(maes.max()),4)},"primary_error_strata":{"by_transition":{k:metric([r for r in primary if r["transition"]==k]) for k in sorted({r["transition"] for r in primary})},"by_delta_bin":{k:metric([r for r in primary if r["delta_bin"]==k]) for k in sorted({r["delta_bin"] for r in primary})}},"limitations":["The crop is selected from baseline-follow-up image differences, so the model requires both images and is not a baseline-only forecast.","Labels and follow-up images are procedurally synthetic; results recover generated edits only.","This does not establish clinical progression, treatment response, prognosis, diagnosis, or external validity."]}
    OUTPUT.mkdir(parents=True); (OUTPUT/"report.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    lines=["# DenPAR synthetic focused-crop candidate — Validation report","","Status: **SYNTHETIC_DEMONSTRATION_ONLY**. Testing was not used.","","| Seed | Best epoch | Validation MAE (px) | Validation RMSE (px) |","|---:|---:|---:|---:|"]
    lines += [f"| {e['seed']} | {e['best_epoch']} | {e['metrics']['mae_pixels']:.4f} | {e['metrics']['rmse_pixels']:.4f} |" for e in run_entries]
    lines += ["",f"Descriptive three-seed MAE: {report['descriptive_seed_summary']['mae_mean_pixels']:.4f} ± {report['descriptive_seed_summary']['mae_sd_pixels']:.4f} px.","","The model needs paired baseline and synthetic follow-up images to choose its crop; it is not a clinical forecast from one image."]
    (OUTPUT/"summary.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    with (OUTPUT/"seed_metrics.csv").open("w",newline="",encoding="utf-8") as f: w=csv.DictWriter(f,fieldnames=("seed","best_epoch","mae_pixels","rmse_pixels"));w.writeheader();w.writerows({"seed":e["seed"],"best_epoch":e["best_epoch"],**e["metrics"]} for e in run_entries)
    print(json.dumps(report,indent=2))


if __name__ == "__main__": main()
