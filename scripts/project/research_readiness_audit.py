"""Create a conservative, evidence-backed capability audit for the prototype.

The audit deliberately reports ``blocked`` when a task lacks the required
reference data or a held-out evaluation artifact. It never treats a model
checkpoint, UI placeholder, or simulated trajectory as evidence of performance.
"""

from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts" / "research-readiness-audit"


def read_json(path: Path):
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def exists(*parts: str) -> bool:
    return (ROOT.joinpath(*parts)).is_file()


def status(name: str, state: str, evidence: list[str], limitation: str) -> dict:
    return {"task": name, "status": state, "evidence": evidence, "limitation": limitation}


def longitudinal_audit() -> dict:
    candidates: list[dict] = []
    for path in ROOT.rglob("*.csv"):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        try:
            with path.open(encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                fields = [field or "" for field in (reader.fieldnames or [])]
                time_fields = [field for field in fields if any(
                    token in field.lower() for token in ("follow_up", "followup", "baseline", "visit_date", "acquisition_date", "timestamp", "longitud")
                )]
                id_fields = [field for field in fields if any(
                    token in field.lower() for token in ("patient", "subject", "case", "study_id")
                )]
                if time_fields or id_fields:
                    candidates.append({"file": str(path.relative_to(ROOT)), "time_fields": time_fields, "id_fields": id_fields})
        except (OSError, UnicodeDecodeError):
            continue
    return {"candidate_tables": candidates, "valid_pairs_verified": False,
            "reason": "No longitudinal pair manifest with same-case anatomy, timestamps, and held-out targets was verified by this audit."}


def main() -> None:
    brar_image = read_json(ROOT / "models" / "brar_image" / "summary.json")
    brar_multi = read_json(ROOT / "models" / "brar_multimodal" / "summary.json")
    gradcam = read_json(ROOT / "models" / "brar_image" / "gradcam" / "manifest.json")
    bone_test = read_json(ROOT / "models" / "bone_line_unet_baseline" / "test_report.json")
    leakage = read_json(ROOT / "artifacts" / "denpar-leakage-remediation-v1" / "stage2b_gate.json")
    longitudinal = longitudinal_audit()

    tasks = [
        status("CNN classification", "evaluated" if brar_image and brar_image.get("test") else "blocked",
               ["models/brar_image/summary.json"] if brar_image else [],
               "BRAR is patient-level panoramic severity grading, not localized periodontal diagnosis."),
        status("Clinical-data integration", "evaluated" if brar_image and brar_multi else "blocked",
               [p for p in ("models/brar_image/summary.json", "models/brar_multimodal/summary.json") if exists(*p.split("/"))],
               "The multimodal comparison is limited to the documented BRAR metadata and identical frozen split."),
        status("U-Net structural localization", "evaluated" if bone_test and "tolerance_f1" in bone_test else "blocked",
               ["models/bone_line_unet_baseline/test_report.json"] if bone_test else [],
               "Bone-line overlap is structural annotation agreement, not disease segmentation or clinical bone-loss measurement."),
        status("Grad-CAM", "available_qualitative" if gradcam else "blocked",
               ["models/brar_image/gradcam/manifest.json"] if gradcam else [],
               "Heatmaps are qualitative attention visualizations and are not validated lesion boundaries."),
        status("Leakage controls", "audited" if leakage else "blocked",
               ["artifacts/denpar-leakage-remediation-v1/stage2b_gate.json"] if leakage else [],
               "Public-dataset patient independence is not always verifiable when patient identifiers are unavailable."),
        status("Longitudinal progression prediction", "blocked",
               [], longitudinal["reason"]),
    ]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "research_only": True,
        "tasks": tasks,
        "longitudinal_data_audit": longitudinal,
        "interpretation": "This report inventories evidence in the repository; it does not establish clinical validity or model generalization.",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Research readiness audit", "", f"Generated: {report['generated_at']}", "", "This is a research-only evidence inventory. It is not clinical validation.", "", "| Task | Status | Evidence |", "|---|---|---|"]
    for task in tasks:
        evidence = ", ".join(task["evidence"]) or "None verified"
        lines.append(f"| {task['task']} | **{task['status']}** | {evidence} |")
    lines += ["", "## Boundaries", ""]
    for task in tasks:
        lines.append(f"- **{task['task']}:** {task['limitation']}")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
