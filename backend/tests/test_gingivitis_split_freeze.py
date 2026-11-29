import csv
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_frozen_gingivitis_split_passes_leakage_gate(tmp_path):
    output = tmp_path / "split"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/gingivitis/freeze_image_split.py"), "--output", str(output)],
        check=True,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    report = json.loads((output / "leakage_audit.json").read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert report["patient_independent"] is False
    assert report["records"] == 1061
    assert report["cross_split_exact_file_duplicate_groups"] == 0
    assert report["cross_split_exact_pixel_duplicate_groups"] == 0
    assert report["unresolved_candidates"] == 0
    with (output / "split_manifest.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1061
    assert len({row["record_id"] for row in rows}) == 1061
