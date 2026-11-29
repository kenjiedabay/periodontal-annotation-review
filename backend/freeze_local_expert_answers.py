"""Create a hash-verified, read-only snapshot of one local expert-quiz session."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil


PROJECT = Path(__file__).resolve().parents[1]
RECORDS = PROJECT / "datasets/review/local_expert_quiz_v1"
ARTIFACTS = PROJECT / "artifacts/local-expert-quiz-v1/answer-freezes"
ASSIGNMENT = PROJECT / "artifacts/local-expert-quiz-v1/assignment_manifest.json"
SESSION_FREEZE = PROJECT / "artifacts/local-expert-quiz-v1/session_freeze.json"


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def freeze_session(session_id: str, destination: Path) -> dict:
    source = RECORDS / session_id
    if not source.is_dir():
        raise FileNotFoundError(f"Expert session not found: {source}")
    if destination.exists():
        raise FileExistsError(f"Answer freeze already exists: {destination}")
    if not ASSIGNMENT.is_file() or not SESSION_FREEZE.is_file():
        raise FileNotFoundError("Frozen assignment provenance is unavailable")

    paths = sorted(source.rglob("*.json"))
    if not paths:
        raise RuntimeError("The selected expert session has no saved answers")
    rows = []
    for path in paths:
        row = json.loads(path.read_text(encoding="utf-8"))
        if row.get("session_id") != session_id:
            raise RuntimeError(f"Session mismatch in {path}")
        if not row.get("record_id") or not row.get("case_id"):
            raise RuntimeError(f"Incomplete expert record: {path}")
        rows.append((path, row, digest(path)))
    if len({row[1]["record_id"] for row in rows}) != len(rows):
        raise RuntimeError("Duplicate record IDs prevent an unambiguous freeze")

    latest = {}
    for _, row, _ in rows:
        key = row["case_id"]
        candidate = (int(row.get("version", 0)), row.get("created_at", ""), row["record_id"])
        if key not in latest or candidate > latest[key][0]:
            latest[key] = (candidate, row)

    destination.mkdir(parents=True, exist_ok=False)
    copied = destination / "records"
    entries = []
    for path, row, source_hash in rows:
        relative = path.relative_to(source)
        target = copied / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        if digest(target) != source_hash or digest(path) != source_hash:
            raise RuntimeError(f"Record changed while freezing: {path}")
        entries.append({
            "record_id": row["record_id"], "case_id": row["case_id"],
            "dataset_category": row.get("dataset_category"), "decision": row.get("decision"),
            "version": row.get("version"), "created_at": row.get("created_at"),
            "latest_for_case": latest[row["case_id"]][1]["record_id"] == row["record_id"],
            "path": (Path("records") / relative).as_posix(), "sha256": source_hash,
        })

    latest_rows = [item[1] for item in latest.values()]
    expert_names = sorted({row.get("expert_name") for _, row, _ in rows if row.get("expert_name")})
    created_by = sorted({row.get("created_by") for _, row, _ in rows if row.get("created_by")})
    manifest = {
        "schema_version": 1,
        "purpose": "local_expert_quiz_answer_freeze",
        "frozen_at": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "expert_names": expert_names,
        "created_by": created_by,
        "scope": "All append-only record versions present at capture; records created later are not part of this freeze.",
        "source_records": str(source.relative_to(PROJECT)).replace("\\", "/"),
        "assignment_manifest_sha256": digest(ASSIGNMENT),
        "session_freeze_sha256": digest(SESSION_FREEZE),
        "summary": {
            "record_versions": len(rows),
            "cases_with_answers": len(latest_rows),
            "latest_decisions": dict(sorted(Counter(row.get("decision", "missing") for row in latest_rows).items())),
            "latest_by_dataset": dict(sorted(Counter(row.get("dataset_category", "missing") for row in latest_rows).items())),
            "assigned_images": json.loads(SESSION_FREEZE.read_text(encoding="utf-8"))["assigned_image_count"],
        },
        "clinical_validation": False,
        "records": entries,
    }
    manifest_path = destination / "freeze_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    checksums = [f"{digest(manifest_path)}  freeze_manifest.json"]
    checksums.extend(f"{entry['sha256']}  {entry['path']}" for entry in entries)
    (destination / "SHA256SUMS.txt").write_text("\n".join(checksums) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output or ARTIFACTS / f"{stamp}-{args.session_id}"
    result = freeze_session(args.session_id, output)
    print(json.dumps({"output": str(output), "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
