from pathlib import Path

from PIL import Image

from app.gingivitis_detection.mio_pretrain import FOLDERS, build_records, metrics
from app.gingivitis_detection.two_stage_pilot import parser


def test_mio_manifest_is_deterministic_and_stratified(tmp_path: Path):
    for label, pieces in FOLDERS.items():
        directory = tmp_path.joinpath(*pieces); directory.mkdir(parents=True)
        for index in range(3):
            Image.new("RGB", (20, 20), color=(index * 30, len(label), 80)).save(directory / f"{index}.jpg")
    records, audit = build_records(tmp_path, seed=42, validation_fraction=0.34)
    assert len(records) == 9
    assert {row["label"] for row in records} == set(FOLDERS)
    assert {row["label"] for row in records if row["split"] == "Validation"} == set(FOLDERS)
    assert audit["retained_unique_files"] == 9


def test_mio_metrics_perfect_predictions():
    result = metrics([0, 1, 2], [0, 1, 2])
    assert result["accuracy"] == 1.0
    assert result["macro_f1"] == 1.0


def test_two_stage_parser_accepts_mio_backbone_checkpoint():
    args = parser().parse_args([
        "--output", "candidate", "--classifier-backbone-initial-checkpoint", "mio/mio_encoder_best.pt",
    ])
    assert str(args.classifier_backbone_initial_checkpoint) == "mio\\mio_encoder_best.pt"
