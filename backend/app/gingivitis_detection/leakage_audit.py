"""Cross-split, image-only leakage audit for the gingivitis dataset.

By default this reads only the Training and Validation image folders.  It does
not read annotations, model predictions, or Test.  Test can be included only
with the explicit ``--include-test`` flag before final evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

EXTENSIONS = (".jpg", ".jpeg", ".png")


def list_split(root: Path, split: str) -> list[Path]:
    """List images only, without examining labels or annotations."""
    folder = root / split / "Images"
    return sorted(path for path in folder.iterdir() if path.suffix.lower() in EXTENSIONS) if folder.is_dir() else []


def dhash(image: Image.Image, size: int = 8) -> np.ndarray:
    gray = np.asarray(image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS), dtype=np.float32)
    return (gray[:, 1:] > gray[:, :-1]).flatten()


def fingerprint(paths: list[Path]) -> dict[str, object]:
    sha, bits, flip = [], [], []
    for path in paths:
        sha.append(hashlib.sha256(path.read_bytes()).hexdigest())
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        bits.append(dhash(image))
        flip.append(dhash(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
    return {"sha": sha, "bits": np.array(bits), "flip": np.array(flip)}


def nearest_hash(query: np.ndarray, query_flip: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    best, arg = np.full(len(query), 99), np.zeros(len(query), dtype=int)
    for start in range(0, len(query), 64):
        q, q_flip = query[start : start + 64], query_flip[start : start + 64]
        distance = np.minimum((q[:, None, :] != ref[None]).sum(2), (q_flip[:, None, :] != ref[None]).sum(2))
        best[start : start + 64], arg[start : start + 64] = distance.min(1), distance.argmin(1)
    return best, arg


def embed(paths: list[Path], device: torch.device) -> np.ndarray:
    """Return fixed ImageNet ResNet-18 features; this is not a clinical model."""
    from torchvision.models import ResNet18_Weights, resnet18

    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    output = []
    with torch.no_grad():
        for start in range(0, len(paths), 32):
            batch = []
            for path in paths[start : start + 32]:
                with Image.open(path) as opened:
                    image = opened.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
                batch.append(torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1))
            tensor = (torch.stack(batch).float().div(255).to(device) - mean) / std
            output.append(torch.nn.functional.normalize(model(tensor), dim=1).cpu())
    return torch.cat(output).numpy()


def nn_max(query: np.ndarray, reference: np.ndarray, exclude_self: bool = False) -> tuple[np.ndarray, np.ndarray]:
    best, arg = np.empty(len(query)), np.empty(len(query), dtype=int)
    for start in range(0, len(query), 512):
        similarity = query[start : start + 512] @ reference.T
        if exclude_self:
            similarity[np.arange(similarity.shape[0]), np.arange(start, start + similarity.shape[0])] = -1
        best[start : start + 512], arg[start : start + 512] = similarity.max(1), similarity.argmax(1)
    return best, arg


def sheet(pairs: list[tuple[float, Path, Path]], output: Path) -> None:
    width, height, columns = 240, 170, 2
    rows = (len(pairs) + columns - 1) // columns
    canvas = Image.new("RGB", (columns * (2 * width + 16), rows * (height + 22)), "white")
    draw = ImageDraw.Draw(canvas)
    for number, (similarity, query, reference) in enumerate(pairs):
        x, y = (number % columns) * (2 * width + 16), (number // columns) * (height + 22)
        for offset, path in enumerate((query, reference)):
            with Image.open(path) as opened:
                canvas.paste(opened.convert("RGB").resize((width, height)), (x + offset * (width + 4), y + 14))
        draw.text((x + 2, y), f"cos {similarity:.3f}   {query.stem}  |  {reference.stem}", fill="black")
    canvas.save(output, quality=88)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--include-test", action="store_true", help="read Test images only; never labels or predictions")
    parser.add_argument("--id-regex", help="regex on filename stem; group 1 is a possible patient ID")
    parser.add_argument("--hash-dist", type=int, default=8, help="dHash Hamming distance (of 64) counted as near-duplicate")
    parser.add_argument("--top", type=int, default=24)
    parser.add_argument("--out", type=Path, default=Path("leakage_report"))
    args = parser.parse_args()

    splits = ["Training", "Validation"] + (["Test"] if args.include_test else [])
    files = {split: list_split(args.dataset, split) for split in splits}
    if not files["Training"] or not files["Validation"]:
        raise SystemExit("Training/Images and Validation/Images must both contain supported image files.")
    print({split: len(paths) for split, paths in files.items()})
    plan = {"Validation": ["Training"], "Test": ["Training", "Validation"]}
    queries = [split for split in plan if split in files]

    fingerprints = {split: fingerprint(files[split]) for split in splits}
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        embeddings = {split: embed(files[split], device) for split in splits}
    except Exception as exc:  # e.g. ImageNet weights unavailable without network
        embeddings = None
        print(f"[warn] feature stage skipped: {type(exc).__name__}: {exc}")

    report_rows, pair_pool = [], []
    for query_split in queries:
        reference_splits = plan[query_split]
        reference_paths = [path for split in reference_splits for path in files[split]]
        reference_split_names = [split for split in reference_splits for _ in files[split]]
        reference_sha = [value for split in reference_splits for value in fingerprints[split]["sha"]]
        reference_bits = np.concatenate([fingerprints[split]["bits"] for split in reference_splits])
        print(f"\n===== {query_split} ({len(files[query_split])} images) vs {'+'.join(reference_splits)} ({len(reference_paths)} images) =====")

        exact_index = {value: index for index, value in enumerate(reference_sha)}
        exact = [(index, exact_index[value]) for index, value in enumerate(fingerprints[query_split]["sha"]) if value in exact_index]
        print(f"1. exact duplicates (identical bytes): {len(exact)}")
        for index, ref_index in exact[:5]:
            print(f"     {files[query_split][index].name}  ==  {reference_split_names[ref_index]}/{reference_paths[ref_index].name}")

        distance, hash_index = nearest_hash(fingerprints[query_split]["bits"], fingerprints[query_split]["flip"], reference_bits)
        near = np.where(distance <= args.hash_dist)[0]
        print(f"2. near-duplicates (dHash distance <= {args.hash_dist}, mirror-aware): {len(near)} of {len(distance)} images")
        for index in near[:5]:
            print(f"     {files[query_split][index].name}  ~  {reference_split_names[hash_index[index]]}/{reference_paths[hash_index[index]].name}  (distance {distance[index]})")

        similarity = np.full(len(distance), np.nan)
        neighbour_index = hash_index.copy()
        if embeddings is not None:
            pool = np.concatenate([embeddings[split] for split in reference_splits])
            similarity, neighbour_index = nn_max(embeddings[query_split], pool)
            baseline, _ = nn_max(embeddings["Training"], embeddings["Training"], exclude_self=True)
            summary = lambda values: " ".join(f"p{quantile}={np.percentile(values, quantile):.3f}" for quantile in (50, 90, 95, 99)) + f" max={values.max():.3f}"
            print("3. nearest-neighbour cosine similarity (ImageNet ResNet-18 features)")
            print(f"     {query_split}->reference : {summary(similarity)}")
            print(f"     Training->Training (leave-one-out baseline): {summary(baseline)}")
            print(f"     {query_split} images with cosine >= 0.95: {(similarity >= 0.95).sum()}   >= 0.98: {(similarity >= 0.98).sum()}")
            print("     Interpret the tail against the baseline and pair sheet; frontal photos are visually alike, so raw values alone are not evidence of leakage.")
            order = np.argsort(-similarity)[: args.top]
            pair_pool += [(float(similarity[index]), files[query_split][index], reference_paths[int(neighbour_index[index])]) for index in order]

        for index in range(len(distance)):
            report_rows.append({
                "query_split": query_split,
                "query_file": files[query_split][index].name,
                "ref_split": reference_split_names[int(neighbour_index[index])],
                "ref_file": reference_paths[int(neighbour_index[index])].name,
                "hash_dist": int(distance[index]),
                "cosine": "" if np.isnan(similarity[index]) else f"{similarity[index]:.4f}",
            })

        if args.id_regex:
            def possible_patient_id(path: Path) -> str | None:
                match = re.search(args.id_regex, path.stem)
                return match.group(1) if match else None

            query_ids = {possible_patient_id(path) for path in files[query_split]} - {None}
            reference_ids = {possible_patient_id(path) for path in reference_paths} - {None}
            shared = query_ids & reference_ids
            affected = sum(possible_patient_id(path) in shared for path in files[query_split])
            print(f"4. possible patient IDs: {len(query_ids)} in {query_split}, {len(shared)} also in {'+'.join(reference_splits)}; {affected} of {len(files[query_split])} images affected")
            if shared:
                print("     examples:", sorted(shared)[:10])

    report_rows.sort(key=lambda row: -float(row["cosine"] or 0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)
    if pair_pool:
        pair_pool.sort(key=lambda pair: -pair[0])
        sheet(pair_pool[: args.top], args.out.parent / f"{args.out.name}_pairs.jpg")
    print(f"\nWrote {args.out.with_suffix('.csv')}" + (f" and {args.out.name}_pairs.jpg" if pair_pool else ""))


if __name__ == "__main__":
    main()
