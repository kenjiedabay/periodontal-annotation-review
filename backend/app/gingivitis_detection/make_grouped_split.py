"""Propose a leakage-safe grouped gingivitis split without moving any files.

The optional Test inspection reads pixels only; it never reads Test labels or
model outputs.  This writes a proposal CSV, not a materialized dataset split.
"""
from __future__ import annotations

import argparse
import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .leakage_audit import embed, fingerprint, list_split


class DSU:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        self.parent[self.find(left)] = self.find(right)


def grade_counts(dataset: Path, split: str, stem: str) -> np.ndarray:
    """Read region-grade labels only for Training/Validation balancing."""
    counts = np.zeros(5)
    label_path = dataset / split / "Labels" / f"{stem}.txt"
    for line in label_path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip() and int(line.split()[0]) >= 2:
            counts[int(line.split()[0]) - 2] += 1
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--include-test", action="store_true", help="read Test images only; never Test labels")
    parser.add_argument("--hash-dist", type=int, default=8)
    parser.add_argument("--cos", type=float, default=0.95)
    parser.add_argument("--seq-window", type=int, default=0, help="also link numeric IDs within this range when cosine >= --seq-cos; 0 disables it")
    parser.add_argument("--seq-cos", type=float, default=0.90)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--trials", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("grouped_split"))
    args = parser.parse_args()

    splits = ["Training", "Validation"] + (["Test"] if args.include_test else [])
    paths, origin = [], []
    for split in splits:
        for path in list_split(args.dataset, split):
            paths.append(path)
            origin.append(split)
    if not paths:
        raise SystemExit("No supported images found.")
    print(Counter(origin))
    sequence = [int(match.group()) if (match := re.search(r"\d+", path.stem)) else -10**9 for path in paths]

    fingerprints = fingerprint(paths)
    embeddings = embed(paths, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    similarity = embeddings @ embeddings.T
    dsu, edges = DSU(len(paths)), Counter()
    cross_split_links: list[tuple[int, int]] = []
    for start in range(0, len(paths), 64):
        distance = np.minimum(
            (fingerprints["bits"][start : start + 64, None, :] != fingerprints["bits"][None]).sum(2),
            (fingerprints["flip"][start : start + 64, None, :] != fingerprints["bits"][None]).sum(2),
        )
        for row in range(distance.shape[0]):
            index = start + row
            for neighbour in np.where(distance[row] <= args.hash_dist)[0]:
                if neighbour > index:
                    dsu.union(index, int(neighbour))
                    edges["hash"] += 1
                    if origin[index] != origin[neighbour]:
                        cross_split_links.append((index, int(neighbour)))

    left, right = np.where(np.triu(similarity >= args.cos, 1))
    for index, neighbour in zip(left, right):
        dsu.union(int(index), int(neighbour))
        edges["cosine"] += 1
        if origin[index] != origin[neighbour]:
            cross_split_links.append((int(index), int(neighbour)))

    if args.seq_window:
        left, right = np.where(np.triu(similarity >= args.seq_cos, 1))
        for index, neighbour in zip(left, right):
            if abs(sequence[index] - sequence[neighbour]) <= args.seq_window:
                dsu.union(int(index), int(neighbour))
                edges["sequence+cosine"] += 1

    roots = [dsu.find(index) for index in range(len(paths))]
    members: dict[int, list[int]] = {}
    for index, root in enumerate(roots):
        members.setdefault(root, []).append(index)
    sizes = Counter(len(indices) for indices in members.values())
    print("links:", dict(edges))
    print(f"{len(members)} groups; size histogram {dict(sorted(sizes.items()))}")
    mixed = [indices for indices in members.values() if len({origin[index] for index in indices}) > 1]
    print(f"{len(mixed)} groups span more than one ORIGINAL split ({sum(len(indices) for indices in mixed)} images)")
    gaps = Counter(abs(sequence[left] - sequence[right]) for left, right in cross_split_links if sequence[left] > -10**8 and sequence[right] > -10**8)
    print("most common sequence-number gaps on cross-split links:", gaps.most_common(8))

    pool = [root for root, indices in members.items() if any(origin[index] != "Test" for index in indices)]
    pool_images = sum(split != "Test" for split in origin)
    pool_counts = {
        root: sum((grade_counts(args.dataset, origin[index], paths[index].stem) for index in members[root] if origin[index] != "Test"), np.zeros(5))
        for root in pool
    }
    overall = sum(pool_counts.values())
    overall = overall / overall.sum()
    rng, best, best_val = np.random.default_rng(args.seed), 9.0, set()
    target = round(args.val_fraction * pool_images)
    for _ in range(args.trials):
        chosen, count, vector = set(), 0, np.zeros(5)
        for index in rng.permutation(len(pool)):
            if count >= target:
                break
            root = pool[index]
            chosen.add(root)
            count += sum(origin[member] != "Test" for member in members[root])
            vector += pool_counts[root]
        score = float(np.abs(vector / max(vector.sum(), 1) - overall).sum() + abs(count - target) / pool_images)
        if score < best:
            best, best_val = score, chosen

    rows, tally = [], Counter()
    for index in range(len(paths)):
        root = roots[index]
        if origin[index] == "Test":
            proposed = "purged_test" if any(origin[member] != "Test" for member in members[root]) else "test"
        else:
            proposed = "val" if root in best_val else "train"
        tally[proposed] += 1
        rows.append({"image": paths[index].stem, "original_split": origin[index], "group_id": root, "group_size": len(members[root]), "proposed_split": proposed})
    print("proposed:", dict(tally))
    for name in ("train", "val"):
        vector = sum((grade_counts(args.dataset, origin[index], paths[index].stem) for index in range(len(paths)) if rows[index]["proposed_split"] == name), np.zeros(5))
        print(f"  {name} region counts MGI0..4: {vector.astype(int).tolist()}")

    output = args.out.with_suffix(".csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {output}. Review the largest groups before using it; no files were changed.")


if __name__ == "__main__":
    main()
