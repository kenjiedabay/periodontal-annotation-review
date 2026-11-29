"""Build a reproducible Training/Validation development rating-pilot list.

The derived percentage band is a sampling stratum only, not a clinical stage or
rating target.  This script never reads Testing rows and never creates studies,
accounts, or ratings.
"""
import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path


STAGES = ("I (<15%)", "II (15-33%)", "III (>33%)")
PARTITIONS = ("Training", "Validation")


def rank(seed, partition, stage, image_id):
    return hashlib.sha256(f"{seed}|{partition}|{stage}|{image_id}".encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sites-csv", type=Path, default=Path("artifacts/denpar-bone-loss-v5/bone_loss_sites.csv"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-stratum", type=int, default=5)
    ap.add_argument("--sites-per-image", type=int, default=6)
    ap.add_argument("--repeat-images", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    grouped = defaultdict(list)
    with a.sites_csv.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["partition"] not in PARTITIONS or row["mode"] != "two_cej" or row["stage"] not in STAGES:
                continue
            grouped[(row["partition"], row["image_id"])].append(row)

    pools = defaultdict(list)
    for (partition, image_id), rows in grouped.items():
        rows.sort(key=lambda r: (int(r["tooth_index"]), r["site"]))
        if len(rows) < a.sites_per_image:
            continue
        stage = max(STAGES, key=lambda s: sum(r["stage"] == s for r in rows))
        pools[(partition, stage)].append((image_id, rows[:a.sites_per_image]))

    selected = []
    for partition in PARTITIONS:
        for stage in STAGES:
            pool = sorted(pools[(partition, stage)], key=lambda x: rank(a.seed, partition, stage, x[0]))
            if len(pool) < a.per_stratum:
                raise SystemExit(f"Only {len(pool)} eligible images in {partition}/{stage}; need {a.per_stratum}")
            for image_id, rows in pool[:a.per_stratum]:
                selected.append({"case_code": f"{partition[:1]}-{image_id}", "partition": partition,
                                 "source_image_id": image_id, "derived_sampling_stratum": stage,
                                 "planned_sites": [{"tooth_index": int(r["tooth_index"]), "side": r["site"]} for r in rows]})

    selected.sort(key=lambda r: (r["partition"], STAGES.index(r["derived_sampling_stratum"]), int(r["source_image_id"])))
    rng = random.Random(a.seed)
    repeat = rng.sample(selected, a.repeat_images)
    orders = {}
    for rater, offset in (("rater_a", 101), ("rater_b", 202)):
        sequence = [r["case_code"] for r in selected] + [f"{r['case_code']}-repeat" for r in repeat]
        random.Random(a.seed + offset).shuffle(sequence)
        orders[rater] = sequence

    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "purpose": "development dentist-rating pilot; not independent-final evaluation",
        "source": str(a.sites_csv), "seed": a.seed, "partitions": list(PARTITIONS), "testing_rows_used": False,
        "sampling": {"per_partition_per_derived_stratum": a.per_stratum, "unique_images": len(selected),
                     "planned_sites_per_image": a.sites_per_image, "planned_unique_sites": len(selected) * a.sites_per_image,
                     "blinded_repeat_images_per_rater": a.repeat_images,
                     "planned_presentations_per_rater": len(selected) + a.repeat_images},
        "caveats": ["Derived bands are annotation-geometry sampling strata, not clinical stage labels.",
                    "Raters may mark any site unassessable; planned sites are not guaranteed analyzable ratings.",
                    "Training/Validation development cases cannot establish independent final performance."],
        "cases": selected, "rater_order_templates": orders,
    }
    a.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {a.out}: {len(selected)} images, {len(selected) * a.sites_per_image} planned unique sites")


if __name__ == "__main__":
    main()
