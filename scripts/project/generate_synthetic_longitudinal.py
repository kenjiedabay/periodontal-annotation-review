#!/usr/bin/env python3
"""Create a provenance-tagged, simulated periodontal longitudinal dataset.

This utility deliberately creates *simulated* trajectories for prototype,
visualisation, and sensitivity-testing work.  It does not create observed
clinical outcomes and must not be used to validate progression forecasting.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


GENERATOR_VERSION = "synthetic-longitudinal-v1"
TIME_MONTHS = (0, 12, 36, 60)
SCENARIOS = {
    "stable": {"probability": 0.35, "annual_rbl_change_pp": 0.0},
    "slow_change": {"probability": 0.45, "annual_rbl_change_pp": 0.5},
    "faster_change": {"probability": 0.20, "annual_rbl_change_pp": 1.5},
}
FIELDNAMES = (
    "synthetic_patient_id",
    "time_months",
    "timepoint_label",
    "scenario",
    "latent_rbl_percent",
    "observed_rbl_percent",
    "followup_available",
    "measurement_status",
    "record_provenance",
    "clinical_validity",
    "generator_version",
    "random_seed",
)


def bounded(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261109)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts") / GENERATOR_VERSION,
        help="New directory for the CSV, manifest, and data dictionary.",
    )
    return parser.parse_args()


def validate_arguments(args: argparse.Namespace) -> None:
    if args.patients < 1:
        raise ValueError("--patients must be at least 1")
    if args.output_dir.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output directory: {args.output_dir}"
        )


def generate_rows(patient_count: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    scenario_names = tuple(SCENARIOS)
    scenario_weights = tuple(SCENARIOS[name]["probability"] for name in scenario_names)
    rows: list[dict[str, Any]] = []

    for number in range(1, patient_count + 1):
        patient_id = f"SYN-{number:04d}"
        scenario = rng.choices(scenario_names, weights=scenario_weights, k=1)[0]
        baseline_rbl = bounded(rng.gauss(25.0, 10.0), 5.0, 60.0)
        annual_rate = max(
            0.0,
            SCENARIOS[scenario]["annual_rbl_change_pp"] + rng.gauss(0.0, 0.15),
        )

        for month in TIME_MONTHS:
            years = month / 12
            latent_rbl = bounded(baseline_rbl + annual_rate * years, 0.0, 100.0)
            available = month == 0 or rng.random() >= 0.15
            observed_rbl = (
                bounded(latent_rbl + rng.gauss(0.0, 1.5), 0.0, 100.0)
                if available
                else None
            )
            rows.append(
                {
                    "synthetic_patient_id": patient_id,
                    "time_months": month,
                    "timepoint_label": f"T{TIME_MONTHS.index(month)}",
                    "scenario": scenario,
                    "latent_rbl_percent": f"{latent_rbl:.2f}",
                    "observed_rbl_percent": (
                        f"{observed_rbl:.2f}" if observed_rbl is not None else ""
                    ),
                    "followup_available": str(available).lower(),
                    "measurement_status": "SIMULATED" if available else "NOT_AVAILABLE",
                    "record_provenance": "SYNTHETIC_SIMULATION",
                    "clinical_validity": "NOT_VALIDATED",
                    "generator_version": GENERATOR_VERSION,
                    "random_seed": seed,
                }
            )
    return rows


def validate_rows(rows: list[dict[str, Any]], patient_count: int) -> None:
    if len(rows) != patient_count * len(TIME_MONTHS):
        raise AssertionError("unexpected generated row count")
    keys = {(row["synthetic_patient_id"], row["time_months"]) for row in rows}
    if len(keys) != len(rows):
        raise AssertionError("duplicate patient/timepoint row")
    for row in rows:
        if not 0.0 <= float(row["latent_rbl_percent"]) <= 100.0:
            raise AssertionError("latent RBL is out of range")
        if row["time_months"] == 0 and row["followup_available"] != "true":
            raise AssertionError("baseline must be available")
        if row["followup_available"] == "false" and row["observed_rbl_percent"]:
            raise AssertionError("unavailable follow-up has an observed measurement")


def write_outputs(output_dir: Path, rows: list[dict[str, Any]], args: argparse.Namespace) -> None:
    output_dir.mkdir(parents=True)
    csv_path = output_dir / "synthetic_longitudinal_records.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    scenario_counts = Counter(row["scenario"] for row in rows if row["time_months"] == 0)
    manifest = {
        "dataset_name": "simulated longitudinal periodontal trajectories",
        "dataset_status": "SYNTHETIC_SIMULATION_NOT_CLINICALLY_VALIDATED",
        "generator_version": GENERATOR_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": args.seed,
        "patients": args.patients,
        "time_months": list(TIME_MONTHS),
        "records": len(rows),
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "assumptions": {
            "baseline_rbl_percent": "Normal(mean=25.0, sd=10.0), clipped to [5.0, 60.0]",
            "scenario_annual_rbl_change_percentage_points": {
                name: spec["annual_rbl_change_pp"] for name, spec in SCENARIOS.items()
            },
            "patient_rate_noise_percentage_points_per_year": 0.15,
            "observed_measurement_noise_percentage_points": 1.5,
            "followup_missing_probability": 0.15,
        },
        "allowed_uses": [
            "prototype development",
            "visualisation",
            "software and data-pipeline testing",
            "sensitivity analysis",
        ],
        "prohibited_uses": [
            "clinical progression forecasting validation",
            "replacement for observed patient follow-up",
            "final validation or test-set records",
            "claims of clinical accuracy or generalisability",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "README.md").write_text(
        "# Simulated longitudinal trajectories\n\n"
        "This directory contains synthetic, provenance-tagged RBL trajectories. "
        "They are not observed clinical outcomes and cannot validate progression "
        "forecasting. See `manifest.json` for the simulation assumptions and use "
        "restrictions.\n",
        encoding="utf-8",
    )


def main() -> int:
    args = parse_args()
    validate_arguments(args)
    rows = generate_rows(args.patients, args.seed)
    validate_rows(rows, args.patients)
    write_outputs(args.output_dir, rows, args)
    print(f"Created {len(rows)} records for {args.patients} synthetic patients.")
    print(f"Output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
