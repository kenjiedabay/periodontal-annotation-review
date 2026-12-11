
import math

def predict_progression(
    current_rbl,
    months,
    root_length_mm,
    untreated_annual_mm=0.57 / 7,
    treated_annual_mm=0.0
):
    values = [
        current_rbl, months, root_length_mm,
        untreated_annual_mm, treated_annual_mm
    ]

    if not all(math.isfinite(v) for v in values):
        raise ValueError("Inputs must be finite.")

    if not 0 <= current_rbl <= 100:
        raise ValueError("Invalid RBL percentage.")

    if months < 0 or root_length_mm <= 0:
        raise ValueError("Invalid duration or root length.")

    if min(untreated_annual_mm, treated_annual_mm) < 0:
        raise ValueError("Invalid progression rate.")

    years = months / 12

    untreated = min(
        100,
        current_rbl +
        (untreated_annual_mm * years / root_length_mm) * 100
    )

    treated = min(
        100,
        current_rbl +
        (treated_annual_mm * years / root_length_mm) * 100
    )

    return {
        "current_rbl": round(current_rbl, 2),
        "months": months,
        "untreated_rbl": round(untreated, 2),
        "treated_rbl": round(treated, 2),
        "difference_pp": round(untreated - treated, 2),
        "experimental_only": True,
        "clinical_validation": False,
        "disclaimer": "Experimental scenario, not a clinical forecast."
    }
