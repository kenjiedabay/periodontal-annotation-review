import pytest
from pydantic import ValidationError

from app.synthetic_progression import SyntheticProgressionRequest, synthetic_progression


def test_synthetic_progression_requires_reviewed_baseline_and_is_not_a_forecast():
    payload = SyntheticProgressionRequest(
        baseline_rbl_percent=25.0,
        scenario="slow_change",
        baseline_validation="reviewed_for_simulation",
    )
    result = synthetic_progression(payload)

    assert result["status"] == "SIMULATED"
    assert result["model_status"] == "SYNTHETIC_DEMONSTRATION_ONLY"
    assert result["clinical_progression_prediction"].startswith("NOT AVAILABLE")
    assert result["trajectory"][0]["simulated_rbl_percent"] == 25.0
    assert result["trajectory"][-1]["status"] == "SIMULATED_MODEL_OUTPUT"


def test_synthetic_progression_rejects_unreviewed_baseline():
    with pytest.raises(ValidationError):
        SyntheticProgressionRequest(
            baseline_rbl_percent=25.0,
            scenario="slow_change",
            baseline_validation="unreviewed_model_output",
        )
