"""Explicit DenPAR -> Perio-KPT hybrid bone-line research inference.

DenPAR supplies the full-image coarse structural overlay. The connected
DenPAR tooth detector then supplies crops to the Perio-KPT landmark model for
fine CEJ/bone-level/root predictions. The two annotation systems remain
separate; this adapter does not create tooth-to-bone-line correspondences.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from app.anatomy_prediction import service as denpar_coarse_service
from app.perio_kpt_connected_inference import service as perio_kpt_service


class HybridBoneLineService:
    """Run the ordered coarse-to-fine research pipeline without retraining."""

    def predict(self, image_id: str, original: np.ndarray) -> dict[str, Any]:
        coarse = denpar_coarse_service.predict(image_id, original)
        fine = perio_kpt_service.predict(image_id, original)

        instances = fine.get("instances", []) if isinstance(fine, dict) else []
        fine_measurements = [
            measurement
            for instance in instances
            for measurement in (instance.get("measurements", {}) or {}).values()
        ]
        assessable = sum(item.get("status") == "assessable" for item in fine_measurements)
        not_assessable = sum(item.get("status") == "not_assessable" for item in fine_measurements)
        uncertain = sum(item.get("status") == "uncertain" for item in fine_measurements)

        return {
            "image_id": image_id,
            "task": "denpar_coarse_to_perio_kpt_fine_boneline_research",
            "model_status": "available" if coarse.get("model_status") == "available" or fine.get("model_status") == "available" else "unavailable",
            "training_status": "opt_in_not_run",
            "stage_order": [
                "denpar_full_image_coarse_bone_line",
                "denpar_tooth_instance_crop",
                "perio_kpt_fine_landmarks",
                "validity_gated_radiographic_geometry",
            ],
            "coarse_denpar": coarse,
            "fine_perio_kpt": fine,
            "fine_measurement_summary": {
                "tooth_instances": len(instances),
                "surface_measurements": len(fine_measurements),
                "assessable": int(assessable),
                "uncertain": int(uncertain),
                "not_assessable": int(not_assessable),
            },
            "coarse_to_fine_linkage": {
                "status": "review_signal_only",
                "used_for_measurement": False,
                "reason": "DenPAR image-level bone lines are not deterministically paired to Perio-KPT tooth surfaces.",
            },
            "disclaimer": "Research-only structural preview. Bone loss may be present; this is not a diagnosis or treatment recommendation. Clinical periodontal examination is required.",
        }


service = HybridBoneLineService()
