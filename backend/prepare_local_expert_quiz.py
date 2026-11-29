"""Freeze the local expert-quiz assignment before a review session begins."""
import json

from app.local_expert_quiz import ASSIGNMENT_MANIFEST, prepare_assignment_manifest


if __name__ == '__main__':
    prepared = prepare_assignment_manifest()
    print(json.dumps({
        'assignment_manifest': str(ASSIGNMENT_MANIFEST),
        'perio_kpt_cases': prepared['radiographic_core']['perio_kpt_cases'],
        'denpar_cases': prepared['radiographic_core']['denpar_cases'],
        'brar_cases': len(prepared['brar']['selected']),
        'brar_seed': prepared['brar']['seed'],
        'mgi_cases': len(prepared['gingivitis_mgi']['selected']),
        'mgi_availability_by_highest_grade': prepared['gingivitis_mgi']['availability_by_highest_grade'],
    }, indent=2))
