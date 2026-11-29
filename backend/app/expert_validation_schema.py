"""Strict, independently versioned expert-validation records (schema 1)."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

CODE = r'^[A-Za-z0-9_-]{2,64}$'
Label = Literal['present', 'absent', 'indeterminate', 'uncertain', 'not_assessable']
QUESTIONNAIRE_ITEMS = [
    'The localized visualization is easy to interpret.',
    'The identified tooth and periodontal region are clearly presented.',
    'The bone-loss measurement is understandable.',
    'The severity output is presented clearly.',
    'The uncertainty indicators are useful.',
    'The system helps organize periodontal radiographic findings.',
    'The output could support, but not replace, professional assessment.',
    'The progression simulation is clearly identified as an estimate, if implemented.',
    'The limitations of the model are communicated adequately.',
]


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)

    @model_validator(mode='before')
    @classmethod
    def privacy_guard(cls, data):
        # A conservative tripwire, not a substitute for operator de-identification.
        import re
        def check(item):
            if isinstance(item, dict):
                for value in item.values():
                    check(value)
            elif isinstance(item, list):
                for value in item:
                    check(value)
            elif isinstance(item, str) and (re.search(r'[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}', item) or re.search(r'(?:[A-Za-z]:[\\/]|\\\\[^\\]+\\)', item)):
                raise ValueError('Use de-identified text: email addresses and absolute local/network paths are not permitted')
        check(data)
        return data


class Protocol(Strict):
    require_adjudication_before_scoring: bool = False
    version: str = Field(min_length=1, max_length=80)
    instructions: str = Field(min_length=20, max_length=10000)
    severity_categories: list[str] = Field(default_factory=list, max_length=20)
    severity_definition: str = Field(default='', max_length=5000)
    approved_by: str = Field(pattern=CODE)
    approval_reference: str = Field(min_length=1, max_length=200)
    positive_class: Literal['present'] = 'present'
    reference_reviewer: str = Field(pattern=CODE)

    @model_validator(mode='after')
    def categories(self):
        if len(set(self.severity_categories)) != len(self.severity_categories):
            raise ValueError('Severity categories must be unique')
        if self.severity_categories and not self.severity_definition.strip():
            raise ValueError('Document expert-approved severity definitions; no default clinical stages')
        if any(not x.strip() or len(x) > 80 or x in {'uncertain', 'not_assessable'} for x in self.severity_categories):
            raise ValueError('Invalid severity category')
        return self


class StudyInput(Strict):
    title: str = Field(min_length=1, max_length=160)
    purpose: Literal['development', 'independent_final', 'historical_image_expert_reference_review']
    reviewers: list[str] = Field(min_length=1, max_length=20)
    adjudicators: list[str] = Field(default_factory=list, max_length=20)
    protocol: Protocol
    model: Literal['maskrcnn', 'maskrcnn_perio_kpt'] = 'maskrcnn'


class ExpertNameInput(Strict):
    name: str = Field(min_length=2, max_length=160)


class CaseInput(Strict):
    pilot_case_id: str | None = Field(default=None, pattern=CODE)
    original_partition: str = Field(default='', max_length=120)
    known_exposure_history: str = Field(default='', max_length=2000)
    selection_criteria: str = Field(default='', max_length=2000)
    dataset_code: str = Field(pattern=CODE)
    source_image_code: str = Field(pattern=CODE)
    split: Literal['Training', 'Validation', 'development', 'Testing', 'holdout', 'independent_holdout']
    patient_group: str | None = Field(default=None, pattern=CODE)
    privacy_checked: bool
    never_used_for_development: bool = False
    provenance_reference: str = Field(min_length=1, max_length=200)
    eligibility: Literal['eligible', 'unresolved', 'excluded'] = 'unresolved'
    exclusion_reason: str = Field(default='', max_length=1000)


class EligibilityInput(Strict):
    parent_id: str | None = None
    eligibility: Literal['eligible', 'unresolved', 'excluded']
    reason: str = Field(min_length=1, max_length=2000)


class CalibrationInput(Strict):
    parent_id: str | None = None
    mm_per_pixel_x: float = Field(gt=0, le=10)
    mm_per_pixel_y: float = Field(gt=0, le=10)
    calibration_reference: str = Field(min_length=1, max_length=200)
    verified_by: str = Field(pattern=CODE)
    reason: str = Field(min_length=1, max_length=2000)


class Landmark(Strict):
    state: Literal['visible', 'not_visible', 'uncertain', 'not_applicable'] = 'uncertain'
    point: tuple[float, float] | None = None
    reason: str = Field(default='', max_length=1000)

    @model_validator(mode='after')
    def geometry(self):
        if (self.state == 'visible') != (self.point is not None):
            raise ValueError('Only visible landmarks have coordinates; visible landmarks require a point')
        if self.state != 'visible' and not self.reason.strip():
            raise ValueError('Explain obscured, ambiguous, missing or inapplicable landmarks')
        return self


class Root(Strict):
    root_id: str = Field(pattern=CODE)
    apex: Landmark


class Surface(Strict):
    surface: Literal['mesial', 'distal']
    finding: Label
    pattern: Literal['horizontal', 'angular', 'indeterminate', 'not_assessable']
    severity: str = Field(default='uncertain', max_length=80)
    annotation_provenance: Literal['not_recorded', 'expert_created', 'expert_corrected', 'existing_annotation_accepted'] = 'not_recorded'
    rbl_percent: float | None = Field(default=None, ge=0, le=1000)
    cej: Landmark
    crest: Landmark
    root_id: str | None = Field(default=None, pattern=CODE)
    uncertainty_reasons: list[str] = Field(default_factory=list, max_length=20)
    notes: str = Field(default='', max_length=2000)


class Tooth(Strict):
    tooth_key: str = Field(pattern=CODE)
    fdi: str | None = Field(default=None, pattern=r'^[1-4][1-8]$')
    tooth_type: Literal['incisor', 'canine', 'premolar', 'molar', 'unknown'] = 'unknown'
    root_information: str = Field(default='', max_length=1000)
    annotation_provenance: Literal['not_recorded', 'expert_created', 'expert_corrected', 'existing_annotation_accepted'] = 'not_recorded'
    roots: list[Root] = Field(default_factory=list, max_length=8)
    surfaces: list[Surface] = Field(default_factory=list, max_length=2)
    mask_polygon: list[tuple[float, float]] = Field(default_factory=list, max_length=2000)

    @model_validator(mode='after')
    def distinct(self):
        roots = [r.root_id for r in self.roots]
        if len(roots) != len(set(roots)) or len({s.surface for s in self.surfaces}) != len(self.surfaces):
            raise ValueError('Keep roots and mesial/distal surfaces distinct')
        if any(s.root_id is not None and s.root_id not in roots for s in self.surfaces):
            raise ValueError('Surface apex must reference a recorded anatomical root')
        if self.mask_polygon and len(set(self.mask_polygon)) < 3:
            raise ValueError('A reference tooth polygon requires three distinct vertices')
        return self


class Assessment(Strict):
    quality: Literal['suitable', 'limited', 'unusable']
    assessability: Literal['assessable', 'partially_assessable', 'not_assessable']
    uncertainty_reasons: list[str] = Field(default_factory=list, max_length=30)
    comments: str = Field(default='', max_length=4000)
    teeth: list[Tooth] = Field(default_factory=list, max_length=32)
    cej_rule_confirmed: bool = False
    quiz_answers: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def consistent(self):
        if len(self.quiz_answers) > 20 or any(len(key) > 80 or len(value) > 200 for key, value in self.quiz_answers.items()):
            raise ValueError('Quiz answers exceed the supported limits')
        if len({t.tooth_key for t in self.teeth}) != len(self.teeth):
            raise ValueError('Tooth keys must be unique')
        fdi = [t.fdi for t in self.teeth if t.fdi]
        if len(set(fdi)) != len(fdi):
            raise ValueError('FDI identity must be unique within a case')
        if (self.assessability != 'assessable' or self.quality != 'suitable') and not any(r.strip() for r in self.uncertainty_reasons):
            raise ValueError('Explain limited quality or assessability')
        if self.assessability == 'not_assessable' and any(s.finding != 'not_assessable' for t in self.teeth for s in t.surfaces):
            raise ValueError('An unassessable case cannot have definite surface findings')
        return self


class ReviewInput(Strict):
    parent_id: str | None = None
    decision: Literal['draft', 'submitted']
    revision_reason: str = Field(default='', max_length=2000)
    assessment: Assessment


class AdjudicationInput(Strict):
    parent_id: str | None = None
    reason: str = Field(min_length=1, max_length=4000)
    reference_review_ids: list[str] = Field(min_length=1)
    assessment: Assessment


class Match(Strict):
    tooth_key: str = Field(pattern=CODE)
    instance_id: int = Field(ge=1)
    # Explicit correspondence, not a model-predicted FDI identity or root label.
    root_landmark_map: dict[str, Literal['RL-m', 'RL-d', 'RL-c']] = Field(default_factory=dict)


class MatchingInput(Strict):
    parent_id: str | None = None
    reference_id: str
    prediction_id: str
    reason: str = Field(min_length=1, max_length=2000)
    matches: list[Match]


class DiscrepancyInput(Strict):
    parent_id: str | None = None
    discrepancy_id: str | None = None
    tooth_key: str | None = Field(default=None, pattern=CODE)
    surface: Literal['mesial', 'distal'] | None = None
    component: Literal['tooth_identity', 'surface', 'landmark', 'finding', 'pattern', 'severity', 'rbl', 'mask', 'image_quality', 'expert_agreement']
    category: Literal['incorrect_tooth_identity', 'incorrect_tooth_surface', 'landmark_localization_error', 'incorrect_disease_classification', 'incorrect_severity_category', 'bone_loss_measurement_difference', 'image_quality_limitation', 'expert_disagreement', 'uncertain_or_unassessable']
    notes: str = Field(min_length=1, max_length=4000)
    status: Literal['unresolved', 'adjudicated'] = 'unresolved'
    adjudication_id: str | None = None


class Questionnaire(Strict):
    ratings: dict[str, StrictInt | None]
    feedback: str = Field(default='', max_length=4000)

    @model_validator(mode='after')
    def scale(self):
        if set(self.ratings) != {str(n) for n in range(1, 10)}:
            raise ValueError('Supply items 1-9, with null for not applicable')
        if any(v is not None and (isinstance(v, bool) or v < 1 or v > 5) for v in self.ratings.values()):
            raise ValueError('Ratings use 1-5 or null')
        return self
