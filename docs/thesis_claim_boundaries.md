# Current thesis claim boundaries

## Supported now

- Tooth-instance masks and bone-line localization can be reported as structural
  image-analysis components.
- With annotated landmarks, the v3 bone-line output has Validation geometric
  error evidence in the landmark evaluator. Its approximately 6-point S2 error
  is relative to annotation-derived geometric reference values, not clinical
  truth, until expert ratings exist.
- BRAR is an image-level panoramic research estimate only, with its recorded
  split and exposure caveats.
- Expert ratings can establish a new, versioned reference only after the
  approved blind-first workflow is completed.

## Assessment-support module boundary

The assessment-support module reports only what the evidence available for an
individual record permits. A higher radiographic bone-loss percentage divided
by age (RBL/age) is an **indirect grading criterion** in the AAP/EFP framework.
It does not prove the patient's historical progression rate and does not
predict future deterioration. The module therefore reports an A, B, or C
*criterion band*, never a patient Grade A, B, or C.

The module can report current structural condition only when tooth-level RBL
is based on landmarks explicitly marked `expert_confirmed` or `expert_edited`.
Native DenPAR annotations and percentages produced by
`measure_boneloss_masks.py` are annotation-derived research geometry; they are
not dentist review of the resulting measurement and must not be imported as
expert-reviewed values. If they are imported for later review, their
annotation-derived provenance and a separate review status must be retained.

The current DenPAR metadata contain no record-specific verified age. They also
contain no assessment-module record marked with reviewed tooth-level
measurements. Consequently, current DenPAR records are `NOT_ASSESSABLE` for
both module sections: structural condition remains unavailable until expert
review creates qualifying measurements, and the RBL/age criterion remains
unavailable until properly linked age-at-acquisition data exist. For the
current dataset, grade-criterion coverage is therefore 0 assessable records
because verified age is absent. This is a current data-coverage result, not a
claim that the method could never become assessable after valid, record-level
data collection.

### Externally sourced criterion boundaries

- RBL/age below `0.25`: A criterion band.
- RBL/age from `0.25` through `1.0`, inclusive: B criterion band.
- RBL/age above `1.0`: C criterion band.
- These boundaries come from the
  [AAP/EFP periodontitis grading framework](https://www.perio.org/wp-content/uploads/2019/08/Staging-and-Grading-Periodontitis.pdf).

### Project validation rules

- Age must be numeric and between 1 and 120 years for this implementation.
- RBL must be numeric and between 0% and 100%.
- These are software validation choices. They are not presented as AAP/EFP
  diagnostic or grading thresholds.

### Descriptive radiographic grouping

- RBL below 15%, from 15% through 33%, and above 33% is displayed as a
  descriptive radiographic bone-loss band.
- This grouping is not a periodontitis stage. Definitive staging requires an
  established diagnosis and compatible clinical severity, tooth-loss, extent,
  and complexity evidence.

The module's 29 deterministic tests verify that the implementation follows
these specified rules, including missing-data and boundary behavior. They do
not demonstrate clinical validity, predictive accuracy, or correctness of an
expert assessment.

## Not supported now

- Fully automatic per-tooth bone-loss percentage: the current CEJ/apex baseline
  is worse than a constant predictor on frozen Validation data.
- Any current geometric measurement evidence applies only to fully annotated
  teeth: 329 of 643 Validation teeth lack complete reference landmarks.
- Clinical diagnosis, definitive periodontal stage/grade, CAL/PD inference, or
  clinical-data fusion: the required compatible clinical reference data are not
  present.
- Progression prediction or prognosis: no verified longitudinal pair manifest,
  time interval, outcome definition, or held-out longitudinal evaluation exists.
- Treatment planning or treatment recommendation: no expert-validated target or
  prospective clinical evaluation supports this claim.

All reported values are research results, not clinical performance claims.
Validation selected epochs and thresholds, so those Validation figures are
optimistic and are not independent performance estimates.
