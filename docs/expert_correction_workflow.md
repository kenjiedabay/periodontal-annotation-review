# Expert correction starter batch

Open `?pilot=dataset-validation` (or `?pilot=expert-correction`). The default
workspace now shows ten DenPAR Training cases, frozen in
`configs/expert_correction_batch_v1.json`. This is a usability/calibration batch,
not a representative sample, clinical validation cohort or independent test set.
The previous full checklist remains under Researcher tools, or
`?pilot=dataset-inventory`.

## Expert workflow

1. Enter the same anonymous reviewer ID each time to resume.
2. Assess the raw image's suitability. Existing source proposals are visible;
   this workflow is explicitly assisted correction.
3. Select an annotation. Drag its handles to correct points or bone-line
   vertices. Add a missing CEJ, apex, bone-crest point or multi-point bone line.
   Original-pixel coordinates are preserved through zoom and display fitting.
4. Enter the FDI tooth identity and surface/scope. Single-tooth features require
   one tooth; interproximal bone lines require two. Split longer shared lines
   into separate annotations if needed, rejecting the original with a reason.
5. Confirm each annotation. `not_visible`, `uncertain`, `not_applicable`, and
   `rejected` states contain no coordinates and require a reason when confirmed.
   Source annotations cannot be silently deleted or relabeled.
6. Review the final decision. Approve only a suitable image with all annotations
   confirmed, at least one visible annotation, and no unresolved uncertainty.
   Otherwise request a second review or exclude, with an explanation.
7. Export approved corrections from the batch dashboard.

Drafts autosave after a pause. Undo creates an editable earlier state; it never
deletes historical versions. Editing a previously approved record makes a new
draft, which must be approved again before export. A stale browser tab cannot
overwrite a newer version. Source changes or hash mismatches block save/export.

## What is exported

The ZIP contains an original-pixel `annotations.jsonl`, editable `annotations.csv`,
a source-relative manifest with image/annotation hashes and approved record IDs,
source-to-expert comparisons, a separate `clinical_evidence_UNVERIFIED.jsonl`,
and task-specific readiness metadata. Only latest approved Training versions
are included. Source images and models are not modified or copied.

Edit distances compare the frozen structural proposal with the expert correction.
They are not model-performance metrics: the frozen source is not a newly run
model, and assisted corrections are not an independent evaluation reference.

## Disease, clinical severity and progression

The optional clinical section collects anonymous patient grouping, clinician and
record reference IDs, examination date, documented diagnosis/stage/grade, and
dated tooth/site measurements (CAL, probing depth and bleeding on probing), with
treatment context. Blank evidence remains unavailable. The application does not
infer these fields from a radiograph or invent missing measurements.

Entered references are not themselves proof of source records or correct linkage.
All clinical evidence stays `UNVERIFIED` until a separate source/linkage audit.
Stage and grade require a recorded periodontitis diagnosis in this schema; the
application does not apply diagnostic/staging rules or calculate a grade.

When two entered CAL records refer to the same patient group, tooth and site,
the record can display their dated observed difference. This is an unverified
observed change, not a progression forecast. A clinician-recorded grade is also
not a forecast-training outcome.

The clinical distinction follows the AAP/EFP framework: staging describes disease
severity and management complexity, while grading considers progression evidence
and risk. See the [AAP classification resources](https://www.perio.org/research-science/2017-classification-of-periodontal-and-peri-implant-diseases-and-conditions/)
and [AAP staging and grading guide](https://www.perio.org/wp-content/uploads/2019/08/Staging-and-Grading-Periodontitis.pdf).

The inspected local readiness artifact, `reports/data_readiness_gate/readiness_manifest.json`,
reports no verified image-paired clinical reference and no verified longitudinal
pairs/outcomes. This workspace does not change those research conclusions.

## Before a model update

Disease detection needs verified clinical target labels linked to images;
clinical severity needs verified clinician-assigned targets and examination
evidence; forecasting needs a defined horizon and verified same-patient/site
follow-up outcomes with treatment context. Patient/group separation, target
coverage and a locked independent evaluation protocol must also be audited.

Structural exports are candidates for a later controlled training experiment.
No training is started by saving, approving or exporting. Preserve the baseline,
agree on a reproducible task-specific recipe, and assess validation results
before promoting an updated model. None of these ten previously used development
images can establish independent model performance.

## Persistence and verification

Records are stored separately under `datasets/review/expert_corrections_v1/`.
The local API uses anonymous self-entered reviewer IDs, without authentication;
operate it as a local research prototype. Its write lock assumes one API process.

Validation commands (from the respective project directories):

```text
frontend: npm.cmd run build
backend: .venv/Scripts/python.exe -m pytest test_expert_correction.py test_dataset_validation.py -q
backend: .venv/Scripts/python.exe -m pytest test_expert_correction_browser.py -q
```

The browser test uses real source images but synthetic expert decisions in an
isolated temporary directory. It does not add reviews to the expert batch.
