# Guided dataset validation

The default `?pilot=dataset-validation` entry now opens the ten-case correction
workspace described in [expert_correction_workflow.md](expert_correction_workflow.md).
Open the full checklist through **Researcher tools and full inventory**, or
`?pilot=dataset-inventory`.
Enter an anonymous reviewer ID (letters, digits, hyphens and underscores). Reuse
that ID to resume. Reviewer IDs are self-entered, not authenticated identities.

1. Select a dataset and resume the next pending case.
2. Inspect the original image. Toggle source annotations and zoom; scroll to pan.
3. Select image suitability only, or image and annotation review, and complete
   the relevant checklist. Blank answers never count as approval.
4. Approve, request correction, mark uncertain, or exclude. Non-approval decisions
   require a preset reason or note. Decisions remain on screen so they can be
   checked before moving to the next case.
5. Use queue filters to revisit cases or export all records and their history.

Drafts autosave after a short pause. Leaving through the queue controls saves
pending edits first. Failed saves remain visible and prevent navigation. Undo
restores the previous form state as a new draft; saved versions remain intact.

## Scope and provenance

- DenPAR uses the existing 40-case Stage 2C targeted development pilot.
- Gingivitis uses the 887 Training/Validation entries in the frozen v2 manifest.
- Test partitions are excluded. Neither queue is a representative random sample.
- Source image bytes must match the frozen hash, including when resolving an
  older DenPAR path to its preserved raw-image location.
- The displayed DenPAR coordinates come from frozen structural proposals;
  anatomical correspondence is provisional. Gingivitis displays original source
  region boxes/classes. No inference or training runs when opening this queue.
- Records are stored under `datasets/review/guided_validation/<reviewer>/<case>/`
  with source hashes, reviewer, task, decision, timestamp and parent record ID.
- Updates append new records. Stale-tab writes return a conflict instead of
  silently overwriting newer work. Source annotations are never modified.
- A correction decision is a follow-up disposition, not a corrected annotation.
  Detailed correction and independent annotation remain in the existing expert
  editors in the main workspace.
- This queue shows existing labels and cannot create an independent evaluation
  reference. Existing review-foundation blinding guards are checked before any
  overlay is returned. Use the independent workflow before revealing labels.
- Image approval is not clinical validation, diagnostic ground truth, evidence
  of patient independence, or approval of the entire dataset.

## Checks

Run `npm.cmd run build` in `frontend`, and run the backend tests with the project
Python environment: `python -m pytest test_dataset_validation.py -q`.
The optional `test_dataset_validation_browser.py` checks both datasets, approval,
draft autosave, reload/resume, filters and export against real images while
writing review records only to a temporary test directory.
