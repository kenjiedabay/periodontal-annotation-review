# Dentist-rating launch checklist

This is an operational checklist for starting the existing blind-first expert
validation workflow. It creates no accounts, study, ratings, qualifications, or
approval records by itself.

## Before inviting raters

1. Obtain institutional/privacy approval and an expert-approved protocol. State
   the target structures, assessability rules, uncertainty handling, tooth and
   surface policy, rating definitions, and adjudication procedure.
2. Confirm that the proposed radiographs are de-identified and eligible for the
   stated study purpose. Historical Testing images may only enter the documented
   historical-reference pilot; they are not an independent final test.
3. Select two qualified independent reviewers and one qualified adjudicator.
   Record authorization and qualifications outside the repository unless their
   inclusion is authorized and necessary.
4. Use development images for calibration only. Do not reveal model outputs or
   source labels during the independent rating phase.
5. Prespecify the image/site sample size and analysis. A 30-image pilot with a
   few sites per image will have wide intervals: report the number of eligible,
   rated and excluded sites, Cohen's kappa with a confidence interval, and do
   not base a conclusion on a small point estimate.
6. Randomize case order separately for each rater. Include a prespecified small
   set of repeated cases, blinded as repeats, for intra-rater consistency.

## Local launch

Follow [expert_validation_workflow.md](expert_validation_workflow.md) to
provision authorized reviewer identities, start the local backend, create the
study, register de-identified images, and assign cases. The workflow preserves
append-only submissions and releases model comparison only after every assigned
reviewer submits.

For the prepared historical workload, use
[historical_expert_pilot.md](historical_expert_pilot.md). Its 30-image workload
is a historical expert-reference review with recorded exposure history, not a
new independent-final evaluation.

## Ratings to collect

Collect only what the approved protocol supports: image assessability,
tooth/surface identity, visible CEJ/crest/root landmarks, structural geometry,
uncertainty reasons, and any separately approved categorical ratings. Do not
ask raters to validate progression, treatment recommendations, or clinical-data
fusion outputs when the required longitudinal/examination data are unavailable.

## After collection

Complete adjudication and correspondence before calculating any model-versus-
expert metric. First report inter-rater agreement, then compare a frozen model
with the adjudicated/expert reference; this keeps model performance separate
from human disagreement. Report missingness and unassessable records; do not
convert them to negative findings. Patient independence remains UNVERIFIED
unless verified grouping is supplied.
