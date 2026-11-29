# Chapter 3 insert: local expert-quiz sample selection

Use this text in the methodology chapter after the study-sample description.

## Frozen review assignment

The local expert-review assignment contained 60 images: 18 Perio-KPT images,
12 DenPAR images, 15 BRAR panoramic radiographs, and 15 gingivitis
photographs. The assignment manifest and a separate session-freeze record
preserved the SHA-256 hash of the assignment and every selected source image.
The review-session identifier was derived from the reviewer code and the
assignment-manifest hash. The assignment was therefore treated as fixed before
the expert session started.

All 18 technically verified Perio-KPT holdout images were included. The 12
DenPAR images were the first technically verified historical Testing images
after ordering by `SHA256("pilot-v1" + stable source ID)`; no model-performance
criterion was used. BRAR used a class-balanced seeded-random selection of five
blinded images for each published level from the prepared 45-image pilot
manifest (seed `20261104`).

For gingivitis, photographs were selected only from the frozen Test split and
were grouped by the highest visible source MGI category in each image. The
target was up to four images per MGI0-4 category. The split contained zero
images whose highest visible category was MGI0 and three whose highest visible
category was MGI1; the final allocation was consequently MGI0-4 = 0/3/4/4/4.
No image was substituted from another grade or split. MGI0 is therefore not
covered by this expert-reference sample, and MGI1 is reported as a count
(n=3), not as a stable percentage estimate.

## Planned MGI analysis and pre-specified unresolved decision

For the 15 MGI images, report exact agreement and agreement within one MGI
grade, with confidence intervals. Any weighted Kappa is exploratory because
the sample is small and MGI0 is empty; report its supporting counts alongside
it. An expert response of MGI0 remains valid even though no assigned source
image has MGI0 as its highest grade; it is a disagreement, not an invalid
answer.

Before review starts, select and document one handling rule for an expert/source
MGI disagreement: **[KEEP SOURCE LABEL / USE EXPERT LABEL / EXCLUDE FROM
AGREEMENT ANALYSIS WITH REASON]**. This choice is not yet made in the current
protocol and must not be inferred after seeing results.

## Human-paced dry run log

Complete this with a human operator before stating a review-time estimate in a
letter or certificate. Use a distinct test identity such as `Pre-session
human-paced dry run 2026-11-04`, review five images at realistic pace including
at least one Perio-KPT image, and move its records out of
`datasets/review/local_expert_quiz_v1/` immediately afterward.

| Field | Record before the real session |
| --- | --- |
| Operator | ____________________ |
| Start time | ____________________ |
| End time | ____________________ |
| Images completed | ____________________ |
| Perio-KPT included | Yes / No |
| Pauses or technical issues | ____________________ |
| Mean time per image | ____________________ |
