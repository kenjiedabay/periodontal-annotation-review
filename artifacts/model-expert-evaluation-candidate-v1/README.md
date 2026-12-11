# Candidate model-expert evaluation images

`manifest.json` lists the 18 images in the protected Perio-KPT holdout and
records their dimensions and SHA-256 hashes. The source images remain in the
dataset; this preparation did not copy, rename, or modify them.

Before importing any image into the expert-validation study, the operator must:

1. Inspect the original pixels for burned-in identifiers.
2. Confirm metadata/privacy clearance and record the provenance reference.
3. Verify that the image was not used for model training, tuning, or external
   model development.
4. Confirm whether provider patient IDs establish patient-independent grouping.

Until these checks are recorded, the manifest is **not ready for independent
final import**. Patient independence remains `UNVERIFIED`; the holdout is a
protected research partition, not automatically an external clinical test set.
`Image24` is retained as an image for expert review, but one source label object
is quarantined for malformed value count and must not be treated as a clean
ground-truth label.
