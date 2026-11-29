# Gingivitis clean v1

This is a derived, reproducible training view. The original RAR and extracted
source are unchanged. Records with malformed or unexpected annotations are
excluded as whole image-label-caption units; clinical labels are never guessed
or silently rewritten.

Use `Dataset/Training`, `Dataset/Validation`, and `Dataset/Test` for model work.
Each retained image has one label file, 14 boxes (two jaw ROIs plus 12 tooth
MGI boxes), and three matching caption rows. For a primary gingivitis detector,
train on classes `2` through `6`; classes `0` and `1` are jaw-level ROIs.

See `audit_report.json`, `provenance.json`, and `manifests/` for exclusions,
hashes, exact duplicates, and near-duplicate review candidates.
