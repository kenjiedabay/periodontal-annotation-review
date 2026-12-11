# Reduced-inflammation synthetic-image protocol

Status: preparation only. No generated image under this protocol is approved
for model training or patient-facing education until it has an expert record.

## Purpose

Create generic lower-inflammation illustrations that complement the existing
expert-reviewed synthetic worsening pairs. They are education assets, not
patient forecasts, treatment-response evidence, MGI labels, or clinical
outcomes.

## Required inputs

- A source image with documented permission for the intended use.
- A gum-only mask reviewed for geometry; teeth, lips, and background are
  protected from editing.
- A source record with baseline ID, source hash, and intended scenario.
- Fixed generator/version, prompt or edit parameters, random seed, and output
  hash.

## Allowed edit

Reduce visible gingival redness and swelling only inside the approved gum mask.
Do not invent attachment gain, bone regeneration, pocket closure, tooth
movement, tooth mobility resolution, plaque removal, or other unobserved
clinical effects.

## Expert gate

For every candidate, the expert records: accept/exclude, visual plausibility,
geometry preserved, permitted use (education and/or Training), and any MGI
label decision. Excluded candidates are retained with their exclusion reason.

## Dataset boundary

Keep approved synthetic images in a separate, provenance-tagged Training-only
manifest. Do not add them to frozen real Validation or Test splits. Group each
synthetic image with its source baseline to prevent split leakage.

## Patient-facing wording

“Synthetic educational illustration. This is not your predicted treatment
result, diagnosis, timeline, or future clinical outcome.”
