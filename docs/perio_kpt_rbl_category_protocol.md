# Experimental Perio-KPT radiographic bone-loss categories

This feature estimates mesial and distal radiographic bone-loss percentage from
an expanded tooth crop. It does not estimate clinical attachment loss or
probing depth and does not assign clinical periodontitis Stage I-IV.

## Research categories

- Below 15%: `mild_radiographic_bone_loss`
- 15% through 33%: `moderate_radiographic_bone_loss`
- Above 33%: `advanced_radiographic_bone_loss`

The output wording is **“bone loss may be present”** and the recommendation is
**“clinical periodontal examination required.”**

## Uncertainty rule

Fold-0 validation residuals calibrate a separate 90th-percentile absolute-error
radius for each surface. A category is withheld as `uncertain` whenever the
prediction plus/minus this radius crosses either category boundary. Invalid or
unavailable geometry is never converted to zero bone loss.

## Release gates

The frontend must not label these categories as clinical severity or staging.
Frontend activation requires adequate non-rejected coverage and accuracy on
unseen data, a validated source of root-class information or a class-independent
model, connected DenPAR-crop evaluation, and dentist review of the underlying
CEJ, bone-level, and root annotations. The fold-0 pilot does not pass these
gates because acceptable category coverage is too low.
