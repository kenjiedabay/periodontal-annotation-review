# Amendment: trained-epoch-only MGI jitter comparison

Date: 2026-12-03. This amendment preserves the six completed warm-start runs
and their original protocol record. It authorizes no training by itself.

## Reason for amendment

In the original protocol, the incumbent warm-start checkpoint was evaluated as
epoch 0 and was eligible for checkpoint selection. It won all six arms. Thus
the selected-state comparison is inconclusive about crop jitter: each selected
state was the incumbent rather than a trained control or jitter state.

## Fixed amended design

- Warm-start both arms from the same incumbent classifier checkpoint.
- Evaluate and report epoch 0 as an **incumbent reference only**.
- Select only from trained epochs (epoch >= 1) by Validation crop macro-F1.
- Early stopping begins with epoch 1 as the first eligible candidate; epoch 0
  cannot set the early-stopping best score or consume patience.
- Retain the 1e-4 improvement margin and patience 5 among eligible epochs.
- Keep learning rate 1e-4, fresh optimizer, 50-epoch maximum, batch size 16,
  effective-number loss weights, no balanced sampler, seeds 42/314/2718,
  fixed detector hash, detector threshold 0.80, IoU 0.50, crop cache geometry,
  and the original paired success rule unchanged.
- Retain the original success screen: positive paired mean connected macro-F1
  and QWK change, plus at least two of three seeds improving macro-F1; report
  every pair, paired range, MGI0 Wilson interval, and image-bootstrap CIs.
- Keep Test untouched until one configuration is frozen.

## Descriptive feasibility note (post hoc; not used to change the design)

The existing histories were read after the original runs completed. Training
loss fell in every arm, while no trained Validation crop macro-F1 exceeded the
0.361407 incumbent reference. Best trained macro-F1 values were 0.353592,
0.332474, and 0.348249 for control seeds 2718, 314, and 42 respectively; and
0.327606, 0.283145, and 0.328936 for the corresponding jitter arms. These
observations are descriptive only and do not establish a jitter effect.

The learning rate remains unchanged in this amendment to isolate the
trained-epoch selection correction from optimizer changes. A future learning-
rate experiment, if needed, must be separately pre-registered.
