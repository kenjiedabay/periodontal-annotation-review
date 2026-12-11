# Box-jitter paired Validation table

Frozen development evaluation only. Test was not accessed. Detector checkpoint
is fixed at SHA-256 `23622a1c8f7ef9be93da1589980d7155e8fdc7bb32ad9906853206682963bccd`,
region threshold 0.80, and one-to-one IoU matching threshold 0.50.

All *selected* classifier states have identical model-state SHA-256:
`84bc10714987c8fadc306e638a6642cabcbaeba4b767c5e7e29915fd0f00b8d1`.
Therefore a single frozen decoder audit applies identically to every row.

| Seed | Arm | Selected epoch | Crop macro-F1 | Connected macro-F1 | Matched-grade macro-F1 | QWK | MAE | MGI0 recall (Wilson 95% CI) |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 42 | Control | 0 | 0.3614 | 0.3398 | 0.3455 | 0.4417 | 0.6370 | 0.0% (0.0%–11.7%) |
| 42 | Jitter | 0 | 0.3614 | 0.3398 | 0.3455 | 0.4417 | 0.6370 | 0.0% (0.0%–11.7%) |
| 314 | Control | 0 | 0.3614 | 0.3398 | 0.3455 | 0.4417 | 0.6370 | 0.0% (0.0%–11.7%) |
| 314 | Jitter | 0 | 0.3614 | 0.3398 | 0.3455 | 0.4417 | 0.6370 | 0.0% (0.0%–11.7%) |
| 2718 | Control | 0 | 0.3614 | 0.3398 | 0.3455 | 0.4417 | 0.6370 | 0.0% (0.0%–11.7%) |
| 2718 | Jitter | 0 | 0.3614 | 0.3398 | 0.3455 | 0.4417 | 0.6370 | 0.0% (0.0%–11.7%) |

`Connected macro-F1` is the pilot's full connected evaluation. The remaining
metrics are the frozen decoder audit on 2,121 detector-matched regions
(98.19% localization coverage); they use the deployed fused-round decoder.
The matched-grade image-bootstrap 95% CIs are 0.3164–0.3766 for macro-F1 and
0.3808–0.5062 for QWK (180 Validation images, 1,000 resamples).

## Paired result

For every seed, jitter minus control is 0.0000 for every reported metric.
The pre-registered success screen is not met: there is no positive mean change
in connected macro-F1 or QWK and zero of three pairs improved macro-F1.

This is **inconclusive by design for the effect of jitter**, not a null-effect
finding. Each run warm-started from the incumbent classifier, evaluated it as
epoch 0, and selected it when no trained epoch improved Validation crop
macro-F1 by more than the fixed 1e-4 margin. Consequently the selected models
contain no trained state and cannot compare jitter versus control.

The valid finding from this protocol is narrower: fine-tuning the incumbent at
learning rate 1e-4 with a fresh optimizer and the 30%/224px cache did not beat
the incumbent on Validation crop macro-F1 in any of the six runs. This is a
fine-tuning result, not evidence for or against box jitter.

The trained latest checkpoints are not identical across arms, confirming that
jitter was applied and that the training trajectories diverged. Any comparison
of their histories is post-hoc descriptive only; it is outside the
pre-registered selected-checkpoint rule.
