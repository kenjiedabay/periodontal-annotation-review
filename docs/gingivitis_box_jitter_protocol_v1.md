# MGI classifier box-jitter comparison protocol v1

## Status

Pre-registered development protocol. It uses only the frozen Training and Validation split. Test is excluded until one classifier, decoder, detector threshold, and reporting policy are frozen.

## Motivation

The MGI classifier trains on annotation-centered crops but connected evaluation grades detector-proposed crops. The MGI0 Validation review bundle contains severe errors despite IoU-matched boxes. The crop-context audit must be reviewed before the training comparison is launched.

## Fixed comparison

Two classifier-only runs will use the same frozen manifest, ResNet-18 backbone, detector checkpoint, crop size, padding, loss, balanced-sampling policy, optimizer, batch size, epoch budget, early-stopping patience, seed, and Validation checkpoint-selection metric. The only changed factor is Training crop box jitter.

The detector will be reused without retraining. Validation and Test crops receive no jitter. The control run has zero jitter; the experimental run applies bounded center perturbations independently within plus/minus 15% of annotated box width/height and a crop scale sampled uniformly from 0.85 to 1.15. Perturbations are clipped to the real cached context bounds.

This magnitude is fixed before training from `detector-box-error-profile-validation-20261203`: with the pinned detector at threshold 0.80, the 90th-percentile absolute centre shifts were 6.95% (x) and 12.64% (y) of annotated box size, and the 75th-percentile maximum width/height scale error was 15.81%. The 30%-padding cache bounds the perturbation without synthetic zero padding.

The paired runs use seeds 42, 314, and 2718; 50 maximum classifier epochs; patience 5; batch size 16; and AdamW learning rate 1e-4. Both arms use `classifier_balanced_sampling=false` and the same effective-number class weights computed from the frozen Training crop counts. No sampler, class-weight, loss, or label change is permitted between arms. Each control/jitter seed pair starts from the same saved current classifier checkpoint and uses the same fixed detector checkpoint.

Both arms pin `backend/artifacts/gingivitis-detection/candidate-region-recall-retrain-rerun/detector_best.pt` with SHA-256 `23622a1c8f7ef9be93da1589980d7155e8fdc7bb32ad9906853206682963bccd`. Connected evaluation fixes the detector threshold at 0.80 and uses descending-IoU one-to-one matching at IoU 0.50.

Both Training arms build the same 30%-padding, 224px context cache and resample it to the 160px classifier input. The control arm uses the centered 10%-padding subcrop from that cache; the experimental arm alone jitters the subcrop. Validation, Test, and upload inference retain the existing direct deterministic 10%-padding crop geometry.

The jitter generator is separate from model, sampler, flip, and color-augmentation RNG streams. Within a seed pair, model initialization, sampler order, and non-jitter augmentation draws must be identical until jitter is applied.

## Checkpoint selection

Both arms select the classifier checkpoint by Validation crop macro-F1, with the same improvement tolerance and patience. The selected epoch and its crop-level Validation metrics must be retained for every seed. This selection is noisy because MGI0 has only 29 Validation crops; therefore connected metrics, not a single selected epoch, are the comparison result.

## Predeclared measures

For each seed, evaluate the unchanged frozen-Validation decoder audit at the same detector threshold and IoU matching rule. Report:

- connected macro-F1;
- quadratic weighted kappa;
- MGI0 recall with Wilson 95% confidence interval;
- MAE;
- per-class recalls and confusion matrices;
- image-level bootstrap confidence intervals for macro-F1 and QWK.

The existing decoder remains deployed during development. Decoder policy is not changed within this comparison.

## Predeclared success interpretation

The primary comparison is the paired mean change in connected Validation macro-F1 across seeds. Secondary comparisons are paired mean change in connected QWK, MAE, and MGI0 recall with Wilson intervals. Report every seed, selected epoch, and image-level bootstrap interval; do not pool regions as independent observations.

Jitter is described as a promising development improvement only when its paired mean macro-F1 and QWK changes are both positive and at least two of three seed pairs improve macro-F1. If seed-to-seed spread or image-level bootstrap intervals are larger than the observed change, report the effect as not distinguishable. MGI0 recall must be reported even if it is not improved.

Report each paired difference and its range. If the range crosses zero, label the result **suggestive, not established**, rather than improved.

Jitter is disabled for Validation, Test, and upload inference. The unchanged audit grades only detector-matched boxes at the fixed detector threshold and IoU rule.

## Interpretation and freeze gate

The comparison is a development result, not clinical validation. It does not promote a checkpoint or permit Test access by itself. After expert review of the MGI0 bundle and the fixed-seed comparison, freeze the chosen configuration and run the protected Test once without any further tuning or seed selection from Test results.

If jitter does not clear the predeclared screen, conclude that crop mismatch is not a distinguishable lever at this data scale. Move to expert-reviewed labels and additional MGI0 evidence rather than further jitter tuning.
