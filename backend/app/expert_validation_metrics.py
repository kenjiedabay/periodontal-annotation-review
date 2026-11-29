"""Numpy metrics with explicit missing values; no synthetic runtime observations.

No sklearn/scipy/statsmodels is installed in the project environment. Small
standard definitions are tested against hand-checkable fixtures. Report builder
controls eligibility, pairing, units, reference versions and clustering.
"""
from itertools import combinations
import numpy as np


def ratio(a, b):
    return float(a / b) if b else None


def classification(reference, predicted, labels, positive=None):
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    excluded = 0
    for left, right in zip(reference, predicted, strict=True):
        if left not in labels or right not in labels:
            excluded += 1
        else:
            matrix[labels.index(left), labels.index(right)] += 1
    n = int(matrix.sum())
    per_class = {}
    for i, label in enumerate(labels):
        tp = int(matrix[i, i]); fp = int(matrix[:, i].sum()) - tp
        fn = int(matrix[i].sum()) - tp; tn = n - tp - fp - fn
        per_class[label] = dict(precision=ratio(tp, tp+fp), recall=ratio(tp, tp+fn),
                                sensitivity=ratio(tp, tp+fn), specificity=ratio(tn, tn+fp),
                                f1=ratio(2*tp, 2*tp+fp+fn), support=tp+fn,
                                precision_denominator=tp+fp, recall_denominator=tp+fn,
                                specificity_denominator=tn+fp, f1_denominator=2*tp+fp+fn)
    accuracy = ratio(int(np.trace(matrix)), n)
    expected = float(np.dot(matrix.sum(0), matrix.sum(1)) / (n*n)) if n else None
    kappa = (accuracy-expected)/(1-expected) if expected is not None and expected < 1 else None
    return dict(n=n, excluded=excluded, labels=labels, confusion_matrix=matrix.tolist(),
                accuracy=accuracy, per_class=per_class, positive_class=positive,
                cohen_kappa=kappa, undefined_reason='No eligible pairs or constant ratings' if kappa is None else None)


def continuous(reference, predicted):
    if len(reference) != len(predicted):
        raise ValueError('Measurement arrays must contain paired observations')
    if not reference:
        return dict(n=0, mae=None, rmse=None, bias=None)
    error = np.asarray(predicted, dtype=float)-np.asarray(reference, dtype=float)
    if not np.isfinite(error).all():
        raise ValueError('Continuous metric inputs must be finite')
    return dict(n=len(error), mae=float(np.mean(np.abs(error))),
                rmse=float(np.sqrt(np.mean(error**2))), bias=float(np.mean(error)))


def landmark_error(reference, predicted, mm_per_pixel=None):
    if len(reference) != len(predicted):
        raise ValueError('Landmark arrays must contain paired observations')
    distances = np.linalg.norm(np.asarray(predicted)-np.asarray(reference), axis=1) if reference else np.array([])
    return dict(n=len(distances), mean_euclidean_error_px=float(distances.mean()) if len(distances) else None,
                mean_error_mm=float(distances.mean()*mm_per_pixel) if len(distances) and mm_per_pixel and mm_per_pixel > 0 else None)


def overlap(reference, predicted):
    a, b = np.asarray(reference, dtype=bool), np.asarray(predicted, dtype=bool)
    if a.shape != b.shape:
        raise ValueError('Reference and model mask must share the original image grid')
    intersection = int((a & b).sum()); union = int((a | b).sum())
    return dict(dice=ratio(2*intersection, int(a.sum()+b.sum())), iou=ratio(intersection, union))


def fleiss(ratings, labels):
    """Complete balanced panels only, at least 3 raters, no imputation."""
    if not ratings or len(ratings[0]) < 3 or any(len(r) != len(ratings[0]) or any(x not in labels for x in r) for r in ratings):
        return dict(n=0, fleiss_kappa=None, reason='Requires complete balanced panels of at least three categorical raters')
    counts = np.array([[row.count(label) for label in labels] for row in ratings], dtype=float)
    m = len(ratings[0]); observed = float(np.mean((np.sum(counts**2, axis=1)-m)/(m*(m-1))))
    expected = float(np.sum((counts.sum(0)/counts.sum())**2))
    return dict(n=len(ratings), raters=m, fleiss_kappa=(observed-expected)/(1-expected) if expected < 1 else None)


def cluster_interval(values, groups, seed=2026, repeats=1000):
    """Percentile CI for a mean, resampling whole known patient clusters."""
    if len(values) != len(groups):
        raise ValueError('Each observation requires a corresponding group entry')
    if not values or any(g is None for g in groups) or len(set(groups)) < 2:
        return dict(interval=None, reason='Requires at least two known patient groups; teeth are not independent patients')
    clusters = [np.asarray([v for v, g in zip(values, groups, strict=True) if g == key]) for key in sorted(set(groups))]
    rng = np.random.default_rng(seed)
    estimates = [float(np.concatenate([clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]).mean()) for _ in range(repeats)]
    return dict(interval=np.quantile(estimates, [.025, .975]).tolist(), confidence=.95,
                method='patient-cluster percentile bootstrap', seed=seed, resamples=repeats, patient_groups=len(clusters))


def paired_agreement(reviews, field, labels):
    # Keys use confirmed FDI + surface; unresolved tooth identity is not paired.
    indexed = {}
    for reviewer, review in reviews.items():
        indexed[reviewer] = {(t['fdi'], s['surface']): s[field] for t in review['assessment']['teeth'] if t['fdi']
                             for s in t['surfaces']}
    pairs = []
    for left, right in combinations(indexed, 2):
        keys = sorted(set(indexed[left]) | set(indexed[right]))
        pairs.append(dict(reviewers=[left, right], observations=[(indexed[left].get(k), indexed[right].get(k)) for k in keys]))
    common = set.intersection(*(set(v) for v in indexed.values())) if indexed else set()
    return pairs, [[indexed[r][k] for r in indexed] for k in sorted(common)]
