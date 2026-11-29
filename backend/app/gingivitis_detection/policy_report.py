"""Baseline-aware summaries for frozen-Validation gingivitis policy selection.

``report(true, fused, logits, cum)`` accepts matched-box arrays only:
``true`` and ``fused`` have shape ``(n,)`` with grades 0..4, ``logits`` has
shape ``(n, 5)``, and ``cum`` has shape ``(n, 4)`` where ``cum[:, k]`` is
the ordinal-head probability of grade greater than ``k``.  This module reads
no files and makes no policy change.
"""
from __future__ import annotations

import numpy as np


def _softmax(values: np.ndarray) -> np.ndarray:
    shifted = values - values.max(1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / exponentiated.sum(1, keepdims=True)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        end = start
        while end + 1 < len(values) and sorted_values[end + 1] == sorted_values[start]:
            end += 1
        ranks[order[start:end + 1]] = (start + end) / 2 + 1
        start = end + 1
    return ranks


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    positive = positive.astype(bool)
    positives, negatives = int(positive.sum()), int((~positive).sum())
    if positives == 0 or negatives == 0:
        return float("nan")
    rank_sum = _average_ranks(score)[positive].sum()
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def report(true: np.ndarray, fused: np.ndarray, logits: np.ndarray, cum: np.ndarray) -> None:
    true, fused = np.asarray(true), np.asarray(fused)
    logits, cumulative = np.asarray(logits), np.asarray(cum)
    if true.ndim != 1 or fused.shape != true.shape or logits.shape != (len(true), 5) or cumulative.shape != (len(true), 4):
        raise ValueError(f"Expected (n,), (n,), (n,5), (n,4); got {true.shape}, {fused.shape}, {logits.shape}, {cumulative.shape}")
    probabilities = _softmax(logits)

    print("\n=== BASELINES (constant grade; no model) ===")
    for grade in range(5):
        print(f"  always MGI{grade}: exact {(true == grade).mean():.3f}, within one {(np.abs(true - grade) <= 1).mean():.3f}")

    print("\n=== DECODERS (exact / within-one / mean absolute grade error) ===")
    decoders = {
        "categorical argmax": probabilities.argmax(1),
        "ordinal only (sum P>0.5)": (cumulative > 0.5).sum(1),
        "fused (service)": fused,
    }
    for name, prediction in decoders.items():
        print(f"  {name:<28} {(prediction == true).mean():.3f} / {(np.abs(prediction - true) <= 1).mean():.3f} / {np.abs(prediction - true).mean():.3f}")

    print("\n=== GRADE >= cut: prevalence and discrimination (AUROC 0.5 = chance) ===")
    print("  cut     prevalence  AUROC ordinal  AUROC categorical")
    prevalence: dict[int, float] = {}
    for cut in (1, 2, 3, 4):
        positive = true >= cut
        prevalence[cut] = float(positive.mean())
        print(f"  >=MGI{cut}  {positive.mean():.3f}       {auroc(cumulative[:, cut - 1], positive):.3f}          {auroc(probabilities[:, cut:].sum(1), positive):.3f}")

    cut = min(prevalence, key=lambda candidate: abs(prevalence[candidate] - 0.5))
    positive, score = true >= cut, cumulative[:, cut - 1]
    print(f"\n=== OPERATING POINTS: >= MGI{cut} (prevalence {positive.mean():.3f}) ===")
    print("  threshold  flagged  recall  precision  lift")
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        flagged = score >= threshold
        true_positive = int((flagged & positive).sum())
        precision = true_positive / max(1, int(flagged.sum()))
        recall = true_positive / max(1, int(positive.sum()))
        print(f"  {threshold:.2f}       {flagged.mean():.3f}    {recall:.3f}   {precision:.3f}    {precision - positive.mean():+.3f}")

    confidence, prediction = probabilities.max(1), probabilities.argmax(1)
    print("\n=== CATEGORICAL ARGMAX: coverage vs accuracy using its own probability ===")
    print("  threshold  coverage  exact   within-one")
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7):
        accepted = confidence >= threshold
        values = f"{(prediction[accepted] == true[accepted]).mean():.3f}   {(np.abs(prediction[accepted] - true[accepted]) <= 1).mean():.3f}" if accepted.any() else "-       -"
        print(f"  {threshold:.2f}       {accepted.mean():.3f}     {values}")
    print(f"\n(n = {len(true)} one-to-one matched Validation boxes. Compare every model metric with its baseline.)")
