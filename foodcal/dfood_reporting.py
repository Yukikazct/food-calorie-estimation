"""Fixed reporting rules for the DFood mixed-plate experiment."""

import numpy as np


BASE_THRESHOLD = 0.50
THRESHOLDS = (0.35, 0.40, 0.45, BASE_THRESHOLD)


def reporting_mask(scores, weights, support, codes, rule, threshold):
    """Select a menu without changing the dish scores or reference weights."""
    if rule not in ("baseline", "uniform", "one_extra"):
        raise ValueError(f"Unknown DFood reporting rule: {rule}")
    if threshold not in THRESHOLDS or (rule == "baseline" and threshold != BASE_THRESHOLD):
        raise ValueError(f"Invalid threshold {threshold} for {rule}")

    supported = (weights > 0) & (support > 0)
    if rule == "uniform":
        return (scores >= threshold) & supported

    reported = (scores >= BASE_THRESHOLD) & supported
    if rule == "one_extra":
        eligible = np.flatnonzero((scores < BASE_THRESHOLD) & (scores >= threshold) & supported & (support >= 9))
        if eligible.size:
            best = min(eligible, key=lambda index: (-scores[index], codes[index]))
            reported[best] = True
    return reported
