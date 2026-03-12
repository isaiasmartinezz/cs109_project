"""
Player calibration tracking.

Tracks every round's submitted confidence vs actual outcome to measure
long-run calibration — a core CS109 concept.
"""
from typing import List, Dict, Tuple
import numpy as np


def compute_calibration_data(
    history: List[Dict],
    n_bins: int = 5,
) -> Tuple[List[float], List[float], List[int]]:
    """
    Given a list of {"confidence": float 0-1, "is_outbreak": bool},
    compute calibration curve data.

    Returns (bin_centers, observed_fractions, bin_counts).
    """
    if not history:
        return [], [], []

    edges = np.linspace(0, 1, n_bins + 1)
    centers = ((edges[:-1] + edges[1:]) / 2).tolist()
    fracs = []
    counts = []

    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = [h for h in history if lo <= h["confidence"] < hi]
        counts.append(len(in_bin))
        if in_bin:
            fracs.append(sum(1 for h in in_bin if h["is_outbreak"]) / len(in_bin))
        else:
            fracs.append(0.0)

    return centers, fracs, counts


def calibration_summary(history: List[Dict]) -> str:
    """One-line summary of calibration quality."""
    if len(history) < 3:
        return "Play more rounds to see calibration stats."

    briers = [(h["confidence"] - (1.0 if h["is_outbreak"] else 0.0)) ** 2 for h in history]
    avg = sum(briers) / len(briers)

    if avg < 0.08:
        return f"Excellent calibration (avg Brier: {avg:.3f}). Your confidence matches reality."
    if avg < 0.18:
        return f"Good calibration (avg Brier: {avg:.3f}). Room to sharpen."
    if avg < 0.30:
        return f"Moderate calibration (avg Brier: {avg:.3f}). Confidence often mismatches outcomes."
    return f"Poor calibration (avg Brier: {avg:.3f}). Predictions are far from reality."
