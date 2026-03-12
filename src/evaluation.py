"""
Evaluation and cost-sensitive decision helpers for AI Surveillance Models.

Calibration summaries, alarm thresholds from costs, and threshold sweep.
"""
from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
)


def calibration_summary_rows(
    history: Optional[List[dict]],
    y_true_model: np.ndarray,
    y_proba_model: np.ndarray,
) -> List[dict]:
    """
    Build rows for calibration summary table: Source, Avg Brier, Avg confidence,
    Empirical accuracy, N samples.
    """
    rows = []

    # Model row (always)
    n_model = len(y_true_model)
    brier_model = brier_score_loss(y_true_model, y_proba_model)
    avg_conf_model = float(np.mean(y_proba_model))
    pred_binary = (y_proba_model >= 0.5).astype(int)
    acc_model = float(np.mean(pred_binary == y_true_model))
    rows.append({
        "Source": "Logistic regression",
        "Avg Brier": round(brier_model, 4),
        "Avg confidence": round(avg_conf_model, 4),
        "Empirical accuracy": round(acc_model, 4),
        "N samples": n_model,
    })

    # Human row (if enough history)
    if history and len(history) >= 3:
        confs = np.array([h["confidence"] for h in history])
        outcomes = np.array([1.0 if h["is_outbreak"] else 0.0 for h in history])
        brier_h = float(brier_score_loss(outcomes, confs))
        avg_conf_h = float(np.mean(confs))
        acc_h = float(np.mean((confs >= 0.5) == outcomes))
        rows.append({
            "Source": "Player",
            "Avg Brier": round(brier_h, 4),
            "Avg confidence": round(avg_conf_h, 4),
            "Empirical accuracy": round(acc_h, 4),
            "N samples": len(history),
        })

    return rows


def cost_sensitive_threshold(c_fp: float, c_fn: float) -> float:
    """
    Optimal threshold for minimum expected cost when cost of false positive is C_FP
    and cost of false negative is C_FN: tau = C_FP / (C_FP + C_FN).
    """
    total = c_fp + c_fn
    if total <= 0:
        return 0.5
    return c_fp / total


def decisions_at_threshold(y_proba: np.ndarray, tau: float) -> np.ndarray:
    """Binary alarm decisions: 1 if proba >= tau, else 0."""
    return (y_proba >= tau).astype(int)


def average_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    c_fp: float,
    c_fn: float,
) -> float:
    """Average cost per case: C_FP * FP_rate + C_FN * FN_rate (normalized by n)."""
    n = len(y_true)
    if n == 0:
        return 0.0
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    return (c_fp * fp + c_fn * fn) / n


def threshold_sweep_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    c_fp: float,
    c_fn: float,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    For each threshold compute: FPR, TPR, precision, recall, avg_cost.
    Returns DataFrame with columns threshold, FPR, TPR, precision, recall, avg_cost.
    """
    if thresholds is None:
        thresholds = np.arange(0.1, 1.0, 0.1)
    rows = []
    for tau in thresholds:
        y_pred = decisions_at_threshold(y_proba, tau)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        n_neg = tn + fp
        n_pos = fn + tp
        fpr = fp / n_neg if n_neg else 0.0
        tpr = tp / n_pos if n_pos else 0.0
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        cost = average_cost(y_true, y_pred, c_fp, c_fn)
        rows.append({
            "threshold": round(tau, 2),
            "FPR": round(fpr, 4),
            "TPR": round(tpr, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "avg_cost": round(cost, 4),
        })
    return pd.DataFrame(rows)


def min_cost_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    c_fp: float,
    c_fn: float,
    thresholds: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Return (best_threshold, min_avg_cost)."""
    df = threshold_sweep_metrics(y_true, y_proba, c_fp, c_fn, thresholds)
    if df.empty:
        return 0.5, 0.0
    idx = df["avg_cost"].idxmin()
    return float(df.loc[idx, "threshold"]), float(df.loc[idx, "avg_cost"])
