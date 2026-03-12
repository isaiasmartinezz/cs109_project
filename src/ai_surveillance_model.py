"""
AI Surveillance Models — logistic regression for outbreak prediction.

Feature extraction from game cases, synthetic training data,
model training, evaluation, and calibration.
Used by the "AI Surveillance Models" Streamlit tab.
"""
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    roc_curve,
    confusion_matrix,
)
from sklearn.calibration import calibration_curve

# Feature order for consistent vectors
FEATURE_NAMES = [
    "icu_spike_ratio",
    "wastewater_signal",
    "lab_positive_rate",
    "absenteeism_z",
    "pharmacy_spike_ratio",
    "travel_exposure",
    "symptom_severity_score",
]

# Map game signal_key -> index in feature vector
SIGNAL_TO_FEATURE_INDEX = {
    "hospital": 0,   # icu_spike_ratio
    "wastewater": 1, # wastewater_signal
    "lab": 2,        # lab_positive_rate
    "school": 3,     # absenteeism_z
    "pharmacy": 4,   # pharmacy_spike_ratio
    "travel": 5,     # travel_exposure
    "severity": 6,   # symptom_severity_score
}

# Neutral/default values when a signal is not present (unknown)
FEATURE_DEFAULTS = np.array([1.0, 0.5, 0.3, 0.0, 1.0, 0.5, 0.3])


def _signal_map_from_scenario(scenario) -> Dict[str, bool]:
    """Build signal_key -> positive from scenario's follow_up_pool."""
    return {fu.signal_key: fu.positive for fu in scenario.follow_up_pool}


def _signal_map_from_evidence(evidence_list) -> Dict[str, bool]:
    """Build signal_key -> positive from game evidence (BeliefUpdate list)."""
    from src.signals import SIGNAL_MAP
    out = {}
    for ev in evidence_list:
        for key, sig in SIGNAL_MAP.items():
            if sig.name == ev.signal_name:
                out[key] = ev.positive
                break
    return out


def extract_features(case: Any) -> np.ndarray:
    """
    Convert a case into a numerical feature vector.

    Case can be:
    - (scenario,) — use scenario.follow_up_pool for signal positives
    - (scenario, evidence_list) — use evidence (e.g. from game session)
    - dict: signal_key -> positive (bool)

    Returns:
        X: shape (7,) or (1, 7) — we return (7,) for single case.
    """
    if isinstance(case, dict):
        signal_map = case
    elif isinstance(case, (list, tuple)):
        scenario = case[0]
        if len(case) > 1 and case[1] is not None:
            signal_map = _signal_map_from_evidence(case[1])
        else:
            signal_map = _signal_map_from_scenario(scenario)
    else:
        # assume scenario-like with follow_up_pool
        signal_map = _signal_map_from_scenario(case)

    X = FEATURE_DEFAULTS.copy().astype(float)
    for key, idx in SIGNAL_TO_FEATURE_INDEX.items():
        if key not in signal_map:
            continue
        pos = signal_map[key]
        if idx == 0:  # icu_spike_ratio
            X[idx] = 1.8 if pos else 1.0
        elif idx == 1:  # wastewater_signal
            X[idx] = 1.0 if pos else 0.0
        elif idx == 2:  # lab_positive_rate
            X[idx] = 0.65 if pos else 0.15
        elif idx == 3:  # absenteeism_z
            X[idx] = 1.2 if pos else -0.3
        elif idx == 4:  # pharmacy_spike_ratio
            X[idx] = 1.45 if pos else 1.0
        elif idx == 5:  # travel_exposure
            X[idx] = 1.0 if pos else 0.0
        elif idx == 6:  # symptom_severity_score
            X[idx] = 0.85 if pos else 0.2
    return X


def generate_training_data(
    n_samples: int = 5000,
    random_state: Optional[int] = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate realistic synthetic (X, y): overlapping class distributions
    and substantial noise so the classifier is not perfect with small samples.
    More training data typically improves held-out performance.
    """
    rng = np.random.default_rng(random_state)
    n = n_samples
    y = rng.binomial(1, 0.35, size=n).astype(float)  # ~35% outbreak

    X = np.zeros((n, len(FEATURE_NAMES)))
    for i in range(n):
        if y[i] == 1:
            # Outbreak: higher on average, wide overlap with non-outbreak
            X[i, 0] = rng.uniform(0.95, 2.4)   # strong overlap
            X[i, 1] = rng.binomial(1, 0.58)
            X[i, 2] = rng.uniform(0.28, 0.82)
            X[i, 3] = rng.uniform(0.15, 2.0)
            X[i, 4] = rng.uniform(1.0, 1.65)
            X[i, 5] = rng.binomial(1, 0.38)
            X[i, 6] = rng.uniform(0.38, 0.88)
        else:
            # No outbreak: lower on average, overlap with outbreak
            X[i, 0] = rng.uniform(0.7, 1.45)
            X[i, 1] = rng.binomial(1, 0.32)
            X[i, 2] = rng.uniform(0.05, 0.48)
            X[i, 3] = rng.uniform(-0.35, 1.15)
            X[i, 4] = rng.uniform(0.82, 1.35)
            X[i, 5] = rng.binomial(1, 0.25)
            X[i, 6] = rng.uniform(0.05, 0.52)
        # Feature noise: 15% get several features from the other class (ambiguous cases)
        if rng.random() < 0.15:
            if y[i] == 1:
                X[i, 0] = rng.uniform(0.7, 1.45)
                X[i, 1] = rng.binomial(1, 0.32)
                X[i, 2] = rng.uniform(0.05, 0.48)
                X[i, 6] = rng.uniform(0.05, 0.52)
            else:
                X[i, 0] = rng.uniform(0.95, 2.4)
                X[i, 1] = rng.binomial(1, 0.58)
                X[i, 2] = rng.uniform(0.28, 0.82)
                X[i, 6] = rng.uniform(0.38, 0.88)
    return X, y


def get_fixed_test_set(n_test: int = 1000, random_state: int = 999) -> Tuple[np.ndarray, np.ndarray]:
    """Return a fixed held-out test set for consistent evaluation across training runs."""
    return generate_training_data(n_samples=n_test, random_state=random_state)


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int = 42,
) -> LogisticRegression:
    """Train logistic regression for P(outbreak | features)."""
    model = LogisticRegression(
        random_state=random_state,
        max_iter=1000,
        C=0.5,
        solver="lbfgs",
    )
    model.fit(X_train, y_train)
    return model


def get_feature_importance_df(model: LogisticRegression) -> pd.DataFrame:
    """DataFrame of feature names and weights, sorted by |weight|."""
    coef = model.coef_[0]
    df = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "Weight": coef,
    })
    df["AbsWeight"] = np.abs(df["Weight"])
    df = df.sort_values("AbsWeight", ascending=False).drop(columns=["AbsWeight"])
    return df.reset_index(drop=True)


def evaluate_classifier(
    model: LogisticRegression,
    X: np.ndarray,
    y: np.ndarray,
) -> Tuple[Dict[str, float], np.ndarray, np.ndarray]:
    """
    Compute metrics and return (metrics_dict, y_true, y_proba_positive).
    """
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y, y_pred),
        "Precision": precision_score(y, y_pred, zero_division=0),
        "Recall": recall_score(y, y_pred, zero_division=0),
        "F1 Score": f1_score(y, y_pred, zero_division=0),
        "ROC AUC": roc_auc_score(y, y_proba) if len(np.unique(y)) > 1 else 0.0,
        "Brier Score": brier_score_loss(y, y_proba),
    }
    return metrics, y, y_proba


def get_roc_curve_data(y_true: np.ndarray, y_proba: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """fpr, tpr, thresholds for ROC curve."""
    fpr, tpr, thresh = roc_curve(y_true, y_proba)
    return fpr, tpr, thresh


def get_calibration_curve_data(y_true: np.ndarray, y_proba: np.ndarray, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Mean predicted probability and fraction of positives per bin."""
    prob_true, prob_pred = calibration_curve(y_true, y_proba, n_bins=n_bins)
    return prob_true, prob_pred
