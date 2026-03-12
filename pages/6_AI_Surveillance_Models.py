"""
AI Surveillance Models — logistic regression for outbreak prediction.

Compares human judgment, logistic regression, and baseline heuristics.
Educational tab: machine learning as an aid to biosurveillance directors.
"""
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from sklearn.calibration import calibration_curve as sk_calibration_curve
from sklearn.metrics import confusion_matrix as sk_confusion_matrix

from src.ai_surveillance_model import (
    FEATURE_NAMES,
    extract_features,
    generate_training_data,
    get_fixed_test_set,
    train_model,
    get_feature_importance_df,
    evaluate_classifier,
    get_roc_curve_data,
    get_calibration_curve_data,
)
from src.evaluation import (
    calibration_summary_rows,
    cost_sensitive_threshold,
    decisions_at_threshold,
    average_cost,
    threshold_sweep_metrics,
    min_cost_threshold,
)
from src.scenarios import SCENARIO_POOL
import random

st.title("🤖 AI Surveillance Models")
st.markdown("---")

# ---------------------------------------------------------------------------
# Section: How Machine Learning Detects Outbreaks
# ---------------------------------------------------------------------------
st.subheader("How Machine Learning Detects Outbreaks")
st.markdown("""
This tab shows how a **logistic regression model** can learn outbreak patterns from surveillance signals.
The model does **not** replace the player's decision in the game; it demonstrates how statistical learning
can assist biosurveillance directors by estimating P(outbreak | features) from data.
We compare **human judgment** (your decisions in the game), **model predictions**, and optional **baseline heuristics**.
""")

st.subheader("Where the data comes from")
with st.expander("Explain data sources", expanded=True):
    st.markdown("""
    - **Training data (synthetic):** The model is trained on **simulated cases**, not real outbreaks. When you click *Train Model on Simulated Cases*, we generate thousands of fake surveillance records: each has a random **feature vector** (ICU spike ratio, wastewater signal, lab rate, etc.) and a **label** (outbreak = 1, not outbreak = 0). Outbreak cases tend to have higher values on outbreak-associated features; non-outbreak cases tend to have baseline or noisy values. No real patient or surveillance data is used.

    - **Predictions on game cases:** When we show *Model predicted outbreak probability* for a case, the **features** are derived from the **current or last game case**: we take the scenario’s follow-up memos (which signals were positive or negative) and map them to the same 7 numerical features. The model then computes **P(outbreak | features) = sigmoid(θᵀX)** — a single probability from 0 to 1. So the *data* for that probability is: the case you see in the game (briefing + evidence log), converted into numbers and fed into the logistic model.
    """)
st.markdown("---")

# ---------------------------------------------------------------------------
# Section: Feature Extraction
# ---------------------------------------------------------------------------
st.subheader("Feature Extraction")
with st.expander("Show feature definitions", expanded=True):
    st.markdown("""
    Narrative clues from the game are converted into a **numerical feature vector**:

    | Feature | Description |
    |---------|-------------|
    | **icu_spike_ratio** | Observed cases / historical mean (hospital signal) |
    | **wastewater_signal** | Binary: 0 or 1 (wastewater detection) |
    | **lab_positive_rate** | Positives / total samples (lab signal) |
    | **absenteeism_z** | Z-score of absenteeism relative to baseline (school signal) |
    | **pharmacy_spike_ratio** | Pharmacy sales / baseline sales |
    | **travel_exposure** | Binary: travel-linked exposure |
    | **symptom_severity_score** | Normalized severity index (0–1) |

    Each game case (scenario + evidence) is mapped to these 7 features for model input.
    """)
st.markdown("---")

# ---------------------------------------------------------------------------
# Section: Train Logistic Regression
# ---------------------------------------------------------------------------
st.subheader("Train Logistic Regression")

batch_size = st.number_input(
    "Samples per training batch",
    min_value=250,
    max_value=5000,
    value=1000,
    step=250,
    key="n_train",
    help="Each time you click Train, this many new samples are added and the model is retrained. More data usually improves scores.",
)
if st.button("Train Model on Simulated Cases", type="primary", key="train_btn"):
    with st.spinner("Generating data and training..."):
        if "ai_X_te" not in st.session_state:
            X_te, y_te = get_fixed_test_set(n_test=1000, random_state=999)
            st.session_state["ai_X_te"] = X_te
            st.session_state["ai_y_te"] = y_te
        else:
            X_te = st.session_state["ai_X_te"]
            y_te = st.session_state["ai_y_te"]
        run = st.session_state.get("ai_train_run", 0)
        new_X, new_y = generate_training_data(n_samples=int(batch_size), random_state=run + 100)
        if run == 0:
            X_tr, y_tr = new_X, new_y
        else:
            X_tr = np.vstack([st.session_state["ai_X_tr"], new_X])
            y_tr = np.concatenate([st.session_state["ai_y_tr"], new_y])
        model = train_model(X_tr, y_tr)
        metrics, _, _ = evaluate_classifier(model, X_te, y_te)
        st.session_state["ai_model"] = model
        st.session_state["ai_X_tr"] = X_tr
        st.session_state["ai_y_tr"] = y_tr
        st.session_state["ai_train_run"] = run + 1
        history = st.session_state.get("ai_metrics_history", [])
        history.append({
            "run": run + 1,
            "train_size": len(y_tr),
            "accuracy": metrics["Accuracy"],
            "precision": metrics["Precision"],
            "recall": metrics["Recall"],
            "f1": metrics["F1 Score"],
            "brier": metrics["Brier Score"],
        })
        st.session_state["ai_metrics_history"] = history
    st.success(f"Run {run + 1}: trained on {len(y_tr)} samples. Evaluation below.")

model = st.session_state.get("ai_model")
if model is None:
    st.info("Click **Train Model on Simulated Cases** to train the logistic regression model. Train again to add more data and see scores improve.")
    st.markdown("---")
else:
    X_te = st.session_state.get("ai_X_te")
    y_te = st.session_state.get("ai_y_te")
    X_tr = st.session_state.get("ai_X_tr")
    y_tr = st.session_state.get("ai_y_tr")
    run = st.session_state.get("ai_train_run", 1)
    metrics_history = st.session_state.get("ai_metrics_history", [])

    if metrics_history:
        st.caption(f"**Training set size:** {len(y_tr)} samples · **Run:** {run} · Same fixed test set (1000 samples) for all runs.")
        hist_df = pd.DataFrame(metrics_history)[["run", "train_size", "accuracy", "precision", "recall", "f1", "brier"]]
        hist_df = hist_df.rename(columns={"f1": "F1"})
        for c in ["accuracy", "precision", "recall", "F1", "brier"]:
            hist_df[c] = hist_df[c].round(3)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
        st.caption("Adding more training data and retraining typically improves accuracy, precision, recall, and Brier on the held-out test set.")
        st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section: Feature Importance
    # ---------------------------------------------------------------------------
    st.subheader("Feature Importance")
    imp_df = get_feature_importance_df(model)
    imp_df_display = imp_df.copy()
    imp_df_display["Weight"] = imp_df_display["Weight"].round(3)
    st.dataframe(imp_df_display, use_container_width=True, hide_index=True)
    chart_df = imp_df.set_index("Feature")
    st.bar_chart(chart_df["Weight"])
    st.caption("Higher absolute weight means stronger influence on predicted outbreak probability. Logistic regression: P(Y=1|X) = sigmoid(θᵀX).")
    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section: Model Predictions on Game Cases
    # ---------------------------------------------------------------------------
    st.subheader("Model Predictions on Game Cases")

    # Use last game case from session if available; else sample a scenario
    scenario = None
    evidence = None
    player_alarm = None
    player_conf = None
    if "scenario" in st.session_state and "evidence" in st.session_state:
        scenario = st.session_state.scenario
        evidence = st.session_state.evidence
        if "round_result" in st.session_state and st.session_state.get("round_result"):
            player_alarm = st.session_state.round_result.player_alarm
            player_conf = st.session_state.round_result.player_confidence
        elif "round_resolved" in st.session_state and st.session_state.round_resolved:
            rr = st.session_state.get("round_result")
            if rr:
                player_alarm = rr.player_alarm
                player_conf = rr.player_confidence

    if scenario is None:
        scenario = random.choice(SCENARIO_POOL)
        evidence = None
        player_alarm = None
        player_conf = None

    case = (scenario, evidence) if evidence is not None else (scenario, None)
    X_case = extract_features(case)
    if X_case.ndim == 1:
        X_case = X_case.reshape(1, -1)
    model_prob = model.predict_proba(X_case)[0][1]

    # Show model probability prominently
    st.markdown("**Model predicted outbreak probability**")
    # One decimal so small probs (e.g. 0.004) display as 0.4% not 0%
    pct_str = "100%" if model_prob >= 0.9995 else f"{model_prob * 100:.1f}%"
    st.markdown(
        f'<div style="text-align:center; padding:1.2rem; background:rgba(0,212,170,.15); border-radius:12px; border:1px solid rgba(0,212,170,.35); margin:.5rem 0">'
        f'<div style="font-size:3rem; font-weight:700; color:#00d4aa;">{pct_str}</div>'
        f'<div style="font-size:.9rem; color:#a0a0a0;">P(outbreak | features) from logistic regression</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.progress(float(model_prob), text=f"**{pct_str}** — probability the model assigns to this case being an outbreak, given the extracted features.")
    st.caption("This number comes from the **same case** (briefing + evidence) converted into the 7 features, then passed through the trained model: P(outbreak) = sigmoid(θᵀX).")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Model probability (numeric)", f"{model_prob:.3f}")
    with col2:
        if player_alarm is not None and player_conf is not None:
            st.markdown("**Player decision**")
            st.write("Alarm: **Yes**" if player_alarm else "Alarm: **No**")
            st.write(f"Your stated confidence: **{player_conf*100:.0f}%**")
        else:
            st.caption("Play a round in **Play** to see your decision here.")
            st.write(f"True outcome (this case): **{'Outbreak' if scenario.is_outbreak else 'Not outbreak'}**")

    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section: Human vs Model Comparison
    # ---------------------------------------------------------------------------
    st.subheader("Human vs Model Comparison")

    # Baseline: simple heuristic = mean of positive-signal-like features (e.g. wastewater, lab, severity)
    baseline_prob = float(np.clip(0.2 + 0.15 * X_case[0, 1] + 0.25 * X_case[0, 2] + 0.2 * X_case[0, 6], 0, 1))
    baseline_alarm = baseline_prob >= 0.5

    comp_data = [
        {"Decision Source": "Logistic Regression", "Alarm?": "Yes" if model_prob >= 0.5 else "No", "Probability": f"{model_prob:.2f}"},
        {"Decision Source": "Baseline heuristic", "Alarm?": "Yes" if baseline_alarm else "No", "Probability": f"{baseline_prob:.2f}"},
    ]
    if player_alarm is not None and player_conf is not None:
        comp_data.insert(0, {"Decision Source": "Player", "Alarm?": "Yes" if player_alarm else "No", "Probability": f"{player_conf:.2f}"})
    st.dataframe(pd.DataFrame(comp_data), use_container_width=True, hide_index=True)
    st.caption("The baseline heuristic is a simple weighted combination of a few signals. The logistic model learns optimal weights from data.")
    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section: Classifier Evaluation
    # ---------------------------------------------------------------------------
    st.subheader("Classifier Evaluation")
    st.caption("Model evaluation on held-out synthetic test set. This supports interpretability, not replacement of human judgment.")
    metrics, y_true, y_proba = evaluate_classifier(model, X_te, y_te)
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Accuracy", f"{metrics['Accuracy']:.3f}")
    m2.metric("Precision", f"{metrics['Precision']:.3f}")
    m3.metric("Recall", f"{metrics['Recall']:.3f}")
    m4.metric("F1", f"{metrics['F1 Score']:.3f}")
    m5.metric("ROC AUC", f"{metrics['ROC AUC']:.3f}")
    m6.metric("Brier", f"{metrics['Brier Score']:.3f}")
    with st.expander("What these metrics mean"):
        st.markdown("""
        - **Accuracy:** Fraction of cases classified correctly (any threshold).
        - **Precision:** Of cases the model predicted as outbreak, how many were actually outbreaks. Low precision → many false alarms.
        - **Recall:** Of actual outbreaks, how many the model flagged. Low recall → missed outbreaks.
        - **F1:** Harmonic mean of precision and recall; balances the two.
        - **ROC AUC:** How well the model *ranks* outbreak vs non-outbreak (1.0 = perfect separation). Independent of threshold.
        - **Brier:** How accurate the *probabilities* are (0 = perfect); lower is better. Matters for calibration and decision-making.
        """)
    y_pred_50 = (y_proba >= 0.5).astype(int)
    cm = sk_confusion_matrix(y_true, y_pred_50, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    cm_df = pd.DataFrame(cm, index=["Actual: No", "Actual: Yes"], columns=["Pred: No", "Pred: Yes"])
    st.markdown("**Confusion matrix** (threshold = 0.5)")
    st.dataframe(cm_df, use_container_width=True, hide_index=True)
    st.caption(
        f"At τ = 0.5: **{int(tn)}** true negatives, **{int(tp)}** true positives, **{int(fp)}** false positives (false alarms), **{int(fn)}** false negatives (missed outbreaks). "
        f"Total test set: {len(y_true)} cases."
    )
    st.markdown("**ROC curve** — trade-off between true positive rate and false positive rate as the decision threshold varies. Curve toward top-left = better. See **Threshold Sweep** below for threshold vs cost.")
    fpr, tpr, _ = get_roc_curve_data(y_true, y_proba)
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name="Model", line=dict(color="#00d4aa", width=2)))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="gray")))
    fig_roc.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=360,
        template="plotly_dark",
        margin=dict(l=50, r=30, t=40, b=40),
    )
    st.plotly_chart(fig_roc, use_container_width=True)
    st.caption(
        "The test set is synthetic and drawn from the same process as training, so strong metrics are expected. "
        "In practice, **calibration** (do predicted probabilities match observed rates?) and **threshold choice** "
        "(Cost-Sensitive Alarm Policy, Threshold Sweep) matter as much as raw accuracy."
    )
    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section: Calibration Analysis (unified: curves + summary table)
    # ---------------------------------------------------------------------------
    st.subheader("Calibration Analysis")
    st.caption("Calibration compares predicted probabilities to observed frequencies. Well-calibrated: when you predict 70%, about 70% of those cases are outbreaks.")
    prob_true, prob_pred = get_calibration_curve_data(y_true, y_proba, n_bins=10)
    history = st.session_state.get("history", [])
    fig_cal = go.Figure()
    fig_cal.add_trace(go.Scatter(x=prob_pred, y=prob_true, mode="lines+markers", name="Model", line=dict(color="#00d4aa", width=2)))
    if history and len(history) >= 5:
        confs = np.array([h["confidence"] for h in history])
        outcomes = np.array([1.0 if h["is_outbreak"] else 0.0 for h in history])
        try:
            p_true_h, p_pred_h = sk_calibration_curve(outcomes, confs, n_bins=min(5, max(2, len(history) // 2)))
            fig_cal.add_trace(go.Scatter(x=p_pred_h, y=p_true_h, mode="lines+markers", name="Player", line=dict(color="#ffd93d")))
        except Exception:
            pass
    fig_cal.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash", color="gray")))
    fig_cal.update_layout(
        title="Calibration: predicted vs observed frequency",
        xaxis_title="Mean predicted probability",
        yaxis_title="Fraction of positives",
        height=360,
        template="plotly_dark",
        margin=dict(l=50, r=30, t=40, b=40),
    )
    st.plotly_chart(fig_cal, use_container_width=True)
    summary_rows = calibration_summary_rows(history, y_true, y_proba)
    st.markdown("**Calibration summary**")
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    if not (history and len(history) >= 3):
        st.caption("Play at least 3 rounds to see your calibration summary next to the model.")
    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section: Cost-Sensitive Alarm Policy
    # ---------------------------------------------------------------------------
    st.subheader("Cost-Sensitive Alarm Policy")
    st.caption("The alarm threshold depends on the relative cost of false alarms and missed outbreaks. Same model, different operational policy.")
    c_fp = st.number_input("Cost of false positive (false alarm) C_FP", min_value=0.1, max_value=10.0, value=1.0, step=0.5, key="c_fp")
    c_fn = st.number_input("Cost of false negative (missed outbreak) C_FN", min_value=0.1, max_value=10.0, value=2.0, step=0.5, key="c_fn")
    tau = cost_sensitive_threshold(c_fp, c_fn)
    st.markdown(r"**Optimal threshold:** $\tau = C_{FP} / (C_{FP} + C_{FN})$")
    st.write(f"τ = {c_fp} / ({c_fp} + {c_fn}) = **{tau:.3f}**")
    st.caption("If missed outbreaks are more costly, threshold goes down (alarm more often). If false alarms are more costly, threshold goes up.")
    y_pred_tau = decisions_at_threshold(y_proba, tau)
    tn, fp, fn, tp = sk_confusion_matrix(y_true, y_pred_tau, labels=[0, 1]).ravel()
    st.markdown("**Decisions on test set at this threshold**")
    col1, col2, col3 = st.columns(3)
    col1.metric("False positives", int(fp))
    col2.metric("False negatives", int(fn))
    col3.metric("Average cost per case", f"{average_cost(y_true, y_pred_tau, c_fp, c_fn):.3f}")
    st.markdown("---")

    # ---------------------------------------------------------------------------
    # Section: Threshold Sweep
    # ---------------------------------------------------------------------------
    st.subheader("Threshold Sweep")
    st.caption("Evaluating multiple decision thresholds shows the tradeoff between precision, recall, and cost. Minimum-cost threshold under current C_FP / C_FN is highlighted.")
    thresholds = np.arange(0.1, 1.0, 0.1)
    sweep_df = threshold_sweep_metrics(y_true, y_proba, c_fp, c_fn, thresholds)
    best_tau, best_cost = min_cost_threshold(y_true, y_proba, c_fp, c_fn, thresholds)
    st.markdown("**Sweep table**")
    st.dataframe(sweep_df, use_container_width=True, hide_index=True)
    st.caption(f"Minimum average cost at threshold **τ = {best_tau}** (avg cost = {best_cost:.3f}).")
    fig_sweep = go.Figure()
    fig_sweep.add_trace(go.Scatter(x=sweep_df["threshold"], y=sweep_df["avg_cost"], mode="lines+markers", name="Avg cost", line=dict(color="#00d4aa", width=2)))
    fig_sweep.add_trace(go.Scatter(x=[best_tau], y=[best_cost], mode="markers", name="Min cost", marker=dict(size=14, color="#ffd93d", symbol="star")))
    fig_sweep.update_layout(
        title="Threshold vs average cost",
        xaxis_title="Decision threshold τ",
        yaxis_title="Average cost per case",
        height=360,
        template="plotly_dark",
        margin=dict(l=50, r=30, t=40, b=40),
    )
    st.plotly_chart(fig_sweep, use_container_width=True)
    st.markdown("---")

# Probability gauge for current case (when model exists)
if model is not None:
    demo_scenario = st.session_state.get("scenario") or random.choice(SCENARIO_POOL)
    demo_evidence = st.session_state.get("evidence")
    st.subheader("Current case: probability gauge")
    X_case = extract_features((demo_scenario, demo_evidence))
    if X_case.ndim == 1:
        X_case = X_case.reshape(1, -1)
    p = model.predict_proba(X_case)[0][1]
    pct_str = "100%" if p >= 0.9995 else f"{p * 100:.1f}%"
    st.markdown(
        f'<div style="text-align:center; padding:1rem; background:rgba(0,212,170,.1); border-radius:10px; border:1px solid rgba(0,212,170,.25)">'
        f'<div style="font-size:2.2rem; font-weight:700; color:#00d4aa;">{pct_str}</div>'
        f'<div style="font-size:.8rem; color:#888;">Model P(outbreak) for this case — from features extracted from the case briefing and evidence.</div>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.progress(float(p), text=f"**{pct_str}**")
    st.markdown("---")

st.caption("Educational simulation — the model supports but does not replace human judgment in biosurveillance.")
