"""
Bayesian belief updating.

Given a prior P(outbreak) and evidence from signals, compute the posterior
using Bayes' rule.  Assumes conditional independence of signals given
outbreak state — a standard and explainable simplification.

P(outbreak | evidence) = P(evidence | outbreak) * P(outbreak) / P(evidence)

With the likelihood ratio LR = P(e|O) / P(e|~O):
  posterior_odds = prior_odds * LR
"""
from dataclasses import dataclass
from typing import List, Tuple
from src.signals import Signal, likelihood_ratio


@dataclass
class BeliefUpdate:
    """One step of evidence accumulation."""
    signal_name: str
    signal_icon: str
    positive: bool
    lr: float
    prior: float
    posterior: float
    delta: float
    strength_label: str


def update_belief(prior: float, signal: Signal, positive: bool) -> Tuple[float, float]:
    """Apply Bayes' rule and return (posterior, likelihood_ratio)."""
    lr = likelihood_ratio(signal, positive)
    prior_odds = prior / max(1 - prior, 1e-12)
    posterior_odds = prior_odds * lr
    posterior = posterior_odds / (1 + posterior_odds)
    posterior = max(0.001, min(0.999, posterior))
    return posterior, lr


def strength_label(lr: float) -> str:
    """Human-readable label for evidence strength."""
    if lr > 5:
        return "Strong for outbreak"
    if lr > 2:
        return "Moderate for outbreak"
    if lr > 1.2:
        return "Weak for outbreak"
    if lr > 0.8:
        return "Inconclusive"
    if lr > 0.5:
        return "Weak against outbreak"
    if lr > 0.2:
        return "Moderate against outbreak"
    return "Strong against outbreak"


def compute_update(prior: float, signal: Signal, positive: bool) -> BeliefUpdate:
    """Full belief update with metadata for display."""
    posterior, lr = update_belief(prior, signal, positive)
    return BeliefUpdate(
        signal_name=signal.name,
        signal_icon=signal.icon,
        positive=positive,
        lr=lr,
        prior=prior,
        posterior=posterior,
        delta=posterior - prior,
        strength_label=strength_label(lr),
    )


def explain_update(update: BeliefUpdate) -> str:
    """One-sentence explanation of why belief changed."""
    direction = "up" if update.delta > 0 else "down"
    result = "positive" if update.positive else "negative"
    return (
        f"{update.signal_name} came back **{result}** — belief moved {direction} "
        f"by {abs(update.delta):.0%} ({update.strength_label.lower()})."
    )
