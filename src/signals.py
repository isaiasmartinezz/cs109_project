"""
Evidence sources / signal definitions.

Each signal type has a name, cost, reliability profile (likelihood under
outbreak vs no-outbreak), and a flavor description.  The game uses these
to generate clues and update beliefs via Bayes' rule.
"""
from dataclasses import dataclass
from typing import List


@dataclass
class Signal:
    key: str
    name: str
    icon: str
    cost: int
    p_positive_given_outbreak: float    # P(signal positive | outbreak)
    p_positive_given_no_outbreak: float # P(signal positive | no outbreak)
    reliability_label: str              # "Early / Noisy", "Reliable / Delayed", etc.
    description: str


SIGNALS: List[Signal] = [
    Signal("wastewater", "Wastewater Analysis", "🧪", 3,
           0.80, 0.15, "Early / Noisy",
           "Pathogen RNA concentration in sewage. Detects early but noisy."),
    Signal("hospital", "Hospital Admissions", "🏥", 6,
           0.90, 0.08, "Reliable / Delayed",
           "Confirmed hospital admissions. Slower to appear but very reliable."),
    Signal("pharmacy", "Pharmacy Sales", "💊", 3,
           0.65, 0.25, "Moderate",
           "OTC cold/flu medication purchases. Accessible but often misleading."),
    Signal("school", "School Absenteeism", "🏫", 4,
           0.70, 0.18, "Moderate / Delayed",
           "Student absence rates. Sensitive to pediatric outbreaks."),
    Signal("social", "Social Media Chatter", "📱", 2,
           0.55, 0.35, "Very Noisy",
           "Keyword spikes on social platforms. Cheap but unreliable."),
    Signal("clustering", "Geographic Clustering", "📍", 5,
           0.75, 0.10, "Strong",
           "Spatial analysis of case locations. Expensive but informative."),
    Signal("lab", "Lab Testing Backlog", "🔬", 5,
           0.70, 0.12, "Strong / Indirect",
           "Surge in pending lab tests. Indirect but low false-positive rate."),
    Signal("travel", "Travel History Review", "✈️", 4,
           0.60, 0.20, "Moderate / Contextual",
           "Recent international travel linked to cases. Context-dependent."),
    Signal("severity", "Symptom Severity Patterns", "🌡️", 5,
           0.80, 0.10, "Reliable",
           "Unusual severity or atypical symptom clusters. Highly informative."),
]

SIGNAL_MAP = {s.key: s for s in SIGNALS}


def get_signal(key: str) -> Signal:
    return SIGNAL_MAP[key]


def likelihood_ratio(signal: Signal, positive: bool) -> float:
    """Compute LR = P(evidence | outbreak) / P(evidence | no outbreak)."""
    if positive:
        return signal.p_positive_given_outbreak / max(signal.p_positive_given_no_outbreak, 1e-9)
    else:
        return (1 - signal.p_positive_given_outbreak) / max(1 - signal.p_positive_given_no_outbreak, 1e-9)
