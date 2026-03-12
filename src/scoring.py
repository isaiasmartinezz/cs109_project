"""
Scoring: Brier-based with immediate game-over on wrong binary call.

The binary choice (outbreak / not outbreak) determines streak survival:
  - Wrong binary → streak dies immediately, regardless of confidence
  - Correct binary → score based on calibration and question cost
"""
from dataclasses import dataclass

BASE_POINTS = 100


@dataclass
class RoundResult:
    is_outbreak: bool
    player_alarm: bool
    player_confidence: float      # 0–1
    brier_score: float
    question_cost: int
    raw_points: float
    round_points: int
    streak_alive: bool
    correct: bool


def compute_round_score(
    is_outbreak: bool,
    player_alarm: bool,
    player_confidence_pct: float,
    question_cost: int,
) -> RoundResult:
    outcome = 1.0 if is_outbreak else 0.0
    forecast = player_confidence_pct / 100.0

    brier = (forecast - outcome) ** 2
    correct = player_alarm == is_outbreak

    raw = BASE_POINTS * (1.0 - brier) - question_cost
    points = max(0, int(round(raw)))

    # Wrong binary call = instant death, no exceptions
    streak_alive = correct

    return RoundResult(
        is_outbreak=is_outbreak,
        player_alarm=player_alarm,
        player_confidence=forecast,
        brier_score=brier,
        question_cost=question_cost,
        raw_points=raw,
        round_points=points,
        streak_alive=streak_alive,
        correct=correct,
    )


def explain_score(result: RoundResult) -> str:
    if not result.correct:
        return "Wrong call — the streak ends here."

    if result.brier_score < 0.05:
        cal = "Excellent calibration."
    elif result.brier_score < 0.15:
        cal = "Well calibrated."
    elif result.brier_score < 0.30:
        cal = "Decent, but confidence could be sharper."
    else:
        cal = "Overconfident or underconfident — calibration was off."

    cost = f" Questions cost {result.question_cost} pts." if result.question_cost > 0 else ""
    return f"Correct. {cal}{cost}"


def calibration_feedback(result: RoundResult) -> str:
    """One-line feedback on confidence vs reality."""
    if not result.correct:
        return ""
    diff = abs(result.player_confidence - (1.0 if result.is_outbreak else 0.0))
    if diff < 0.15:
        return "Your confidence closely matched reality."
    if result.player_confidence > 0.5 and not result.is_outbreak:
        return "You were overconfident about an outbreak that wasn't there."
    if result.player_confidence < 0.5 and result.is_outbreak:
        return "You called it right but weren't confident enough — underconfident."
    if diff > 0.4:
        return "Large gap between your confidence and the outcome — work on calibration."
    return "Confidence was in the right direction but could be sharper."
