"""
Scripted guided demo — a fixed case that teaches the game in ~6 steps.
Uses a real scenario but with predetermined follow-ups and step prompts.
"""
from dataclasses import dataclass
from typing import List, Optional
from src.scenarios import Scenario, FollowUp


@dataclass
class TutorialStep:
    title: str
    instruction: str
    why: str
    action: Optional[str] = None   # "ask_question", "submit", None (just click Next)
    signal_key: Optional[str] = None  # which question to guide toward


TUTORIAL_SCENARIO = Scenario(
    id="tutorial_case",
    category="Tutorial",
    is_outbreak=True,
    base_prior=0.12,
    initial_clue=(
        "County hospitals logged 22 ICU respiratory admissions this week. "
        "The weekly average is 8 (σ ≈ 2.8). That's a z-score of 5.0."
    ),
    follow_up_pool=[
        FollowUp("social", "Scan social media", "Trending posts about 'bad flu going around' — 8K posts. Social media spikes are common every cold season and often misleading.", True),
        FollowUp("hospital", "Request hospital trend summary", "The state hospital network reports admissions rose for 4 consecutive days. Not a single-day spike — a sustained trend.", True),
        FollowUp("wastewater", "Review wastewater bulletin", "Viral RNA concentration is 3.8× seasonal baseline. Independent confirmation from environmental surveillance.", True),
        FollowUp("severity", "Review symptom severity summary", "12% of patients need ventilator support — 4× the usual rate for seasonal flu.", True),
    ],
    explanation="A novel respiratory pathogen was confirmed. The sustained hospital trend and wastewater confirmation were the strongest evidence.",
    flavor="Real Outbreak",
    n_questions_shown=4,
    statistical_lesson="",
)

TUTORIAL_FOLLOWUPS = TUTORIAL_SCENARIO.follow_up_pool

TUTORIAL_STEPS: List[TutorialStep] = [
    TutorialStep(
        title="Read the briefing",
        instruction="Start with the case card. The ICU count is far above normal — but one number is rarely enough to decide.",
        why="A high z-score is suspicious, but you'll want more evidence before sounding the alarm.",
    ),
    TutorialStep(
        title="Ask a follow-up",
        instruction="Click **Scan social media** to request a report. Each request costs points.",
        why="Questions cost points, so you can't ask everything. Pick what might help most.",
        action="ask_question",
        signal_key="social",
    ),
    TutorialStep(
        title="Gather stronger evidence",
        instruction="Click **Request hospital trend summary** for more reliable data.",
        why="A sustained multi-day trend is much more informative than a single noisy signal.",
        action="ask_question",
        signal_key="hospital",
    ),
    TutorialStep(
        title="Use the case file",
        instruction="Read the evidence log. Two reports that agree are more convincing than one.",
        why="Real directors weigh multiple sources before deciding.",
    ),
    TutorialStep(
        title="Make your call",
        instruction="Choose **Yes — this is an outbreak** and set confidence to match the evidence (e.g. 70–90%). Then click Submit decision.",
        why="Your confidence should reflect what the evidence supports. A wrong binary choice ends your streak immediately.",
        action="submit",
    ),
    TutorialStep(
        title="See the result",
        instruction="If your outbreak / not-outbreak call was wrong, the run ends and your streak resets. If right, you get points and the streak continues.",
        why="The game rewards correct calls and honest confidence. Calibration affects your score when you're right.",
    ),
]
