# Is It an Outbreak?

**A probability game about biosurveillance under uncertainty — Stanford CS109 Probability Challenge**

## The Game

You receive a suspicious clue about a possible disease outbreak. Ask follow-up questions to gather evidence, update your belief, then make your call: **outbreak or not?**

Your score depends on:
- **Correctness** — did you get the right answer?
- **Calibration** — did your confidence match reality? (Brier score)
- **Efficiency** — how many questions did you need?

Build a streak by clearing rounds. One bad call ends it.

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

## How It Works

1. **Read the clue** — a short description of a suspicious public health event
2. **Ask questions** — check wastewater, hospitals, pharmacy sales, social media, etc. Each costs points.
3. **Submit your call** — outbreak or no outbreak, plus your confidence (0–100%)
4. **Get scored** — Brier-based scoring rewards honest, well-calibrated predictions
5. **Build your streak** — consecutive good rounds keep the streak alive

## Scoring

Points per round = 100 × (1 − Brier score) − question costs

**Brier score** = (your probability − actual outcome)². Range: 0 (perfect) to 1 (worst).

Streak continues if round score ≥ 40 points.

## Signal Types

| Signal | Cost | Reliability | Notes |
|---|---|---|---|
| Wastewater | 3 | Early / Noisy | Detects early, high false positive rate |
| Hospital Admissions | 6 | Reliable / Delayed | Slow to appear but trustworthy |
| Pharmacy Sales | 3 | Moderate | Accessible but often misleading |
| School Absenteeism | 4 | Moderate / Delayed | Sensitive to pediatric outbreaks |
| Social Media | 2 | Very Noisy | Cheap but unreliable |
| Geographic Clustering | 5 | Strong | Expensive, informative |
| Lab Testing Backlog | 5 | Strong / Indirect | Indirect but low false positive |
| Travel History | 4 | Contextual | Useful for imported cases |
| Symptom Severity | 5 | Reliable | Highly informative |

## CS109 Concepts

- **Conditional Probability** — P(signal | outbreak) vs P(signal | no outbreak)
- **Bayes' Theorem** — sequential belief updating as evidence arrives
- **Likelihood Ratio** — quantifies how much a signal shifts belief
- **Calibration** — predictions should match observed frequencies
- **Proper Scoring Rules** — Brier score incentivizes honest probability estimates
- **False Positives** — noisy signals can mislead
- **Information Value** — is the expected update worth the question cost?

## Project Structure

```
├── app.py                  # Streamlit entry point
├── pages/
│   ├── 1_Home.py           # Landing page
│   ├── 2_Play.py           # Core game loop
│   ├── 3_Stats.py          # Calibration + leaderboard
│   └── 4_Methodology.py    # CS109 math
├── src/
│   ├── scenarios.py        # Scenario templates
│   ├── signals.py          # Evidence source definitions
│   ├── inference.py        # Bayesian belief updates
│   ├── scoring.py          # Brier-based scoring
│   ├── calibration.py      # Calibration tracking
│   ├── leaderboard.py      # Persistent leaderboard
│   └── plots.py            # Plotly charts
├── tests/
│   └── test_core.py        # 20 tests
├── data/                   # Leaderboard JSON
└── .streamlit/config.toml  # Dark theme
```

## Demo Script (3 minutes)

1. **[0:00–0:30]** Home page — explain the concept in one sentence
2. **[0:30–1:30]** Play a round — read clue, ask 2–3 questions, show belief updating visually, submit answer
3. **[1:30–2:15]** Show the result — correct/wrong, Brier score, streak status
4. **[2:15–2:45]** Stats page — show calibration chart, explain what it means
5. **[2:45–3:00]** Methodology — flash the Bayes' rule formula and proper scoring explanation

## Running Tests

```bash
python -m pytest tests/test_core.py -v
```

---

*Educational simulation only — not a real public health decision system.*
