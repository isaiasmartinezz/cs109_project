"""
Scenario templates with statistically-grounded clues and per-scenario
follow-up question pools.  Each follow-up has a narrative response text
so the evidence feels like a story, not a lookup table.
"""
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import random


@dataclass
class FollowUp:
    """One available follow-up question for a scenario."""
    signal_key: str        # maps to Signal in signals.py
    question: str          # what the player sees on the button
    response: str          # narrative answer revealed after asking
    positive: bool         # whether this counts as positive evidence


@dataclass
class Scenario:
    id: str
    category: str
    is_outbreak: bool
    base_prior: float
    initial_clue: str
    follow_up_pool: List[FollowUp]
    explanation: str
    flavor: str
    n_questions_shown: int = 5   # how many follow-ups to sample per round
    statistical_lesson: str = ""  # optional one-line lesson for post-round feedback


SCENARIO_POOL: List[Scenario] = [
    # ──────────────────────────────────────────────────────────────
    # REAL OUTBREAKS — statistical clues baked in
    # ──────────────────────────────────────────────────────────────
    Scenario("respiratory_poisson", "Respiratory cluster", True, 0.15,
        "In the last 7 days, metro hospitals logged 34 ICU respiratory admissions. The historical weekly average is 12 (σ ≈ 3.5). That's more than 6 standard deviations above normal.",
        [
            FollowUp("wastewater", "Request wastewater bulletin", "Wastewater RNA concentration is 4.2× the seasonal baseline — a strong independent signal.", True),
            FollowUp("hospital", "Request hospital trend summary", "Admissions rose steadily over 5 consecutive days, not a single-day spike.", True),
            FollowUp("pharmacy", "Review pharmacy purchase summary", "Cold/flu medication sales are up 45% week-over-week across the metro.", True),
            FollowUp("school", "Check school absenteeism report", "Three districts report absenteeism 2.1σ above the monthly mean.", True),
            FollowUp("social", "Scan social media", "Trending hashtag about 'mystery flu' with 12K posts in 48 hours.", True),
            FollowUp("clustering", "Request geographic clustering review", "Cases cluster tightly in two adjacent zip codes — not random scatter.", True),
            FollowUp("lab", "Check lab backlog memo", "Pending respiratory panels jumped from 80 to 340 in one week.", True),
            FollowUp("severity", "Review symptom severity summary", "18% of cases require oxygen support — 3× the usual rate for seasonal flu.", True),
        ],
        "A novel respiratory pathogen was circulating. The Poisson count was far outside normal range, and multiple independent signals confirmed it.",
        "Real Outbreak",
        statistical_lesson="An extreme count (Poisson) plus multiple independent signals made the call clear."),

    Scenario("gi_binomial", "GI cluster", True, 0.12,
        "Of 30 stool samples collected from patients at a neighborhood clinic, 19 tested positive for the same bacterial marker. The community background positive rate is about 8%.",
        [
            FollowUp("wastewater", "Request wastewater bulletin", "Bacterial load in local sewage is 6× the seasonal norm.", True),
            FollowUp("hospital", "Request hospital trend summary", "ER visits for acute gastroenteritis doubled in one week in that zip code.", True),
            FollowUp("clustering", "Request geographic clustering review", "All 19 positive cases live within 0.5 miles of the same restaurant.", True),
            FollowUp("lab", "Check lab confirmation memo", "Cultures confirmed Shigella in 14 of 19 positive samples.", True),
            FollowUp("social", "Scan social media", "A few Yelp reviews mention food poisoning, but no viral spread.", False),
            FollowUp("travel", "Review travel history note", "No recent international travel among cases. All local.", False),
            FollowUp("severity", "Review symptom severity summary", "Most cases are mild — only 2 hospitalizations out of 19.", False),
        ],
        "A foodborne outbreak from a contaminated restaurant. The binomial proportion (19/30 vs 8% baseline) was the key statistical signal.",
        "Real Outbreak",
        statistical_lesson="The binomial proportion (19/30 vs 8% baseline) was the key; clustering confirmed a common source."),

    Scenario("import_zscore", "Unusual hemorrhagic presentation", True, 0.18,
        "A traveler returning from West Africa was hospitalized with hemorrhagic fever symptoms. The regional lab flags the case as highly unusual — fewer than one such presentation per year is typically recorded in this hospital system.",
        [
            FollowUp("hospital", "Request hospital trend summary", "The state hospital network reports two more febrile patients with recent Africa travel this week. No parallel increase has been observed in neighboring counties.", True),
            FollowUp("lab", "Request lab note", "Preliminary viral panel results are conclusive: PCR positive for a filovirus. Confirmatory testing has been sent to the state reference lab.", True),
            FollowUp("travel", "Ask for field interview notes", "Interview notes indicate the patient recently attended a large funeral in a known outbreak zone 10 days ago.", True),
            FollowUp("severity", "Check symptom severity summary", "Patient is in critical condition with multi-organ involvement.", True),
            FollowUp("wastewater", "Review wastewater bulletin", "No related signal has been detected in wastewater surveillance; this monitoring system is not considered reliable for this pathogen class.", False),
            FollowUp("pharmacy", "Review pharmacy purchase summary", "No unusual medication purchasing patterns.", False),
            FollowUp("social", "Scan social media", "No public awareness yet. Case is too new.", False),
        ],
        "An imported filovirus case with secondary exposure risk. Travel history and lab confirmation were decisive.",
        "Real Outbreak",
        statistical_lesson="A rare presentation alone was not enough; travel history and lab confirmation mattered more."),

    Scenario("school_wave", "Pediatric wave", True, 0.14,
        "School districts report absenteeism at 14% this week, versus a historical mean of 6% (σ ≈ 1.8%). That's a z-score of roughly 4.4.",
        [
            FollowUp("school", "Check school absenteeism report", "Absenteeism is concentrated in K-5 grades. Middle and high school are near normal.", True),
            FollowUp("wastewater", "Request wastewater bulletin", "Enterovirus RNA detected at 3× seasonal levels in school-district sewersheds.", True),
            FollowUp("pharmacy", "Review pharmacy purchase summary", "Pediatric fever reducer sales are up 60% at pharmacies near affected schools.", True),
            FollowUp("hospital", "Request hospital trend summary", "Pediatric ER visits are up, but not dramatically — most cases are mild.", False),
            FollowUp("social", "Scan social media", "Parents posting about 'something going around,' but that happens every fall.", False),
            FollowUp("severity", "Review symptom severity summary", "No ICU admissions. Symptoms are typical upper-respiratory.", False),
        ],
        "A fast-spreading but mild enterovirus swept through schools. The z-score on absenteeism was the clearest statistical flag.",
        "Real Outbreak",
        statistical_lesson="The absenteeism z-score was the clearest flag; trend data confirmed it wasn't random."),

    Scenario("silent_wastewater", "Silent spread", True, 0.10,
        "Wastewater monitoring detects a 5× spike in SARS-like viral RNA. Zero clinical reports so far. The detection system has a historical false-positive rate of about 5%.",
        [
            FollowUp("wastewater", "Request confirmatory resampling", "Second sample confirms: viral load is 4.8× baseline. Not a lab error.", True),
            FollowUp("lab", "Check lab backlog memo", "Two commercial labs report a small uptick in positive respiratory panels — not yet flagged clinically.", True),
            FollowUp("hospital", "Request hospital trend summary", "No significant ER increase yet. If real, clinical signal may lag by 5–10 days.", False),
            FollowUp("pharmacy", "Review pharmacy purchase summary", "No change. People aren't symptomatic enough to self-treat yet.", False),
            FollowUp("social", "Scan social media", "Nothing. The public has no awareness.", False),
            FollowUp("severity", "Review symptom severity summary", "Too few confirmed cases to assess severity patterns.", False),
        ],
        "The outbreak was real but pre-symptomatic. Wastewater caught it 7 days before clinical signals appeared — a textbook example of early but uncertain evidence.",
        "Real Outbreak",
        statistical_lesson="The positive wastewater screen was concerning; confirmatory resampling and lagging clinical data supported the call."),

    # ──────────────────────────────────────────────────────────────
    # FALSE ALARMS — misleading or noisy evidence
    # ──────────────────────────────────────────────────────────────
    Scenario("seasonal_noise", "Seasonal noise", False, 0.12,
        "Emergency departments report flu-like illness visits at 1.8× the rate from two weeks ago. However, this time of year typically sees a 40–60% seasonal increase.",
        [
            FollowUp("hospital", "Request hospital trend summary", "Admissions are up slightly but within the normal seasonal range. No ICU surge.", False),
            FollowUp("wastewater", "Review wastewater bulletin", "Influenza RNA is elevated — but consistent with typical winter levels, not anomalous.", False),
            FollowUp("pharmacy", "Review pharmacy purchase summary", "Cold medication sales spiked — as they do every November.", True),
            FollowUp("school", "Check school absenteeism report", "Absenteeism is 1.2σ above average. Elevated, but not alarming for flu season.", True),
            FollowUp("social", "Scan social media", "People are complaining about being sick. Standard flu season chatter.", True),
            FollowUp("severity", "Review symptom severity summary", "Severity patterns match seasonal influenza perfectly. Nothing atypical.", False),
            FollowUp("lab", "Check lab backlog memo", "Circulating strains are known seasonal variants. No novel pathogen.", False),
        ],
        "Normal seasonal flu activity. The 1.8× rate was within expected range for this time of year — a classic base-rate reasoning trap.",
        "False Alarm — Seasonal",
        statistical_lesson="The positive screen looked concerning, but its false-positive rate during seasonal surges was substantial."),

    Scenario("social_panic_v2", "Social media panic", False, 0.08,
        "A viral TikTok video claims a 'deadly new virus' is spreading. It has 2M views. Several urgent care clinics report a 25% increase in worried-well visits.",
        [
            FollowUp("social", "Scan social media", "The video was posted by a non-medical influencer. No credible sources confirm the claim.", True),
            FollowUp("hospital", "Request hospital trend summary", "ER admissions are flat. The increase is in walk-in 'worried well' visits only.", False),
            FollowUp("wastewater", "Review wastewater bulletin", "All pathogen levels are at baseline. No biological signal whatsoever.", False),
            FollowUp("lab", "Check lab backlog memo", "Lab volumes are normal. No unusual test orders.", False),
            FollowUp("pharmacy", "Review pharmacy purchase summary", "Mask sales spiked. Medication sales did not. Fear-driven purchasing.", True),
            FollowUp("severity", "Review symptom severity summary", "Patients presenting with anxiety, not infectious symptoms.", False),
        ],
        "No outbreak. Social media panic drove worried-well visits. The only 'positive' signals were social media itself and panic-buying — not clinical evidence.",
        "False Alarm — Social Panic",
        statistical_lesson="Social media and pharmacy spikes can be misleading; clinical and wastewater data had no signal."),

    Scenario("data_glitch_v2", "Reporting anomaly", False, 0.10,
        "The state surveillance dashboard shows case counts doubling overnight in one county — from 45 to 91 in a single day.",
        [
            FollowUp("hospital", "Request hospital trend summary", "Hospital contacts report no unusual activity. 'Our numbers look normal.'", False),
            FollowUp("lab", "Check lab backlog memo", "A software update caused 3 days of backlogged results to post simultaneously. Not a real spike.", False),
            FollowUp("wastewater", "Review wastewater bulletin", "Wastewater levels are flat. No biological signal.", False),
            FollowUp("clustering", "Request geographic clustering review", "The 'spike' is evenly distributed — no clustering. Consistent with a data artifact.", False),
            FollowUp("social", "Scan social media", "No public concern. Nobody noticed except the dashboard.", False),
            FollowUp("pharmacy", "Review pharmacy purchase summary", "Pharmacy sales are flat. No behavioral signal.", False),
        ],
        "A software update caused a batch data dump that mimicked a spike. Every independent signal was negative — the dashboard was the only anomaly.",
        "False Alarm — Data Glitch",
        statistical_lesson="A single dashboard spike with no corroborating signals pointed to a system artifact, not biology."),

    Scenario("allergy_confusion", "Allergy confusion", False, 0.09,
        "Urgent care clinics log a 55% increase in respiratory symptom visits this week. Pollen counts are at historic highs.",
        [
            FollowUp("pharmacy", "Review pharmacy purchase summary", "Antihistamine sales surged 80%. Fever reducer sales are flat. This points to allergy, not infection.", True),
            FollowUp("hospital", "Request hospital trend summary", "ER respiratory admissions are unchanged. The increase is outpatient only.", False),
            FollowUp("wastewater", "Review wastewater bulletin", "No pathogen signal. All respiratory virus markers at baseline.", False),
            FollowUp("school", "Check school absenteeism report", "Absenteeism is up slightly — but only in outdoor-activity-heavy schools.", True),
            FollowUp("severity", "Review symptom severity summary", "Presenting symptoms are sneezing, congestion, itchy eyes — allergy pattern, not infectious.", False),
            FollowUp("lab", "Check lab backlog memo", "All respiratory pathogen tests are negative.", False),
        ],
        "Allergy season, not an outbreak. The pharmacy data was the key: antihistamines up, fever reducers flat. Symptom patterns didn't match infection.",
        "False Alarm — Allergy Season",
        statistical_lesson="Symptom and pharmacy patterns (antihistamines vs fever reducers) distinguished allergy from infection."),

    Scenario("exercise_spike", "Fitness event", False, 0.07,
        "Three hospitals report a weekend spike in patients with muscle pain, nausea, and elevated creatinine — 28 cases versus a weekend average of 4.",
        [
            FollowUp("clustering", "Request geographic clustering review", "All 28 patients participated in the same charity endurance event on Saturday.", False),
            FollowUp("hospital", "Request hospital trend summary", "Admissions returned to baseline by Monday. The spike was entirely Saturday–Sunday.", False),
            FollowUp("lab", "Check lab backlog memo", "Elevated CK levels consistent with rhabdomyolysis from extreme exertion, not infection.", False),
            FollowUp("wastewater", "Review wastewater bulletin", "No pathogen signal.", False),
            FollowUp("social", "Scan social media", "Participants are posting about the event being 'brutal' — heat index was 105°F.", True),
            FollowUp("severity", "Review symptom severity summary", "Several patients required IV fluids. One ICU admission for renal complications.", True),
        ],
        "Exertional rhabdomyolysis from an endurance event in extreme heat. The count was alarming (28 vs 4, z ≈ 12), but the cause was non-infectious.",
        "False Alarm — Non-Infectious Cluster",
        statistical_lesson="The cluster count was unusually high, but a single common exposure (the event) explained it — not an infectious outbreak."),

    Scenario("lab_policy_surge", "Lab policy change", False, 0.10,
        "Respiratory pathogen tests pending in the state lab jumped from 200 to 680 this week — a 3.4× increase.",
        [
            FollowUp("lab", "Check lab backlog memo", "A new insurance mandate now requires respiratory panels for all ER visits with cough. Volume tripled overnight.", False),
            FollowUp("hospital", "Request hospital trend summary", "ER visit volume is unchanged. The testing increase is policy-driven, not patient-driven.", False),
            FollowUp("wastewater", "Review wastewater bulletin", "All pathogen markers at baseline.", False),
            FollowUp("pharmacy", "Review pharmacy purchase summary", "No change in medication purchasing.", False),
            FollowUp("social", "Scan social media", "Healthcare workers are complaining about the new testing policy on forums.", True),
            FollowUp("severity", "Review symptom severity summary", "Positivity rate on the new tests is actually lower than usual — more tests, fewer true positives.", False),
        ],
        "An insurance policy change flooded the lab. The surge was administrative, not clinical. The positivity rate going down was the key counter-signal.",
        "False Alarm — System Artifact",
        statistical_lesson="Volume alone was misleading; the positivity rate going down indicated a system change, not more disease."),
]


def generate_round(rng: random.Random) -> Scenario:
    return rng.choice(SCENARIO_POOL)


def sample_followups(scenario: Scenario, rng: random.Random) -> List[FollowUp]:
    """Sample a random subset of follow-ups for this round."""
    pool = scenario.follow_up_pool
    n = min(scenario.n_questions_shown, len(pool))
    return rng.sample(pool, n)
