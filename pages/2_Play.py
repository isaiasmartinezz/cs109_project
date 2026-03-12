"""
Is It an Outbreak? — core game loop.
Case-file UX: briefing, evidence log, follow-up requests, decision.
No probability tracker; narrative clues only.
"""
import streamlit as st
import random

from src.scenarios import generate_round, sample_followups, Scenario, FollowUp
from src.signals import SIGNAL_MAP
from src.inference import compute_update, BeliefUpdate
from src.scoring import compute_round_score, explain_score, calibration_feedback, RoundResult
from src.leaderboard import load_leaderboard
from src.tutorial import TUTORIAL_SCENARIO, TUTORIAL_FOLLOWUPS, TUTORIAL_STEPS, TutorialStep

st.sidebar.markdown("### Mode")
if st.sidebar.button("📖 Guided Demo", use_container_width=True, key="sb_tut"):
    _new_round("tutorial")
    st.rerun()
if st.sidebar.button("🎮 New Streak", use_container_width=True, key="sb_new"):
    st.session_state.streak = 0
    _new_round("play")
    st.rerun()

st.markdown("""<style>
.card{background:rgba(26,31,46,.85);border:1px solid rgba(0,212,170,.2);border-radius:12px;padding:1rem;margin-bottom:.5rem}
.card h3{color:#00d4aa;margin:0 0 .3rem 0;font-size:1.05rem}.card p{color:#c0c0c0;margin:0;font-size:.88rem}
.card .tag{font-size:.75rem;color:#888;margin-top:.25rem}
.case-file{background:rgba(20,24,35,.9);border:1px solid rgba(255,255,255,.06);border-radius:10px;padding:.9rem;margin:.6rem 0}
.case-file h4{color:#b0b0b0;font-size:.85rem;margin:0 0 .4rem 0;font-weight:600}
.memo{background:rgba(0,0,0,.25);border-left:3px solid rgba(0,212,170,.4);padding:.6rem .8rem;margin-bottom:.5rem;font-size:.85rem;color:#c0c0c0}
.memo:last-child{margin-bottom:0}
.memo-title{color:#00d4aa;font-size:.8rem;margin-bottom:.2rem}
.result-card{border-radius:12px;padding:1.1rem;margin:.4rem 0}
.result-ok{background:rgba(0,212,170,.08);border:1px solid rgba(0,212,170,.25)}
.result-bad{background:rgba(255,107,107,.08);border:1px solid rgba(255,107,107,.2)}
.step-card{background:rgba(0,212,170,.06);border:1px solid rgba(0,212,170,.2);border-radius:10px;padding:.7rem .9rem;margin-bottom:.5rem}
.step-card b{color:#00d4aa}.step-card .why{color:#888;font-size:.78rem;margin-top:2px}
.cost-bar{font-size:.8rem;color:#888;margin-bottom:.3rem}
.cost-bar b{color:#ffd93d}
.decision-card{background:rgba(26,31,46,.9);border:2px solid rgba(0,212,170,.3);border-radius:12px;padding:1.2rem;margin:1rem 0}
.decision-card h3{color:#00d4aa;margin:0 0 .6rem 0;font-size:1.1rem}
.foot{text-align:center;color:#555;font-size:.68rem;margin-top:1.2rem;padding-top:.4rem;border-top:1px solid rgba(255,255,255,.05)}
</style>""", unsafe_allow_html=True)


# ─── Session helpers ──────────────────────────────────────────────
def _new_round(mode="play"):
    s = st.session_state
    rng = random.Random()
    if mode == "tutorial":
        scenario = TUTORIAL_SCENARIO
        followups = TUTORIAL_FOLLOWUPS
    else:
        scenario = generate_round(rng)
        followups = sample_followups(scenario, rng)
    s.scenario = scenario
    s.followups = followups
    s.belief = scenario.base_prior
    s.evidence = []
    s.questions_asked = set()
    s.question_cost = 0
    s.round_resolved = False
    s.round_result = None
    s.mode = mode
    s.tut_step = 0

def _ensure_session():
    s = st.session_state
    if "streak" not in s:
        s.streak = 0
        s.best_streak = 0
        s.total_points = 0
        s.rounds_played = 0
        s.history = []
        _new_round("play")

# Handle tutorial launch from Home page *before* _ensure_session so we don't overwrite with play mode
if st.session_state.get("_start_tutorial"):
    del st.session_state._start_tutorial
    # Ensure minimal keys so _new_round doesn't assume anything
    s = st.session_state
    if "streak" not in s:
        s.streak = 0
        s.best_streak = 0
        s.total_points = 0
        s.rounds_played = 0
        s.history = []
    _new_round("tutorial")
    st.rerun()

_ensure_session()

S = st.session_state
scenario: Scenario = S.scenario
is_tutorial = S.get("mode") == "tutorial"
# Ensure tutorial step index is valid
if is_tutorial and "tut_step" not in S:
    S.tut_step = 0
if is_tutorial and (S.tut_step < 0 or S.tut_step >= len(TUTORIAL_STEPS)):
    S.tut_step = min(max(0, S.tut_step), len(TUTORIAL_STEPS) - 1)


# ─── Header ───────────────────────────────────────────────
st.markdown("## Is It an Outbreak?")

if is_tutorial:
    st.caption("📖 **Guided Demo** — follow the steps to learn the game")
else:
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Streak", S.streak)
    h2.metric("Best", S.best_streak)
    h3.metric("Points", S.total_points)
    h4.metric("Rounds", S.rounds_played)


# ─── Tutorial step card ───────────────────────────────────────────
tut_step: TutorialStep = None
if is_tutorial and S.tut_step < len(TUTORIAL_STEPS):
    tut_step = TUTORIAL_STEPS[S.tut_step]
    st.markdown(
        f'<div class="step-card"><b>Step {S.tut_step + 1}: {tut_step.title}</b><br>'
        f'{tut_step.instruction}<div class="why">{tut_step.why}</div></div>',
        unsafe_allow_html=True,
    )
    if tut_step.action is None and not S.round_resolved:
        if st.button("Next Step →", key="tut_next_info"):
            S.tut_step += 1
            st.rerun()


# ─── Round resolved ───────────────────────────────────────────────
if S.round_resolved:
    result: RoundResult = S.round_result
    verdict = "Outbreak" if scenario.is_outbreak else "Not an outbreak"
    icon = "🔴" if scenario.is_outbreak else "🟢"
    css = "result-ok" if result.correct else "result-bad"
    your_call = "Outbreak" if result.player_alarm else "Not an outbreak"

    st.markdown(f"""
    <div class="result-card {css}">
    <h3>{icon} True outcome: {verdict}</h3>
    <p>Your call: <b>{your_call}</b>. {scenario.explanation}</p>
    </div>
    """, unsafe_allow_html=True)

    if result.correct:
        sc1, sc2, sc3 = st.columns(3)
        sc1.metric("Score", f"{result.round_points} pts")
        sc2.metric("Confidence you gave", f"{result.player_confidence * 100:.0f}%")
        sc3.metric("Question cost", f"−{result.question_cost} pts")
        st.caption(explain_score(result))
        cal_fb = calibration_feedback(result)
        if cal_fb:
            st.caption(cal_fb)
        if getattr(scenario, "statistical_lesson", None):
            st.info(scenario.statistical_lesson)
        st.success(f"Streak continues — {S.streak} in a row.")
    else:
        st.markdown("**The run ended because your outbreak / not-outbreak call was wrong.**")
        st.metric("Streak ended; best was", S.best_streak)
        st.caption("Confidence still affects your score when you're right; but a wrong binary choice ends the streak immediately.")
        if getattr(scenario, "statistical_lesson", None):
            st.info(scenario.statistical_lesson)

    # Tutorial end-step
    if is_tutorial and S.tut_step < len(TUTORIAL_STEPS):
        tut_s = TUTORIAL_STEPS[S.tut_step]
        st.markdown(
            f'<div class="step-card"><b>{tut_s.title}</b><br>{tut_s.instruction}'
            f'<div class="why">{tut_s.why}</div></div>',
            unsafe_allow_html=True,
        )

    if is_tutorial:
        if st.button("Finish Demo → Play for Real", type="primary", use_container_width=True, key="tut_done"):
            _new_round("play")
            st.rerun()
    elif result.correct:
        if st.button("Next Round →", type="primary", use_container_width=True, key="next"):
            _new_round("play")
            st.rerun()
    else:
        if st.button("New Streak →", type="primary", use_container_width=True, key="restart"):
            S.streak = 0
            _new_round("play")
            st.rerun()

    st.markdown('<div class="foot">Educational simulation only — not a real public health system.</div>', unsafe_allow_html=True)
    st.stop()


# ─── Case briefing ────────────────────────────────────────────────
case_tag = scenario.category
st.markdown(f"""
<div class="card">
<h3>📋 Case {"(Tutorial)" if is_tutorial else f"#{S.rounds_played + 1}"}</h3>
<p>{scenario.initial_clue}</p>
<span class="tag">{case_tag}</span>
</div>
""", unsafe_allow_html=True)

# Cost tracker (no probability bar)
max_pts = 100
potential = max(0, max_pts - S.question_cost)
st.markdown(f'<div class="cost-bar">Questions spent: <b>−{S.question_cost} pts</b> · Potential round score: <b>≤ {potential} pts</b></div>', unsafe_allow_html=True)


# ─── Case file / evidence log (narrative memos only) ──────────────
if S.evidence:
    st.markdown("**Case file / evidence log**")
    st.markdown('<div class="case-file">', unsafe_allow_html=True)
    for ev in S.evidence:
        resp_text = ""
        request_label = ev.signal_name
        for f in S.followups:
            sig = SIGNAL_MAP.get(f.signal_key)
            if sig and sig.name == ev.signal_name:
                resp_text = f.response
                request_label = f.question
                break
        st.markdown(
            f'<div class="memo"><div class="memo-title">{request_label}</div>{resp_text}</div>',
            unsafe_allow_html=True,
        )
    st.markdown("</div>", unsafe_allow_html=True)


# ─── Follow-up requests (random subset; request-style labels) ──────
st.markdown("---")
st.markdown("**Follow-up requests** — each request costs points")

available = [fu for fu in S.followups if fu.signal_key not in S.questions_asked]

guided_key = None
if is_tutorial and tut_step and tut_step.action == "ask_question":
    guided_key = tut_step.signal_key

if available:
    cols = st.columns(min(len(available), 3))
    for i, fu in enumerate(available):
        sig = SIGNAL_MAP.get(fu.signal_key)
        if sig is None:
            continue
        with cols[i % 3]:
            label = f"{fu.question} (−{sig.cost} pts)"
            is_guided = (guided_key == fu.signal_key)
            help_text = f"Cost: {sig.cost} pts"
            if is_guided:
                help_text += " — tutorial suggests this"
            if st.button(label, key=f"q_{fu.signal_key}", use_container_width=True,
                         help=help_text, type="primary" if is_guided else "secondary"):
                update = compute_update(S.belief, sig, fu.positive)
                S.belief = update.posterior  # kept for internal scoring; not shown
                S.evidence.append(update)
                S.questions_asked.add(fu.signal_key)
                S.question_cost += sig.cost
                if is_tutorial:
                    S.tut_step += 1
                st.rerun()
else:
    st.caption("No further requests available for this case.")


# ─── Decision ─────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div class="decision-card"><h3>Do you sound the alarm?</h3></div>',
    unsafe_allow_html=True,
)

alarm = st.radio(
    "Your call:",
    ["Yes — this is an outbreak", "No — this is not an outbreak"],
    index=1,
    key="alarm_choice",
    label_visibility="collapsed",
)

st.markdown("**What probability do you assign to this being an outbreak?**")
conf = st.slider(
    "Estimated probability of outbreak",
    0, 100, 50,
    key="conf_slider",
    format="%d%%",
    help="0% = almost certainly not an outbreak; 100% = almost certainly an outbreak.",
)

# Show selected probability prominently
st.markdown(
    f'<div style="text-align:center; padding:1rem; background:rgba(0,212,170,.12); border-radius:12px; border:1px solid rgba(0,212,170,.3); margin:.5rem 0">'
    f'<div style="font-size:2.5rem; font-weight:700; color:#00d4aa;">{conf}%</div>'
    f'<div style="font-size:.85rem; color:#a0a0a0;">Your estimated probability of outbreak</div>'
    f'</div>',
    unsafe_allow_html=True,
)
st.progress(conf / 100.0, text=f"**{conf}%** — adjust the slider above to change.")

st.markdown("**Where this number comes from**")
st.caption(
    "Your probability should reflect the **evidence in your case file**: the initial briefing and every follow-up memo you requested. "
    "You have no other data — just that case file. So your job is to turn that narrative evidence into a single number: "
    "how likely is it that this situation is a real outbreak? If your call is **No**, choose **below 50%**; if **Yes**, choose **above 50%**. "
    "Honest estimates are rewarded; over- or under-confidence costs points."
)

with st.expander("How to choose your probability"):
    st.markdown("""
Use your **case file** to decide how strong the evidence is:

| Evidence picture | Suggested range | Meaning |
|------------------|-----------------|---------|
| **Very weak or conflicting** — one noisy signal, or reports point both ways | **20–40%** or **60–80%** | Low confidence either way |
| **Moderate** — one solid report or several weak ones that agree | **45–55%** (uncertain) or **65–75%** (leaning) | Some support, but one good counter-report would change your mind |
| **Strong** — several independent sources agree (e.g. hospital trend + wastewater + labs) | **75–90%** | Good reason to lean one way; still some uncertainty |
| **Very strong** — multiple reliable sources, no conflicting evidence | **85–100%** or **0–15%** | High confidence in your call |

**Tips:**
- One positive (or negative) memo is usually not enough — look for a pattern.
- If you said **No**, your probability should be **below 50%** (e.g. 20–40%).
- If you said **Yes**, your probability should be **above 50%** (e.g. 60–90%).
- The game scores **calibration**: when you say 70%, reality should be “outbreak” about 70% of the time in similar cases.
""")

if st.button("Submit decision", type="primary", use_container_width=True, key="submit"):
    player_alarm = alarm.startswith("Yes")
    result = compute_round_score(
        is_outbreak=scenario.is_outbreak,
        player_alarm=player_alarm,
        player_confidence_pct=conf,
        question_cost=S.question_cost,
    )
    S.round_result = result
    S.round_resolved = True

    if not is_tutorial:
        S.rounds_played += 1
        S.total_points += result.round_points
        if result.streak_alive:
            S.streak += 1
            S.best_streak = max(S.best_streak, S.streak)
        else:
            S.streak = 0
        S.history.append({"confidence": conf / 100.0, "is_outbreak": scenario.is_outbreak})

    if is_tutorial:
        S.tut_step += 1

    st.rerun()

st.markdown('<div class="foot">Educational simulation only — not a real public health system.</div>', unsafe_allow_html=True)
