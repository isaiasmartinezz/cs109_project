"""Home — clean entry point."""
import streamlit as st
from src.leaderboard import load_leaderboard

st.markdown("""<style>
.title{font-size:2.5rem;font-weight:700;color:#00d4aa;margin-bottom:.1rem;letter-spacing:-.5px}
.sub{font-size:1.15rem;color:#a0a0a0;margin-bottom:1.2rem;font-style:italic}
.steps{display:flex;gap:1rem;margin:1rem 0}
.step-item{flex:1;text-align:center;padding:.7rem;background:rgba(26,31,46,.6);border:1px solid rgba(255,255,255,.06);border-radius:10px}
.step-item .num{font-size:1.4rem;color:#00d4aa;font-weight:700}
.step-item .lbl{font-size:.82rem;color:#b0b0b0;margin-top:.15rem}
.card{background:rgba(26,31,46,.8);border:1px solid rgba(0,212,170,.2);border-radius:12px;padding:1rem;margin-bottom:.6rem}
.card h3{color:#00d4aa;margin-top:0;font-size:1.05rem}.card p{color:#c0c0c0;font-size:.86rem;margin:0}
.foot{text-align:center;color:#666;font-size:.72rem;margin-top:2rem;padding-top:.6rem;border-top:1px solid rgba(255,255,255,.06)}
</style>""", unsafe_allow_html=True)

st.markdown('<div class="title">Is It an Outbreak?</div>', unsafe_allow_html=True)
st.markdown('<div class="sub">A probability game about biosurveillance under uncertainty — Stanford CS109</div>', unsafe_allow_html=True)

st.markdown("""
You receive a suspicious clue about a possible disease outbreak.
Ask follow-up questions, weigh the evidence, and decide:
**is this real, or just noise?**
""")

st.markdown("""
<div class="steps">
<div class="step-item"><div class="num">1</div><div class="lbl">Read the clue</div></div>
<div class="step-item"><div class="num">2</div><div class="lbl">Ask questions</div></div>
<div class="step-item"><div class="num">3</div><div class="lbl">Submit your call</div></div>
</div>
""", unsafe_allow_html=True)

c1, c2, c3 = st.columns(3)
with c1:
    st.markdown('<div class="card"><h3>🎮 Play</h3><p>Fast rounds. Build your streak. Wrong call = game over.</p></div>', unsafe_allow_html=True)
    if st.button("Start Playing →", use_container_width=True, type="primary"):
        st.switch_page("pages/2_Play.py")
with c2:
    st.markdown('<div class="card"><h3>📖 Guided Demo</h3><p>Learn the game step by step with a scripted case.</p></div>', unsafe_allow_html=True)
    if st.button("Start Demo →", use_container_width=True):
        st.session_state._start_tutorial = True
        st.switch_page("pages/2_Play.py")
with c3:
    st.markdown('<div class="card"><h3>📊 Stats</h3><p>Calibration, accuracy, and your leaderboard.</p></div>', unsafe_allow_html=True)
    if st.button("View Stats →", use_container_width=True):
        st.switch_page("pages/3_Stats.py")

# Leaderboard preview
board = load_leaderboard()
if board:
    st.markdown("---")
    st.markdown("**Leaderboard**")
    for i, e in enumerate(board[:5]):
        medal = "🥇🥈🥉"[i] if i < 3 else f"{i+1}."
        st.caption(f"{medal} Streak **{e['best_streak']}** · {e['total_points']} pts — {e['player_name']}")

with st.expander("CS109 Concepts"):
    st.markdown("""
    **Conditional Probability** — P(signal | outbreak) vs P(signal | no outbreak)

    **Bayes' Theorem** — belief updates as evidence arrives

    **Calibration** — do your 70% predictions come true 70% of the time?

    **Proper Scoring** — Brier score rewards honest probability estimates

    **Signal Reliability** — not all evidence is equally trustworthy

    **False Positives** — noisy signals can mislead
    """)

st.markdown('<div class="foot">Educational simulation only — not a real public health system. · Stanford CS109</div>', unsafe_allow_html=True)
