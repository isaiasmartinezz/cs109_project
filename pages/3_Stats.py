"""Stats / Calibration page."""
import streamlit as st
from src.calibration import compute_calibration_data, calibration_summary
from src.plots import calibration_chart
from src.leaderboard import load_leaderboard, save_entry, LeaderboardEntry

st.markdown("""<style>
.foot{text-align:center;color:#555;font-size:.68rem;margin-top:1.5rem;padding-top:.5rem;border-top:1px solid rgba(255,255,255,.05)}
</style>""", unsafe_allow_html=True)

st.markdown("## Your Stats")

S = st.session_state

if "history" not in S or not S.history:
    st.info("Play some rounds first to see your stats.")
    st.stop()

history = S.history

# Summary metrics
st.markdown("---")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rounds Played", S.get("rounds_played", 0))
c2.metric("Current Streak", S.get("streak", 0))
c3.metric("Best Streak", S.get("best_streak", 0))
c4.metric("Total Points", S.get("total_points", 0))

st.markdown("---")
st.markdown("### Calibration")
st.caption(calibration_summary(history))

centers, fracs, counts = compute_calibration_data(history, n_bins=5)
if centers:
    fig = calibration_chart(centers, fracs, counts)
    st.plotly_chart(fig, use_container_width=True)
    st.caption("If you're well calibrated, dots land on the dashed line: your 70% predictions should be outbreaks ~70% of the time. Compare your calibration to the logistic model in **AI Surveillance Models** → Calibration Analysis.")

# Accuracy breakdown
st.markdown("---")
st.markdown("### Accuracy")
total = len(history)
correct = sum(1 for h in history if (h["confidence"] >= 0.5) == h["is_outbreak"])
st.metric("Accuracy (at 50% threshold)", f"{correct/total:.0%}" if total else "—")

avg_conf = sum(h["confidence"] for h in history) / total
avg_brier = sum((h["confidence"] - (1.0 if h["is_outbreak"] else 0.0)) ** 2 for h in history) / total
st.caption(f"Average confidence: {avg_conf:.0%} · Average Brier score: {avg_brier:.3f}")

# Save to leaderboard
st.markdown("---")
st.markdown("### Save to Leaderboard")
pname = st.text_input("Your name", value="Player", max_chars=30, key="lb_name")
if st.button("Save Score", type="primary", use_container_width=True, key="lb_save"):
    save_entry(LeaderboardEntry(
        player_name=pname,
        best_streak=S.get("best_streak", 0),
        total_points=S.get("total_points", 0),
        rounds_played=S.get("rounds_played", 0),
        avg_brier=round(avg_brier, 3),
    ))
    st.success("Saved!")

# Leaderboard
board = load_leaderboard()
if board:
    st.markdown("---")
    st.markdown("### Leaderboard")
    for i, e in enumerate(board[:10]):
        medal = "🥇🥈🥉"[i] if i < 3 else f"{i+1}."
        st.caption(f"{medal} Streak **{e['best_streak']}** · {e['total_points']} pts · Brier {e['avg_brier']:.3f} — {e['player_name']}")

st.markdown('<div class="foot">Educational simulation only — not a real public health system.</div>', unsafe_allow_html=True)
